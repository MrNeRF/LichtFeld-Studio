/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "training/components/background_sh.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/background_sh_math.hpp"
#include "training/kernels/parent_projection.cuh"
#include "training/rasterization/fast_rasterizer.hpp"

#include "gut_camera_model_cuda.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <glm/glm.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <sstream>
#include <vector>

namespace {

    using lfs::core::Camera;
    using lfs::core::CameraModelType;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::BackgroundSH;
    using lfs::training::BackgroundSHConfig;
    using lfs::training::BackgroundSHMask;
    using lfs::training::ParallaxViewInput;
    namespace sky = lfs::training::background_sh;

    constexpr int kW = 32;
    constexpr int kH = 24;
    constexpr double kPi = 3.14159265358979323846;

    std::unique_ptr<Camera> make_camera(const std::array<float, 9>& r, const int w = kW, const int h = kH,
                                        const CameraModelType model = CameraModelType::PINHOLE) {
        auto rot = Tensor::from_vector(std::vector<float>(r.begin(), r.end()), {3, 3}, Device::CPU);
        auto t = Tensor::from_vector(std::vector<float>{0.3f, -0.2f, 1.1f}, {3}, Device::CPU);
        return std::make_unique<Camera>(rot, t, 24.0f, 22.0f, w * 0.5f, h * 0.5f, Tensor{}, Tensor{},
                                        model, "sky", std::filesystem::path{}, std::filesystem::path{}, w, h, 0);
    }

    std::array<float, 9> test_rot() {
        const float cy = std::cos(0.6f), sy = std::sin(0.6f), cp = std::cos(-0.35f), sp = std::sin(-0.35f);
        return {cy, 0.0f, sy, sp * sy, cp, -sp * cy, -cp * sy, sp, cp * cy};
    }

    std::vector<glm::dvec3> host_directions(const Camera& cam) {
        const auto w2c = cam.world_view_transform().cpu().to_vector();
        const auto [fx, fy, cx, cy] = cam.get_intrinsics();
        const int w = cam.image_width(), h = cam.image_height();
        std::vector<glm::dvec3> dirs(static_cast<size_t>(w * h));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double cdir[3], wdir[3];
                sky::camera_ray<double>(static_cast<int>(cam.camera_model_type()), x, y, w, h, fx, fy, cx, cy, cdir);
                sky::world_direction<double>(w2c.data(), cdir, wdir);
                dirs[static_cast<size_t>(y * w + x)] = glm::normalize(glm::dvec3(wdir[0], wdir[1], wdir[2]));
            }
        return dirs;
    }

    std::vector<double> host_raw(const std::vector<glm::dvec3>& dirs, const std::vector<double>& coeffs) {
        const size_t n = dirs.size();
        std::vector<double> raw(3 * n);
        double b[sky::kMaxCoeffs];
        for (size_t p = 0; p < n; ++p) {
            sky::eval_basis<3, double>(dirs[p].x, dirs[p].y, dirs[p].z, b);
            for (int c = 0; c < 3; ++c) {
                double v = sky::kColorOffset;
                for (int k = 0; k < sky::kMaxCoeffs; ++k)
                    v += coeffs[3 * k + c] * b[k];
                raw[c * n + p] = v;
            }
        }
        return raw;
    }

    std::array<double, 9> look_at_w2c(const glm::dvec3& eye, const glm::dvec3& target) {
        const glm::dvec3 f = glm::normalize(target - eye);
        const glm::dvec3 r = glm::normalize(glm::cross(f, glm::dvec3(0.0, -1.0, 0.0)));
        const glm::dvec3 d = glm::cross(f, r);
        return {r.x, r.y, r.z, d.x, d.y, d.z, f.x, f.y, f.z};
    }

    std::vector<ParallaxViewInput> make_outdoor_views(const int n_views, const int w, const int h) {
        std::vector<ParallaxViewInput> views;
        views.reserve(static_cast<size_t>(n_views));
        const double fx = 0.75 * w, fy = 0.75 * w, cx = 0.5 * w, cy = 0.5 * h;
        for (int i = 0; i < n_views; ++i) {
            const double ang = 2.0 * kPi * i / n_views;
            const glm::dvec3 eye(10.0 * std::cos(ang), -1.0, 10.0 * std::sin(ang));
            const glm::dvec3 target(eye.x - std::cos(ang + 0.35), eye.y + 0.05, eye.z - std::sin(ang + 0.35));
            const auto R = look_at_w2c(eye, target);
            ParallaxViewInput v{.rotation_w2c = R,
                                .cam_center = {eye.x, eye.y, eye.z},
                                .fx = fx,
                                .fy = fy,
                                .cx = cx,
                                .cy = cy,
                                .model = sky::kModelPinhole,
                                .width = w,
                                .height = h,
                                .rgb_hwc = std::vector<float>(static_cast<size_t>(w * h * 3))};
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    double cd[3];
                    sky::camera_ray<double>(sky::kModelPinhole, x, y, w, h, fx, fy, cx, cy, cd);
                    const glm::dvec3 d = glm::normalize(glm::dvec3(
                        R[0] * cd[0] + R[3] * cd[1] + R[6] * cd[2],
                        R[1] * cd[0] + R[4] * cd[1] + R[7] * cd[2],
                        R[2] * cd[0] + R[5] * cd[1] + R[8] * cd[2]));
                    const double el = std::clamp(-d.y, 0.0, 1.0);
                    const double tex = 0.07 * (((x ^ y) & 1) ? 1.0 : -1.0);
                    const glm::dvec3 rgb =
                        (-d.y > 0.08) ? glm::dvec3(0.84 - 0.22 * el + 0.04 * d.x, 0.86 - 0.08 * el, 0.90 + 0.06 * el)
                                      : glm::dvec3(0.20 + tex, 0.24 + tex, 0.18 + tex);
                    const size_t base = static_cast<size_t>(y * w + x) * 3;
                    for (int c = 0; c < 3; ++c)
                        v.rgb_hwc[base + c] = static_cast<float>(std::clamp(rgb[c], 0.0, 1.0));
                }
            views.push_back(std::move(v));
        }
        return views;
    }

    double min_raw_4pi(const std::vector<float>& coeffs) {
        double basis[sky::kMaxCoeffs]{};
        double mn = std::numeric_limits<double>::infinity();
        for (int ie = 0; ie < 24; ++ie) {
            const double se = -1.0 + 2.0 * (ie + 0.5) / 24.0;
            const double ce = std::sqrt(std::max(0.0, 1.0 - se * se));
            for (int ia = 0; ia < 48; ++ia) {
                const double phi = 2.0 * kPi * (ia + 0.5) / 48.0;
                sky::eval_basis<3, double>(ce * std::cos(phi), -se, ce * std::sin(phi), basis);
                for (int c = 0; c < 3; ++c) {
                    double v = sky::kColorOffset;
                    for (int k = 0; k < sky::kMaxCoeffs; ++k)
                        v += coeffs[3 * k + c] * basis[k];
                    mn = std::min(mn, v);
                }
            }
        }
        return mn;
    }

} // namespace

TEST(BackgroundShTest, ForwardBackwardMatchCentralDifferencesMaskAndUpwardRecovery) {
    const auto cam = make_camera(test_rot());
    const auto dirs = host_directions(*cam);
    const size_t n = dirs.size();

    std::vector<double> coeffs(48, 0.0);
    for (size_t i = 0; i < 48; ++i)
        coeffs[i] = 0.08 * std::sin(static_cast<double>(i) * 1.3 + 0.4);
    coeffs[0] = 0.6;
    coeffs[1] = -0.5;
    coeffs[2] = -1.85; // straddles ReLU clamp

    BackgroundSH sky_bg(3);
    sky_bg.set_coefficient_values(std::vector<float>(coeffs.begin(), coeffs.end()));

    // Forward matches host reference + masked kept pixels show kept_background.
    Tensor out;
    std::vector<float> mask_v(n, 0.0f);
    for (size_t p = 0; p < n; ++p)
        mask_v[p] = (p % 3 == 0) ? 1.0f : 0.0f;
    const Tensor kept_bg = Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, 0.123f, Device::CUDA);
    const BackgroundSHMask mask{.mask = Tensor::from_vector(mask_v, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                                .segment_and_ignore = true};
    sky_bg.render(*cam, out, &mask, kept_bg);
    Tensor solid;
    sky_bg.render(*cam, solid, &mask, {}, std::array{0.123f, 0.123f, 0.123f});
    EXPECT_EQ(solid.to_vector(), out.to_vector());
    const auto rendered = out.to_vector();
    const auto raw = host_raw(dirs, coeffs);
    for (size_t p = 0; p < n; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double expected = mask_v[p] > 0.5f ? 0.123 : std::max(raw[c * n + p], 0.0);
            EXPECT_NEAR(rendered[c * n + p], expected, 1e-5);
        }
    }

    // Backward matches float64 central differences (keeping clamped pixels non-negative g so FD is smooth).
    std::vector<double> g(3 * n), alpha(n);
    for (size_t p = 0; p < n; ++p) {
        alpha[p] = (p % 5) * 0.2;
        bool near_zero = false;
        for (int c = 0; c < 3; ++c) {
            double gv = 0.5 * std::cos(static_cast<double>(c * n + p) * 0.37);
            if (raw[c * n + p] <= 0.0)
                gv = std::abs(gv);
            if (std::abs(raw[c * n + p]) < 2e-3)
                near_zero = true;
            g[c * n + p] = gv;
        }
        if (near_zero)
            alpha[p] = 1.0;
    }
    const auto eval_loss = [&](const std::vector<double>& cvec) {
        const auto r = host_raw(dirs, cvec);
        double loss = 0.0;
        for (size_t p = 0; p < n; ++p)
            for (int c = 0; c < 3; ++c)
                loss += g[c * n + p] * (1.0 - alpha[p]) * (1.0 - mask_v[p]) * std::max(r[c * n + p], 0.0);
        return loss;
    };
    sky_bg.zero_grad();
    sky_bg.backward(*cam,
                    Tensor::from_vector(std::vector<float>(g.begin(), g.end()),
                                        {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                    Tensor::from_vector(std::vector<float>(alpha.begin(), alpha.end()),
                                        {1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                    &mask);
    const auto grad = sky_bg.grad().to_vector();
    constexpr double eps = 1e-5;
    for (size_t i = 0; i < 48; ++i) {
        auto plus = coeffs, minus = coeffs;
        plus[i] += eps;
        minus[i] -= eps;
        const double fd = (eval_loss(plus) - eval_loss(minus)) / (2.0 * eps);
        EXPECT_NEAR(grad[i], fd, 1e-4 * std::abs(fd) + 1e-4) << "coeff=" << i;
    }

    // One-sided upward recovery unblocks negative lobes when open, but stays bitwise 0 when closed-black.
    const float dark_dc = static_cast<float>((-0.05 - 0.5) / 0.28209479177387814);
    std::vector<float> dark(48, 0.0f);
    dark[0] = dark[1] = dark[2] = dark_dc;
    BackgroundSH open_dark(3);
    open_dark.set_coefficient_values(dark); // c_init is zero -> NOT closed_black
    ASSERT_FALSE(open_dark.is_closed_black());
    const Tensor neg_g = Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -1.0f, Device::CUDA);
    const Tensor zero_a = Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    open_dark.backward(*cam, neg_g, zero_a);
    EXPECT_LT(open_dark.grad().to_vector()[0], -10.0f);

    BackgroundSH locked_dark(3);
    locked_dark.set_coefficient_values(dark);
    locked_dark.set_prior_anchor(dark, {0.0f, -1.0f, 0.0f});
    ASSERT_TRUE(locked_dark.is_closed_black());
    locked_dark.backward(*cam, neg_g, zero_a);
    for (const float gv : locked_dark.grad().to_vector())
        EXPECT_EQ(gv, 0.0f);
}

TEST(BackgroundShTest, AdamRegularizersKeepFull4PiPositiveWithoutBlackSeams) {
    BackgroundSH sky_bg(3);
    std::vector<float> bad(48, 0.0f);
    bad[0] = bad[1] = bad[2] = 0.5f;
    bad[9] = -1.8f; // drives negative lobe on part of the sphere
    sky_bg.set_coefficient_values(bad);
    ASSERT_LT(min_raw_4pi(sky_bg.coefficient_values()), -0.2);

    for (int s = 0; s < 800; ++s) {
        sky_bg.zero_grad();
        sky_bg.step();
    }
    EXPECT_GT(min_raw_4pi(sky_bg.coefficient_values()), 0.0);
}

TEST(BackgroundShTest, RollingSkyRaysAndEvidenceUseCroppedSensorTime) {
    namespace kernels = lfs::training::kernels;
    using Shutter = fast_lfs::rasterization::RollingShutterParams;
    constexpr int w = 32, h = 24, n = w * h;
    constexpr int x = 6, y = 5, sample = y * w + x;
    const auto pose = [](float u) {
        const float angle = 0.6f * (u - 0.5f);
        const float c = std::cos(angle), s = std::sin(angle);
        return Tensor::from_vector(std::vector<float>{
                                       c, 0, s, 0.6f * (u - 0.5f), 0, 1, 0, 0.4f * (u - 0.5f),
                                       -s, 0, c, 0, 0, 0, 0, 1},
                                   {4, 4}, Device::CUDA);
    };
    const auto start = pose(0), mid = pose(0.5f), end = pose(1);
    const auto coeffs = Tensor::from_vector(std::vector<float>{
                                                0, 0, 0, 0.5f, 0, 0, 0, 0.5f, 0, 0, 0, 0.5f},
                                            {4, 3}, Device::CUDA);
    const auto center = Tensor::zeros({3}, Device::CUDA);
    const auto opacity = Tensor::zeros({1}, Device::CUDA);
    const auto alpha = Tensor::zeros({h, w}, Device::CUDA);
    const auto seal = Tensor::full({h, w}, -2.f, Device::CUDA);
    std::vector<float> one(n);
    one[sample] = 1.f;
    const auto valid = Tensor::from_vector(one, {h, w}, Device::CUDA);
    one.resize(3 * n);
    const auto grad = Tensor::from_vector(one, {3, h, w}, Device::CUDA);
    for (int direction : {Shutter::TopToBottom, Shutter::RightToLeft}) {
        const kernels::BackgroundShCamera cam{
            .world_to_camera = mid.ptr<float>(),
            .fx = 30.f,
            .fy = 30.f,
            .cx = 16.f,
            .cy = 12.f,
            .width = w,
            .height = h,
            .model = sky::kModelPinhole,
            .shutter = {start.ptr<float>(), end.ptr<float>(), direction, 80, 60, 9, 7}};
        const double u = direction == Shutter::TopToBottom ? (y + 7.) / 59. : 1. - (x + 9.) / 79.;
        const double c = std::cos(0.6 * (u - 0.5)), s = std::sin(0.6 * (u - 0.5));
        const auto rotate_back = [&](glm::dvec3 p) {
            return glm::dvec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
        };
        const glm::dvec3 ray((x + 0.5 - cam.cx) / cam.fx, (y + 0.5 - cam.cy) / cam.fy, 1.);
        const auto dir = glm::normalize(rotate_back(ray));
        double basis[4];
        sky::eval_basis<1, double>(dir.x, dir.y, dir.z, basis);
        auto rgb = Tensor::zeros({3, h, w}, Device::CUDA);
        auto gc = Tensor::zeros({4, 3}, Device::CUDA);
        kernels::launch_background_sh_forward(coeffs.ptr<float>(), 1, cam, {}, nullptr, rgb.ptr<float>());
        kernels::launch_background_sh_backward(coeffs.ptr<float>(), 1, cam, {}, grad.ptr<float>(),
                                               alpha.ptr<float>(), gc.ptr<float>());
        const auto rendered = rgb.cpu().to_vector(), gradient = gc.cpu().to_vector();
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(rendered[i * n + sample], sky::kColorOffset + 0.5 * basis[i + 1], 2.e-6);
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(gradient[3 * i], basis[i], 2.e-6);

        // Construct a world point hitting the sole valid pixel exactly at its acquisition time.
        const auto p = rotate_back(3. * ray - (u - 0.5) * glm::dvec3(0.6, 0.4, 0.));
        const auto means = Tensor::from_vector(std::vector<float>{float(p.x), float(p.y), float(p.z)},
                                               {1, 3}, Device::CUDA);
        auto votes = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
        auto* counts = reinterpret_cast<uint32_t*>(votes.ptr<int32_t>());
        const float up[3] = {0, 0, 1};
        kernels::launch_accumulate_sfm_sky_evidence(
            means.ptr<float>(), opacity.ptr<float>(), 1, cam, coeffs.ptr<float>(), 1, nullptr,
            rgb.ptr<float>(), kernels::FloatImageView(rgb), kernels::PhotoCHW(rgb.data_ptr(), false),
            seal.ptr<float>(), nullptr, valid.ptr<float>(), alpha.ptr<float>(), alpha.ptr<float>(),
            center.ptr<float>(), up, counts, counts + 1, counts + 2);
        EXPECT_EQ(votes.cpu().to_vector_int(), (std::vector<int>{1, 1, 0}));
    }
}

TEST(BackgroundShTest, SkyVoteCheckpointKeepsOnlyMatchingResolution) {
    BackgroundSH source(0);
    source.set_render_factor(2);
    auto& votes = source.prepare_sky_votes(1);
    votes.vis.fill_(3);
    votes.sky.fill_(2);
    votes.views = 3;
    std::stringstream sky_state, window;
    source.serialize(sky_state);
    source.serialize_sky_votes(window);
    auto state = BackgroundSH::deserialize(sky_state);
    state.sky_votes = BackgroundSH::deserialize_sky_votes(window, 1);
    BackgroundSH resumed(0);
    resumed.adopt(std::move(state));
    resumed.set_render_factor(2);
    EXPECT_EQ(resumed.prepare_sky_votes(1).views, 3);
    EXPECT_EQ(resumed.sky_votes().sky.cpu().to_vector_int(), std::vector<int>{2});
    resumed.set_render_factor(1);
    EXPECT_EQ(resumed.prepare_sky_votes(1).views, 0);
    EXPECT_EQ(resumed.sky_votes().sky.cpu().to_vector_int(), std::vector<int>{0});

    std::stringstream legacy;
    const int32_t views = votes.views;
    legacy.write(reinterpret_cast<const char*>(&views), sizeof(views));
    legacy << votes.vis << votes.sky << votes.fg;
    EXPECT_EQ(BackgroundSH::deserialize_sky_votes(legacy, 1).views, 0);
}

TEST(BackgroundShTest, SerializeRoundTripsAndRejectsMalformedData) {
    BackgroundSH sky_bg(3);
    std::vector<float> c(48, 0.0f);
    for (size_t i = 0; i < 48; ++i)
        c[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    sky_bg.set_coefficient_values(c);
    sky_bg.set_prior_anchor(c, {0.2f, -0.95f, 0.24f});
    sky_bg.step();

    std::ostringstream out(std::ios::binary);
    sky_bg.serialize(out);
    const std::string blob = out.str();

    std::istringstream in(blob, std::ios::binary);
    BackgroundSH restored(0);
    restored.adopt(BackgroundSH::deserialize(in));
    EXPECT_EQ(restored.degree(), 3);
    EXPECT_EQ(restored.step_count(), 1);
    EXPECT_EQ(restored.values().to_vector(), sky_bg.values().to_vector());
    EXPECT_EQ(restored.c_init().to_vector(), sky_bg.c_init().to_vector());
    EXPECT_EQ(restored.up_axis(), sky_bg.up_axis());

    // Bad version, degree > 3, and truncated streams throw.
    for (const std::pair<size_t, uint32_t>& corrupt : std::array<std::pair<size_t, uint32_t>, 2>{{{0, 99u}, {4, 4u}}}) {
        std::string bad = blob;
        std::memcpy(bad.data() + corrupt.first, &corrupt.second, sizeof(uint32_t));
        std::istringstream bad_in(bad, std::ios::binary);
        EXPECT_THROW((void)BackgroundSH::deserialize(bad_in), std::runtime_error);
    }
    std::istringstream trunc(blob.substr(0, blob.size() / 2), std::ios::binary);
    EXPECT_THROW((void)BackgroundSH::deserialize(trunc), std::runtime_error);
}

TEST(BackgroundShTest, ParallaxPriorFitsOutdoorSkyAndLocksClosedSceneBlack) {
    // Outdoor scene: recovers upper sky accurately and keeps full 4pi positive.
    const auto outdoor = make_outdoor_views(24, 48, 36);
    BackgroundSH sky_bg(3);
    const auto summary = sky_bg.fit_parallax_prior_from_views(outdoor);
    EXPECT_FALSE(summary.closed_scene);
    EXPECT_FALSE(sky_bg.is_closed_black());
    EXPECT_GT(summary.stage2_bins, 20);
    EXPECT_GT(min_raw_4pi(sky_bg.coefficient_values()), 0.0);

    // Closed textured box (no consistent infinity sky): locks pitch-black and remains invariant.
    auto closed = outdoor;
    for (size_t i = 0; i < closed.size(); ++i)
        for (size_t p = 0; p < closed[i].rgb_hwc.size(); p += 3) {
            const float pat = (((p / 3 + i * 7) & 1u) ? 0.35f : 0.15f);
            closed[i].rgb_hwc[p + 0] = pat;
            closed[i].rgb_hwc[p + 1] = pat;
            closed[i].rgb_hwc[p + 2] = pat;
        }
    BackgroundSH closed_sky(3);
    const auto closed_summary = closed_sky.fit_parallax_prior_from_views(closed);
    EXPECT_TRUE(closed_summary.closed_scene);
    EXPECT_TRUE(closed_sky.is_closed_black());
    const auto cam = make_camera(test_rot());
    Tensor rendered;
    closed_sky.render(*cam, rendered);
    for (const float px : rendered.to_vector())
        EXPECT_EQ(px, 0.0f);
    closed_sky.backward(*cam, Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -1.0f, Device::CUDA),
                        Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA));
    closed_sky.step();
    EXPECT_TRUE(closed_sky.is_closed_black());
}

TEST(BackgroundShTest, ParallaxPriorDiskLoaderMatchesInMemoryFit) {
    const auto views = make_outdoor_views(24, 48, 36);
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_sky_prior_disk_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    std::vector<std::shared_ptr<Camera>> cams;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& v = views[i];
        const auto path = tmp / ("v_" + std::to_string(i) + ".png");
        std::vector<uint8_t> u8(v.rgb_hwc.size());
        for (size_t j = 0; j < v.rgb_hwc.size(); ++j)
            u8[j] = static_cast<uint8_t>(std::lround(std::clamp(v.rgb_hwc[j], 0.0f, 1.0f) * 255.0f));
        ASSERT_TRUE(lfs::core::save_png(path, u8.data(), v.width, v.height, 3, 8, 1));

        std::vector<float> rf(v.rotation_w2c.begin(), v.rotation_w2c.end());
        std::vector<float> tf(3);
        for (int r = 0; r < 3; ++r)
            tf[r] = -static_cast<float>(v.rotation_w2c[r * 3 + 0] * v.cam_center[0] +
                                        v.rotation_w2c[r * 3 + 1] * v.cam_center[1] +
                                        v.rotation_w2c[r * 3 + 2] * v.cam_center[2]);
        cams.push_back(std::make_shared<Camera>(
            Tensor::from_vector(rf, {3, 3}, Device::CPU), Tensor::from_vector(tf, {3}, Device::CPU),
            static_cast<float>(v.fx), static_cast<float>(v.fy), static_cast<float>(v.cx), static_cast<float>(v.cy),
            Tensor{}, Tensor{}, CameraModelType::PINHOLE, path.filename().string(), path, std::filesystem::path{},
            v.width, v.height, static_cast<int>(i)));
    }

    BackgroundSH disk_sky(3), mem_sky(3);
    const auto s_disk = disk_sky.fit_parallax_prior(cams);
    const auto s_mem = mem_sky.fit_parallax_prior_from_views(views);
    std::filesystem::remove_all(tmp);

    EXPECT_EQ(s_disk.closed_scene, s_mem.closed_scene);
    EXPECT_FALSE(s_disk.closed_scene);
    const auto c_disk = disk_sky.coefficient_values();
    const auto c_mem = mem_sky.coefficient_values();
    ASSERT_EQ(c_disk.size(), c_mem.size());
    for (size_t i = 0; i < c_disk.size(); ++i)
        EXPECT_NEAR(c_disk[i], c_mem[i], 2e-2f) << "coeff=" << i;
}

TEST(BackgroundShTest, ParallaxPriorRecoversSplitFisheyeViewsAndOccludedCourtyardSky) {
    // 1) Split pinhole views cut from raw equidistant fisheye photos: fit_parallax_prior must
    //    deduplicate by photograph_uid, undo view_rotation (R_src = V * R_view), and read
    //    source fisheye intrinsics from undistort_params so split-view training recovers the
    //    exact same open sky as direct fisheye cameras.
    constexpr int kN = 20;
    constexpr int kSize = 64;
    const double src_fx = 19.0, src_fy = 19.0, src_cx = 32.0, src_cy = 32.0;
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_sky_split_fisheye_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    // 5 rotated view faces (non-identity tilted side FIRST so deduplication strictly exercises
    // R_src = V * R_view rather than identity), row-major V: dst -> src.
    const float c45 = std::cos(0.75f), s45 = std::sin(0.75f);
    const std::array<std::array<float, 9>, 5> face_rots = {{
        {c45, 0, s45, 0, 1, 0, -s45, 0, c45},
        {1, 0, 0, 0, 1, 0, 0, 0, 1},
        {c45, 0, -s45, 0, 1, 0, s45, 0, c45},
        {1, 0, 0, 0, c45, -s45, 0, s45, c45},
        {1, 0, 0, 0, c45, s45, 0, -s45, c45},
    }};

    std::vector<std::shared_ptr<Camera>> src_cams;
    std::vector<std::shared_ptr<Camera>> split_views;
    int next_uid = 1000;
    for (int i = 0; i < kN; ++i) {
        const double ang = 2.0 * kPi * i / kN;
        const glm::dvec3 eye(8.0 * std::cos(ang), -1.0, 8.0 * std::sin(ang));
        const glm::dvec3 target(eye.x - std::cos(ang + 0.25), eye.y + 0.02, eye.z - std::sin(ang + 0.25));
        const auto R = look_at_w2c(eye, target);
        std::vector<uint8_t> u8(static_cast<size_t>(kSize * kSize * 3), 0);
        for (int y = 0; y < kSize; ++y) {
            for (int x = 0; x < kSize; ++x) {
                const double u = (x + 0.5 - src_cx) / src_fx;
                const double v = (y + 0.5 - src_cy) / src_fy;
                if (std::hypot(u, v) >= 0.49 * kPi)
                    continue;
                double cd[3];
                sky::camera_ray<double>(sky::kModelFisheye, x, y, kSize, kSize, src_fx, src_fy, src_cx, src_cy, cd);
                const glm::dvec3 d = glm::normalize(glm::dvec3(
                    R[0] * cd[0] + R[3] * cd[1] + R[6] * cd[2],
                    R[1] * cd[0] + R[4] * cd[1] + R[7] * cd[2],
                    R[2] * cd[0] + R[5] * cd[1] + R[8] * cd[2]));
                const double el = std::clamp(-d.y, 0.0, 1.0);
                const glm::dvec3 rgb =
                    (-d.y > 0.12) ? glm::dvec3(0.68 - 0.12 * el, 0.78 - 0.04 * el, 0.94)
                                  : glm::dvec3(0.22, 0.24, 0.20);
                const size_t base = static_cast<size_t>(y * kSize + x) * 3;
                for (int c = 0; c < 3; ++c)
                    u8[base + c] = static_cast<uint8_t>(std::lround(std::clamp(rgb[c], 0.0, 1.0) * 255.0));
            }
        }
        const auto path = tmp / ("fish_" + std::to_string(i) + ".png");
        ASSERT_TRUE(lfs::core::save_png(path, u8.data(), kSize, kSize, 3, 8, 1));

        std::vector<float> rf(R.begin(), R.end());
        std::vector<float> tf(3);
        for (int r = 0; r < 3; ++r)
            tf[r] = -static_cast<float>(R[r * 3 + 0] * eye.x + R[r * 3 + 1] * eye.y + R[r * 3 + 2] * eye.z);
        auto src = std::make_shared<Camera>(
            Tensor::from_vector(rf, {3, 3}, Device::CPU), Tensor::from_vector(tf, {3}, Device::CPU),
            static_cast<float>(src_fx), static_cast<float>(src_fy),
            static_cast<float>(src_cx), static_cast<float>(src_cy),
            Tensor{}, Tensor{}, CameraModelType::FISHEYE, path.filename().string(), path, std::filesystem::path{},
            kSize, kSize, i);
        src_cams.push_back(src);

        for (size_t f = 0; f < face_rots.size(); ++f) {
            lfs::core::UndistortParams up{};
            up.src_fx = static_cast<float>(src_fx);
            up.src_fy = static_cast<float>(src_fy);
            up.src_cx = static_cast<float>(src_cx);
            up.src_cy = static_cast<float>(src_cy);
            up.dst_fx = 24.0f;
            up.dst_fy = 24.0f;
            up.dst_cx = 16.0f;
            up.dst_cy = 16.0f;
            up.src_width = kSize;
            up.src_height = kSize;
            up.dst_width = 32;
            up.dst_height = 32;
            up.model_type = CameraModelType::FISHEYE;
            up.view = true;
            std::copy(face_rots[f].begin(), face_rots[f].end(), std::begin(up.view_rotation));
            split_views.push_back(src->make_pinhole_view(up, next_uid++, "face_" + std::to_string(next_uid)));
        }
    }

    BackgroundSH src_sky(3), split_sky(3);
    const auto s_src = src_sky.fit_parallax_prior(src_cams);
    const auto s_split = split_sky.fit_parallax_prior(split_views);
    std::filesystem::remove_all(tmp);

    EXPECT_FALSE(s_src.closed_scene);
    EXPECT_FALSE(s_split.closed_scene);
    EXPECT_FALSE(split_sky.is_closed_black());
    EXPECT_EQ(s_split.views_used, kN); // 100 split faces deduplicated back to 20 source photos
    const auto c_src = src_sky.coefficient_values();
    const auto c_split = split_sky.coefficient_values();
    ASSERT_EQ(c_src.size(), c_split.size());
    for (size_t i = 0; i < c_src.size(); ++i)
        EXPECT_NEAR(c_split[i], c_src[i], 1e-4f) << "coeff=" << i;

    // 2) Partially occluded outdoor courtyard (60% of cameras under dark stone roof, 40% see open sky):
    //    must recover the bright sky rather than locking closed-black on untrimmed Stage-1 variance.
    auto courtyard = make_outdoor_views(60, 48, 36);
    for (size_t i = 0; i < courtyard.size(); ++i) {
        if ((i % 5) < 3) { // 60% occluded overhead by smooth dark stone vaulting
            for (size_t p = 0; p < courtyard[i].rgb_hwc.size(); p += 3) {
                courtyard[i].rgb_hwc[p + 0] = 0.24f;
                courtyard[i].rgb_hwc[p + 1] = 0.22f;
                courtyard[i].rgb_hwc[p + 2] = 0.20f;
            }
        }
    }
    BackgroundSH courtyard_sky(3);
    const auto s_court = courtyard_sky.fit_parallax_prior_from_views(courtyard);
    EXPECT_FALSE(s_court.closed_scene);
    EXPECT_FALSE(courtyard_sky.is_closed_black());
    EXPECT_GT(s_court.stage2_bins, 20);
    EXPECT_GT(min_raw_4pi(courtyard_sky.coefficient_values()), 0.0);

    // 3) sky_camera() on an undistorted FISHEYE camera (non-split) must render PINHOLE rays.
    const auto r_arr = test_rot();
    auto rot_t = Tensor::from_vector(std::vector<float>(r_arr.begin(), r_arr.end()), {3, 3}, Device::CPU);
    auto t_t = Tensor::from_vector(std::vector<float>{0.3f, -0.2f, 1.1f}, {3}, Device::CPU);
    Camera pinhole_cam(rot_t, t_t, 24.0f, 22.0f, 16.0f, 12.0f, Tensor{}, Tensor{},
                       CameraModelType::PINHOLE, "pin", {}, {}, kW, kH, 0);
    Camera undist_fish(rot_t, t_t, 24.0f, 22.0f, 16.0f, 12.0f, Tensor{}, Tensor{},
                       CameraModelType::FISHEYE, "ufish", {}, {}, kW, kH, 1);
    lfs::core::UndistortParams up{};
    up.src_fx = 18.0f;
    up.src_fy = 18.0f;
    up.src_cx = 16.0f;
    up.src_cy = 12.0f;
    up.dst_fx = 24.0f;
    up.dst_fy = 22.0f;
    up.dst_cx = 16.0f;
    up.dst_cy = 12.0f;
    up.src_width = kW;
    up.src_height = kH;
    up.dst_width = kW;
    up.dst_height = kH;
    up.model_type = CameraModelType::FISHEYE;
    up.view = false;
    undist_fish.adopt_undistortion(up, Camera::UndistortDestination::Explicit);
    undist_fish.prepare_undistortion();
    Tensor out_pin, out_ufish;
    src_sky.render(pinhole_cam, out_pin);
    src_sky.render(undist_fish, out_ufish);
    const auto v_pin = out_pin.cpu().to_vector();
    const auto v_ufish = out_ufish.cpu().to_vector();
    ASSERT_EQ(v_pin.size(), v_ufish.size());
    for (size_t i = 0; i < v_pin.size(); ++i)
        EXPECT_NEAR(v_ufish[i], v_pin[i], 1e-5f);
}

TEST(BackgroundShTest, LowerSoftAnchorPullsNadirNotZenith) {
    BackgroundSHConfig cfg{};
    cfg.lr_dc = 0.02f;
    cfg.lr_rest = 0.02f;
    cfg.lambda_anc = 0.0f;
    cfg.lambda_lap = 0.0f;
    cfg.lambda_floor = 0.0f;
    cfg.lambda_lower_soft = 0.25f;
    cfg.lower_target = 0.20f;

    // 1) Degree-1 dipole cleanly isolates the sign of the lower-cap slice m in [0, 21) (el < -20 deg).
    BackgroundSH sky_d1(1, cfg);
    const float dc_bright = static_cast<float>((0.85 - sky::kColorOffset) / 0.28209479177387814);
    std::vector<float> init1(static_cast<size_t>(3 * sky_d1.num_coeffs()), 0.0f);
    init1[0] = init1[1] = init1[2] = dc_bright;
    sky_d1.set_coefficient_values(init1);
    sky_d1.set_prior_anchor(init1, {0.0f, 0.0f, 1.0f});
    for (int s = 0; s < 25; ++s) {
        sky_d1.zero_grad();
        sky_d1.step();
    }
    const auto c1 = sky_d1.coefficient_values();
    auto eval_d1 = [&](const double dx, const double dy, const double dz) {
        double b[sky::kMaxCoeffs]{};
        sky::eval_basis<3, double>(dx, dy, dz, b);
        double v = sky::kColorOffset;
        for (int k = 0; k < sky_d1.num_coeffs(); ++k)
            v += static_cast<double>(c1[3 * k]) * b[k];
        return v;
    };
    const double zenith = eval_d1(0.0, 0.0, 1.0);
    const double nadir = eval_d1(0.0, 0.0, -1.0);
    EXPECT_GT(zenith, 0.70);
    EXPECT_LT(nadir, 0.50);
    EXPECT_GT(zenith - nadir, 0.25);

    // 2) Degree-3 with production ratios (lr_dc > lr_rest, nonzero lambda_lap) pulls the lower-cap
    //    average (z < -0.35) strongly below the upper-cap average (z > +0.35).
    BackgroundSHConfig cfg3{};
    cfg3.lambda_anc = 0.0f;
    cfg3.lambda_floor = 0.0f;
    cfg3.lambda_lower_soft = 0.25f;
    BackgroundSH sky_d3(3, cfg3);
    std::vector<float> init3(static_cast<size_t>(3 * sky_d3.num_coeffs()), 0.0f);
    init3[0] = init3[1] = init3[2] = dc_bright;
    sky_d3.set_coefficient_values(init3);
    sky_d3.set_prior_anchor(init3, {0.0f, 0.0f, 1.0f});
    for (int s = 0; s < 300; ++s) {
        sky_d3.zero_grad();
        sky_d3.step();
    }
    const auto c3 = sky_d3.coefficient_values();
    double lower_avg = 0.0, upper_avg = 0.0;
    int lower_n = 0, upper_n = 0;
    for (int m = 0; m < 64; ++m) {
        const double z = -1.0 + (2.0 * m + 1.0) / 64.0;
        const double r = std::sqrt(std::max(1.0 - z * z, 0.0));
        const double phi = static_cast<double>(m) * kPi * (3.0 - std::sqrt(5.0));
        double b[sky::kMaxCoeffs]{};
        sky::eval_basis<3, double>(r * std::cos(phi), r * std::sin(phi), z, b);
        double v = sky::kColorOffset;
        for (int k = 0; k < sky_d3.num_coeffs(); ++k)
            v += static_cast<double>(c3[3 * k]) * b[k];
        if (z < -0.35) {
            lower_avg += v;
            ++lower_n;
        } else if (z > 0.35) {
            upper_avg += v;
            ++upper_n;
        }
    }
    lower_avg /= static_cast<double>(lower_n);
    upper_avg /= static_cast<double>(upper_n);
    EXPECT_LT(lower_avg, 0.45);
    EXPECT_GT(upper_avg, 0.55);
    EXPECT_GT(upper_avg - lower_avg, 0.20);
}

TEST(BackgroundShTest, NarrowCanyonSkyStripAndNeutralLearnableFallback) {
    // 1) Petra-style narrow canyon: 90%+ of directions hit warm textured sandstone cliffs,
    //    only a narrow bright smooth overhead strip sees sky. Stage 2b must recover the sky
    //    strip without locking closed-black.
    constexpr int kViews = 24;
    constexpr int kW_c = 64;
    constexpr int kH_c = 48;
    std::vector<ParallaxViewInput> canyon;
    canyon.reserve(kViews);
    const double fx = 0.65 * kW_c, fy = 0.65 * kW_c, cx = 0.5 * kW_c, cy = 0.5 * kH_c;
    for (int i = 0; i < kViews; ++i) {
        const double t = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(kViews - 1);
        const glm::dvec3 eye(0.4 * std::sin(t * 2.0), -1.0, 6.0 * t);
        const glm::dvec3 target(eye.x + 0.1 * std::cos(t * 3.0), -1.8, eye.z + 2.0);
        const auto R = look_at_w2c(eye, target);
        ParallaxViewInput v{.rotation_w2c = R,
                            .cam_center = {eye.x, eye.y, eye.z},
                            .fx = fx,
                            .fy = fy,
                            .cx = cx,
                            .cy = cy,
                            .model = sky::kModelPinhole,
                            .width = kW_c,
                            .height = kH_c,
                            .rgb_hwc = std::vector<float>(static_cast<size_t>(kW_c * kH_c * 3))};
        for (int y = 0; y < kH_c; ++y) {
            for (int x = 0; x < kW_c; ++x) {
                double cd[3];
                sky::camera_ray<double>(sky::kModelPinhole, x, y, kW_c, kH_c, fx, fy, cx, cy, cd);
                const glm::dvec3 d = glm::normalize(glm::dvec3(
                    R[0] * cd[0] + R[3] * cd[1] + R[6] * cd[2],
                    R[1] * cd[0] + R[4] * cd[1] + R[7] * cd[2],
                    R[2] * cd[0] + R[5] * cd[1] + R[8] * cd[2]));
                // Narrow overhead slit: |d.x| < 0.22 and elevation -d.y > 0.55.
                const bool in_sky_slit = (-d.y > 0.55) && (std::abs(d.x) < 0.22);
                const double rock_tex = 0.08 * ((((x + i) ^ y) & 1) ? 1.0 : -1.0);
                const glm::dvec3 rgb =
                    in_sky_slit ? glm::dvec3(0.86, 0.90, 0.96)
                                : glm::dvec3(0.42 + rock_tex, 0.30 + rock_tex, 0.22 + rock_tex);
                const size_t base = static_cast<size_t>(y * kW_c + x) * 3;
                for (int c = 0; c < 3; ++c)
                    v.rgb_hwc[base + c] = static_cast<float>(std::clamp(rgb[c], 0.0, 1.0));
            }
        }
        canyon.push_back(std::move(v));
    }

    BackgroundSH canyon_sky(3);
    const auto canyon_summary = canyon_sky.fit_parallax_prior_from_views(canyon);
    EXPECT_FALSE(canyon_summary.closed_scene);
    EXPECT_FALSE(canyon_sky.is_closed_black());
    EXPECT_GT(min_raw_4pi(canyon_sky.coefficient_values()), 0.0);

    // 2) Neutral learnable fallback: even after a closed-room detection, explicit
    //    initialize_neutral_learnable unlocks the skysphere into positive learnable SH.
    auto closed = make_outdoor_views(16, 48, 36);
    for (size_t i = 0; i < closed.size(); ++i) {
        for (size_t p = 0; p < closed[i].rgb_hwc.size(); p += 3) {
            const float pat = (((p / 3 + i * 7) & 1u) ? 0.30f : 0.14f);
            closed[i].rgb_hwc[p + 0] = pat;
            closed[i].rgb_hwc[p + 1] = pat;
            closed[i].rgb_hwc[p + 2] = pat;
        }
    }
    BackgroundSH neutral_sky(3);
    const auto closed_summary = neutral_sky.fit_parallax_prior_from_views(closed);
    EXPECT_TRUE(closed_summary.closed_scene);
    EXPECT_TRUE(neutral_sky.is_closed_black());

    neutral_sky.initialize_neutral_learnable();
    EXPECT_FALSE(neutral_sky.is_closed_black());
    EXPECT_GT(min_raw_4pi(neutral_sky.coefficient_values()), 0.4);

    const auto before = neutral_sky.coefficient_values();
    const auto cam = make_camera(test_rot());
    neutral_sky.zero_grad();
    neutral_sky.backward(*cam,
                         Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -1.0f, Device::CUDA),
                         Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA));
    neutral_sky.step();
    const auto after = neutral_sky.coefficient_values();
    EXPECT_GT(after[0], before[0]);
}

TEST(BackgroundShTest, ResidualMapWarmStartFgProtectionAndCheckpointRoundTrip) {
    const auto views = make_outdoor_views(16, 48, 36);
    BackgroundSH sky(3);
    const auto summary = sky.fit_parallax_prior_from_views(views);
    ASSERT_FALSE(summary.closed_scene);
    ASSERT_TRUE(sky.has_sky_prior());

    sky.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/16,
                            /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    EXPECT_TRUE(sky.has_residual_map());

    // Advance past 1-step ramp so residual strength reaches 1.0.
    sky.zero_grad();
    sky.step();
    EXPECT_GT(sky.residual_strength(), 0.9f);

    // Camera looking upward into the sky (-Y is world up in make_outdoor_views).
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -1.0, 1.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    const auto cam = make_camera(r_f, kW, kH);

    Tensor out_before;
    sky.render(*cam, out_before);
    const auto rgb_before = out_before.cpu().to_vector();

    // 1) Foreground-masked pixels (fg_bwd = 255) must NEVER leak gradient into R_sky.
    {
        auto fg_u8 = Tensor::empty({static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CPU, DataType::UInt8);
        std::memset(fg_u8.ptr<uint8_t>(), 255, fg_u8.numel());
        const auto fg_cuda = fg_u8.cuda();
        BackgroundSHMask mask;
        mask.sky_fg_bwd_mask = fg_cuda;
        sky.zero_grad();
        sky.backward(*cam,
                     Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -5.0f, Device::CUDA),
                     Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                     &mask);
        sky.step();
    }
    lfs::core::SkyboxSHSnapshot snap_fg;
    sky.bake_residual_to_snapshot(snap_fg);
    EXPECT_EQ(snap_fg.res_width, 64);
    EXPECT_EQ(snap_fg.res_height, 16);
    ASSERT_EQ(snap_fg.res_rgb.size(), static_cast<size_t>(64 * 16 * 3));

    // 2) Unmasked open-sky pixels (fg_bwd = 0, alpha = 0) DO update R_sky and brighten render().
    for (int it = 0; it < 5; ++it) {
        sky.zero_grad();
        sky.backward(*cam,
                     Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -2.0f, Device::CUDA),
                     Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA));
        sky.step();
    }
    Tensor out_after;
    sky.render(*cam, out_after);
    const auto rgb_after = out_after.cpu().to_vector();
    double mean_before = 0.0, mean_after = 0.0;
    for (size_t i = 0; i < rgb_before.size(); ++i) {
        mean_before += rgb_before[i];
        mean_after += rgb_after[i];
    }
    EXPECT_GT(mean_after, mean_before);

    // 3) Checkpoint v2 round-trip preserves both SH3 and R_sky identically.
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    sky.serialize(ss);
    auto restored_state = BackgroundSH::deserialize(ss);
    BackgroundSH restored(3);
    restored.adopt(std::move(restored_state));
    EXPECT_TRUE(restored.has_residual_map());
    Tensor out_restored;
    restored.render(*cam, out_restored);
    const auto rgb_restored = out_restored.cpu().to_vector();
    ASSERT_EQ(rgb_restored.size(), rgb_after.size());
    for (size_t i = 0; i < rgb_after.size(); ++i) {
        EXPECT_NEAR(rgb_restored[i], rgb_after[i], 1e-5f);
    }
}

TEST(BackgroundShTest, SfmSkyMasksUint8Float32ParityAndSealBelowMountains) {
    const auto views = make_outdoor_views(16, 48, 36);
    BackgroundSH sky(3);
    ASSERT_FALSE(sky.fit_parallax_prior_from_views(views).closed_scene);

    constexpr int W = 96, H = 96;
    const auto R_horiz = look_at_w2c(glm::dvec3(0.0, -1.0, 0.0), glm::dvec3(0.0, -1.0, 5.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_horiz[i]);
    // Narrower vertical FOV (fy=120) so y=0..32 spans el_sin in [0.13, 0.37], inside
    // make_outdoor_views' parallax-verified sky band [0.08, 0.40], and y>=64 sits well below horizon.
    auto rot_t = Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU);
    auto t_t = Tensor::from_vector(std::vector<float>{0.0f, 1.0f, 0.0f}, {3}, Device::CPU);
    const auto cam = std::make_unique<Camera>(rot_t, t_t, 120.0f, 120.0f, W * 0.5f, H * 0.5f, Tensor{}, Tensor{},
                                              CameraModelType::PINHOLE, "sfm_mask", std::filesystem::path{},
                                              std::filesystem::path{}, W, H, 0);

    // Construct synthetic photo:
    // - Top band (y < 32): smooth bright sky matching outdoor prior (0.78, 0.84, 0.92)
    // - Middle band (32 <= y < 64): dark textured mountain ridge
    // - Lower band (64 <= y < H): bright white valley cloud sea (0.90, 0.90, 0.92) well below horizon!
    //   The unified geometric SfM mask pipeline MUST seal the valley cloud sea as FG (255), never OPEN_SKY (-2.0f).
    std::vector<float> photo_f(static_cast<size_t>(3 * H * W));
    std::vector<uint8_t> photo_u8(static_cast<size_t>(3 * H * W));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r, g, b;
            if (y < 32) {
                r = 0.78f;
                g = 0.84f;
                b = 0.92f;
            } else if (y < 64) {
                const float tex = (((x ^ y) & 1) ? 0.12f : -0.10f);
                r = 0.24f + tex;
                g = 0.26f + tex;
                b = 0.20f + tex;
            } else {
                r = 0.90f;
                g = 0.90f;
                b = 0.92f;
            }
            const size_t idx = static_cast<size_t>(y * W + x);
            const float rgb[3] = {r, g, b};
            for (int c = 0; c < 3; ++c) {
                photo_f[static_cast<size_t>(c * H * W) + idx] = rgb[c];
                photo_u8[static_cast<size_t>(c * H * W) + idx] =
                    static_cast<uint8_t>(std::clamp(std::lround(rgb[c] * 255.0f), 0L, 255L));
            }
        }
    }
    const Tensor t_f = Tensor::from_vector(photo_f, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    Tensor t_u8_cpu = Tensor::empty({3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CPU, DataType::UInt8);
    std::memcpy(t_u8_cpu.ptr<uint8_t>(), photo_u8.data(), photo_u8.size());
    const Tensor t_u8 = t_u8_cpu.cuda();

    Tensor fg_seal_f, fg_bwd_f, seal_depth_f;
    Tensor fg_seal_u8, fg_bwd_u8, seal_depth_u8;
    ASSERT_TRUE(sky.build_sfm_sky_masks(*cam, t_f, fg_seal_f, fg_bwd_f, seal_depth_f));
    ASSERT_TRUE(sky.build_sfm_sky_masks(*cam, t_u8, fg_seal_u8, fg_bwd_u8, seal_depth_u8));

    const auto sd_f = seal_depth_f.cpu().to_vector();
    const auto sd_u8 = seal_depth_u8.cpu().to_vector();
    const auto fs_f = fg_seal_f.cpu();
    const auto fs_u8 = fg_seal_u8.cpu();

    // Exact Float32 vs UInt8 parity on interior sky and mountain/valley pixels.
    int sky_carve_top = 0;
    int valley_sealed_fg = 0;
    int valley_misclassified_sky = 0;
    int parity_matches = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            if (fs_f.ptr<uint8_t>()[idx] == fs_u8.ptr<uint8_t>()[idx])
                ++parity_matches;
            if (y >= 8 && y <= 24 && x >= 8 && x < W - 8 && sd_u8[idx] < -1.5f)
                ++sky_carve_top;
            if (y >= 70 && y < H - 4 && x >= 8 && x < W - 8) {
                if (sd_u8[idx] < -1.5f)
                    ++valley_misclassified_sky;
                if (fs_u8.ptr<uint8_t>()[idx] == 255u)
                    ++valley_sealed_fg;
            }
        }
    }
    EXPECT_GT(parity_matches, static_cast<int>(0.98 * W * H));
    EXPECT_GT(sky_carve_top, 0);
    EXPECT_EQ(valley_misclassified_sky, 0);
    EXPECT_GT(valley_sealed_fg, 0);
}

TEST(BackgroundShTest, SkyFloaterVotingAndDepthAwareSuppression) {
    const auto views = make_outdoor_views(16, 48, 36);
    BackgroundSH sky(3);
    ASSERT_FALSE(sky.fit_parallax_prior_from_views(views).closed_scene);

    constexpr int W = 48, H = 48;
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -1.0, 1.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    const auto cam = make_camera(r_f, W, H);
    // Camera center in make_camera is -R^T * t; read actual position from inverse transform.
    const auto w2c = cam->world_view_transform().cpu().to_vector();
    const glm::vec3 cam_pos(
        -(w2c[0] * w2c[3] + w2c[4] * w2c[7] + w2c[8] * w2c[11]),
        -(w2c[1] * w2c[3] + w2c[5] * w2c[7] + w2c[9] * w2c[11]),
        -(w2c[2] * w2c[3] + w2c[6] * w2c[7] + w2c[10] * w2c[11]));
    const glm::vec3 fwd(w2c[8], w2c[9], w2c[10]);

    // 3 splats along camera forward ray:
    // 0: Open-sky floater at d=30m (outside cap_radius=10m), unoccluded (rendered_alpha=0.2), sky-colored SH0.
    // 1: Foreground splat at d=4m (inside cap_radius=10m) -> MUST NEVER be voted or pruned.
    // 2: Occluded splat at d=30m, shifted slightly right into an occluded pixel (rendered_alpha=0.98, depth=5m < 30m)
    //    -> MUST NEVER be voted or pruned.
    const glm::vec3 right(w2c[0], w2c[1], w2c[2]);
    const glm::vec3 p0 = cam_pos + 30.0f * fwd - 6.0f * right;
    const glm::vec3 p1 = cam_pos + 4.0f * fwd;
    const glm::vec3 p2 = cam_pos + 30.0f * fwd + 6.0f * right;

    const Tensor means = Tensor::from_vector(
        std::vector<float>{p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z}, {3, 3}, Device::CUDA);
    // SH0 DC for bright sky RGB ~(0.84, 0.86, 0.90): (rgb - 0.5) / 0.28209479
    constexpr float kInvC0 = 1.0f / 0.28209479177387814f;
    const Tensor sh0 = Tensor::from_vector(
        std::vector<float>{(0.84f - 0.5f) * kInvC0, (0.86f - 0.5f) * kInvC0, (0.90f - 0.5f) * kInvC0,
                           (0.84f - 0.5f) * kInvC0, (0.86f - 0.5f) * kInvC0, (0.90f - 0.5f) * kInvC0,
                           (0.84f - 0.5f) * kInvC0, (0.86f - 0.5f) * kInvC0, (0.90f - 0.5f) * kInvC0},
        {3, 1, 3}, Device::CUDA);
    Tensor raw_op = Tensor::from_vector(std::vector<float>{2.0f, 2.0f, 2.0f}, {3, 1}, Device::CUDA);

    // Seal depth = -2.0f (eroded OPEN_SKY) everywhere, fg_bwd = 0 everywhere.
    const Tensor seal_depth = Tensor::full({static_cast<size_t>(H), static_cast<size_t>(W)}, -2.0f, Device::CUDA);
    const Tensor fg_bwd = Tensor::zeros({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA, DataType::UInt8);

    // Left half (x < W/2, where p0 lands): transparent sky (alpha=0.2, depth=30m).
    // Right half (x >= W/2, where p2 lands): opaque foreground wall (alpha=0.99, depth=5m).
    std::vector<float> r_alpha(static_cast<size_t>(H * W), 0.2f);
    std::vector<float> r_depth(static_cast<size_t>(H * W), 30.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = W / 2; x < W; ++x) {
            r_alpha[static_cast<size_t>(y * W + x)] = 0.99f;
            r_depth[static_cast<size_t>(y * W + x)] = 5.0f;
        }
    }
    const Tensor rendered_alpha = Tensor::from_vector(r_alpha, {1, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    const Tensor rendered_depth = Tensor::from_vector(r_depth, {1, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

    Tensor vis_cnt = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
    Tensor sky_cnt = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
    Tensor fg_cnt = Tensor::zeros({3}, Device::CUDA, DataType::Int32);

    const std::array<float, 3> cap_center = {cam_pos.x, cam_pos.y, cam_pos.z};
    for (int v = 0; v < 4; ++v) {
        sky.accumulate_sky_floater_votes(
            means, raw_op, Tensor{}, Tensor{}, *cam, seal_depth, fg_bwd,
            rendered_alpha, rendered_depth, cap_center, /*min_cap_radius=*/10.0f,
            vis_cnt, sky_cnt, fg_cnt);
    }

    const auto vis_h = vis_cnt.cpu();
    const auto sky_h = sky_cnt.cpu();
    const auto fg_h = fg_cnt.cpu();
    EXPECT_EQ(vis_h.ptr<int32_t>()[0], 4);
    EXPECT_EQ(sky_h.ptr<int32_t>()[0], 4);
    EXPECT_EQ(fg_h.ptr<int32_t>()[0], 0);
    EXPECT_EQ(vis_h.ptr<int32_t>()[1], 0); // inside capture volume
    EXPECT_EQ(vis_h.ptr<int32_t>()[2], 0); // occluded behind opaque foreground wall

    const size_t suppressed = sky.suppress_sky_floaters(
        means, sh0, raw_op, vis_cnt, sky_cnt, fg_cnt, cap_center,
        /*min_vis=*/3, /*min_sky_ratio=*/0.85f, /*far_uncond_radius=*/0.0f);
    EXPECT_EQ(suppressed, 1u);
    const auto op_after = raw_op.cpu().to_vector();
    EXPECT_LE(op_after[0], -9.5f);
    EXPECT_FLOAT_EQ(op_after[1], 2.0f);
    EXPECT_FLOAT_EQ(op_after[2], 2.0f);
}

namespace {

    // Builds a spinning vertical-mount dual-fisheye rig (one nadir lens, one zenith lens)
    // around `true_up`, adding a slight constant pitch bias so the raw mean of camera -Y_cam
    // vectors cancels to a tiny residual pointing toward `-true_up` (upside down).
    std::vector<ParallaxViewInput> make_vertical_dual_fisheye_views(
        const glm::dvec3& true_up, const bool outdoor, const int n_pairs = 16, const int w = 48, const int h = 48) {
        const glm::dvec3 u = glm::normalize(true_up);
        const glm::dvec3 ref = std::abs(u.x) < 0.9 ? glm::dvec3(1.0, 0.0, 0.0) : glm::dvec3(0.0, 0.0, 1.0);
        const glm::dvec3 e1 = glm::normalize(glm::cross(ref, u));
        const glm::dvec3 e2 = glm::cross(u, e1);

        const double fx = 0.28 * w;
        const double fy = 0.28 * h;
        const double cx = 0.5 * w;
        const double cy = 0.5 * h;
        constexpr double pitch_bias = 0.03; // ~1.7 deg bias so sum(-R_row1) points slightly along -true_up

        std::vector<ParallaxViewInput> views;
        views.reserve(static_cast<size_t>(n_pairs * 2));
        for (int i = 0; i < n_pairs; ++i) {
            const double yaw = 2.0 * kPi * i / n_pairs;
            const glm::dvec3 eye = 12.0 * std::cos(yaw) * e1 + 12.0 * std::sin(yaw) * e2 + 4.0 * u;
            const glm::dvec3 h_up = std::cos(yaw) * e1 + std::sin(yaw) * e2;
            const glm::dvec3 cam_up = glm::normalize(h_up - pitch_bias * u);
            for (const double sign : {-1.0, 1.0}) {
                const glm::dvec3 fwd = glm::normalize(sign * u - (sign * pitch_bias) * h_up);
                const glm::dvec3 d = glm::normalize(-cam_up - glm::dot(-cam_up, fwd) * fwd);
                const glm::dvec3 r = glm::normalize(glm::cross(d, fwd));
                const std::array<double, 9> R{r.x, r.y, r.z, d.x, d.y, d.z, fwd.x, fwd.y, fwd.z};

                ParallaxViewInput v{.rotation_w2c = R,
                                    .cam_center = {eye.x, eye.y, eye.z},
                                    .fx = fx,
                                    .fy = fy,
                                    .cx = cx,
                                    .cy = cy,
                                    .model = sky::kModelThinPrismFisheye,
                                    .width = w,
                                    .height = h,
                                    .rgb_hwc = std::vector<float>(static_cast<size_t>(w * h * 3))};
                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        double cd[3];
                        sky::camera_ray<double>(sky::kModelThinPrismFisheye, x, y, w, h, fx, fy, cx, cy, cd);
                        const glm::dvec3 dir = glm::normalize(glm::dvec3(
                            R[0] * cd[0] + R[3] * cd[1] + R[6] * cd[2],
                            R[1] * cd[0] + R[4] * cd[1] + R[7] * cd[2],
                            R[2] * cd[0] + R[5] * cd[1] + R[8] * cd[2]));
                        const double el = glm::dot(dir, u);
                        const double tex = 0.09 * (((x + y + i * 3) & 1) ? 1.0 : -1.0);
                        glm::dvec3 rgb;
                        if (outdoor && el > 0.05) {
                            const double e = std::clamp(el, 0.0, 1.0);
                            rgb = glm::dvec3(0.50 - 0.18 * e, 0.68 - 0.12 * e, 0.90 + 0.06 * e);
                        } else {
                            rgb = glm::dvec3(0.24 + tex, 0.22 + tex, 0.19 + tex);
                        }
                        const size_t base = static_cast<size_t>(y * w + x) * 3;
                        for (int c = 0; c < 3; ++c)
                            v.rgb_hwc[base + c] = static_cast<float>(std::clamp(rgb[c], 0.0, 1.0));
                    }
                }
                views.push_back(std::move(v));
            }
        }
        return views;
    }

} // namespace

TEST(BackgroundShTest, ParallaxPriorRecoversUpAxisForVerticalDualFisheyeRigs) {
    // 1. Leveled COLMAP (-Y up) vertical nadir/zenith rig whose -R_row1 average cancels to upside-down +Y noise.
    {
        const auto views = make_vertical_dual_fisheye_views(glm::dvec3(0.0, -1.0, 0.0), /*outdoor=*/true);
        BackgroundSH sky_bg(3);
        const auto summary = sky_bg.fit_parallax_prior_from_views(views);
        EXPECT_FALSE(summary.closed_scene);
        EXPECT_FALSE(sky_bg.is_closed_black());
        EXPECT_GT(summary.stage2_bins, 20);
        const auto up = sky_bg.up_axis();
        EXPECT_NEAR(up[0], 0.0f, 1e-4f);
        EXPECT_NEAR(up[1], -1.0f, 1e-4f);
        EXPECT_NEAR(up[2], 0.0f, 1e-4f);
        EXPECT_GT(min_raw_4pi(sky_bg.coefficient_values()), 0.0);
    }

    // 2. Non-Y-leveled (Z-up) vertical nadir/zenith rig: recovers +Z from optical-axis PCA + sky-pole check.
    {
        const auto views = make_vertical_dual_fisheye_views(glm::dvec3(0.0, 0.0, 1.0), /*outdoor=*/true);
        BackgroundSH sky_bg(3);
        const auto summary = sky_bg.fit_parallax_prior_from_views(views);
        EXPECT_FALSE(summary.closed_scene);
        EXPECT_GT(summary.stage2_bins, 20);
        const auto up = sky_bg.up_axis();
        EXPECT_GT(up[2], 0.99f);
    }

    // 3. Indoor vertical dual-fisheye capture (no sky on either pole): stays closed-black with canonical -Y up.
    {
        const auto views = make_vertical_dual_fisheye_views(glm::dvec3(0.0, -1.0, 0.0), /*outdoor=*/false);
        BackgroundSH sky_bg(3);
        const auto summary = sky_bg.fit_parallax_prior_from_views(views);
        EXPECT_TRUE(summary.closed_scene);
        EXPECT_TRUE(sky_bg.is_closed_black());
        const auto up = sky_bg.up_axis();
        EXPECT_NEAR(up[1], -1.0f, 1e-4f);
    }
}

TEST(BackgroundShTest, SfmSkyMasksProtectShadedWhiteWallsAndCoolRoofsAboveHorizon) {
    const auto views = make_outdoor_views(16, 48, 36);
    BackgroundSH sky(3);
    ASSERT_FALSE(sky.fit_parallax_prior_from_views(views).closed_scene);
    sky.enable_residual_map(/*use_prior_gate=*/true, /*width=*/64, /*height=*/16, /*warmup_start_step=*/0,
                            /*warmup_ramp_steps=*/1);
    sky.zero_grad();
    sky.step(); // activate residual map (res_active = true)

    constexpr int W = 48, H = 48;
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -0.35, 1.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    auto rot_t = Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU);
    auto t_t = Tensor::zeros({3}, Device::CPU);
    const auto cam = std::make_unique<Camera>(rot_t, t_t, 60.0f, 60.0f, W * 0.5f, H * 0.5f, Tensor{}, Tensor{},
                                              CameraModelType::PINHOLE, "shaded_wall", std::filesystem::path{},
                                              std::filesystem::path{}, W, H, 0);

    // Entire frame is above horizon (elev_sin in [0.12, 0.55]):
    // - Top third (y < 14): real clear sky matching outdoor prior (0.76, 0.84, 0.92).
    // - Middle third (14 <= y < 32): smooth sky-lit shaded white plaster wall (0.50, 0.56, 0.64).
    // - Bottom third (y >= 32): smooth cool-tinted turquoise copper roof (0.34, 0.48, 0.54).
    std::vector<float> photo(static_cast<size_t>(3 * H * W));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r, g, b;
            if (y < 14) {
                r = 0.76f;
                g = 0.84f;
                b = 0.92f;
            } else if (y < 32) {
                r = 0.50f;
                g = 0.56f;
                b = 0.64f;
            } else {
                r = 0.34f;
                g = 0.48f;
                b = 0.54f;
            }
            const size_t idx = static_cast<size_t>(y * W + x);
            photo[0 * H * W + idx] = r;
            photo[1 * H * W + idx] = g;
            photo[2 * H * W + idx] = b;
        }
    }
    const Tensor t_photo = Tensor::from_vector(photo, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

    Tensor fg_seal, fg_bwd, seal_depth;
    ASSERT_TRUE(sky.build_sfm_sky_masks(*cam, t_photo, fg_seal, fg_bwd, seal_depth));
    const auto sd = seal_depth.cpu().to_vector();
    const auto fb = fg_bwd.cpu();

    int wall_or_roof_carved = 0;
    int wall_or_roof_leaked_bwd = 0;
    for (int y = 18; y < H - 4; ++y) {
        for (int x = 6; x < W - 6; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            if (sd[idx] < -1.5f)
                ++wall_or_roof_carved;
            if (fb.ptr<uint8_t>()[idx] == 0u)
                ++wall_or_roof_leaked_bwd;
        }
    }
    EXPECT_EQ(wall_or_roof_carved, 0);
    EXPECT_EQ(wall_or_roof_leaked_bwd, 0);
}

TEST(BackgroundShTest, SfmSkyEvidenceEnforcesOcclusionExposureInvarianceAndSurfaceSupport) {
    BackgroundSH sky(3);
    constexpr float kShC0 = 0.28209479177387814f;

    // Constant clear blue sky (0.31, 0.49, 0.66) across all directions via interleaved [K, 3] DC SH0.
    constexpr size_t kCoeffs = static_cast<size_t>(sky::num_coeffs(3));
    std::vector<float> c_init(3u * kCoeffs, 0.0f);
    c_init[0] = (0.31f - sky::kColorOffset) / kShC0;
    c_init[1] = (0.49f - sky::kColorOffset) / kShC0;
    c_init[2] = (0.66f - sky::kColorOffset) / kShC0;
    sky.set_prior_anchor(c_init, {0.0f, -1.0f, 0.0f});
    sky.set_coefficient_values(c_init);

    constexpr int W = 32, H = 32;
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -0.5, 1.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    auto rot_t = Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU);
    auto t_t = Tensor::zeros({3}, Device::CPU);
    const auto cam = std::make_unique<Camera>(rot_t, t_t, 40.0f, 40.0f, W * 0.5f, H * 0.5f, Tensor{}, Tensor{},
                                              CameraModelType::PINHOLE, "sky_evid", std::filesystem::path{},
                                              std::filesystem::path{}, W, H, 0);

    // Two splats along the upward ray:
    // 0: front splat at z ~ 11.2m (0, -5, 10)
    // 1: rear splat at z ~ 22.4m (0, -10, 20)
    auto means = Tensor::from_vector(std::vector<float>{0.0f, -5.0f, 10.0f, 0.0f, -10.0f, 20.0f}, {2, 3}, Device::CUDA);
    auto op = Tensor::from_vector(std::vector<float>{2.0f, 2.0f}, {2}, Device::CUDA);
    auto vis = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
    auto sky_c = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
    auto fg_c = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
    const Tensor empty_t;

    auto make_solid = [&](const float r, const float g, const float b) {
        std::vector<float> p(static_cast<size_t>(3 * H * W));
        for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
            p[0 * H * W + k] = r;
            p[1 * H * W + k] = g;
            p[2 * H * W + k] = b;
        }
        return Tensor::from_vector(p, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    };

    const auto sd_sky = Tensor::full({H, W}, -2.0f, Device::CUDA, DataType::Float32);
    const auto sd_fg = Tensor::full({H, W}, -1.0f, Device::CUDA, DataType::Float32);
    const auto alpha_opaque = Tensor::full({H, W}, 0.9f, Device::CUDA, DataType::Float32);
    const auto depth_front = Tensor::full({H, W}, 0.9f * 11.18f, Device::CUDA, DataType::Float32);
    const auto depth_far = Tensor::full({H, W}, 0.9f * 50.0f, Device::CUDA, DataType::Float32);

    const auto sky_rgb = make_solid(0.31f, 0.49f, 0.66f);
    const auto sky_bright = make_solid(0.45f, 0.63f, 0.80f); // exposure-shifted sky
    const auto wall_rgb = make_solid(0.50f, 0.56f, 0.64f);
    const auto forest_rgb = make_solid(0.15f, 0.18f, 0.12f);

    // 1) Masked-out pixel (valid_mask = 0) -> abstains completely.
    const auto valid_zero = Tensor::zeros({H, W}, Device::CUDA, DataType::Float32);
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, valid_zero,
                                                alpha_opaque, depth_front, vis, sky_c, fg_c));
    EXPECT_EQ(vis.cpu().to_vector()[0], 0);
    EXPECT_EQ(vis.cpu().to_vector()[1], 0);

    // 2) Universal occlusion culling on OPEN_SKY + exposure invariance:
    //    Front splat matches sky under +exposure shift (sky_cnt += 1), while rear splat at 22m
    //    behind opaque front surface at 11m is occlusion-culled (zero votes, preventing cannonball holes).
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_bright, sky_bright, sd_sky, empty_t,
                                                alpha_opaque, depth_front, vis, sky_c, fg_c));
    EXPECT_EQ(sky_c.cpu().to_vector()[0], 1);
    EXPECT_EQ(fg_c.cpu().to_vector()[0], 0);
    EXPECT_EQ(vis.cpu().to_vector()[1], 0);

    // 3) Misclassified OPEN_SKY on a real shaded wall where 3DGS beats S(w) significantly:
    //    Must reject sky_cnt and instead credit fg_cnt on the front wall (rear splat still occluded).
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, wall_rgb, wall_rgb, wall_rgb, sd_sky, empty_t,
                                                alpha_opaque, depth_front, vis, sky_c, fg_c));
    EXPECT_EQ(sky_c.cpu().to_vector()[0], 1);
    EXPECT_EQ(fg_c.cpu().to_vector()[0], 1);
    EXPECT_EQ(vis.cpu().to_vector()[1], 0);

    // 4) Floating blue wave hovering at 11m in front of distant dark forest at 50m (or opaque blue over forest):
    //    Fails depth match (11m vs 50m) AND fails photometric match (blue vs dark forest) -> zero false fg_cnt.
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, forest_rgb, forest_rgb, forest_rgb, sd_fg, empty_t,
                                                alpha_opaque, depth_far, vis, sky_c, fg_c));
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, forest_rgb, sd_fg, empty_t,
                                                alpha_opaque, depth_front, vis, sky_c, fg_c));
    EXPECT_EQ(fg_c.cpu().to_vector()[0], 1); // unchanged!

    // 5) Missing rendered depth, alpha, seal_depth, or mismatched valid_mask MUST abstain completely.
    EXPECT_FALSE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t,
                                                 alpha_opaque, empty_t, vis, sky_c, fg_c));
    EXPECT_FALSE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t,
                                                 empty_t, depth_front, vis, sky_c, fg_c));
    EXPECT_FALSE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, empty_t, empty_t,
                                                 alpha_opaque, depth_front, vis, sky_c, fg_c));
    const auto bad_mask = Tensor::ones({H / 2, W / 2}, Device::CUDA, DataType::Float32);
    EXPECT_FALSE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, bad_mask,
                                                 alpha_opaque, depth_front, vis, sky_c, fg_c));
    // Opaque pixel with invalid/zero depth MUST abstain rather than bypassing occlusion culling.
    const auto depth_zero = Tensor::zeros({H, W}, Device::CUDA, DataType::Float32);
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t,
                                                alpha_opaque, depth_zero, vis, sky_c, fg_c));
    EXPECT_EQ(sky_c.cpu().to_vector()[0], 1);
    EXPECT_EQ(vis.cpu().to_vector()[1], 0);

    // 6) Non-direct (fg_bwd_mask = 255) pixels never accumulate sky_cnt AND never self-validate fg_cnt
    //    on geometrically open sky (seal_depth == -2) matching sky appearance.
    const auto fg_bwd_blocked = Tensor::full({H, W}, static_cast<uint8_t>(255), Device::CUDA, DataType::UInt8);
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t,
                                                alpha_opaque, depth_front, vis, sky_c, fg_c, fg_bwd_blocked));
    EXPECT_EQ(sky_c.cpu().to_vector()[0], 1); // still 1, not incremented on propagated/blocked mask
    EXPECT_EQ(fg_c.cpu().to_vector()[0], 1);  // still 1, clipped/blocked open sky must NOT earn fg_cnt!

    // 6b) Giant cloud behind an occluding wall whose center is occluded (depth=22.4m vs rd=11.18m)
    //     while its 1.5-sigma wing pokes into unoccluded open sky earns sky_cnt via footprint wing sampling.
    {
        std::vector<float> split_rd(static_cast<size_t>(H * W), 0.9f * 11.18f);
        std::vector<float> split_ra(static_cast<size_t>(H * W), 0.9f);
        for (int y = 0; y < H; ++y) {
            for (int x = W / 2 + 2; x < W; ++x) {
                split_ra[static_cast<size_t>(y * W + x)] = 0.0f; // right half is unoccluded open sky!
                split_rd[static_cast<size_t>(y * W + x)] = 0.0f;
            }
        }
        const auto ra_half = Tensor::from_vector(split_ra, {H, W}, Device::CUDA);
        const auto rd_half = Tensor::from_vector(split_rd, {H, W}, Device::CUDA);
        auto giant_mean = Tensor::from_vector(std::vector<float>{0.0f, -10.0f, 20.0f}, {1, 3}, Device::CUDA);
        auto giant_op = Tensor::from_vector(std::vector<float>{2.0f}, {1}, Device::CUDA);
        auto giant_ls = Tensor::from_vector(std::vector<float>{std::log(3.0f), std::log(1.0f), std::log(1.0f)}, {1, 3}, Device::CUDA);
        auto giant_rot = Tensor::from_vector(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        auto gv = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        auto gs = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        auto gf = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(giant_mean, giant_op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t,
                                                    ra_half, rd_half, gv, gs, gf, empty_t, empty_t, nullptr, giant_ls, giant_rot));
        EXPECT_EQ(gs.cpu().to_vector()[0], 1);
        EXPECT_EQ(gf.cpu().to_vector()[0], 0);

        // 6c) Wing-voting foreground safety: a strongly foreshortened 3D wing (center at z=10m,
        //     wing poking 7m closer to z=3m -> 5 sigma in EWA screen space where alpha < 1e-5),
        //     as well as a masked-out center (valid_mask=0), MUST NOT earn destructive sky_cnt!
        {
            constexpr int Wp = 1280, Hp = 256;
            const auto Rp = Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CPU);
            const auto Tp = Tensor::zeros({3}, Device::CPU);
            const auto cam_p = std::make_unique<Camera>(
                Rp, Tp, 500.f, 500.f, Wp * 0.5f, Hp * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                "wing_safe_pinhole", std::filesystem::path{}, std::filesystem::path{}, Wp, Hp, 1);
            std::vector<float> p_sky(static_cast<size_t>(3 * Hp * Wp));
            for (int i = 0; i < Hp * Wp; ++i) {
                p_sky[i] = 0.25f;
                p_sky[Hp * Wp + i] = 0.50f;
                p_sky[2 * Hp * Wp + i] = 0.85f;
            }
            const auto p_sky_t = Tensor::from_vector(p_sky, {3, Hp, Wp}, Device::CUDA);
            const auto p_sd_sky = Tensor::full({Hp, Wp}, -2.0f, Device::CUDA, DataType::Float32);
            // Center at (0, -1, 10) projects to (640, 78); occlude left/center, clear right wing at x > 900.
            std::vector<float> p_ra(static_cast<size_t>(Hp * Wp), 0.9f);
            std::vector<float> p_rd(static_cast<size_t>(Hp * Wp), 0.9f * 4.0f);
            for (int y = 0; y < Hp; ++y) {
                for (int x = 900; x < Wp; ++x) {
                    p_ra[static_cast<size_t>(y * Wp + x)] = 0.0f;
                    p_rd[static_cast<size_t>(y * Wp + x)] = 0.0f;
                }
            }
            const auto p_ra_t = Tensor::from_vector(p_ra, {Hp, Wp}, Device::CUDA);
            const auto p_rd_t = Tensor::from_vector(p_rd, {Hp, Wp}, Device::CUDA);
            // Align local +X along unit direction (3, 0, -7)/sqrt(58) via Ry(atan2(7, 3)).
            const float ang = std::atan2(7.0f, 3.0f);
            const float s_long = std::sqrt(58.0f) / 1.5f;
            auto fw_mean = Tensor::from_vector(std::vector<float>{0.f, -1.f, 10.f}, {1, 3}, Device::CUDA);
            auto fw_op = Tensor::from_vector(std::vector<float>{std::log(0.9f / 0.1f)}, {1}, Device::CUDA);
            auto fw_ls = Tensor::from_vector(
                std::vector<float>{std::log(s_long), std::log(0.01f), std::log(0.01f)}, {1, 3}, Device::CUDA);
            auto fw_rot = Tensor::from_vector(
                std::vector<float>{std::cos(0.5f * ang), 0.f, std::sin(0.5f * ang), 0.f}, {1, 4}, Device::CUDA);
            auto fv = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto fs = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto ff = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(fw_mean, fw_op, *cam_p, p_sky_t, p_sky_t, p_sky_t, p_sd_sky,
                                                        empty_t, p_ra_t, p_rd_t, fv, fs, ff, empty_t, empty_t, nullptr,
                                                        fw_ls, fw_rot));
            EXPECT_EQ(fs.cpu().to_vector()[0], 0) << "5-sigma foreshortened non-rendered wing must never vote sky";

            // Masked-out center (valid_mask=0 at center pixel) must abstain and NEVER trigger wing voting.
            std::vector<float> vm(static_cast<size_t>(H * W), 1.0f);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x <= W / 2 + 2; ++x)
                    vm[static_cast<size_t>(y * W + x)] = 0.0f;
            const auto vm_t = Tensor::from_vector(vm, {H, W}, Device::CUDA);
            auto mv = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto ms = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto mf = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(giant_mean, giant_op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky,
                                                        vm_t, ra_half, rd_half, mv, ms, mf, empty_t, empty_t, nullptr,
                                                        giant_ls, giant_rot));
            EXPECT_EQ(ms.cpu().to_vector()[0], 0) << "masked center must abstain without triggering wing voting";

            // Sub-pixel thin sliver rejected by FastGS mip opacity compensation (scales=(1, 0.0002, 0.0002)
            // at z=100m, f=500 -> det_raw/det_dilated -> op_mip ~= 0.0016 << 0.08) MUST NOT earn sky_cnt.
            std::vector<float> sl_ra(static_cast<size_t>(Hp * Wp), 0.9f);
            std::vector<float> sl_rd(static_cast<size_t>(Hp * Wp), 0.9f * 4.0f);
            for (int y = 0; y < Hp; ++y)
                for (int x = 644; x < Wp; ++x) {
                    sl_ra[static_cast<size_t>(y * Wp + x)] = 0.0f;
                    sl_rd[static_cast<size_t>(y * Wp + x)] = 0.0f;
                }
            const auto sl_ra_t = Tensor::from_vector(sl_ra, {Hp, Wp}, Device::CUDA);
            const auto sl_rd_t = Tensor::from_vector(sl_rd, {Hp, Wp}, Device::CUDA);
            auto sl_mean = Tensor::from_vector(std::vector<float>{0.f, -10.f, 100.f}, {1, 3}, Device::CUDA);
            auto sl_ls = Tensor::from_vector(
                std::vector<float>{std::log(1.0f), std::log(0.0002f), std::log(0.0002f)}, {1, 3}, Device::CUDA);
            auto sl_rot = Tensor::from_vector(std::vector<float>{1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA);
            auto sv2 = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto ss2 = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto sf2 = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(sl_mean, fw_op, *cam_p, p_sky_t, p_sky_t, p_sky_t, p_sd_sky,
                                                        empty_t, sl_ra_t, sl_rd_t, sv2, ss2, sf2, empty_t, empty_t,
                                                        nullptr, sl_ls, sl_rot));
            EXPECT_EQ(ss2.cpu().to_vector()[0], 0) << "mip-rejected sub-pixel sliver must never earn sky_cnt via wings";

            // Large world-offset (Y=4100 m) rotated thin sliver (scales=(1, 1e-5, 0.16), Rx(atan(1/8)))
            // rejected by FastGS mip filter (op_mip ~= 0.0013 < 1/255) MUST remain translation-invariant
            // and earn zero sky votes via wings (no float32 finite-difference cancellation artifacts).
            {
                const auto R_off = Tensor::from_vector(
                    std::vector<float>{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
                const auto T_off = Tensor::from_vector(std::vector<float>{0.f, -4100.f, 0.f}, {3}, Device::CUDA);
                auto cam_off = std::make_shared<Camera>(R_off, T_off, 500.f, 500.f, 640.f, 128.f, Tensor(), Tensor(),
                                                        CameraModelType::PINHOLE, "pin_off.png", "",
                                                        std::filesystem::path{}, Wp, Hp, 102);
                const float rx = std::atan(1.0f / 8.0f);
                auto off_mean = Tensor::from_vector(std::vector<float>{0.f, 4098.75f, 10.f}, {1, 3}, Device::CUDA);
                auto off_ls = Tensor::from_vector(
                    std::vector<float>{std::log(1.0f), std::log(1e-5f), std::log(0.16f)}, {1, 3}, Device::CUDA);
                auto off_rot = Tensor::from_vector(
                    std::vector<float>{std::cos(0.5f * rx), std::sin(0.5f * rx), 0.f, 0.f}, {1, 4}, Device::CUDA);
                auto ov = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                auto os = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                auto of = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(off_mean, fw_op, *cam_off, p_sky_t, p_sky_t, p_sky_t,
                                                            p_sd_sky, empty_t, sl_ra_t, sl_rd_t, ov, os, of, empty_t,
                                                            empty_t, nullptr, off_ls, off_rot));
                EXPECT_EQ(os.cpu().to_vector()[0], 0)
                    << "world-offset rotated mip-rejected sliver must never earn sky_cnt via wings";

                // Malformed means shape [N, 2] must be rejected cleanly before kernel launch.
                auto bad_means = Tensor::zeros({1, 2}, Device::CUDA, DataType::Float32);
                EXPECT_FALSE(sky.accumulate_sfm_sky_evidence(bad_means, fw_op, *cam_off, p_sky_t, p_sky_t, p_sky_t,
                                                             p_sd_sky, empty_t, sl_ra_t, sl_rd_t, ov, os, of));
            }

            // FP32 covariance parity with FastGS under severe anisotropy:
            // Identity pinhole 3840x2160, f=2048, c=(1920.5, 1080.5), mean=(0,-0.5,1),
            // scales=(0.5, 5e-5, exp(0.5)), q=(0.9732490182, 0.2297529131, 0, 0), mip=true.
            // FastGS rounds cov3d->cov2d to zero Y variance (output_opacity=0); wing voting MUST match
            // bit-identically and emit zero sky votes.
            {
                constexpr int W4 = 3840, H4 = 2160;
                const auto R_id = Tensor::from_vector(
                    std::vector<float>{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f}, {3, 3}, Device::CUDA);
                const auto T_id = Tensor::zeros({3}, Device::CUDA);
                auto cam_4k = std::make_shared<Camera>(R_id, T_id, 2048.f, 2048.f, 1920.5f, 1080.5f, Tensor(), Tensor(),
                                                       CameraModelType::PINHOLE, "pin_4k.png", "",
                                                       std::filesystem::path{}, W4, H4, 103);
                auto sky_4k = Tensor::zeros({3, H4, W4}, Device::CUDA, DataType::Float32);
                sky_4k.slice(0, 0, 1).fill_(0.31f);
                sky_4k.slice(0, 1, 2).fill_(0.49f);
                sky_4k.slice(0, 2, 3).fill_(0.66f);
                auto sd_4k = Tensor::full({H4, W4}, -2.0f, Device::CUDA, DataType::Float32);
                auto ra_4k = Tensor::zeros({H4, W4}, Device::CUDA, DataType::Float32);
                auto rd_4k = Tensor::zeros({H4, W4}, Device::CUDA, DataType::Float32);
                // Occlude only left half (center at x=1920) while leaving positive-X wing (x~3200) open sky.
                ra_4k.slice(1, 0, 2000).fill_(0.9f);
                rd_4k.slice(1, 0, 2000).fill_(0.9f * 0.25f);
                auto an_mean = Tensor::from_vector(std::vector<float>{0.f, -0.5f, 1.f}, {1, 3}, Device::CUDA);
                auto an_ls = Tensor::from_vector(
                    std::vector<float>{std::log(0.5f), std::log(5e-5f), 0.5f}, {1, 3}, Device::CUDA);
                auto an_rot = Tensor::from_vector(
                    std::vector<float>{0.9732490182f, 0.2297529131f, 0.f, 0.f}, {1, 4}, Device::CUDA);
                auto av = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                auto as = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                auto af = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
                EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(an_mean, fw_op, *cam_4k, sky_4k, sky_4k, sky_4k,
                                                            sd_4k, empty_t, ra_4k, rd_4k, av, as, af, empty_t,
                                                            empty_t, nullptr, an_ls, an_rot));
                EXPECT_EQ(as.cpu().to_vector()[0], 0)
                    << "FP32 cov3d->cov2d sliver rejected by FastGS must never earn sky_cnt via wings";
            }

            // Occluded HOLD center (seal_depth == 0 at occluded center, open sky at wing) MUST NOT enable wings.
            std::vector<float> sd_hold_left(static_cast<size_t>(H * W), 0.0f);
            for (int y = 0; y < H; ++y)
                for (int x = W / 2 + 2; x < W; ++x)
                    sd_hold_left[static_cast<size_t>(y * W + x)] = -2.0f;
            const auto sd_hl_t = Tensor::from_vector(sd_hold_left, {H, W}, Device::CUDA);
            auto hv = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto hs = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            auto hf = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(giant_mean, giant_op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_hl_t,
                                                        empty_t, ra_half, rd_half, hv, hs, hf, empty_t, empty_t,
                                                        nullptr, giant_ls, giant_rot));
            EXPECT_EQ(hs.cpu().to_vector()[0], 0) << "occluded HOLD center must abstain without triggering wing voting";
        }

        // 6d) White foreground surface (0.99, 0.99, 0.99) against a blue sky dome (0.25, 0.50, 0.85)
        //     on a HOLD pixel (sd == 0) MUST keep its verified FG vote (never confused with bright overcast).
        {
            const auto white_rgb = Tensor::full({3, H, W}, 0.99f, Device::CUDA, DataType::Float32);
            const auto sd_hold = Tensor::zeros({H, W}, Device::CUDA, DataType::Float32);
            auto wv = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            auto ws = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            auto wf = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, white_rgb, white_rgb, white_rgb, sd_hold,
                                                        empty_t, alpha_opaque, depth_front, wv, ws, wf));
            EXPECT_EQ(wf.cpu().to_vector()[0], 1) << "white foreground wall against blue sky must keep FG support";
            EXPECT_EQ(ws.cpu().to_vector()[0], 0);
        }
    }

    // 7) suppress_sfm_sky_redundant: Bayesian 3:1 log-odds decision kills sky-dominant floaters
    //    and protects real surfaces with verified FG support.
    auto op_sup = Tensor::from_vector(std::vector<float>{2.0f, 2.0f, 2.0f}, {3}, Device::CUDA);
    auto v_sup = Tensor::from_vector(std::vector<int32_t>{4, 5, 10}, {3}, Device::CUDA);
    auto s_sup = Tensor::from_vector(std::vector<int32_t>{4, 4, 2}, {3}, Device::CUDA);
    auto f_sup = Tensor::from_vector(std::vector<int32_t>{0, 1, 8}, {3}, Device::CUDA);
    const size_t killed = sky.suppress_sfm_sky_redundant(
        op_sup, v_sup, s_sup, f_sup, /*min_vis=*/4, /*min_sky_hits=*/3, /*min_sky_to_fg_ratio=*/3);
    EXPECT_EQ(killed, 2u);
    const auto op_out = op_sup.cpu().to_vector();
    EXPECT_LT(op_out[0], -9.0f);
    EXPECT_LT(op_out[1], -9.0f);
    EXPECT_GT(op_out[2], 1.5f);
}
TEST(BackgroundShTest, SkyVoteAccumulatorsTrackDeviceCameraPositionOnStream) {
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    struct StreamGuard {
        cudaStream_t s = nullptr;
        ~StreamGuard() {
            if (s) {
                (void)cudaStreamSynchronize(s);
                lfs::core::CudaMemoryPool::instance().release_stream(s);
                (void)cudaStreamDestroy(s);
            }
        }
    } stream_cleanup{stream};

    BackgroundSH sky(3);
    constexpr float kShC0 = 0.28209479177387814f;
    constexpr size_t kCoeffs = static_cast<size_t>(sky::num_coeffs(3));
    std::vector<float> c_init(3u * kCoeffs, 0.0f);
    c_init[0] = (0.31f - sky::kColorOffset) / kShC0;
    c_init[1] = (0.49f - sky::kColorOffset) / kShC0;
    c_init[2] = (0.66f - sky::kColorOffset) / kShC0;
    sky.set_prior_anchor(c_init, {0.0f, -1.0f, 0.0f});
    sky.set_coefficient_values(c_init);

    constexpr int W = 32, H = 32;
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -0.5, 1.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    auto rot_t = Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU);
    auto t_t = Tensor::zeros({3}, Device::CPU);
    const auto cam = std::make_unique<Camera>(rot_t, t_t, 40.0f, 40.0f, W * 0.5f, H * 0.5f, Tensor{}, Tensor{},
                                              CameraModelType::PINHOLE, "sky_gpu_pose", std::filesystem::path{},
                                              std::filesystem::path{}, W, H, 0);

    // Translate the camera on-device to (0, 20, 0) without updating host R/T.
    // A splat at (0, 15, 10) lies along the same camera ray (0, -5, 10) above the moved camera.
    const glm::vec3 moved_pos(0.0f, 20.0f, 0.0f);
    const std::vector<float> moved_w2c = {
        r_f[0], r_f[1], r_f[2], -(r_f[0] * moved_pos.x + r_f[1] * moved_pos.y + r_f[2] * moved_pos.z),
        r_f[3], r_f[4], r_f[5], -(r_f[3] * moved_pos.x + r_f[4] * moved_pos.y + r_f[5] * moved_pos.z),
        r_f[6], r_f[7], r_f[8], -(r_f[6] * moved_pos.x + r_f[7] * moved_pos.y + r_f[8] * moved_pos.z),
        0.0f, 0.0f, 0.0f, 1.0f};
    const auto w2c_dev = Tensor::from_vector(moved_w2c, {16}, Device::CUDA);
    const auto pos_dev = Tensor::from_vector(std::vector<float>{moved_pos.x, moved_pos.y, moved_pos.z}, {3}, Device::CUDA);

    w2c_dev.sync_to_stream(stream);
    pos_dev.sync_to_stream(stream);
    cam->set_device_pose(w2c_dev.ptr<float>(), pos_dev.ptr<float>(), stream);

    const auto means = Tensor::from_vector(std::vector<float>{0.0f, 15.0f, 10.0f}, {1, 3}, Device::CUDA);
    const auto op = Tensor::from_vector(std::vector<float>{2.0f}, {1}, Device::CUDA);
    const auto sd_sky = Tensor::full({H, W}, -2.0f, Device::CUDA, DataType::Float32);
    const auto fg_bwd = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    std::vector<float> sky_vec(static_cast<size_t>(3 * H * W));
    for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
        sky_vec[0 * H * W + k] = 0.31f;
        sky_vec[1 * H * W + k] = 0.49f;
        sky_vec[2 * H * W + k] = 0.66f;
    }
    const auto sky_rgb = Tensor::from_vector(sky_vec, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    const auto alpha_clear = Tensor::full({H, W}, 0.2f, Device::CUDA, DataType::Float32);
    const auto depth_far = Tensor::full({H, W}, 50.0f, Device::CUDA, DataType::Float32);

    auto vis_vote = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto sky_vote = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto fg_vote = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto vis_evid = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto sky_evid = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto fg_evid = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    const Tensor empty_t;

    {
        const lfs::core::CUDAStreamGuard guard(stream);
        sky.accumulate_sky_floater_votes(
            means, op, empty_t, empty_t, *cam, sd_sky, fg_bwd, alpha_clear, depth_far,
            {moved_pos.x, moved_pos.y, moved_pos.z}, /*min_cap_radius=*/5.0f,
            vis_vote, sky_vote, fg_vote);
        EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(
            means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t, alpha_clear, depth_far,
            vis_evid, sky_evid, fg_evid, fg_bwd));
    }
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

    EXPECT_EQ(vis_vote.cpu().ptr<int32_t>()[0], 1);
    EXPECT_EQ(sky_vote.cpu().ptr<int32_t>()[0], 1);
    EXPECT_EQ(fg_vote.cpu().ptr<int32_t>()[0], 0);
    EXPECT_EQ(vis_evid.cpu().ptr<int32_t>()[0], 1);
    EXPECT_EQ(sky_evid.cpu().ptr<int32_t>()[0], 1);
    EXPECT_EQ(fg_evid.cpu().ptr<int32_t>()[0], 0);
}

TEST(BackgroundShTest, SfmRayLabelsVetoSupportedPaleWallAndDownwardStripes) {
    namespace bsh_kernels = lfs::training::kernels;
    constexpr int W = 128;
    constexpr int H = 128;
    constexpr int cols = (W + bsh_kernels::kSupportPatch - 1) / bsh_kernels::kSupportPatch;
    constexpr int rows = (H + bsh_kernels::kSupportPatch - 1) / bsh_kernels::kSupportPatch;

    // Level camera looking along +Z with world up = (0, -1, 0):
    // top half (y < 64) looks above horizon, bottom half (y > 64) looks below horizon.
    auto w2c_t = Tensor::from_vector(
        std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f,
                           0.0f, 1.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 1.0f, 0.0f,
                           0.0f, 0.0f, 0.0f, 1.0f},
        {4, 4}, Device::CUDA);
    bsh_kernels::BackgroundShCamera cam{};
    cam.world_to_camera = w2c_t.ptr<float>();
    cam.width = W;
    cam.height = H;
    cam.fx = 80.0f;
    cam.fy = 80.0f;
    cam.cx = W * 0.5f;
    cam.cy = H * 0.5f;
    cam.model = static_cast<int>(CameraModelType::PINHOLE);

    // Uniform sky-colored photo on top half (open sky left, pale wall with SfM support right),
    // and alternating dark/sky stripes on bottom half (downward railing below horizon).
    std::vector<float> photo(static_cast<size_t>(3 * H * W));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            float r = 0.62f, g = 0.72f, b = 0.85f;
            if (y >= 72 && y < 112 && ((x / 3) % 2 == 0)) {
                r = 0.12f;
                g = 0.14f;
                b = 0.16f;
            }
            photo[0 * H * W + idx] = r;
            photo[1 * H * W + idx] = g;
            photo[2 * H * W + idx] = b;
        }
    }

    // Place SfM landmarks across the upper-right pale wall (x in [80, 128), y in [0, 64))
    // so every 16x16 patch there has hits > 0 even though its RGB matches the adjacent sky identically.
    std::vector<float> points;
    for (int y = 8; y < 64; y += 16) {
        for (int x = 88; x < 128; x += 16) {
            const float z = 10.0f;
            const float px = (static_cast<float>(x) - cam.cx) * z / cam.fx;
            const float py = (static_cast<float>(y) - cam.cy) * z / cam.fy;
            points.push_back(px);
            points.push_back(py);
            points.push_back(z);
        }
    }

    auto photo_t = Tensor::from_vector(photo, {3, H, W}, Device::CUDA);
    auto pts_t = Tensor::from_vector(points, {points.size() / 3, 3}, Device::CUDA);
    constexpr size_t patches = static_cast<size_t>(cols * rows);
    constexpr size_t off_x = cols / 2, off_y = rows / 2;
    constexpr size_t ex = (cols + 2 * off_x) * (rows + 2 * off_y);
    constexpr size_t links_u32 = (patches + 1u) / 2u;
    auto scratch = Tensor::zeros({12u * patches}, Device::CUDA, DataType::Float32);
    auto geom_u32 = Tensor::zeros({2u * ex + 2u * cols + 128u + links_u32}, Device::CUDA, DataType::Int32);
    auto geom_u8 = Tensor::zeros({patches + 2u * patches}, Device::CUDA, DataType::UInt8);
    auto geom_plane_z = Tensor::zeros({patches}, Device::CUDA, DataType::Float32);
    auto geom_dome = Tensor::zeros({4u * patches}, Device::CUDA, DataType::Float32);
    auto geom_gain = Tensor::zeros({2u}, Device::CUDA, DataType::Float32);
    auto* u32_base = reinterpret_cast<uint32_t*>(geom_u32.ptr<int32_t>());
    auto* u8_base = geom_u8.ptr<uint8_t>();
    auto* gain_hist_ptr = u32_base + 2u * ex + 2u * cols;
    const bsh_kernels::SfmSupportGeometry geom{
        .sup_scale = 1,
        .scols = cols,
        .srows = rows,
        .off_x = static_cast<int>(off_x),
        .off_y = static_cast<int>(off_y),
        .sup_count = u32_base,
        .sup_zmin_bits = u32_base + ex,
        .edge_hits = u32_base + 2u * ex,
        .cell_flags = u8_base,
        .cell_plane_z = geom_plane_z.ptr<float>(),
        .patch_dome = reinterpret_cast<float4*>(geom_dome.ptr<float>()),
        .gain_hist = gain_hist_ptr,
        .photo_gain = geom_gain.ptr<float>(),
        .flood_links = reinterpret_cast<uint16_t*>(gain_hist_ptr + 128u),
        .flood_a = u8_base + patches,
        .flood_b = u8_base + 2u * patches};
    auto raw = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto clear = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto seal = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto blocked = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto labels = Tensor::zeros({H, W}, Device::CUDA, DataType::Float32);

    bsh_kernels::launch_sfm_ray_labels(
        cam, make_float3(0.0f, -1.0f, 0.0f), pts_t.ptr<float>(), static_cast<int>(points.size() / 3),
        /*enclosed=*/false, scratch.ptr<float>(), photo_t.ptr<float>(), raw.ptr<uint8_t>(), clear.ptr<uint8_t>(),
        seal.ptr<uint8_t>(), blocked.ptr<uint8_t>(), labels.ptr<float>(), nullptr, /*refine=*/true,
        nullptr, 0, nullptr, &geom);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto labels_cpu = labels.cpu().to_vector();
    const auto blocked_cpu = blocked.cpu().to_vector_uint8();

    // 1) Upper-left open sky (zero SfM support, above horizon): MUST still get -2.0f and fg_bwd == 0.
    const size_t sky_idx = static_cast<size_t>(24 * W + 24);
    EXPECT_FLOAT_EQ(labels_cpu[sky_idx], -2.0f);
    EXPECT_EQ(blocked_cpu[sky_idx], 0u);

    // 2) Upper-right pale wall matching sky color identically, WITH SfM support:
    //    MUST NEVER receive -2.0f open-sky carving or -0.25f gap carving, and fg_bwd stays 255.
    for (int y = 0; y < 64; ++y) {
        for (int x = 80; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            EXPECT_GE(labels_cpu[idx], -1.5f) << "supported pale wall carved at (" << x << "," << y << ")";
            EXPECT_NE(labels_cpu[idx], -0.25f) << "supported pale wall gap-carved at (" << x << "," << y << ")";
            EXPECT_EQ(blocked_cpu[idx], 255u) << "supported pale wall unblocked at (" << x << "," << y << ")";
        }
    }

    // 3) Below-horizon alternating dark/sky stripes (downward railing/terrace):
    //    MUST NEVER emit -0.25f gap carving or -2.0f open-sky carving.
    for (int y = 76; y < 108; ++y) {
        for (int x = 16; x < W - 16; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            EXPECT_NE(labels_cpu[idx], -0.25f) << "below-horizon stripe gap-carved at (" << x << "," << y << ")";
            EXPECT_NE(labels_cpu[idx], -2.0f) << "below-horizon stripe open-carved at (" << x << "," << y << ")";
        }
    }

    // 4) Direct-seed patch whose interior corner matches a distant +/-4 neighbor seed rather than
    //    its own patch mean (direct_cost >= 0.01f, propagated cost < 0.01f):
    //    MUST stay neutral (never emit -2.0f open-sky carving or fg_bwd == 0).
    std::vector<float> photo_two_tone(static_cast<size_t>(3 * H * W));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            float r = 0.50f, g = 0.62f, b = 0.80f; // blue sky on left half (x < 64)
            if (x >= 64) {
                r = 0.72f;
                g = 0.78f;
                b = 0.86f; // bright haze on right half (x >= 64)
            }
            // Small pale protrusion in the bottom-right corner of cell (3, 1) -> x in [56, 64), y in [24, 32):
            // matches the right-half neighbor seed (x >= 64), NOT cell (3, 1)'s own blue sky seed.
            if (x >= 56 && x < 64 && y >= 24 && y < 32) {
                r = 0.72f;
                g = 0.78f;
                b = 0.86f;
            }
            photo_two_tone[0 * H * W + idx] = r;
            photo_two_tone[1 * H * W + idx] = g;
            photo_two_tone[2 * H * W + idx] = b;
        }
    }
    auto photo2_t = Tensor::from_vector(photo_two_tone, {3, H, W}, Device::CUDA);
    bsh_kernels::launch_sfm_ray_labels(
        cam, make_float3(0.0f, -1.0f, 0.0f), nullptr, 0,
        /*enclosed=*/false, scratch.ptr<float>(), photo2_t.ptr<float>(), raw.ptr<uint8_t>(), clear.ptr<uint8_t>(),
        seal.ptr<uint8_t>(), blocked.ptr<uint8_t>(), labels.ptr<float>(), nullptr, /*refine=*/true,
        nullptr, 0, nullptr, &geom);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto labels2_cpu = labels.cpu().to_vector();
    const auto blocked2_cpu = blocked.cpu().to_vector_uint8();
    const size_t corner_idx = static_cast<size_t>(28 * W + 60);
    EXPECT_GE(labels2_cpu[corner_idx], -1.5f);
    EXPECT_EQ(blocked2_cpu[corner_idx], 255u);
}

namespace {

    struct SfmGeomTestRun {
        int cols = 0, rows = 0, scols = 0, srows = 0;
        int scols_ex = 0, off_x = 0, off_y = 0;
        Tensor geom_u32, flags, plane_z, scratch, seal, labels, blocked, gain;

        bool has_flag(int sx, int sy, uint8_t bit) const {
            return (flags.ptr<uint8_t>()[sy * scols + sx] & bit) != 0u;
        }
        uint32_t support_count(int sx, int sy) const { return static_cast<uint32_t>(geom_u32.ptr<int32_t>()[(sy + off_y) * scols_ex + sx + off_x]); }
        uint32_t edge_hits(bool top, int sx) const { return static_cast<uint32_t>(geom_u32.ptr<int32_t>()[2 * scols_ex * (srows + 2 * off_y) + (top ? 0 : scols) + sx]); }
        bool seeded(int bx, int by) const {
            return scratch.ptr<float>()[4 * (cols * rows + by * cols + bx) + 3] > 0.0f;
        }
    };

    lfs::training::kernels::BackgroundShCamera make_upward_geom_cam(const Tensor& w2c, int w, int h) {
        lfs::training::kernels::BackgroundShCamera cam{};
        cam.world_to_camera = w2c.ptr<float>();
        cam.fx = cam.fy = static_cast<float>(w);
        cam.cx = 0.5f * static_cast<float>(w);
        cam.cy = static_cast<float>(h) + 0.25f * static_cast<float>(w);
        cam.width = w;
        cam.height = h;
        cam.model = sky::kModelPinhole;
        return cam;
    }

    void add_support_cell_pts(std::vector<float>& pts, const lfs::training::kernels::BackgroundShCamera& cam,
                              int sx, int sy, float z, int sup_scale = 1, int count = 2) {
        const float sup_px = static_cast<float>(lfs::training::kernels::kSupportPatch * sup_scale);
        const float x = ((static_cast<float>(sx) + 0.5f) * sup_px - cam.cx) / cam.fx * z;
        const float y = ((static_cast<float>(sy) + 0.5f) * sup_px - cam.cy) / cam.fy * z;
        for (int i = 0; i < count; ++i)
            pts.insert(pts.end(), {x, y, z});
    }

    template <class Fn>
    std::vector<float> make_patch_rgb_photo(int w, int h, Fn color_fn) {
        std::vector<float> p(static_cast<size_t>(3 * w * h));
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const auto rgb = color_fn(x, y);
                const size_t idx = static_cast<size_t>(y * w + x);
                p[0u * static_cast<size_t>(w * h) + idx] = rgb[0];
                p[1u * static_cast<size_t>(w * h) + idx] = rgb[1];
                p[2u * static_cast<size_t>(w * h) + idx] = rgb[2];
            }
        }
        return p;
    }

    SfmGeomTestRun run_sfm_geom_labels(
        const lfs::training::kernels::BackgroundShCamera& cam,
        const std::vector<float>& pts,
        const std::vector<float>& photo,
        const std::array<float, 3>& dome_rgb,
        const int sup_scale = 1,
        const bool refine = true,
        const lfs::training::kernels::SfmMultiViewThumbs* mv_thumbs = nullptr,
        const float prior_p_val = -1.0f, const float max_finite_depth = 0.0f, const std::vector<uint8_t>* validity = nullptr) {
        namespace bsh_kernels = lfs::training::kernels;
        const size_t w = static_cast<size_t>(cam.width);
        const size_t h = static_cast<size_t>(cam.height);
        const size_t side = bsh_kernels::kSupportPatch;
        const size_t cols = (w + side - 1) / side;
        const size_t rows = (h + side - 1) / side;
        const size_t patches = cols * rows;
        const size_t scols = (cols + static_cast<size_t>(sup_scale) - 1) / static_cast<size_t>(sup_scale);
        const size_t srows = (rows + static_cast<size_t>(sup_scale) - 1) / static_cast<size_t>(sup_scale);
        const size_t scells = scols * srows;
        const size_t ox = scols / 2;
        const size_t oy = srows / 2;
        const size_t ex = (scols + 2 * ox) * (srows + 2 * oy);

        const auto make = [](size_t count, DataType t) { return Tensor::empty({count}, Device::CUDA, t); };
        Tensor points = Tensor::from_vector(pts, {pts.size() / 3, size_t{3}}, Device::CUDA);
        Tensor image = Tensor::from_vector(photo, {size_t{3}, h, w}, Device::CUDA);
        constexpr float kC0 = 0.28209479177387814f;
        Tensor sh = Tensor::from_vector(
            std::vector<float>{(dome_rgb[0] - sky::kColorOffset) / kC0,
                               (dome_rgb[1] - sky::kColorOffset) / kC0,
                               (dome_rgb[2] - sky::kColorOffset) / kC0},
            {size_t{3}}, Device::CUDA);
        Tensor scratch = make(12 * patches, DataType::Float32);
        const size_t links_u32 = (patches + 1u) / 2u;
        Tensor u32 = make(2 * ex + 2 * scols + 128 + links_u32, DataType::Int32);
        Tensor flags = make(scells, DataType::UInt8);
        Tensor flood = make(2 * patches, DataType::UInt8);
        Tensor plane = make(scells, DataType::Float32);
        Tensor domes = make(4 * patches, DataType::Float32);
        Tensor gain = make(2, DataType::Float32);
        Tensor labels = make(w * h, DataType::Float32);
        Tensor raw = make(w * h, DataType::UInt8);
        Tensor clear = make(w * h, DataType::UInt8);
        Tensor seal = make(w * h, DataType::UInt8);
        Tensor blocked = make(w * h, DataType::UInt8);
        Tensor valid;
        if (validity != nullptr) {
            EXPECT_EQ(validity->size(), w * h);
            Tensor valid_cpu = Tensor::empty({h, w}, Device::CPU, DataType::UInt8);
            std::memcpy(valid_cpu.ptr<uint8_t>(), validity->data(), validity->size());
            valid = valid_cpu.cuda();
        }

        Tensor prior_p, prior_rgb;
        bsh_kernels::SfmSkyPriorGrid prior_grid{};
        const bsh_kernels::SfmSkyPriorGrid* prior_ptr = nullptr;
        if (prior_p_val >= 0.0f) {
            prior_p = Tensor::full({32, 64}, prior_p_val, Device::CUDA, DataType::Float32);
            std::vector<float> prgb(32u * 64u * 3u);
            for (size_t i = 0; i < 32u * 64u; ++i) {
                prgb[3u * i + 0u] = dome_rgb[0];
                prgb[3u * i + 1u] = dome_rgb[1];
                prgb[3u * i + 2u] = dome_rgb[2];
            }
            prior_rgb = Tensor::from_vector(prgb, {32, 64, 3}, Device::CUDA);
            prior_grid.p_sky = prior_p.ptr<float>();
            prior_grid.rgb_sky = prior_rgb.ptr<float>();
            prior_grid.az_bins = 64;
            prior_grid.el_bins = 32;
            prior_ptr = &prior_grid;
        }

        auto* u = reinterpret_cast<uint32_t*>(u32.ptr<int32_t>());
        bsh_kernels::SfmSupportGeometry g{};
        g.sup_scale = sup_scale;
        g.scols = static_cast<int>(scols);
        g.srows = static_cast<int>(srows);
        g.off_x = static_cast<int>(ox);
        g.off_y = static_cast<int>(oy);
        g.max_finite_depth = max_finite_depth;
        g.sup_count = u;
        g.sup_zmin_bits = u + ex;
        g.edge_hits = u + 2 * ex;
        g.gain_hist = u + 2 * ex + 2 * scols;
        g.cell_flags = flags.ptr<uint8_t>();
        g.cell_plane_z = plane.ptr<float>();
        g.patch_dome = reinterpret_cast<float4*>(domes.ptr<float>());
        g.photo_gain = gain.ptr<float>();
        g.flood_links = reinterpret_cast<uint16_t*>(g.gain_hist + 128);
        g.flood_a = flood.ptr<uint8_t>();
        g.flood_b = g.flood_a + patches;
        if (mv_thumbs != nullptr)
            g.mv_thumbs = *mv_thumbs;

        const auto stream = lfs::core::getCurrentCUDAStream();
        bsh_kernels::launch_sfm_ray_labels(
            cam, make_float3(0.0f, -1.0f, 0.0f), points.ptr<float>(), static_cast<int>(pts.size() / 3),
            /*enclosed=*/false, scratch.ptr<float>(), image.ptr<float>(), raw.ptr<uint8_t>(),
            clear.ptr<uint8_t>(), seal.ptr<uint8_t>(), blocked.ptr<uint8_t>(), labels.ptr<float>(),
            stream, refine, sh.ptr<float>(), 0, prior_ptr, &g,
            valid.is_valid() ? valid.ptr<uint8_t>() : nullptr);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        return {static_cast<int>(cols), static_cast<int>(rows), static_cast<int>(scols), static_cast<int>(srows),
                static_cast<int>(scols + 2 * ox), static_cast<int>(ox), static_cast<int>(oy),
                u32.cpu(), flags.cpu(), plane.cpu(), scratch.cpu(), seal.cpu(), labels.cpu(), blocked.cpu(), gain.cpu()};
    }

} // namespace

TEST(BackgroundShTest, SfmGeometryFiniteFieldDeduplicatesNotchSurvivesOutliersAndBlocksGapCarving) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    const auto cam = make_upward_geom_cam(w2c, 256, 256);

    // 1) Open 3-cell notch must NOT form finite interior F (requires >= 5 unique hit cells).
    {
        std::vector<float> pts;
        add_support_cell_pts(pts, cam, 7, 8, 2.0f);
        add_support_cell_pts(pts, cam, 9, 8, 30.0f);
        add_support_cell_pts(pts, cam, 8, 9, 7.0f);
        const auto photo = make_patch_rgb_photo(256, 256, [](int, int) { return std::array<float, 3>{0.8f, 0.8f, 0.8f}; });
        const auto run = run_sfm_geom_labels(cam, pts, photo, {0.8f, 0.8f, 0.8f});
        EXPECT_FALSE(run.has_flag(8, 8, 4u));
    }

    // 2) 12-cell ring with 2 severe depth outliers at indices 4 and 10 MUST still fit F at z=10m
    //    AND must suppress crossing_alpha gap carving on a pale plaster pillar between dark windows!
    {
        constexpr int ring[12][2] = {{3, 0}, {3, 1}, {2, 2}, {1, 3}, {0, 3}, {-1, 3}, {-2, 2}, {-3, 1}, {-3, 0}, {-3, -1}, {-2, -2}, {-1, -3}};
        std::vector<float> pts;
        for (int k = 0; k < 12; ++k)
            add_support_cell_pts(pts, cam, 8 + ring[k][0], 8 + ring[k][1], (k == 4 || k == 10) ? 2.0f : 10.0f);
        // Bright sky everywhere except two dark vertical windows flanking cell (8, 8) (x in [128, 144)):
        // dark window left x in [120, 128), bright white plaster pillar x in [128, 140), dark window right x in [140, 148).
        const auto photo = make_patch_rgb_photo(256, 256, [](int x, int y) {
            const bool dark_win = (y >= 112 && y < 160) && ((x >= 120 && x < 128) || (x >= 140 && x < 148));
            return dark_win ? std::array<float, 3>{0.10f, 0.10f, 0.10f}
                            : std::array<float, 3>{0.82f, 0.84f, 0.86f};
        });
        const auto run = run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f});
        EXPECT_TRUE(run.has_flag(8, 8, 4u));
        EXPECT_NEAR(run.plane_z.ptr<float>()[8 * run.scols + 8], 10.0f, 0.25f);
        const auto* lbl = run.labels.ptr<float>();
        const auto* blk = run.blocked.ptr<uint8_t>();
        for (int y = 130; y < 142; ++y) {
            for (int x = 129; x < 139; ++x) {
                const size_t idx = static_cast<size_t>(y * 256 + x);
                EXPECT_NE(lbl[idx], -0.25f) << "plaster pillar inside F gap-carved at (" << x << "," << y << ")";
                EXPECT_GE(lbl[idx], -1.5f) << "plaster pillar inside F open-carved at (" << x << "," << y << ")";
                EXPECT_EQ(blk[idx], 255u) << "plaster pillar inside F leaked fg_bwd at (" << x << "," << y << ")";
            }
        }
    }
}

TEST(BackgroundShTest, SfmGeometryFloodRaceFreeStopsUnderRoofAndRejectsClippedBlueSky) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);

    // 1) Flood completeness & race-freedom across 64x16 grid with gradual overcast sky gradient
    //    spanning [0.95*dome .. 0.68*dome] (stays inside sky chromaticity and ratio_in_range).
    {
        const auto cam = make_upward_geom_cam(w2c, 1024, 256);
        const auto photo = make_patch_rgb_photo(1024, 256, [](int x, int) {
            const float v = 0.76f * std::pow(0.9945f, static_cast<float>(x / 16));
            return std::array<float, 3>{v, v, v};
        });
        for (int iter = 0; iter < 16; ++iter) {
            const auto run = run_sfm_geom_labels(cam, {0.0f, 0.0f, -1.0f}, photo, {0.80f, 0.80f, 0.80f});
            int seeds = 0;
            for (int by = 0; by < 16; ++by)
                for (int bx = 0; bx < 64; ++bx)
                    seeds += run.seeded(bx, by) ? 1 : 0;
            ASSERT_EQ(seeds, 1024) << "flood incomplete on iter " << iter;
        }
    }

    // 2) Flood must NEVER drift from overcast sky into pale wall beneath overhead roofline (kCellOverhead).
    {
        const auto cam = make_upward_geom_cam(w2c, 256, 256);
        std::vector<float> pts;
        for (int sx = 8; sx < 16; ++sx)
            for (int sy : {2, 3})
                add_support_cell_pts(pts, cam, sx, sy, 10.0f);
        const auto photo = make_patch_rgb_photo(256, 256, [](int x, int y) {
            const int bx = x / 16, by = y / 16;
            const float v = (bx >= 8 && by >= 2) ? 0.80f * std::pow(0.96f, static_cast<float>(bx - 7)) : 0.80f;
            return std::array<float, 3>{v, v, v};
        });
        const auto run = run_sfm_geom_labels(cam, pts, photo, {0.80f, 0.80f, 0.80f});
        EXPECT_TRUE(run.seeded(3, 8));
        for (int by = 5; by < 16; ++by)
            for (int bx = 11; bx < 16; ++bx)
                EXPECT_FALSE(run.seeded(bx, by)) << "wall under roofline flooded at (" << bx << "," << by << ")";
    }

    // 3) Globally auto-overexposed clipped sky (0.98, 0.99, 1.00) over a clear blue dome (0.42, 0.62, 0.90)
    //    carves foreground floaters (-2.0f). Clipping keeps fg_bwd blocked (255) on these pixels.
    {
        const auto cam = make_upward_geom_cam(w2c, 256, 256);
        const auto photo = make_patch_rgb_photo(256, 256, [](int, int) {
            return std::array<float, 3>{0.98f, 0.99f, 1.00f};
        });
        const auto run = run_sfm_geom_labels(cam, {0.0f, 0.0f, -1.0f}, photo, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f);
        EXPECT_GT(run.gain.ptr<float>()[1], 1.22f);
        const auto* lbl = run.labels.ptr<float>();
        const auto* blk = run.blocked.ptr<uint8_t>();
        for (int y = 32; y < 224; y += 16) {
            for (int x = 32; x < 224; x += 16) {
                const size_t idx = static_cast<size_t>(y * 256 + x);
                EXPECT_FLOAT_EQ(lbl[idx], -2.0f);
                EXPECT_EQ(blk[idx], 255u);
            }
        }
    }

    // A bright, unsaturated frame still contributes to the sky backward pass.
    {
        const auto cam = make_upward_geom_cam(w2c, 256, 256);
        const auto photo = make_patch_rgb_photo(256, 256, [](int, int) {
            return std::array<float, 3>{0.52f, 0.78f, 0.91f};
        });
        const auto run = run_sfm_geom_labels(cam, {0.f, 0.f, -1.f}, photo, {0.4f, 0.6f, 0.7f}, 1, true, nullptr, 0.5f);
        EXPECT_GT(run.gain.ptr<float>()[1], 1.22f);
        EXPECT_EQ(run.blocked.ptr<uint8_t>()[128 * 256 + 128], 0u);
    }

    // 4) Clipped overcast sky under overhead roofline must NEVER trigger secondary_ok bypass.
    {
        const auto cam = make_upward_geom_cam(w2c, 256, 256);
        std::vector<float> pts;
        for (int sx = 8; sx < 16; ++sx)
            for (int sy : {1, 2})
                add_support_cell_pts(pts, cam, sx, sy, 10.0f);
        const auto photo = make_patch_rgb_photo(256, 256, [](int x, int y) {
            // Left half: regular overcast sky (0.82); Right half under roof: sunlit white plaster (0.96).
            return (x >= 128 && y >= 48) ? std::array<float, 3>{0.96f, 0.96f, 0.96f}
                                         : std::array<float, 3>{0.82f, 0.82f, 0.82f};
        });
        const auto run = run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.82f, 0.82f}, 1, true, nullptr, 0.5f);
        EXPECT_TRUE(run.seeded(3, 8));
        EXPECT_FALSE(run.seeded(12, 8));
    }

    // 5) Unobstructed steep sky gradient (deep blue zenith to sunlit cyan-white horizon) MUST seed and
    //    carve cleanly across the whole sky, AND partial clipped white glare must NOT skew k80 to 1.4!
    {
        const auto cam = make_upward_geom_cam(w2c, 512, 256);
        const auto photo = make_patch_rgb_photo(512, 256, [](int x, int) {
            // Left 60%: unclipped blue dome (0.42, 0.62, 0.90); Right 40%: sun-clipped glare (0.95, 0.98, 1.00).
            return (x < 307) ? std::array<float, 3>{0.42f, 0.62f, 0.90f}
                             : std::array<float, 3>{0.95f, 0.98f, 1.00f};
        });
        const auto run = run_sfm_geom_labels(cam, {0.0f, 0.0f, -1.0f}, photo, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f);
        EXPECT_TRUE(run.seeded(2, 8));
        EXPECT_TRUE(run.seeded(28, 8));
        EXPECT_NEAR(run.gain.ptr<float>()[0], 1.0f, 0.05f); // k80 stays unskewed by clipped glare
        EXPECT_NEAR(run.gain.ptr<float>()[1], 1.0f, 0.05f); // k50 stays unskewed by clipped glare
    }

    // 6) Unsupported 1-patch-wide dark gutter/eave (no SfM support at bx=8!) MUST stop flood from sky to
    //    a wall under overhead roofline (step=2 jump is only allowed when an endpoint is kCellOpenAperture).
    {
        const auto cam = make_upward_geom_cam(w2c, 256, 256);
        std::vector<float> pts;
        for (int sx = 9; sx < 16; ++sx)
            for (int sy : {1, 2})
                add_support_cell_pts(pts, cam, sx, sy, 10.0f);
        const auto photo = make_patch_rgb_photo(256, 256, [](int x, int y) {
            const int bx = x / 16;
            if (bx == 8) {
                // Textured dark gutter with no SfM landmarks -> patch rejected (w == 0).
                const float v = ((x ^ y) & 1) ? 0.10f : 0.45f;
                return std::array<float, 3>{v, v, v};
            }
            // Left: open overcast sky (0.80, stepping gently to 0.76 at bx=7);
            // Right (under roofline): shaded wall (0.72, 10% below k80 so secondary_ok fails, yet only 5.2%
            // from bx=7 and inside 14% overhead flood tolerance so a buggy step=2 jump across bx=8 would flood!).
            const float v = (bx < 7) ? 0.80f : (bx == 7 ? 0.76f : 0.72f);
            return std::array<float, 3>{v, v, v};
        });
        const auto run = run_sfm_geom_labels(cam, pts, photo, {0.80f, 0.80f, 0.80f});
        EXPECT_TRUE(run.seeded(3, 8));
        EXPECT_TRUE(run.seeded(7, 8));
        EXPECT_FALSE(run.seeded(9, 8));
        EXPECT_FALSE(run.seeded(10, 8));
    }

    // 7) 90-degree rolled portrait camera (world up along -X in camera frame): roofline at left columns
    //    must set kCellOverhead (bit 1) on wall cells to its right along the rolled gravity-down axis.
    {
        // Camera rolled 90 deg: camera +X points toward world -Y (up), camera +Y points toward world +X.
        // R_w2c maps world (0, -1, 0) -> cam (-1, 0, 0), so image x=0 is highest elevation (gravity-up).
        const Tensor w2c_roll = Tensor::from_vector(
            std::vector<float>{0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
        lfs::training::kernels::BackgroundShCamera rcam{};
        rcam.world_to_camera = w2c_roll.ptr<float>();
        rcam.fx = rcam.fy = 256.0f;
        rcam.cx = 320.0f;
        rcam.cy = 128.0f;
        rcam.width = 256;
        rcam.height = 256;
        rcam.model = sky::kModelPinhole;
        std::vector<float> pts;
        for (int sy = 4; sy < 12; ++sy) {
            // Place finite roofline along sx=4 (x_cam < 0 -> y_world < 0 -> above horizon along -Y up).
            const float x_cam = ((4.5f) * 16.0f - rcam.cx) / rcam.fx * 10.0f;
            const float y_cam = ((static_cast<float>(sy) + 0.5f) * 16.0f - rcam.cy) / rcam.fy * 10.0f;
            // Inverse of R_w2c = [[0,1,0],[-1,0,0],[0,0,1]]: world = (-y_cam, x_cam, z_cam).
            for (int k = 0; k < 2; ++k)
                pts.insert(pts.end(), {-y_cam, x_cam, 10.0f});
        }
        const auto photo = make_patch_rgb_photo(256, 256, [](int, int) {
            return std::array<float, 3>{0.80f, 0.80f, 0.80f};
        });
        const auto run = run_sfm_geom_labels(rcam, pts, photo, {0.80f, 0.80f, 0.80f});
        EXPECT_FALSE(run.has_flag(2, 8, 2u)); // above roofline (toward x=0): NOT overhead
        EXPECT_TRUE(run.has_flag(8, 8, 2u));  // below roofline (toward x=255): MUST be kCellOverhead
    }
}

TEST(BackgroundShTest, SfmMultiViewApertureVerificationAnd4KLatticeCrossing) {
    namespace bsh_kernels = lfs::training::kernels;
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);

    // Build a 6-camera multi-view thumbnail bank orbiting on the same side of the plane z=10m
    // (cos_ang in [0.7, 0.95]), parameterized by constant RGB seen at X.
    auto make_mv_bank = [](int n_cams, const std::vector<std::array<uint8_t, 3>>& cam_colors,
                           Tensor& out_cams, Tensor& out_rgb) -> bsh_kernels::SfmMultiViewThumbs {
        constexpr int tw = 32, th = 32;
        std::vector<bsh_kernels::SfmThumbCamera> metas;
        std::vector<uint8_t> rgb;
        for (int j = 0; j < n_cams; ++j) {
            const float ang = 0.25f + 0.12f * static_cast<float>(j);
            const float cx_pos = 4.0f * std::sin(ang) * ((j & 1) ? 1.0f : -1.0f);
            const float cy_pos = -6.0f + 0.5f * static_cast<float>(j);
            const float cz_pos = 1.0f;
            const auto R = look_at_w2c(glm::dvec3(cx_pos, cy_pos, cz_pos), glm::dvec3(0.0, -7.0, 10.0));
            bsh_kernels::SfmThumbCamera tc{};
            for (int r = 0; r < 9; ++r)
                tc.r[r] = static_cast<float>(R[static_cast<size_t>(r)]);
            tc.c[0] = cx_pos;
            tc.c[1] = cy_pos;
            tc.c[2] = cz_pos;
            tc.fx = tc.fy = 24.0f;
            tc.cx = 16.0f;
            tc.cy = 16.0f;
            tc.width = tw;
            tc.height = th;
            tc.rgb_offset = static_cast<uint32_t>(rgb.size());
            metas.push_back(tc);
            const auto col = cam_colors[static_cast<size_t>(j)];
            // Paint contrasting dark background outside a 9x9 patch around the exact projection of X
            // (0, -7, 10) into view j so reprojection pose/intrinsics errors would fail the test.
            const glm::dvec3 rel = glm::dvec3(0.0, -7.0, 10.0) - glm::dvec3(cx_pos, cy_pos, cz_pos);
            const double px_c = R[0] * rel.x + R[1] * rel.y + R[2] * rel.z;
            const double py_c = R[3] * rel.x + R[4] * rel.y + R[5] * rel.z;
            const double pz_c = R[6] * rel.x + R[7] * rel.y + R[8] * rel.z;
            const double u_proj = tc.fx * (px_c / pz_c) + tc.cx;
            const double v_proj = tc.fy * (py_c / pz_c) + tc.cy;
            for (int ty = 0; ty < th; ++ty) {
                for (int tx = 0; tx < tw; ++tx) {
                    const bool near_proj = (std::abs(tx + 0.5 - u_proj) <= 4.5 && std::abs(ty + 0.5 - v_proj) <= 4.5);
                    if (near_proj)
                        rgb.insert(rgb.end(), {col[0], col[1], col[2], bsh_kernels::kSfmThumbValid});
                    else
                        rgb.insert(rgb.end(), {uint8_t{10}, uint8_t{10}, uint8_t{10}, bsh_kernels::kSfmThumbValid});
                }
            }
        }
        std::vector<int32_t> words(metas.size() * (sizeof(bsh_kernels::SfmThumbCamera) / sizeof(int32_t)));
        std::memcpy(words.data(), metas.data(), metas.size() * sizeof(bsh_kernels::SfmThumbCamera));
        out_cams = Tensor::from_vector(words, {words.size()}, Device::CUDA).contiguous();
        Tensor rgb_cpu = Tensor::empty({rgb.size()}, Device::CPU, DataType::UInt8);
        std::memcpy(rgb_cpu.ptr<uint8_t>(), rgb.data(), rgb.size());
        out_rgb = rgb_cpu.cuda().contiguous();
        return {.cams = reinterpret_cast<const bsh_kernels::SfmThumbCamera*>(out_cams.ptr<int32_t>()),
                .rgb = out_rgb.ptr<uint8_t>(),
                .count = static_cast<int>(metas.size())};
    };

    // Ring of coplanar landmarks at z=10m around support cell (8, 8) across sup_scale={1, 2, 3}
    // (1080p, 4K 3840x2160, and 4000x3000 4-patch lattice-crossing regime).
    for (const int sup_scale : {1, 2, 3}) {
        const int sz = 256 * sup_scale;
        const auto cam = make_upward_geom_cam(w2c, sz, sz);
        std::vector<float> pts;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                if (std::abs(dx) == 2 || std::abs(dy) == 2)
                    add_support_cell_pts(pts, cam, 8 + dx, 8 + dy, 10.0f, sup_scale);
            }
        }
        // Also place a 1-support-cell-wide vertical bar at sx=10 separating cell (9,8) from open sky at sx=11.
        const auto photo = make_patch_rgb_photo(sz, sz, [](int, int) {
            return std::array<float, 3>{0.82f, 0.84f, 0.86f};
        });

        // A) Solid wall: all 6 views agree (210, 214, 220) -> stays kCellFiniteF (bit 2), never open aperture (bit 3).
        {
            Tensor mv_c, mv_r;
            const auto mv = make_mv_bank(
                6, {{210, 214, 220}, {208, 212, 218}, {212, 216, 222}, {209, 213, 219}, {211, 215, 221}, {210, 214, 220}},
                mv_c, mv_r);
            const auto run = run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f}, sup_scale, true, &mv);
            EXPECT_TRUE(run.has_flag(8, 8, 4u)) << "sup_scale=" << sup_scale;
            EXPECT_FALSE(run.has_flag(8, 8, 8u)) << "sup_scale=" << sup_scale;
            EXPECT_FALSE(run.seeded(8 * sup_scale, 8 * sup_scale)) << "sup_scale=" << sup_scale;
        }

        // B) Open coplanar aperture (lattice frame): 4/6 views see dark foliage/ground (30, 50, 30) -> flips to kCellOpenAperture
        //    AND floods across the 1-support-cell-wide bar at sx=10 at BOTH sup_scale=1 AND sup_scale=2!
        {
            Tensor mv_c, mv_r;
            const auto mv = make_mv_bank(
                6, {{30, 50, 30}, {25, 45, 25}, {210, 214, 220}, {35, 55, 35}, {28, 48, 28}, {208, 212, 218}},
                mv_c, mv_r);
            const auto run = run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f}, sup_scale, true, &mv);
            EXPECT_FALSE(run.has_flag(8, 8, 4u)) << "sup_scale=" << sup_scale;
            EXPECT_TRUE(run.has_flag(8, 8, 8u)) << "sup_scale=" << sup_scale;
            EXPECT_TRUE(run.seeded(8 * sup_scale, 8 * sup_scale)) << "sup_scale=" << sup_scale;
        }

        // C) Only 3 same-side views (2 occluded) -> conservative n_same >= 4 guard keeps solid wall kCellFiniteF.
        // D) 3/6 occluded views (50% tie: 2 matching, 1 ambiguous, 3 dark occluders) -> strict majority (>50%)
        //    guard keeps solid wall kCellFiniteF.
        if (sup_scale == 1) {
            Tensor mv_c, mv_r;
            const auto mv = make_mv_bank(3, {{30, 50, 30}, {25, 45, 25}, {210, 214, 220}}, mv_c, mv_r);
            const auto run = run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f}, 1, true, &mv);
            EXPECT_TRUE(run.has_flag(8, 8, 4u));
            EXPECT_FALSE(run.has_flag(8, 8, 8u));

            Tensor mv_c2, mv_r2;
            const auto mv2 = make_mv_bank(
                6, {{30, 50, 30}, {25, 45, 25}, {28, 48, 28}, {175, 178, 182}, {211, 215, 221}, {208, 212, 218}},
                mv_c2, mv_r2);
            const auto run2 = run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f}, 1, true, &mv2);
            EXPECT_TRUE(run2.has_flag(8, 8, 4u));
            EXPECT_FALSE(run2.has_flag(8, 8, 8u));
        }

        // E) True lattice-bar crossing without self-seeding at sup_scale=3 (step=4 across 48px bar at sx=10):
        //    Open sky at sx>=14 is (0.82, 0.84, 0.86) (sets k80=1.0), gently ramping <=5%/cell down to
        //    (0.695, 0.712, 0.729) at sx=11. Inside the aperture (sx=7..9), color is also (0.695, 0.712, 0.729)
        //    (15.2% below k80*dome -> cannot self-seed via 14.5% aperture rule), so sx=7..9 can ONLY become
        //    seeded by flooding across the 3-patch-wide (step=4) support bar at sx=10!
        if (sup_scale == 3) {
            const auto ramp_photo = make_patch_rgb_photo(sz, sz, [&](int x, int) {
                const int sx_i = x / (16 * sup_scale);
                float scale = 1.0f;
                if (sx_i == 13)
                    scale = 0.95f;
                else if (sx_i == 12)
                    scale = 0.90f;
                else if (sx_i <= 11 && sx_i >= 7)
                    scale = 0.848f; // 15.2% darker than dome -> cannot self-seed, 5.8% step from sx=12
                return std::array<float, 3>{0.82f * scale, 0.84f * scale, 0.86f * scale};
            });
            Tensor mv_c, mv_r;
            const auto mv = make_mv_bank(
                6, {{30, 50, 30}, {25, 45, 25}, {210, 214, 220}, {35, 55, 35}, {28, 48, 28}, {208, 212, 218}},
                mv_c, mv_r);
            const auto run = run_sfm_geom_labels(cam, pts, ramp_photo, {0.82f, 0.84f, 0.86f}, 3, true, &mv);
            EXPECT_TRUE(run.has_flag(8, 8, 8u));
            EXPECT_TRUE(run.seeded(8 * 3, 8 * 3));
            EXPECT_TRUE(run.seeded(7 * 3, 8 * 3));
        }
    }
}

TEST(BackgroundShTest, SfmRayGradientsSealStrictlyBeatsCarveAndPreservesNoPrior) {
    namespace bsh_kernels = lfs::training::kernels;
    for (const float carve : {0.0f, 1.0f}) {
        for (const float repeat : {0.0f, 0.25f, 0.5f, 0.9f, 0.98f}) {
            for (const float a : {0.05f, 0.3f, 0.5f, 0.75f, 0.9f, 0.99f}) {
                Tensor labels = Tensor::from_vector(std::vector<float>{-1.0f, -2.0f}, {size_t{2}}, Device::CUDA);
                Tensor alpha = Tensor::from_vector(std::vector<float>{a, a}, {size_t{2}}, Device::CUDA);
                Tensor rgb = Tensor::from_vector(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {size_t{6}}, Device::CUDA);
                Tensor grad = Tensor::zeros({size_t{2}}, Device::CUDA, DataType::Float32);
                Tensor err = Tensor::from_vector(std::vector<float>{1.0f, 2.0f}, {size_t{2}}, Device::CUDA);
                const auto stream = lfs::core::getCurrentCUDAStream();
                bsh_kernels::launch_sfm_ray_gradients(
                    labels.ptr<float>(), alpha.ptr<float>(), rgb.ptr<float>(), grad.ptr<float>(),
                    err.ptr<float>(), 2, repeat, stream, nullptr, carve);
                ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
                const auto g = grad.cpu().to_vector();
                const auto r = rgb.cpu().to_vector();
                const auto e = err.cpu().to_vector();
                if (carve == 0.0f) {
                    EXPECT_GT(-g[0], g[1]) << "alpha=" << a << " repeat=" << repeat;
                    EXPECT_FLOAT_EQ(r[1], 2.0f);
                    EXPECT_FLOAT_EQ(e[1], 2.0f);
                    EXPECT_FLOAT_EQ(g[1], 0.0f);
                } else {
                    EXPECT_FLOAT_EQ(r[1], 0.0f);
                    EXPECT_FLOAT_EQ(e[1], 0.0f);
                    EXPECT_GT(g[1], 0.0f);
                    // Exact dominance condition: 0.25/a > 0.75*(1-repeat)/(1-a) <=> (1-a)/a > 3*(1-repeat).
                    if ((1.0f - a) / a > 3.0f * (1.0f - repeat) + 0.05f)
                        EXPECT_GT(-g[0], g[1]) << "alpha=" << a << " repeat=" << repeat;
                }
            }
        }
    }
    // Verify NaN/Inf gradients and error are explicitly cleared to 0.0f when carve == 1.0f.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        Tensor labels = Tensor::from_vector(std::vector<float>{-2.0f}, {size_t{1}}, Device::CUDA);
        Tensor alpha = Tensor::from_vector(std::vector<float>{0.5f}, {size_t{1}}, Device::CUDA);
        Tensor rgb = Tensor::from_vector(std::vector<float>{qnan, qnan, qnan}, {size_t{3}}, Device::CUDA);
        Tensor grad = Tensor::zeros({size_t{1}}, Device::CUDA, DataType::Float32);
        Tensor err = Tensor::from_vector(std::vector<float>{qnan}, {size_t{1}}, Device::CUDA);
        const auto stream = lfs::core::getCurrentCUDAStream();
        bsh_kernels::launch_sfm_ray_gradients(
            labels.ptr<float>(), alpha.ptr<float>(), rgb.ptr<float>(), grad.ptr<float>(),
            err.ptr<float>(), 1, 0.5f, stream, nullptr, 1.0f);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto r = rgb.cpu().to_vector();
        const auto e = err.cpu().to_vector();
        EXPECT_FLOAT_EQ(r[0], 0.0f);
        EXPECT_FLOAT_EQ(r[1], 0.0f);
        EXPECT_FLOAT_EQ(r[2], 0.0f);
        EXPECT_FLOAT_EQ(e[0], 0.0f);
    }
    // Verify non-destructive sky-appearance neutral label (-0.05f) attenuates densification error
    // only when carve > 0 while leaving alpha_grad and rgb_grad strictly untouched.
    for (const float carve : {0.0f, 0.5f, 1.0f}) {
        Tensor labels = Tensor::from_vector(std::vector<float>{-0.05f}, {size_t{1}}, Device::CUDA);
        Tensor alpha = Tensor::from_vector(std::vector<float>{0.8f}, {size_t{1}}, Device::CUDA);
        Tensor rgb = Tensor::from_vector(std::vector<float>{1.5f, -2.0f, 0.75f}, {size_t{3}}, Device::CUDA);
        Tensor grad = Tensor::zeros({size_t{1}}, Device::CUDA, DataType::Float32);
        Tensor err = Tensor::from_vector(std::vector<float>{2.0f}, {size_t{1}}, Device::CUDA);
        const auto stream = lfs::core::getCurrentCUDAStream();
        bsh_kernels::launch_sfm_ray_gradients(
            labels.ptr<float>(), alpha.ptr<float>(), rgb.ptr<float>(), grad.ptr<float>(),
            err.ptr<float>(), 1, 0.8f, stream, nullptr, carve);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto g = grad.cpu().to_vector();
        const auto r = rgb.cpu().to_vector();
        const auto e = err.cpu().to_vector();
        EXPECT_FLOAT_EQ(g[0], 0.0f) << "carve=" << carve;
        EXPECT_FLOAT_EQ(r[0], 1.5f) << "carve=" << carve;
        EXPECT_FLOAT_EQ(r[1], -2.0f) << "carve=" << carve;
        EXPECT_FLOAT_EQ(r[2], 0.75f) << "carve=" << carve;
        EXPECT_NEAR(e[0], 2.0f * (1.0f - 0.95f * carve), 1e-5f) << "carve=" << carve;
    }
}

TEST(BackgroundShTest, SfmSupportPruneRecomputesEnclosureAndSmallCaptureRadiusFloor) {
    // 1) Near-rotational cameras (0.04m spread) surrounded by 3000 landmarks at r=5m -> capture radius floored > 1m.
    //    Upper-hemisphere landmarks initially mark scene enclosed; suppressing upper points via
    //    prune_sfm_support_by_opacity(..., &cams) MUST flip sfm_enclosed back to false!
    std::vector<std::shared_ptr<Camera>> cams;
    for (int i = 0; i < 8; ++i) {
        const float ang = static_cast<float>(2.0 * kPi * i / 8.0);
        auto rot = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU);
        auto t = Tensor::from_vector(std::vector<float>{-0.02f * std::cos(ang), 0.0f, -0.02f * std::sin(ang)}, {3}, Device::CPU);
        cams.push_back(std::make_shared<Camera>(
            rot, t, 48.0f, 48.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
            CameraModelType::PINHOLE, "c" + std::to_string(i), std::filesystem::path{},
            std::filesystem::path{}, 64, 64, i));
    }
    constexpr int kNLower = 2500;
    constexpr int kNUpper = 2500;
    std::vector<float> pts;
    pts.reserve(static_cast<size_t>((kNLower + kNUpper) * 3));
    std::vector<float> op(static_cast<size_t>(kNLower + kNUpper), 2.0f);
    for (int i = 0; i < kNLower + kNUpper; ++i) {
        const bool upper = (i >= kNLower);
        const int idx = upper ? (i - kNLower) : i;
        const double z_el = upper ? (0.05 + 0.90 * (idx + 0.5) / kNUpper) : -(0.05 + 0.90 * (idx + 0.5) / kNLower);
        const double rad = std::sqrt(std::max(0.0, 1.0 - z_el * z_el));
        const double phi = static_cast<double>(idx) * kPi * (3.0 - std::sqrt(5.0));
        // up_axis default is (0, -1, 0), so upper hemisphere has y < 0.
        pts.push_back(static_cast<float>(5.0 * rad * std::cos(phi)));
        pts.push_back(static_cast<float>(-5.0 * z_el));
        pts.push_back(static_cast<float>(5.0 * rad * std::sin(phi)));
        if (upper)
            op[static_cast<size_t>(i)] = -10.0f; // suppressed isolated upper sky seeds
    }
    BackgroundSH sky(3);
    constexpr float kC0 = 0.28209479177387814f;
    std::vector<float> c_sky(3u * static_cast<size_t>(sky.num_coeffs()), 0.0f);
    c_sky[0] = c_sky[1] = c_sky[2] = (0.85f - sky::kColorOffset) / kC0;
    sky.set_coefficient_values(c_sky);
    sky.set_sfm_support(cams, Tensor::from_vector(pts, {static_cast<size_t>(kNLower + kNUpper), 3}, Device::CUDA));
    ASSERT_TRUE(sky.has_sfm_support());

    // Before pruning: enclosed. After pruning upper seeds with cameras passed: NO longer enclosed!
    // Enabling residual map AFTER pruning must initialize confidence_ so refinement_weight() ramps > 0.
    EXPECT_TRUE(sky.is_sfm_enclosed());
    sky.prune_sfm_support_by_opacity(
        Tensor::from_vector(op, {static_cast<size_t>(kNLower + kNUpper)}, Device::CUDA), &cams);
    EXPECT_TRUE(sky.has_sfm_support());
    EXPECT_FALSE(sky.is_sfm_enclosed());
    sky.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/32, /*warmup_start_step=*/0,
                            /*warmup_ramp_steps=*/1);
    for (int s = 0; s < 16; ++s) {
        sky.zero_grad();
        sky.step();
    }
    EXPECT_GT(sky.refinement_weight(), 0.4f);

    // Build sky masks looking upward at bright smooth sky -> must emit open sky (-2.0f) now that enclosure cleared!
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -1.0, 0.2));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    auto up_cam = std::make_unique<Camera>(
        Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU),
        Tensor::zeros({3}, Device::CPU), 60.0f, 60.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
        CameraModelType::PINHOLE, "up", std::filesystem::path{}, std::filesystem::path{}, 64, 64, 99);
    const Tensor bright_sky = Tensor::full({3, 64, 64}, 0.85f, Device::CUDA, DataType::Float32);
    Tensor fg_seal, fg_bwd, seal_depth;
    ASSERT_TRUE(sky.build_sfm_sky_masks(*up_cam, bright_sky, fg_seal, fg_bwd, seal_depth));
    const auto sd = seal_depth.cpu().to_vector();
    int open_px = 0;
    for (const float v : sd)
        open_px += (v < -1.5f) ? 1 : 0;
    EXPECT_GT(open_px, 256);
}

namespace lfs::training {

    struct BackgroundSHTestAccess {
        struct ThumbnailSnapshot {
            std::vector<kernels::SfmThumbCamera> cameras;
            std::vector<uint8_t> rgb;
        };
        static ThumbnailSnapshot thumbnails(const BackgroundSH& bg) {
            if (bg.mv_thumb_count_ == 0)
                return {};
            const Tensor w = bg.mv_thumb_cams_.cpu().contiguous(), r = bg.mv_thumb_rgb_.cpu().contiguous();
            ThumbnailSnapshot out{std::vector<kernels::SfmThumbCamera>(static_cast<size_t>(bg.mv_thumb_count_)), {r.ptr<uint8_t>(), r.ptr<uint8_t>() + r.numel()}};
            std::memcpy(out.cameras.data(), w.ptr<int32_t>(), out.cameras.size() * sizeof(kernels::SfmThumbCamera));
            return out;
        }
        static ThumbnailSnapshot populate_thumbnails(BackgroundSH& bg, const std::vector<ParallaxViewInput>& v) {
            bg.populate_multiview_thumbs(v);
            return thumbnails(bg);
        }
        static std::vector<float> prior_probability(const BackgroundSH& bg) { return bg.sky_prior_p_cpu_; }
        static kernels::BackgroundShCamera sky_camera(const BackgroundSH& bg, const lfs::core::Camera& c) { return bg.sky_camera(c); }
        static std::vector<ParallaxViewInput> parallax_views(const BackgroundSH& bg, const std::vector<std::shared_ptr<lfs::core::Camera>>& cs) { return bg.decode_parallax_views(cs); }
        static std::array<std::array<float, 3>, 3> prior_frame(const BackgroundSH& bg) { return {bg.sky_frame_e1_, bg.sky_frame_e2_, bg.sky_frame_u_}; }
        static std::vector<float> sfm_support_points(const BackgroundSH& bg) { return bg.sfm_points_.is_valid() ? bg.sfm_points_.cpu().contiguous().to_vector() : std::vector<float>{}; }
    };

} // namespace lfs::training

namespace {

    namespace sky_kernels = lfs::training::kernels;
    using lfs::training::BackgroundSHTestAccess;
    using lfs::training::SourceMaskPolicy;

    constexpr uint8_t kLandscapeFlag = 16u;
    constexpr float kLandscapeMaxFiniteDepth = 10.f, kLandscapeRCap = kLandscapeMaxFiniteDepth / 8.f;
    constexpr std::array<float, 4> kNativeRadial{0.02f, -0.004f, 0.0003f, 0.00001f};
    constexpr std::array<uint8_t, 3> kFoliage{30, 50, 30}, kWall{210, 214, 220}, kUncoveredBlack{0, 0, 0};
    const std::array<glm::dvec3, 5> kVerificationCenters{{{-3, -5, 1}, {3, -5, 1}, {0, -3, 1}, {-2, -4, 1}, {2, -4, 1}}};

    struct ScopedTmpDir {
        std::filesystem::path path;
        explicit ScopedTmpDir(const char* name) : path(std::filesystem::temp_directory_path() / name) {
            std::filesystem::remove_all(path);
            std::filesystem::create_directories(path);
        }
        ~ScopedTmpDir() { std::filesystem::remove_all(path); }
    };

    void add_landmarks_at_elevation(std::vector<float>& pts, const sky_kernels::BackgroundShCamera& cam,
                                    const float u, const float el_deg, const float dist, const int count = 2) {
        const double el = el_deg * kPi / 180.0, a = (u - cam.cx) / cam.fx, z = std::cos(el) * dist / std::sqrt(1.0 + a * a);
        for (int i = 0; i < count; ++i)
            pts.insert(pts.end(), {static_cast<float>(a * z), static_cast<float>(-std::sin(el) * dist), static_cast<float>(z)});
    }

    void expect_bitwise_equal(const Tensor& a, const Tensor& b, const char* name) {
        ASSERT_EQ(a.bytes(), b.bytes()) << name;
        EXPECT_EQ(std::memcmp(a.data_ptr(), b.data_ptr(), a.bytes()), 0) << name;
    }

    bool save_rgb_png(const std::vector<float>& rgb_hwc, const int w, const int h, const std::filesystem::path& path) {
        std::vector<uint8_t> u8(rgb_hwc.size());
        for (size_t i = 0; i < u8.size(); ++i)
            u8[i] = static_cast<uint8_t>(std::lround(std::clamp(rgb_hwc[i], 0.f, 1.f) * 255.f));
        return lfs::core::save_png(path, u8.data(), w, h, 3, 8, 1);
    }

    std::shared_ptr<Camera> make_eye_cam(const CameraModelType model, const int w, const int h, const float f,
                                         const int uid = 0, const std::vector<float>& rad = {}, const std::vector<float>& tang = {},
                                         const std::vector<float>& t = {0, 0, 0}, const std::filesystem::path& img = {}, const std::filesystem::path& mask = {}) {
        const auto vec = [](const std::vector<float>& v) { return v.empty() ? Tensor{} : Tensor::from_vector(v, {v.size()}, Device::CPU); };
        return std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::from_vector(t, {3}, Device::CPU), f, f,
                                        0.5f * w, 0.5f * h, vec(rad), vec(tang), model, "c" + std::to_string(uid), img, mask, w, h, uid);
    }

    std::vector<float> make_spherical_sfm_support(const std::array<float, 3>& up_axis, const bool zenith, const double frac = 1.0) {
        const glm::dvec3 u = glm::normalize(glm::dvec3(up_axis[0], up_axis[1], up_axis[2]));
        const glm::dvec3 e1 = glm::normalize(glm::cross(std::abs(u.y) < 0.9 ? glm::dvec3(0, 1, 0) : glm::dvec3(1, 0, 0), u)), e2 = glm::cross(u, e1);
        const int zlim = zenith ? std::clamp(static_cast<int>(std::lround(frac * 64)), 0, 64) : 0;
        std::vector<float> pts;
        for (int y = 0; y < 32; ++y) {
            const double se = -1.0 + 2.0 * (y + 0.5) / 32.0, ce = std::sqrt(1.0 - se * se);
            for (int x = 0; x < (y >= 28 ? zlim : 64); ++x) {
                const glm::dvec3 d = ce * std::cos(2 * kPi * (x + 0.5) / 64 - kPi) * e1 + ce * std::sin(2 * kPi * (x + 0.5) / 64 - kPi) * e2 + se * u;
                for (double r : {5.0, 6.0})
                    pts.insert(pts.end(), {static_cast<float>(r * d.x), static_cast<float>(r * d.y), static_cast<float>(r * d.z)});
            }
        }
        return pts;
    }

    void init_solid_sky(BackgroundSH& bg, const std::array<float, 3>& rgb) {
        std::vector<float> c(3u * static_cast<size_t>(sky::num_coeffs(3)), 0.f);
        for (size_t i = 0; i < 3; ++i)
            c[i] = (rgb[i] - sky::kColorOffset) / 0.28209479177387814f;
        bg.set_prior_anchor(c, {0, -1, 0});
        bg.set_coefficient_values(c);
    }

    std::shared_ptr<Camera> native_fisheye(const CameraModelType model) {
        const double r = 110.0 * kPi / 180.0, t2 = r * r;
        const auto& k = kNativeRadial;
        const auto f = static_cast<float>(64.0 / (r * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))));
        return make_eye_cam(model, 128, 128, f, 0, {k.begin(), k.end()},
                            model == CameraModelType::THIN_PRISM_FISHEYE ? std::vector<float>{0.002f, -0.001f, 0.0015f, -0.001f} : std::vector<float>{});
    }

    sky_kernels::BackgroundShCamera folded_lens(const int model, const float* w2c) {
        const bool prism = model == sky::kModelThinPrismFisheye;
        sky_kernels::BackgroundShCamera c{.world_to_camera = w2c, .fx = 20, .fy = 20, .cx = 32, .cy = 32, .width = 64, .height = 64, .model = model, .distortion = {-0.5f, 0, 0, 0, prism ? 0.004f : 0.f, 0, prism ? -0.003f : 0.f, 0, prism ? 0.002f : 0.f}, .num_distortion = prism ? 9 : 1, .calibrated = true};
        c.radial_limit = c.gut_max_angle = static_cast<float>(lfs::core::fisheye_radial_limit(c.distortion));
        return c;
    }

    size_t count_prior_only_bins(const std::array<std::array<float, 3>, 3>& fr, const std::vector<float>& a, const std::vector<float>& b,
                                 const int w, const int h, const double f, const int x0, const int x1, const int y0, const int y1) {
        const glm::dvec3 e1(fr[0][0], fr[0][1], fr[0][2]), e2(fr[1][0], fr[1][1], fr[1][2]), up(fr[2][0], fr[2][1], fr[2][2]);
        std::array<bool, 2048> hit{};
        size_t count = 0;
        for (int y = y0; y < y1; ++y)
            for (int x = x0; x < x1; ++x) {
                double cd[3];
                sky::camera_ray<double>(sky::kModelFisheye, x, y, w, h, f, f, 0.5 * w, 0.5 * h, cd);
                const glm::dvec3 d = glm::normalize(glm::dvec3(cd[0], cd[1], cd[2]));
                const int eb = std::clamp(static_cast<int>(std::floor((std::asin(std::clamp(glm::dot(d, up), -1.0, 1.0)) + 0.5 * kPi) / kPi * 32.0)), 0, 31);
                const int ab = std::clamp(static_cast<int>(std::floor((std::atan2(glm::dot(d, e2), glm::dot(d, e1)) + kPi) / (2.0 * kPi) * 64.0)), 0, 63);
                const size_t bin = static_cast<size_t>(eb * 64 + ab);
                if (!hit[bin] && a[bin] > 0.f && b[bin] == 0.f) {
                    hit[bin] = true;
                    ++count;
                }
            }
        return count;
    }

    struct FiniteWall {
        struct Thumb {
            glm::dvec3 center;
            uint32_t photograph = 0u;
            std::array<uint8_t, 3> rgb{};
            bool covered = true;
            glm::dvec3 look_offset{0.0};
        };
        Tensor w2c = Tensor::eye(4, Device::CUDA);
        sky_kernels::BackgroundShCamera cam = make_upward_geom_cam(w2c, 256, 256);
        std::vector<float> photo = make_patch_rgb_photo(256, 256, [](int, int) { return std::array{0.82f, 0.84f, 0.86f}; }), pts;
        glm::dvec3 target{((8.5 * 16.0) - cam.cx) / cam.fx * 10.0, ((8.5 * 16.0) - cam.cy) / cam.fy * 10.0, 10.0};
        FiniteWall() {
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx)
                    if (std::abs(dx) == 2 || std::abs(dy) == 2)
                        add_support_cell_pts(pts, cam, 8 + dx, 8 + dy, 10.f);
        }
        SfmGeomTestRun run(const BackgroundSHTestAccess::ThumbnailSnapshot& th) const {
            if (th.cameras.empty())
                return run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f});
            Tensor ct = Tensor::empty({th.cameras.size() * (sizeof(sky_kernels::SfmThumbCamera) / sizeof(int32_t))}, Device::CPU, DataType::Int32);
            Tensor rc = Tensor::empty({th.rgb.size()}, Device::CPU, DataType::UInt8);
            std::memcpy(ct.data_ptr(), th.cameras.data(), ct.bytes());
            std::memcpy(rc.data_ptr(), th.rgb.data(), rc.bytes());
            const Tensor cg = ct.cuda(), rg = rc.cuda();
            const sky_kernels::SfmMultiViewThumbs bank{.cams = reinterpret_cast<const sky_kernels::SfmThumbCamera*>(cg.ptr<int32_t>()), .rgb = rg.ptr<uint8_t>(), .count = static_cast<int>(th.cameras.size())};
            return run_sfm_geom_labels(cam, pts, photo, {0.82f, 0.84f, 0.86f}, 1, true, &bank);
        }
        SfmGeomTestRun run(const std::vector<Thumb>& thumbs) const {
            BackgroundSHTestAccess::ThumbnailSnapshot bank;
            for (const auto& t : thumbs) {
                const auto rot = look_at_w2c(t.center, target + t.look_offset);
                sky_kernels::SfmThumbCamera c{.c = {static_cast<float>(t.center.x), static_cast<float>(t.center.y), static_cast<float>(t.center.z)}, .fx = 24, .fy = 24, .cx = 16, .cy = 16, .width = 32, .height = 32, .rgb_offset = static_cast<uint32_t>(bank.rgb.size()), .pad = t.photograph};
                std::transform(rot.begin(), rot.end(), c.r, [](double v) { return static_cast<float>(v); });
                bank.cameras.push_back(c);
                for (int p = 0; p < 32 * 32; ++p)
                    bank.rgb.insert(bank.rgb.end(), {t.rgb[0], t.rgb[1], t.rgb[2], t.covered ? sky_kernels::kSfmThumbValid : uint8_t{0}});
            }
            return run(bank);
        }
        static void expect_open(const SfmGeomTestRun& r, const bool open) { EXPECT_TRUE(r.has_flag(8, 8, 4u) == !open && r.has_flag(8, 8, 8u) == open); }
    };

} // namespace

TEST(BackgroundShTest, SfmGeometryCapAndLandscapeHorizonProtection) {
    const Tensor w2c = Tensor::eye(4, Device::CUDA);
    const auto col_u = [](int sx) { return (sx + 0.5f) * static_cast<float>(sky_kernels::kSupportPatch); };
    const auto expect_land = [](const SfmGeomTestRun& r, auto pred) {
        for (int sy = 0; sy < r.srows; ++sy)
            for (int sx = 0; sx < r.scols; ++sx)
                EXPECT_EQ(r.has_flag(sx, sy, kLandscapeFlag), pred(sx, sy));
    };
    const auto photo = make_patch_rgb_photo(256, 256, [](int, int y) { return y < 128 ? std::array{0.8f, 0.8f, 0.8f} : std::array{0.69f, 0.69f, 0.69f}; });
    const auto run_h = [&](const auto& cam, const std::vector<float>& pts, float cap = kLandscapeMaxFiniteDepth) {
        return run_sfm_geom_labels(cam, pts, photo, {0.8f, 0.8f, 0.8f}, 1, true, nullptr, -1.f, cap);
    };

    // 1) Producer-side finite-depth cap filters distant hits; <= 0 disables it.
    const auto cap_cam = make_upward_geom_cam(w2c, 256, 256);
    std::vector<float> distant, mixed;
    add_support_cell_pts(distant, cap_cam, 8, 8, 40.f);
    add_support_cell_pts(mixed, cap_cam, 8, 8, 5.f, 1, 1);
    add_support_cell_pts(mixed, cap_cam, 8, 8, 40.f, 1, 1);
    const auto cd = run_h(cap_cam, distant, 10.f), cm = run_h(cap_cam, mixed, 10.f), u0 = run_h(cap_cam, distant, 0.f), un = run_h(cap_cam, distant, -1.f);
    EXPECT_TRUE(cd.support_count(8, 8) == 0u && !cd.has_flag(8, 8, 1u) && cm.support_count(8, 8) == 1u && cm.has_flag(8, 8, 1u) &&
                u0.support_count(8, 8) == 2u && u0.has_flag(8, 8, 1u) && un.support_count(8, 8) == 2u && un.has_flag(8, 8, 1u));

    // 2) kCellLandscape ridge seals hazy terrain (-1 vs 0), preserves sky, rejects +7 deg / 40 r_cap / singletons,
    //    and obeys transition (+4 deg), pitched/yawed world-horizon elevation, and off-frame edge-bin rules.
    auto hcam = cap_cam;
    hcam.cy = 132.f;
    const auto base = run_h(hcam, {0, 0, -1});
    std::vector<float> pts, bad, trans, ppts, opts;
    for (int sx = 4; sx < 12; ++sx) {
        add_landmarks_at_elevation(pts, hcam, col_u(sx), 2.f, 20.f * kLandscapeRCap);
        add_landmarks_at_elevation(pts, hcam, col_u(sx), -1.f, 20.f * kLandscapeRCap);
    }
    const auto land = run_h(hcam, pts);
    expect_land(land, [](int sx, int sy) { return sx >= 4 && sx < 12 && (sy == 7 || sy == 8); });
    for (int i = 0; i < land.scols * land.srows; ++i)
        EXPECT_TRUE((land.flags.ptr<uint8_t>()[i] & ~kLandscapeFlag) == base.flags.ptr<uint8_t>()[i] &&
                    land.plane_z.ptr<float>()[i] == base.plane_z.ptr<float>()[i] && land.support_count(i % land.scols, i / land.scols) == 0u);
    int open_in_ridge = 0;
    for (int y = 0; y < 142; ++y)
        for (int x = 0; x < 256; ++x) {
            const float lv = land.labels.ptr<float>()[y * 256 + x], bv = base.labels.ptr<float>()[y * 256 + x];
            if (y < 128) {
                EXPECT_EQ(lv, bv);
                open_in_ridge += (y >= 112 && x >= 64 && x < 192 && lv == -2.f);
            } else if (y >= 130 && x >= 66 && x < 190) {
                EXPECT_TRUE(bv == 0.f && lv == -1.f);
            }
        }
    EXPECT_GT(open_in_ridge, 0);

    for (const auto [s0, s1, el, dist, cnt] : {std::tuple{2, 6, 7.f, 20.f, 2}, std::tuple{7, 11, 0.f, 40.f, 2}, std::tuple{12, 15, 0.f, 20.f, 1}})
        for (int sx = s0; sx < s1; ++sx)
            add_landmarks_at_elevation(bad, hcam, col_u(sx), el, dist * kLandscapeRCap, cnt);
    const auto rb = run_h(hcam, bad);
    expect_bitwise_equal(rb.flags, base.flags, "rejected flags");
    expect_bitwise_equal(rb.labels, base.labels, "rejected labels");
    for (int sx : {6, 7, 8, 9})
        add_landmarks_at_elevation(trans, hcam, col_u(sx), 4.f, (sx < 8 ? 18.f : 22.f) * kLandscapeRCap);
    expect_land(run_h(hcam, trans), [](int sx, int sy) { return sy == 7 && (sx == 6 || sx == 7); });

    constexpr double deg = kPi / 180.0;
    const float cp = std::cos(8 * deg), sp = std::sin(8 * deg), cy = std::cos(30 * deg), sy = std::sin(30 * deg);
    const Tensor w2c_p = Tensor::from_vector(std::vector<float>{cy, 0, -sy, 0, sy * sp, cp, cy * sp, 0, sy * cp, -sp, cy * cp, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    auto pcam = make_upward_geom_cam(w2c_p, 256, 256);
    pcam.cy = 132.f;
    std::vector<std::pair<int, int>> counted;
    for (const auto [el_d, hdg_d] : std::array<std::pair<double, double>, 4>{{{2, 24}, {2, 27}, {7, 33}, {7, 36}}}) {
        const float d = 20.f * kLandscapeRCap, wx = d * std::sin(hdg_d * deg) * std::cos(el_d * deg), wy = -d * std::sin(el_d * deg), wz = d * std::cos(hdg_d * deg) * std::cos(el_d * deg);
        const float lx = cy * wx - sy * wz, ly = sy * sp * wx + cp * wy + cy * sp * wz, lz = sy * cp * wx - sp * wy + cy * cp * wz;
        ppts.insert(ppts.end(), {wx, wy, wz, wx, wy, wz});
        if (el_d < 3.0)
            counted.emplace_back(static_cast<int>((pcam.fx * lx / lz + pcam.cx) / 16.f), static_cast<int>((pcam.fy * ly / lz + pcam.cy) / 16.f));
    }
    expect_land(run_h(pcam, ppts), [&](int sx, int sy) { return std::ranges::find(counted, std::pair{sx, sy}) != counted.end(); });

    auto ocam = cap_cam;
    ocam.cy = -40.f;
    for (int sx = 2; sx < 14; ++sx)
        if (sx < 6 || sx >= 10)
            add_landmarks_at_elevation(opts, ocam, col_u(sx), 0.f, sx < 6 ? 20.f * kLandscapeRCap : 0.6f * kLandscapeMaxFiniteDepth);
    const auto ro = run_h(ocam, opts);
    expect_land(ro, [](int, int) { return false; });
    for (int sx = 0; sx < ro.scols; ++sx) {
        const uint32_t expected_near_hits = sx >= 10 && sx < 14 ? 2u : 0u;
        EXPECT_TRUE(ro.edge_hits(true, sx) == expected_near_hits && ro.edge_hits(false, sx) == 0u && ro.support_count(sx, -3) == expected_near_hits);
    }
}

TEST(BackgroundShTest, SfmGeometryZenithOverheadSkipAndValidityMask) {
    const Tensor w2c_z = Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    const sky_kernels::BackgroundShCamera zcam{.world_to_camera = w2c_z.ptr<float>(), .fx = 256, .fy = 256, .cx = 128, .cy = 128, .width = 256, .height = 256, .model = sky::kModelPinhole};
    std::vector<float> zpts;
    for (int sx : {7, 8})
        zpts.insert(zpts.end(), {((sx + 0.5f) * 16.f - 128.f) / 25.6f, -10.f, -3.4375f, ((sx + 0.5f) * 16.f - 128.f) / 25.6f, -10.f, -3.4375f});
    const auto zr = run_sfm_geom_labels(zcam, zpts, make_patch_rgb_photo(256, 256, [](int, int) { return std::array{0.50f, 0.68f, 0.92f}; }), {0.50f, 0.68f, 0.92f});
    EXPECT_TRUE(zr.has_flag(7, 2, 1u) && zr.has_flag(8, 2, 1u));
    for (int sy = 6; sy <= 10; ++sy)
        for (int sx = 6; sx <= 10; ++sx)
            EXPECT_FALSE(zr.has_flag(sx, sy, 2u));

    const Tensor w2c = Tensor::eye(4, Device::CUDA);
    const auto cam = make_upward_geom_cam(w2c, 256, 256);
    std::vector<uint8_t> valid(256u * 256u, 255u), all_valid(256u * 256u, 255u);
    for (int y = 96; y < 160; ++y)
        std::fill_n(valid.begin() + y * 256 + 96, 64, uint8_t{0});
    const auto box_photo = [](std::array<float, 3> box) { return make_patch_rgb_photo(256, 256, [=](int x, int y) { return (x >= 96 && x < 160 && y >= 96 && y < 160) ? box : std::array{0.42f, 0.62f, 0.90f}; }); };
    const auto run_v = [&](const std::vector<float>& ph, const std::vector<uint8_t>* v) { return run_sfm_geom_labels(cam, {0, 0, -1}, ph, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f, 0.f, v); };
    const auto pa = box_photo({1, 0, 0});
    const auto ma = run_v(pa, &valid), mb = run_v(box_photo({0, 0, 0}), &valid), mn = run_v(pa, nullptr), mall = run_v(pa, &all_valid);
    for (auto m : {&SfmGeomTestRun::scratch, &SfmGeomTestRun::seal, &SfmGeomTestRun::blocked, &SfmGeomTestRun::labels, &SfmGeomTestRun::gain}) {
        expect_bitwise_equal(ma.*m, mb.*m, "ignored RGB invariance");
        expect_bitwise_equal(mn.*m, mall.*m, "all-valid vs null");
    }
    int bad = 0;
    for (int y = 96; y < 160; ++y)
        for (int x = 96; x < 160; ++x)
            bad += ma.seal.ptr<uint8_t>()[y * 256 + x] != 0u || ma.blocked.ptr<uint8_t>()[y * 256 + x] != 255u || ma.labels.ptr<float>()[y * 256 + x] != 0.f;
    EXPECT_TRUE(bad == 0 && ma.seal.ptr<uint8_t>()[94 * 256 + 128] == 0u && ma.blocked.ptr<uint8_t>()[94 * 256 + 128] == 255u && ma.labels.ptr<float>()[94 * 256 + 128] == 0.f);
}

TEST(BackgroundShTest, SfmSupportBootstrapEnclosurePruneAndInitFilter) {
    const auto plain_cam = [](int uid) { return make_eye_cam(CameraModelType::PINHOLE, 64, 64, 48.f, uid); };
    const auto dist_cam = [](int uid) { return make_eye_cam(CameraModelType::PINHOLE, 64, 64, 48.f, uid, {-0.12f, 0.03f}); };
    const std::vector<std::shared_ptr<Camera>> single{plain_cam(0)}, native{dist_cam(0), dist_cam(1)}, mixed{plain_cam(0), dist_cam(1)}, plain{plain_cam(0), plain_cam(1)};
    const auto set_sphere = [](BackgroundSH& bg, const std::vector<std::shared_ptr<Camera>>& cs, bool z, double frac = 1.0, int horizon = 0) {
        const auto pts = make_spherical_sfm_support(bg.up_axis(), z, frac);
        bg.set_sfm_support(cs, Tensor::from_vector(pts, {pts.size() / 3, 3}, Device::CUDA), horizon);
        return pts.size() / 3;
    };
    const auto step_n = [](BackgroundSH& bg, int n) {
        for (int s = 0; s < n; ++s) {
            bg.zero_grad();
            bg.step();
        }
    };

    // 1) Split-face horizon-aware refinement bootstrap & live horizon update.
    std::vector<std::shared_ptr<Camera>> faces;
    const lfs::core::UndistortParams up{.src_fx = 48, .src_fy = 48, .src_cx = 32, .src_cy = 32, .dst_fx = 48, .dst_fy = 48, .dst_cx = 32, .dst_cy = 32, .src_width = 64, .src_height = 64, .dst_width = 64, .dst_height = 64, .model_type = CameraModelType::PINHOLE, .view = true};
    for (int p = 0, uid = 100; p < 6; ++p)
        for (int f = 0; f < 5; ++f)
            faces.push_back(plain_cam(p)->make_pinhole_view(up, uid++, "f" + std::to_string(uid)));
    BackgroundSH small_bg(3), large_bg(3), short_bg(3);
    for (auto [bg, h, n] : {std::tuple{&small_bg, 100, 12}, std::tuple{&large_bg, 24, 12}, std::tuple{&short_bg, 8, 8}}) {
        set_sphere(*bg, faces, false, 1.0, h);
        bg->enable_residual_map(false, 64, 32, 0, 1);
        step_n(*bg, n);
    }
    EXPECT_FLOAT_EQ(small_bg.refinement_weight(), 0.f);
    step_n(small_bg, 48);
    EXPECT_TRUE(small_bg.refinement_weight() == 0.5f && large_bg.refinement_weight() == 0.5f && short_bg.refinement_weight() == 0.5f);
    small_bg.update_sfm_refinement_horizon(24);
    EXPECT_FLOAT_EQ(small_bg.refinement_weight(), 0.9f);

    // 2) Zenith coverage enclosure boundary, prune-below-minimum clearing, and native distorted pinhole gate.
    const auto outdoor = make_outdoor_views(24, 48, 36);
    const auto is_enclosed = [&](bool z, double frac, bool prior = false) {
        BackgroundSH bg(3);
        if (prior)
            EXPECT_FALSE(bg.fit_parallax_prior_from_views(outdoor).closed_scene);
        set_sphere(bg, single, z, frac);
        return bg.is_sfm_enclosed();
    };
    EXPECT_TRUE(!is_enclosed(false, 0.0) && !is_enclosed(true, 0.15) && is_enclosed(true, 0.38) && !is_enclosed(true, 1.0, true));
    BackgroundSH room(3), empty_sky(3), sky_bg(3);
    std::vector<float> op_vec(set_sphere(room, single, true), -10.f);
    std::fill_n(op_vec.begin(), 1024, 0.f);
    room.prune_sfm_support_by_opacity(Tensor::from_vector(op_vec, {op_vec.size(), 1}, Device::CUDA), &single);
    EXPECT_FALSE(room.has_sfm_support() || room.is_sfm_enclosed());
    ASSERT_TRUE(lfs::training::renders_through_calibrated_lens(*native.front()));
    const std::vector<std::shared_ptr<Camera>> fisheye{native_fisheye(CameraModelType::FISHEYE)},
        thin_prism{native_fisheye(CameraModelType::THIN_PRISM_FISHEYE)},
        ortho{make_eye_cam(CameraModelType::ORTHO, 64, 64, 48.f, 0)};
    const auto has_sup = [&](const std::vector<std::shared_ptr<Camera>>& cs, bool gut) {
        BackgroundSH bg(3);
        bg.set_gut_lens_domain(gut);
        set_sphere(bg, cs, false);
        return bg.has_sfm_support();
    };
    EXPECT_TRUE(has_sup(native, false) && has_sup(mixed, false) && has_sup(plain, false) && has_sup(native, true) &&
                has_sup(fisheye, false) && has_sup(fisheye, true) &&
                has_sup(thin_prism, false) && has_sup(thin_prism, true) && !has_sup(ortho, false));

    // 3) Sky-init filter: prior-agreement mode disables brightness-only fallback; nearest camera + skips suppressed rows.
    const float pos[3] = {0, -10, 0}, pale[3] = {0.9f, 0.9f, 0.9f}, near_p[3] = {0, -1.71f, 4.70f};
    EXPECT_TRUE(empty_sky.is_sky_prior_point(pos, pale, {0, 0, 0}, 1.f) && !empty_sky.is_sky_prior_point(pos, pale, {0, 0, 0}, 1.f, true));
    ASSERT_FALSE(sky_bg.fit_parallax_prior_from_views(outdoor).closed_scene);
    const std::vector<std::array<float, 3>> centers{{0, 0, 0}, {0, -100, 0}};
    ASSERT_TRUE(sky_bg.is_sky_prior_point(near_p, pale, centers.front(), 4.f, true));
    Tensor op = Tensor::from_vector(std::vector<float>{-10.f, 0.f}, {2, 1}, Device::CUDA);
    EXPECT_EQ(sky_bg.filter_sfm_sky_init_points(Tensor::from_vector(std::vector<float>{0, -1.71f, 4.70f, 0, -1.71f, 4.70f}, {2, 3}, Device::CUDA),
                                                Tensor::from_vector(std::vector<float>(6, (0.9f - 0.5f) / 0.28209479177387814f), {2, 1, 3}, Device::CUDA), op, centers, 1.f),
              1u);
    EXPECT_EQ(op.cpu().to_vector(), (std::vector<float>{-10.f, -10.f}));
}

TEST(BackgroundShTest, ParallaxPriorIgnoreMasksInMemoryDiskAndResampledPreview) {
    const ScopedTmpDir tmp("lfs_sky_prior_ignore_masks");
    auto sky_v = make_outdoor_views(60, 160, 160), fol_v = sky_v;
    std::vector<uint8_t> kept(160u * 160u, 255u);
    auto inv_t = Tensor::zeros({160, 160}, Device::CPU, DataType::UInt8);
    for (int y = 0; y < 160; ++y)
        for (int x = 0; x < 82; ++x) {
            const size_t px = static_cast<size_t>(y * 160 + x);
            kept[px] = 0u;
            inv_t.ptr<uint8_t>()[px] = 255u;
            const float tex = ((x ^ y) & 1) ? 0.07f : -0.07f;
            const std::array<float, 3> col{0.20f + tex, 0.24f + tex, 0.18f + tex};
            for (auto& v : fol_v)
                std::copy_n(col.data(), 3, v.rgb_hwc.data() + px * 3);
        }
    const auto mask_p = tmp.path / "left82.png", broken_p = tmp.path / "broken.png";
    ASSERT_TRUE(lfs::core::save_png(mask_p, kept.data(), 160, 160, 1, 8, 1));
    std::ofstream(broken_p, std::ios::binary) << "not an image";
    const auto disk_cam = [](const ParallaxViewInput& v, const std::filesystem::path& img, const std::filesystem::path& mask, int uid) {
        std::vector<float> r(v.rotation_w2c.begin(), v.rotation_w2c.end()), t(3);
        for (int row = 0; row < 3; ++row)
            t[row] = -static_cast<float>(v.rotation_w2c[row * 3] * v.cam_center[0] + v.rotation_w2c[row * 3 + 1] * v.cam_center[1] + v.rotation_w2c[row * 3 + 2] * v.cam_center[2]);
        return std::make_shared<Camera>(Tensor::from_vector(r, {3, 3}, Device::CPU), Tensor::from_vector(t, {3}, Device::CPU), static_cast<float>(v.fx), static_cast<float>(v.fy), static_cast<float>(v.cx), static_cast<float>(v.cy), Tensor{}, Tensor{}, CameraModelType::PINHOLE, img.filename().string(), img, mask, 160, 160, uid);
    };
    std::vector<std::shared_ptr<Camera>> sky_f, fol_f, fol_mem, broken;
    for (size_t i = 0; i < sky_v.size(); ++i) {
        const auto sp = tmp.path / ("s" + std::to_string(i) + ".png"), fp = tmp.path / ("f" + std::to_string(i) + ".png");
        ASSERT_TRUE(save_rgb_png(sky_v[i].rgb_hwc, 160, 160, sp) && save_rgb_png(fol_v[i].rgb_hwc, 160, 160, fp));
        sky_f.push_back(disk_cam(sky_v[i], sp, mask_p, static_cast<int>(i)));
        fol_f.push_back(disk_cam(fol_v[i], fp, mask_p, static_cast<int>(i)));
        fol_mem.emplace_back(disk_cam(fol_v[i], fp, {}, static_cast<int>(i)))->set_mask_tensor(inv_t);
        broken.push_back(disk_cam(fol_v[i], fp, broken_p, static_cast<int>(i)));
    }
    const auto fit_cams = [](const std::vector<std::shared_ptr<Camera>>& cams, const SourceMaskPolicy& pol, BackgroundSH* out = nullptr) {
        BackgroundSH local(3);
        BackgroundSH& s = out ? *out : local;
        const auto sum = s.fit_parallax_prior(cams, true, pol);
        return std::tuple{BackgroundSHTestAccess::prior_probability(s), s.coefficient_values(), sum.views_used};
    };
    const SourceMaskPolicy ignore{.ignored_below = 0.5f};
    BackgroundSH fol_bank(3);
    const auto d_sky = fit_cams(sky_f, ignore);
    EXPECT_TRUE(std::get<2>(d_sky) == 60 && fit_cams(fol_f, ignore, &fol_bank) == d_sky &&
                fit_cams(fol_mem, {.ignored_below = 0.5f, .invert = true}) == d_sky &&
                std::get<2>(fit_cams(broken, ignore)) == 0 && fit_cams(fol_f, {}) != d_sky);
    const auto thumbs = BackgroundSHTestAccess::thumbnails(fol_bank);
    ASSERT_FALSE(thumbs.cameras.empty());
    for (const auto& cam : thumbs.cameras) {
        ASSERT_TRUE(cam.width == 128 && cam.height == 128);
        for (int y = 0; y < 128; ++y) {
            const auto a = [&](int x) { return thumbs.rgb[cam.rgb_offset + static_cast<size_t>(y * 128 + x) * sky_kernels::kSfmThumbChannels + 3u]; };
            EXPECT_TRUE(a(64) == 0u && a(65) == 0u && a(66) == sky_kernels::kSfmThumbValid);
        }
    }
}

TEST(BackgroundShTest, ThumbnailVotingPerPhotoDedupeOrderIndependenceAndIgnoredTexels) {
    using T = FiniteWall::Thumb;
    const FiniteWall wall;
    FiniteWall::expect_open(wall.run(BackgroundSHTestAccess::ThumbnailSnapshot{}), false);
    const auto& c = kVerificationCenters;

    // 1) Adjacent/interleaved sibling dedupe, uncovered texels, and sibling fallback.
    for (const auto& [thumbs, open] : std::vector<std::pair<std::vector<T>, bool>>{
             {{{c[0], 21u, kFoliage}, {c[0], 21u, kFoliage, true, {0.3, 0, 0}}, {c[1], 22u, kFoliage}, {c[2], 23u, kWall}}, false},
             {{{c[0], 20u, kFoliage}, {c[0], 21u, kFoliage, true, {0.3, 0, 0}}, {c[1], 22u, kFoliage}, {c[2], 23u, kWall}}, true},
             {{{c[0], 31u, kFoliage}, {c[1], 32u, kFoliage}, {c[0], 31u, kFoliage, true, {0.3, 0, 0}}, {c[2], 33u, kWall}}, false},
             {{{c[0], 31u, kFoliage}, {c[1], 32u, kFoliage}, {c[0], 34u, kFoliage, true, {0.3, 0, 0}}, {c[2], 33u, kWall}}, true},
             {{{c[0], 20u, kUncoveredBlack, false}, {c[1], 21u, kUncoveredBlack, false}, {c[2], 22u, kUncoveredBlack, false}, {c[3], 23u, kWall}}, false},
             {{{c[0], 20u, kUncoveredBlack}, {c[1], 21u, kUncoveredBlack}, {c[2], 22u, kUncoveredBlack}, {c[3], 23u, kWall}}, true},
             {{{c[0], 20u, kUncoveredBlack, false}, {c[0], 20u, kFoliage, true, {0.3, 0, 0}}, {c[1], 21u, kFoliage}, {c[2], 22u, kFoliage}, {c[3], 23u, kWall}}, true},
         })
        FiniteWall::expect_open(wall.run(thumbs), open);

    // 2) Conflicting overlapping siblings: front-facing beats oblique in either order; exact tie is order-invariant.
    const auto both = [&](const T& a, const T& b) {
        return std::pair{wall.run({a, b, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}}),
                         wall.run({b, a, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}})};
    };
    for (const auto& [a, b, open] : {std::tuple{T{c[0], 501u, kWall}, T{c[0], 501u, kFoliage, true, {1.2, 0, 0}}, false},
                                     std::tuple{T{c[0], 505u, kFoliage}, T{c[0], 505u, kWall, true, {1.2, 0, 0}}, true}}) {
        const auto [r1, r2] = both(a, b);
        FiniteWall::expect_open(r1, open);
        FiniteWall::expect_open(r2, open);
    }
    const auto [t1, t2] = both({c[0], 506u, kWall}, {c[0], 506u, kFoliage});
    EXPECT_EQ(t1.has_flag(8, 8, 8u), t2.has_flag(8, 8, 8u));

    // 3) >16 photographs: majority vote is order-independent (9/11 finite; 12/8 open).
    for (const auto [nd, nm, open] : {std::tuple{9u, 11u, false}, std::tuple{12u, 8u, true}}) {
        std::vector<T> a(nd + nm);
        for (uint32_t i = 0; i < nd + nm; ++i)
            a[i] = {c[(i < nd ? i : i - nd) % c.size()], i < nd ? 100u + i : 200u + i - nd, i < nd ? kFoliage : kWall};
        FiniteWall::expect_open(wall.run(a), open);
        std::rotate(a.begin(), a.begin() + nd, a.end());
        FiniteWall::expect_open(wall.run(a), open);
    }

    // 4) Ignored source pixels on whole photos & split faces propagate to uncovered thumbnail alpha.
    for (const uint8_t keep : {uint8_t{0}, uint8_t{1}}) {
        std::vector<ParallaxViewInput> views;
        for (int i = 0; i < 4; ++i) {
            const auto& rgb = i < 3 ? kFoliage : kWall;
            ParallaxViewInput v{.rotation_w2c = look_at_w2c(c[i], wall.target), .cam_center = {c[i].x, c[i].y, c[i].z}, .fx = 24, .fy = 24, .cx = 16, .cy = 16, .model = sky::kModelPinhole, .width = 32, .height = 32, .valid = std::vector<uint8_t>(32u * 32u, i < 3 ? keep : uint8_t{1}), .photograph_uid = 20 + i};
            for (int p = 0; p < 32 * 32; ++p)
                v.rgb_hwc.insert(v.rgb_hwc.end(), {rgb[0] / 255.f, rgb[1] / 255.f, rgb[2] / 255.f});
            if (i == 0)
                v.thumbnail_faces.push_back({.rotation_w2c = v.rotation_w2c, .cam_center = v.cam_center, .fx = 24, .fy = 24, .cx = 16, .cy = 16, .width = 32, .height = 32});
            views.push_back(std::move(v));
        }
        BackgroundSH bank(3);
        FiniteWall::expect_open(wall.run(BackgroundSHTestAccess::populate_thumbnails(bank, views)), keep != 0u);
    }
}

TEST(BackgroundShTest, SfmSeedRejectionAndResumePreserveSupportAndResidual) {
    const std::vector<std::shared_ptr<Camera>> cams{make_eye_cam(CameraModelType::PINHOLE, 64, 64, 48.f, 0)};
    const std::vector<std::array<float, 3>> centers{{0, 0, 0}};
    const float init_logit = std::log(0.01f / 0.99f);
    BackgroundSH fresh(3), resumed(3);
    init_solid_sky(fresh, {0.5f, 0.7f, 0.9f});
    auto cloud = make_spherical_sfm_support(fresh.up_axis(), false);
    cloud.insert(cloud.end(), {0.f, 400.f, 0.f});
    const size_t n = cloud.size() / 3;
    const Tensor recon = Tensor::from_vector(cloud, {n, 3}, Device::CUDA);

    // Low init_opacity (< -4.5 prune threshold) preserves support under reject_sfm_seeds & prune_support=false.
    Tensor op = Tensor::full({n, 1}, init_logit, Device::CUDA, DataType::Float32), seed_op = Tensor::zeros({2047, 1}, Device::CUDA, DataType::Float32);
    fresh.set_sfm_support(cams, recon);
    EXPECT_EQ(fresh.reject_sfm_seeds(cams, recon, Tensor{}, centers, 20.f, &op).unresolved, 1u);
    const auto support = BackgroundSHTestAccess::sfm_support_points(fresh), logits = op.cpu().to_vector();
    EXPECT_TRUE(support.size() == (n - 1) * 3 && logits.back() == -10.f && std::count(logits.begin(), logits.end() - 1, init_logit) == static_cast<std::ptrdiff_t>(n - 1));
    (void)fresh.reject_sfm_seeds(cams, recon.slice(0, 0, 2047).contiguous(), Tensor{}, centers, 20.f, &seed_op, false);
    EXPECT_EQ(BackgroundSHTestAccess::sfm_support_points(fresh), support);

    // Resume after adopt() rebuilds identical support while keeping restored residual + Adam moments bitwise.
    fresh.enable_residual_map(false, 64, 32, 0, 1);
    fresh.zero_grad();
    fresh.backward(*make_camera({1, 0, 0, 0, 0, 1, 0, -1, 0}, kW, kH), Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -2.f, Device::CUDA), Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA));
    fresh.step();
    std::stringstream saved(std::ios::in | std::ios::out | std::ios::binary), resaved(std::ios::in | std::ios::out | std::ios::binary);
    fresh.serialize(saved);
    resumed.adopt(BackgroundSH::deserialize(saved));
    resumed.set_sfm_support(cams, recon);
    EXPECT_EQ(resumed.reject_sfm_seeds(cams, recon, Tensor{}, centers, 20.f).unresolved, 1u);
    resumed.build_multiview_thumbs(cams);
    resumed.serialize(resaved);
    EXPECT_TRUE(BackgroundSHTestAccess::sfm_support_points(resumed) == support && resumed.is_sfm_enclosed() == fresh.is_sfm_enclosed() && resaved.str() == saved.str());
}

TEST(BackgroundShTest, CalibratedFisheyeRaysForwardBackwardAndBehindPlaneVotes) {
    // 1) Calibrated fisheye/thin-prism ray round-trip behind optical plane, split pinhole, folded & degenerate edges.
    BackgroundSH bg(3);
    float dir[3], depth;
    float2 px2;
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const auto cam = native_fisheye(model);
        const auto view = BackgroundSHTestAccess::sky_camera(bg, *cam);
        ASSERT_TRUE(view.calibrated && view.num_distortion == (model == CameraModelType::FISHEYE ? 4 : 9));
        EXPECT_FLOAT_EQ(view.radial_limit, std::hypot(64.f, 64.f) / view.fx);
        int behind = 0;
        for (int py = 0; py < 128; py += 3)
            for (int px = 0; px < 128; px += 3)
                if (std::hypot(px + 0.5 - view.cx, py + 0.5 - view.cy) <= 63.0) {
                    ASSERT_TRUE(sky_kernels::calibrated_camera_ray(view, px, py, dir));
                    behind += dir[2] <= 0.f;
                    ASSERT_TRUE(sky_kernels::project_camera_point(view, make_float3(3 * dir[0], 3 * dir[1], 3 * dir[2]), px2, depth));
                    EXPECT_TRUE(std::abs(depth - 3.f) < 1e-4f && std::abs(px2.x - (px + 0.5f)) < 0.02f && std::abs(px2.y - (py + 0.5f)) < 0.02f);
                }
        const lfs::core::UndistortParams face{.src_fx = cam->focal_x(), .src_fy = cam->focal_x(), .src_cx = 64, .src_cy = 64, .dst_fx = 8, .dst_fy = 8, .dst_cx = 8, .dst_cy = 8, .src_width = 128, .src_height = 128, .dst_width = 16, .dst_height = 16, .model_type = model, .view = true};
        const auto split = BackgroundSHTestAccess::sky_camera(bg, *cam->make_pinhole_view(face, 5, "face"));
        EXPECT_TRUE(behind > 100 && !sky_kernels::project_camera_point(view, make_float3(0, 0, -1), px2, depth) && split.model == sky::kModelPinhole && !split.calibrated);
    }
    const auto fold = folded_lens(sky::kModelFisheye, nullptr);
    sky_kernels::BackgroundShCamera deg{.fy = 40, .cx = 16, .cy = 16, .width = 32, .height = 32};
    EXPECT_TRUE(sky_kernels::calibrated_camera_ray(fold, 32, 32, dir) && !sky_kernels::calibrated_camera_ray(fold, 63, 63, dir) && std::isfinite(dir[0]) &&
                !sky_kernels::project_camera_point(fold, make_float3(std::sin(1.2f), 0, std::cos(1.2f)), px2, depth) && !sky_kernels::calibrated_camera_ray(deg, 3, 7, dir));
    deg.fx = 40;
    EXPECT_FALSE(sky_kernels::project_camera_point(deg, make_float3(0.1f, 0.1f, std::numeric_limits<float>::infinity()), px2, depth));
    deg.model = sky::kModelFisheye;
    deg.calibrated = true;
    EXPECT_FALSE(sky_kernels::calibrated_camera_ray(deg, 16, 16, dir));
    deg.radial_limit = deg.gut_max_angle = 1.f;
    EXPECT_TRUE(sky_kernels::calibrated_camera_ray(deg, 16, 16, dir));

    // 2) SH forward/backward match calibrated rays and emit exact zero grad/residual hits on folded pixels.
    constexpr int W = 64, N = W * W, K = sky::num_coeffs(3);
    const auto w2c = Tensor::eye(4, Device::CUDA), alpha = Tensor::zeros({W, W}, Device::CUDA), res_rgb = Tensor::zeros({8, 16, 3}, Device::CUDA);
    std::vector<float> coeffs(3 * K, 0.f), g_in(3 * N);
    for (int i = 3; i < 3 * K; ++i)
        coeffs[static_cast<size_t>(i)] = 0.04f * std::sin(1.7f * i);
    const auto c_dev = Tensor::from_vector(coeffs, {static_cast<size_t>(K), 3}, Device::CUDA);
    const sky_kernels::SkyResidualGrid res{.res_rgb = res_rgb.ptr<float>(), .width = 16, .height = 8, .el_min = -2.f, .strength = 1.f};
    for (const int model : {sky::kModelFisheye, sky::kModelThinPrismFisheye}) {
        const auto cam = folded_lens(model, w2c.ptr<float>());
        auto out = Tensor::zeros({3, W, W}, Device::CUDA);
        sky_kernels::launch_background_sh_forward(c_dev.ptr<float>(), 3, cam, {}, nullptr, out.ptr<float>());
        const auto ren = out.cpu().to_vector();
        std::vector<bool> valid(N);
        std::array<double, K> ref_bwd{};
        for (int i = 0; i < N; ++i) {
            float b[K];
            valid[i] = sky_kernels::calibrated_camera_ray(cam, i % W, i / W, dir);
            sky::eval_basis<3, float>(dir[0], dir[1], dir[2], b);
            for (int k = 0; k < K; ++k)
                ref_bwd[k] += valid[i] ? b[k] : 0.0;
            for (int c = 0; c < 3; ++c) {
                float r = sky::kColorOffset;
                for (int k = 0; k < K; ++k)
                    r += coeffs[3 * k + c] * b[k];
                EXPECT_NEAR(ren[c * N + i], std::max(r, 0.f), 2e-4f);
            }
        }
        for (const bool on_valid : {false, true}) {
            for (int i = 0; i < 3 * N; ++i)
                g_in[i] = valid[i % N] == on_valid ? 1.f : 0.f;
            auto gi = Tensor::from_vector(g_in, {3, W, W}, Device::CUDA), gc = Tensor::zeros({K, 3}, Device::CUDA), gr = Tensor::zeros({8, 16, 3}, Device::CUDA), gh = Tensor::zeros({8, 16}, Device::CUDA);
            sky_kernels::launch_background_sh_backward(c_dev.ptr<float>(), 3, cam, {}, gi.ptr<float>(), alpha.ptr<float>(), gc.ptr<float>(), true, nullptr, &res, gr.ptr<float>(), gh.ptr<float>());
            const auto vgc = gc.cpu().to_vector(), vgr = gr.cpu().to_vector(), vgh = gh.cpu().to_vector();
            if (!on_valid)
                EXPECT_TRUE(std::ranges::all_of(vgc, [](float v) { return v == 0.f; }) && std::ranges::all_of(vgr, [](float v) { return v == 0.f; }) && std::ranges::all_of(vgh, [](float v) { return v == 0.f; }));
            else {
                EXPECT_TRUE(std::ranges::max(vgr) > 0.f && std::ranges::max(vgh) > 0.f);
                for (int k = 0; k < K; ++k)
                    for (int c = 0; c < 3; ++c)
                        EXPECT_NEAR(vgc[3 * k + c], ref_bwd[k], 1e-3 * (1.0 + std::abs(ref_bwd[k])));
            }
        }
    }

    // 3) Behind-plane ray-distance voting: 95 deg sky floater suppressed, 70 deg surface & occluded rear kept.
    constexpr std::array<float, 3> kSky{0.31f, 0.49f, 0.66f}, kForest{0.15f, 0.18f, 0.12f};
    const float up = static_cast<float>(95.0 * kPi / 180.0), dn = static_cast<float>(70.0 * kPi / 180.0);
    const auto means = Tensor::from_vector(std::vector<float>{0, -40 * std::sin(up), 40 * std::cos(up), 0, 10 * std::sin(dn), 10 * std::cos(dn), 0, 30 * std::sin(dn), 30 * std::cos(dn)}, {3, 3}, Device::CUDA);
    const auto seal = Tensor::full({128, 128}, -2.f, Device::CUDA, DataType::Float32);
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        BackgroundSH sky_bg(3);
        init_solid_sky(sky_bg, kSky);
        const auto cam = native_fisheye(model);
        ASSERT_TRUE(sky_kernels::project_camera_point(BackgroundSHTestAccess::sky_camera(sky_bg, *cam), make_float3(0, 10 * std::sin(dn), 10 * std::cos(dn)), px2, depth));
        const int gx = static_cast<int>(std::floor(px2.x)), gy = static_cast<int>(std::floor(px2.y));
        std::vector<float> ph(3 * 128 * 128), a_v(128 * 128, 0.2f), d_v(128 * 128, 10.f);
        for (int i = 0; i < 128 * 128; ++i) {
            const bool surf = std::abs(i % 128 - gx) <= 2 && std::abs(i / 128 - gy) <= 2;
            for (int c = 0; c < 3; ++c)
                ph[c * 128 * 128 + i] = surf ? kForest[c] : kSky[c];
            a_v[i] = surf ? 0.9f : 0.2f;
            d_v[i] = surf ? 9.f : 10.f;
        }
        auto op = Tensor::from_vector(std::vector<float>{2, 2, 2}, {3}, Device::CUDA), vis = Tensor::zeros({3}, Device::CUDA, DataType::Int32), sv = Tensor::zeros({3}, Device::CUDA, DataType::Int32), fv = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
        const auto pt = Tensor::from_vector(ph, {3, 128, 128}, Device::CUDA), at = Tensor::from_vector(a_v, {128, 128}, Device::CUDA), dt = Tensor::from_vector(d_v, {128, 128}, Device::CUDA);
        for (int p = 0; p < 4; ++p)
            ASSERT_TRUE(sky_bg.accumulate_sfm_sky_evidence(means, op, *cam, pt, pt, pt, seal, Tensor{}, at, dt, vis, sv, fv));
        EXPECT_TRUE(vis.cpu().to_vector_int() == (std::vector<int>{4, 4, 0}) && sv.cpu().to_vector_int() == (std::vector<int>{4, 0, 0}) && fv.cpu().to_vector_int() == (std::vector<int>{0, 4, 0}) &&
                    sky_bg.suppress_sfm_sky_redundant(op, vis, sv, fv, 4, 3, 3) == 1u);
        const auto op_out = op.cpu().to_vector();
        EXPECT_TRUE(op_out[0] < -9.f && op_out[1] > 1.5f && op_out[2] > 1.5f);
    }
}

TEST(BackgroundShTest, CalibratedFisheyeLensDomainGutFastGsAndParallax) {
    namespace gut = gut_camera_model_test;
    float2 px2;
    float dep, d[3];

    // 1) GUT lens-domain parity, Astra counterexamples (sx1, k4), and held-edge pixel abstention.
    constexpr int W = 100;
    const std::array<float, 4> rad{-0.05f, 0, 0, 0};
    const std::vector<float> ray{std::sin(1.45f) / std::sqrt(2.f), -std::sin(1.45f) / std::sqrt(2.f), std::cos(1.45f)};
    std::vector<float> centres;
    for (int i = 0; i < W * W; ++i)
        centres.insert(centres.end(), {i % W + 0.5f, i / W + 0.5f});
    const auto pt_t = Tensor::from_vector(make_patch_rgb_photo(W, W, [](int, int) { return std::array{0.31f, 0.49f, 0.66f}; }), {3, W, W}, Device::CUDA);
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const bool prism = model == CameraModelType::THIN_PRISM_FISHEYE;
        const auto cam = make_eye_cam(model, W, W, 50.f, 0, {rad.begin(), rad.end()}, prism ? std::vector<float>(4, 0.f) : std::vector<float>{});
        BackgroundSH sky_bg(3);
        init_solid_sky(sky_bg, {0.31f, 0.49f, 0.66f});
        const auto view = BackgroundSHTestAccess::sky_camera(sky_bg, *cam);
        const auto pt = prism ? gut::project(gut::ThinPrismCamera{{50, 50}, {50, 50}, {W, W}, rad, {}}, ray) : gut::project(gut::OpenCvFisheyeCamera{{50, 50}, {50, 50}, {W, W}, rad}, ray);
        const auto gr = prism ? gut::unproject(gut::ThinPrismCamera{{50, 50}, {50, 50}, {W, W}, rad, {}}, centres) : gut::unproject(gut::OpenCvFisheyeCamera{{50, 50}, {50, 50}, {W, W}, rad}, centres);
        EXPECT_TRUE(view.radial_limit == std::sqrt(2.f) && pt[2] == 0.f && !sky_kernels::project_camera_point(view, make_float3(ray[0], ray[1], ray[2]), px2, dep));
        int seen = 0, bad = 0;
        for (int i = 0; i < W * W; ++i) {
            const bool h = sky_kernels::calibrated_camera_ray(view, i % W, i / W, d), g = gr[4 * i + 3] != 0.f;
            if (std::abs(std::acos(std::clamp(h ? d[2] : (g ? gr[4 * i + 2] : -2.f), -1.f, 1.f)) - view.radial_limit) < 1e-4f)
                continue;
            seen += h && g;
            bad += (h != g) || (h && (std::abs(d[0] - gr[4 * i]) > 1e-4f || std::abs(d[1] - gr[4 * i + 1]) > 1e-4f || std::abs(d[2] - gr[4 * i + 2]) > 1e-4f));
        }
        EXPECT_TRUE(seen > 9000 && bad == 0);
        if (prism) {
            const auto sx1_v = BackgroundSHTestAccess::sky_camera(sky_bg, *make_eye_cam(model, W, W, 50.f, 1, {rad.begin(), rad.end()}, {0, 0, 0.005f, 0}));
            // Pixel (96.5, 6.5) has |uv| > pure-radial max_normalized_dist due to sx1, but true theta = 1.405 < sqrt(2):
            // coupled 2D Newton in both GUT and BackgroundSH must accept it and agree on the ray.
            const auto g_sx1_in = gut::unproject(gut::ThinPrismCamera{{50, 50}, {50, 50}, {W, W}, rad, {0, 0, 0.005f, 0}}, {96.5f, 6.5f});
            EXPECT_TRUE(g_sx1_in[3] != 0.f && sky_kernels::calibrated_camera_ray(sx1_v, 96, 6, d) &&
                        std::abs(d[0] - g_sx1_in[0]) < 1e-4f && std::abs(d[1] - g_sx1_in[1]) < 1e-4f &&
                        std::abs(d[2] - g_sx1_in[2]) < 1e-4f);
            // Pixel (99.5, 0.5) genuinely exceeds max_angle (theta ~ 1.59 > sqrt(2)): both must reject it.
            EXPECT_TRUE(gut::unproject(gut::ThinPrismCamera{{50, 50}, {50, 50}, {W, W}, rad, {0, 0, 0.005f, 0}}, {99.5f, 0.5f})[3] == 0.f &&
                        !sky_kernels::calibrated_camera_ray(sx1_v, 99, 0, d));
            const std::array<float, 4> k4_multi{-0.4f, 0.06f, 0.f, 0.0001f};
            const auto g_in = gut::unproject(gut::ThinPrismCamera{{500, 500}, {1024.f, 1024.f}, {2048, 2048}, k4_multi, {}}, {1334.5f, 1024.5f});
            const auto bg_v = BackgroundSHTestAccess::sky_camera(sky_bg, *make_eye_cam(model, 2048, 2048, 500.f, 3, {k4_multi.begin(), k4_multi.end()}, {0, 0, 0, 0}));
            EXPECT_TRUE(g_in[3] != 0.f && sky_kernels::calibrated_camera_ray(bg_v, 1334, 1024, d) &&
                        std::abs(d[0] - g_in[0]) < 1e-4f && std::abs(d[2] - g_in[2]) < 1e-4f);
            EXPECT_TRUE(gut::unproject(gut::ThinPrismCamera{{500, 500}, {1024.f, 1024.f}, {2048, 2048}, k4_multi, {}}, {1360.5f, 1024.5f})[3] == 0.f &&
                        !sky_kernels::calibrated_camera_ray(bg_v, 1360, 1024, d));
            // Damped coupled Newton past near-inflection plateau (pixel (1541, 1024) at theta=1.95851 < 2.0):
            // both GUT and BackgroundSH must accept and agree on the ray.
            const std::array<float, 4> damped_rad{-0.749666690826416f, 0.2999500036239624f, -0.0357142873108387f, 0.f};
            const std::array<float, 4> damped_tp{0.f, 0.001f, 0.f, 0.f};
            Camera damped_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 500.f, 500.f,
                              1024.5f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(damped_rad.begin(), damped_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(damped_tp.begin(), damped_tp.end()), {4}, Device::CPU),
                              model, "c4", {}, {}, 2048, 2048, 4);
            const auto damped_v = BackgroundSHTestAccess::sky_camera(sky_bg, damped_cam);
            const auto g_damped = gut::unproject(
                gut::ThinPrismCamera{{500, 500}, {1024.5f, 1024.5f}, {2048, 2048}, damped_rad, damped_tp},
                {1541.5f, 1024.5f});
            EXPECT_TRUE(g_damped[3] != 0.f && sky_kernels::calibrated_camera_ray(damped_v, 1541, 1024, d) &&
                        std::abs(d[0] - g_damped[0]) < 1e-4f && std::abs(d[2] - g_damped[2]) < 1e-4f);
            // Shared GUT inverse branch parity on negative-x pixels (767, 1024) and (768, 1024)
            // where an independent parent::unproject solver stalls on the inner turning point.
            for (const int probe_x : {767, 768}) {
                const auto g_neg = gut::unproject(
                    gut::ThinPrismCamera{{500, 500}, {1024.5f, 1024.5f}, {2048, 2048}, damped_rad, damped_tp},
                    {probe_x + 0.5f, 1024.5f});
                EXPECT_TRUE(g_neg[3] != 0.f && sky_kernels::calibrated_camera_ray(damped_v, probe_x, 1024, d) &&
                            std::abs(d[0] - g_neg[0]) < 1e-4f && std::abs(d[2] - g_neg[2]) < 1e-4f);
            }
            // Steep pure-radial k4=0.015625 at (1813, 1024) where adjacent FP32 angles exceed 2.5e-13:
            // double-precision residual refinement keeps both GUT and BackgroundSH accepting the reachable ray.
            const std::array<float, 4> steep_rad{0.f, 0.f, 0.f, 0.015625f};
            const std::array<float, 4> zero_tp{0.f, 0.f, 0.f, 0.f};
            Camera steep_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 256.f, 256.f,
                             1024.5f, 1024.5f,
                             Tensor::from_vector(std::vector<float>(steep_rad.begin(), steep_rad.end()), {4}, Device::CPU),
                             Tensor::from_vector(std::vector<float>(zero_tp.begin(), zero_tp.end()), {4}, Device::CPU),
                             model, "c6", {}, {}, 2048, 2048, 6);
            const auto steep_v = BackgroundSHTestAccess::sky_camera(sky_bg, steep_cam);
            const auto g_steep = gut::unproject(
                gut::ThinPrismCamera{{256, 256}, {1024.5f, 1024.5f}, {2048, 2048}, steep_rad, zero_tp},
                {1813.5f, 1024.5f});
            EXPECT_TRUE(g_steep[3] != 0.f && sky_kernels::calibrated_camera_ray(steep_v, 1813, 1024, d) &&
                        std::abs(d[0] - g_steep[0]) < 1e-4f && std::abs(d[2] - g_steep[2]) < 1e-4f);
            // Unreachable boundary pixel (1751, 1024) at u=0.72667 > max_reachable=0.7266667:
            // tightened double-precision residual threshold ensures both GUT and BackgroundSH reject it.
            const std::array<float, 4> bnd_rad{-1.f / 3.f, 0.f, 0.f, 0.f};
            const std::array<float, 4> bnd_tp{0.f, 0.02f, 0.f, 0.f};
            Camera bnd_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 1000.f, 1000.f,
                           1024.83f, 1024.5f,
                           Tensor::from_vector(std::vector<float>(bnd_rad.begin(), bnd_rad.end()), {4}, Device::CPU),
                           Tensor::from_vector(std::vector<float>(bnd_tp.begin(), bnd_tp.end()), {4}, Device::CPU),
                           model, "c5", {}, {}, 2048, 2048, 5);
            const auto bnd_v = BackgroundSHTestAccess::sky_camera(sky_bg, bnd_cam);
            EXPECT_TRUE(gut::unproject(
                            gut::ThinPrismCamera{{1000, 1000}, {1024.83f, 1024.5f}, {2048, 2048}, bnd_rad, bnd_tp},
                            {1751.5f, 1024.5f})[3] == 0.f &&
                        !sky_kernels::calibrated_camera_ray(bnd_v, 1751, 1024, d));
            // Unreachable tangential fold boundary pixels (p2=-0.125 and tighter p2=-0.1248132586479187 where
            // u - u_max = 3.80e-12): Kantorovich certification rejects (1707, 1024) in both GUT and BackgroundSH
            // while (1706, 1024) is accepted and matches.
            const std::array<float, 4> zero_rad{0.f, 0.f, 0.f, 0.f};
            for (const auto [cx_tf, p2_tf, uid_tf] :
                 {std::tuple{1024.833251953125f, -0.125f, 8},
                  std::tuple{1023.81195068359375f, -0.1248132586479187f, 10}}) {
                const std::array<float, 4> fold_tp{0.f, p2_tf, 0.f, 0.f};
                Camera fold_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 1024.f, 1024.f,
                                cx_tf, 1024.5f,
                                Tensor::from_vector(std::vector<float>(zero_rad.begin(), zero_rad.end()), {4}, Device::CPU),
                                Tensor::from_vector(std::vector<float>(fold_tp.begin(), fold_tp.end()), {4}, Device::CPU),
                                model, "c_fold", {}, {}, 2048, 2048, uid_tf);
                const auto fold_v = BackgroundSHTestAccess::sky_camera(sky_bg, fold_cam);
                EXPECT_TRUE(gut::unproject(
                                gut::ThinPrismCamera{{1024, 1024}, {cx_tf, 1024.5f}, {2048, 2048}, zero_rad, fold_tp},
                                {1707.5f, 1024.5f})[3] == 0.f &&
                            !sky_kernels::calibrated_camera_ray(fold_v, 1707, 1024, d));
                const auto g_fold_ok = gut::unproject(
                    gut::ThinPrismCamera{{1024, 1024}, {cx_tf, 1024.5f}, {2048, 2048}, zero_rad, fold_tp},
                    {1706.5f, 1024.5f});
                EXPECT_TRUE(g_fold_ok[3] != 0.f && sky_kernels::calibrated_camera_ray(fold_v, 1706, 1024, d) &&
                            std::abs(d[0] - g_fold_ok[0]) < 1e-4f && std::abs(d[2] - g_fold_ok[2]) < 1e-4f);
            }
            // Unfolded principal branch selection (k1=-0.15, k2=0.011, p2=-0.125, f=500):
            // (344, 1024) selects unfolded (-0.8872353, 0, 0.4613172) and (334, 1234) succeeds in both GUT & BackgroundSH.
            {
                const std::array<float, 4> ub_rad{-0.15f, 0.011f, 0.f, 0.f};
                const std::array<float, 4> ub_tp{0.f, -0.125f, 0.f, 0.f};
                Camera ub_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 500.f, 500.f,
                              1024.5f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(ub_rad.begin(), ub_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(ub_tp.begin(), ub_tp.end()), {4}, Device::CPU),
                              model, "c_ub", {}, {}, 2048, 2048, 11);
                const auto ub_v = BackgroundSHTestAccess::sky_camera(sky_bg, ub_cam);
                const auto g_ub_a = gut::unproject(
                    gut::ThinPrismCamera{{500, 500}, {1024.5f, 1024.5f}, {2048, 2048}, ub_rad, ub_tp},
                    {344.5f, 1024.5f});
                EXPECT_TRUE(g_ub_a[3] != 0.f && sky_kernels::calibrated_camera_ray(ub_v, 344, 1024, d) &&
                            std::abs(g_ub_a[0] - (-0.8872353f)) < 1e-4f && std::abs(g_ub_a[2] - 0.4613172f) < 1e-4f &&
                            std::abs(d[0] - g_ub_a[0]) < 1e-4f && std::abs(d[2] - g_ub_a[2]) < 1e-4f);
                const auto g_ub_b = gut::unproject(
                    gut::ThinPrismCamera{{500, 500}, {1024.5f, 1024.5f}, {2048, 2048}, ub_rad, ub_tp},
                    {334.5f, 1234.5f});
                EXPECT_TRUE(g_ub_b[3] != 0.f && sky_kernels::calibrated_camera_ray(ub_v, 334, 1234, d) &&
                            std::abs(d[0] - g_ub_b[0]) < 1e-4f && std::abs(d[1] - g_ub_b[1]) < 1e-4f &&
                            std::abs(d[2] - g_ub_b[2]) < 1e-4f);
            }
            // Polar-detour outer-ring unfolded rays (k1=-0.15, k2=0.011, p2=-0.02, f=500):
            // (1498, 1024), (1499, 1024), and (1500, 1024) all succeed and agree between GUT and BackgroundSH.
            {
                const std::array<float, 4> pd_rad{-0.15f, 0.011f, 0.f, 0.f};
                const std::array<float, 4> pd_tp{0.f, -0.02f, 0.f, 0.f};
                Camera pd_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 500.f, 500.f,
                              1024.5f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(pd_rad.begin(), pd_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(pd_tp.begin(), pd_tp.end()), {4}, Device::CPU),
                              model, "c_pd", {}, {}, 2048, 2048, 13);
                const auto pd_v = BackgroundSHTestAccess::sky_camera(sky_bg, pd_cam);
                for (const int px_pd : {1498, 1499, 1500}) {
                    const auto g_pd = gut::unproject(
                        gut::ThinPrismCamera{{500, 500}, {1024.5f, 1024.5f}, {2048, 2048}, pd_rad, pd_tp},
                        {px_pd + 0.5f, 1024.5f});
                    EXPECT_TRUE(g_pd[3] != 0.f && sky_kernels::calibrated_camera_ray(pd_v, px_pd, 1024, d) &&
                                std::abs(d[0] - g_pd[0]) < 1e-4f && std::abs(d[2] - g_pd[2]) < 1e-4f);
                }
            }
            // Near-singular reachable tangential-fold pixel (p2=-0.11924339830875397f, pp=(1008.6492919921875, 1024.5),
            // f=1000, u_max - u = +2.54e-14): 106-bit secondary certificate admits (1707, 1024) in both GUT & BackgroundSH.
            {
                const std::array<float, 4> nf_tp{0.f, -0.11924339830875397f, 0.f, 0.f};
                Camera nf_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 1000.f, 1000.f,
                              1008.6492919921875f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(zero_rad.begin(), zero_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(nf_tp.begin(), nf_tp.end()), {4}, Device::CPU),
                              model, "c_nf", {}, {}, 2048, 2048, 14);
                const auto nf_v = BackgroundSHTestAccess::sky_camera(sky_bg, nf_cam);
                const auto g_nf = gut::unproject(
                    gut::ThinPrismCamera{{1000, 1000}, {1008.6492919921875f, 1024.5f}, {2048, 2048}, zero_rad, nf_tp},
                    {1707.5f, 1024.5f});
                EXPECT_TRUE(g_nf[3] != 0.f && sky_kernels::calibrated_camera_ray(nf_v, 1707, 1024, d) &&
                            std::abs(d[0] - g_nf[0]) < 1e-4f && std::abs(d[2] - g_nf[2]) < 1e-4f);
            }
            // Exact double radial-fold ceiling rejects post-fold root at (1751, 1024) (k1=-1/3, p2=0.020277781412005424f).
            {
                const std::array<float, 4> pf_rad{-1.f / 3.f, 0.f, 0.f, 0.f};
                const std::array<float, 4> pf_tp{0.f, 0.020277781412005424f, 0.f, 0.f};
                Camera pf_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 1000.f, 1000.f,
                              1024.0f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(pf_rad.begin(), pf_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(pf_tp.begin(), pf_tp.end()), {4}, Device::CPU),
                              model, "c_pf", {}, {}, 2048, 2048, 15);
                const auto pf_v = BackgroundSHTestAccess::sky_camera(sky_bg, pf_cam);
                EXPECT_TRUE(gut::unproject(
                                gut::ThinPrismCamera{{1000, 1000}, {1024.0f, 1024.5f}, {2048, 2048}, pf_rad, pf_tp},
                                {1751.5f, 1024.5f})[3] == 0.f &&
                            !sky_kernels::calibrated_camera_ray(pf_v, 1751, 1024, d));
            }
            // Adaptive polar radial bracketing (k=(-0.2133, 0.03304, -0.001883, 0), p2=-0.02, f=500):
            // pixel (1460, 1024) recovers theta=2.237514 in both GUT and BackgroundSH.
            {
                const std::array<float, 4> ab_rad{-0.2133f, 0.03304f, -0.001883f, 0.f};
                const std::array<float, 4> ab_tp{0.f, -0.02f, 0.f, 0.f};
                Camera ab_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 500.f, 500.f,
                              1024.5f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(ab_rad.begin(), ab_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(ab_tp.begin(), ab_tp.end()), {4}, Device::CPU),
                              model, "c_ab", {}, {}, 2048, 2048, 16);
                const auto ab_v = BackgroundSHTestAccess::sky_camera(sky_bg, ab_cam);
                const auto g_ab = gut::unproject(
                    gut::ThinPrismCamera{{500, 500}, {1024.5f, 1024.5f}, {2048, 2048}, ab_rad, ab_tp},
                    {1460.5f, 1024.5f});
                EXPECT_TRUE(g_ab[3] != 0.f && sky_kernels::calibrated_camera_ray(ab_v, 1460, 1024, d) &&
                            std::abs(std::acos(std::clamp(g_ab[2], -1.f, 1.f)) - 2.2375140f) < 1e-4f &&
                            std::abs(d[0] - g_ab[0]) < 1e-4f && std::abs(d[2] - g_ab[2]) < 1e-4f);
            }
            // Convergence-aware DD polish preserving principal root theta=1.0 at (1552, 1024)
            // instead of falling through to outer root theta=1.0545.
            {
                const std::array<float, 4> pr_rad{-0.5f, 0.1513671875f, 0.0029296893626451492f, 0.f};
                const std::array<float, 4> pr_tp{0.f, -0.046875f, 0.0019531231373548508f, 0.f};
                Camera pr_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 1024.f, 1024.f,
                              1024.5f, 1024.5f,
                              Tensor::from_vector(std::vector<float>(pr_rad.begin(), pr_rad.end()), {4}, Device::CPU),
                              Tensor::from_vector(std::vector<float>(pr_tp.begin(), pr_tp.end()), {4}, Device::CPU),
                              model, "c_pr", {}, {}, 2048, 2048, 17);
                const auto pr_v = BackgroundSHTestAccess::sky_camera(sky_bg, pr_cam);
                const auto g_pr = gut::unproject(
                    gut::ThinPrismCamera{{1024, 1024}, {1024.5f, 1024.5f}, {2048, 2048}, pr_rad, pr_tp},
                    {1552.5f, 1024.5f});
                EXPECT_TRUE(g_pr[3] != 0.f && sky_kernels::calibrated_camera_ray(pr_v, 1552, 1024, d) &&
                            std::abs(std::acos(std::clamp(g_pr[2], -1.f, 1.f)) - 1.0f) < 1e-4f &&
                            std::abs(d[0] - g_pr[0]) < 1e-4f && std::abs(d[2] - g_pr[2]) < 1e-4f);
            }
        } else {
            const auto k4_v = BackgroundSHTestAccess::sky_camera(sky_bg, *make_eye_cam(model, W, W, 20.f, 2, {0, 0, 0, -2.5e-5f}));
            const auto g_ok = gut::unproject(gut::OpenCvFisheyeCamera{{20, 20}, {50, 50}, {W, W}, {0, 0, 0, -2.5e-5f}}, {96.5f, 50.5f});
            EXPECT_TRUE(g_ok[3] != 0.f && sky_kernels::calibrated_camera_ray(k4_v, 96, 50, d) &&
                        std::abs(d[0] - g_ok[0]) < 1e-4f && std::abs(d[2] - g_ok[2]) < 1e-4f);
            EXPECT_TRUE(gut::unproject(gut::OpenCvFisheyeCamera{{20, 20}, {50, 50}, {W, W}, {0, 0, 0, -2.5e-5f}}, {99.5f, 65.5f})[3] == 0.f &&
                        !sky_kernels::calibrated_camera_ray(k4_v, 99, 65, d));
        }
        // Double-precision pi ceiling (f=302, pp=(1017.739013671875, 1024.5), zero distortion):
        // pixel (1966, 1024) has radius 3.141592670 > double pi and is rejected by both GUT and BackgroundSH.
        {
            const std::array<float, 4> z4{0.f, 0.f, 0.f, 0.f};
            Camera pi_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 302.f, 302.f,
                          1017.739013671875f, 1024.5f,
                          Tensor::from_vector(std::vector<float>(z4.begin(), z4.end()), {4}, Device::CPU),
                          prism ? Tensor::from_vector(std::vector<float>(z4.begin(), z4.end()), {4}, Device::CPU) : Tensor{},
                          model, "c_pi", {}, {}, 2048, 2048, 12);
            const auto pi_v = BackgroundSHTestAccess::sky_camera(sky_bg, pi_cam);
            const auto g_past = prism
                                    ? gut::unproject(gut::ThinPrismCamera{{302, 302}, {1017.739013671875f, 1024.5f}, {2048, 2048}, z4, z4},
                                                     {1966.5f, 1024.5f})
                                    : gut::unproject(gut::OpenCvFisheyeCamera{{302, 302}, {1017.739013671875f, 1024.5f}, {2048, 2048}, z4},
                                                     {1966.5f, 1024.5f});
            EXPECT_TRUE(g_past[3] == 0.f && !sky_kernels::calibrated_camera_ray(pi_v, 1966, 1024, d));
        }
        // Pre-fold boundary rays (k1=-1/3): double radial ceiling + double image normalization admit both
        // (1707, 1024) at pp=(1024.833374, 1024.5) and (800, 1436) at pp=(256.174957275390625, 1024.5).
        {
            const std::array<float, 4> pre_rad{-1.f / 3.f, 0.f, 0.f, 0.f};
            const std::array<float, 4> pre_tp{0.f, 0.f, 0.f, 0.f};
            struct PreCase {
                float cx;
                int px;
                int py;
                int uid;
            };
            for (const auto& c : {PreCase{1024.8333740234375f, 1707, 1024, 7},
                                  PreCase{256.174957275390625f, 800, 1436, 9}}) {
                Camera pre_cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 1024.f, 1024.f,
                               c.cx, 1024.5f,
                               Tensor::from_vector(std::vector<float>(pre_rad.begin(), pre_rad.end()), {4}, Device::CPU),
                               prism ? Tensor::from_vector(std::vector<float>(pre_tp.begin(), pre_tp.end()), {4}, Device::CPU) : Tensor{},
                               model, "c_pre", {}, {}, 2048, 2048, c.uid);
                const auto pre_v = BackgroundSHTestAccess::sky_camera(sky_bg, pre_cam);
                const auto g_pre = prism
                                       ? gut::unproject(gut::ThinPrismCamera{{1024, 1024}, {c.cx, 1024.5f}, {2048, 2048}, pre_rad, pre_tp},
                                                        {c.px + 0.5f, c.py + 0.5f})
                                       : gut::unproject(gut::OpenCvFisheyeCamera{{1024, 1024}, {c.cx, 1024.5f}, {2048, 2048}, pre_rad},
                                                        {c.px + 0.5f, c.py + 0.5f});
                EXPECT_TRUE(g_pre[3] != 0.f && sky_kernels::calibrated_camera_ray(pre_v, c.px, c.py, d) &&
                            std::abs(d[0] - g_pre[0]) < 1e-4f && std::abs(d[1] - g_pre[1]) < 1e-4f &&
                            std::abs(d[2] - g_pre[2]) < 1e-4f);
            }
        }
        float3 hd, sd;
        ASSERT_TRUE(lfs::training::parent::unproject(sky_kernels::calibrated_lens(view), 96.05f, 6.95f, view.radial_limit, hd) &&
                    lfs::training::parent::unproject(sky_kernels::calibrated_lens(view), 80.3f, 20.3f, view.radial_limit, sd));
        auto op = Tensor::from_vector(std::vector<float>{2, 2}, {2}, Device::CUDA), vis = Tensor::zeros({2}, Device::CUDA, DataType::Int32), sv = Tensor::zeros({2}, Device::CUDA, DataType::Int32), fv = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
        const auto means = Tensor::from_vector(std::vector<float>{10 * hd.x, 10 * hd.y, 10 * hd.z, 10 * sd.x, 10 * sd.y, 10 * sd.z}, {2, 3}, Device::CUDA);
        ASSERT_TRUE(sky_bg.accumulate_sfm_sky_evidence(means, op, *cam, pt_t, pt_t, pt_t, Tensor::full({W, W}, -2.f, Device::CUDA, DataType::Float32), Tensor{}, Tensor::full({W, W}, 0.2f, Device::CUDA, DataType::Float32), Tensor::full({W, W}, 10.f, Device::CUDA, DataType::Float32), vis, sv, fv));
        EXPECT_TRUE(vis.cpu().to_vector_int() == (std::vector<int>{0, 1}) && sv.cpu().to_vector_int() == (std::vector<int>{0, 1}) && fv.cpu().to_vector_int() == (std::vector<int>{0, 0}));
    }

    // 2) FastGS native lens domain projects up to fold (1.6 rad > GUT sqrt(2)) and matches native_lens_validity.
    const auto fcam = make_eye_cam(CameraModelType::FISHEYE, 1000, 1000, 500.f, 0, {-0.08f});
    const auto lens = lfs::training::resolve_fastgs_lens(*fcam);
    ASSERT_TRUE(lens.has_value());
    const float3 fray = make_float3(std::sin(1.6f) * std::cos(static_cast<float>(kPi / 4)), std::sin(1.6f) * std::sin(static_cast<float>(kPi / 4)), std::cos(1.6f));
    BackgroundSH gut_bg(3), fast_bg(3), ibg(3), cbg(3), tb(3);
    fast_bg.set_gut_lens_domain(false);
    const auto fview = BackgroundSHTestAccess::sky_camera(fast_bg, *fcam);
    EXPECT_TRUE(!sky_kernels::project_camera_point(BackgroundSHTestAccess::sky_camera(gut_bg, *fcam), fray, px2, dep) && fview.native_lens_domain && fview.radial_limit == lens->domain_limit &&
                sky_kernels::project_camera_point(fview, make_float3(2 * fray.x, 2 * fray.y, 2 * fray.z), px2, dep) && std::abs(px2.x - 949.833f) < 1e-3f && std::abs(px2.y - 949.833f) < 1e-3f);
    const auto val = lfs::training::native_lens_validity(*fcam, *lens, nullptr).cpu().to_vector_uint8();
    const double edge = 500.0 * lens->domain_limit * (1.0 + lens->distortion[0] * lens->domain_limit * lens->domain_limit);
    int diff = 0, unreached = 0;
    for (int y = 0; y < 1000; y += 3)
        for (int x = 0; x < 1000; x += 3)
            if (std::abs(std::hypot(x + 0.5 - 500.0, y + 0.5 - 500.0) - edge) >= 0.5) {
                const bool h = sky_kernels::calibrated_camera_ray(fview, x, y, d);
                diff += h != (val[static_cast<size_t>(y) * 1000 + x] != 0);
                unreached += !h;
            }
    EXPECT_TRUE(diff == 0 && unreached > 100);

    // 3) Parallax binning (calibrated fold rejection + FastGS wide domain) & calibrated split-fisheye thumbnails.
    const auto sky_ring = [](int ox0, int ox1) {
        constexpr std::array<float, 3> kHi{0.82f, 0.86f, 0.92f}, kLo{0.12f, 0.16f, 0.14f};
        std::vector<float> f(64u * 64u * 3u);
        for (int i = 0; i < 64 * 64; ++i) {
            const int x = i % 64, y = i / 64;
            const auto& col = ((x >= 20 && x < 44 && y >= 22 && y < 32) || (x >= ox0 && x < ox1 && y >= 20 && y < 28)) ? kHi : kLo;
            std::copy_n(col.data(), 3, f.data() + i * 3);
        }
        return f;
    };
    const auto fold_img = sky_ring(52, 60);
    const std::array<float, 4> fold_k{-0.5f, 0, 0, 0};
    const float flim = static_cast<float>(lfs::core::fisheye_radial_limit(fold_k.data()));
    std::vector<ParallaxViewInput> ideal_v(12), cal_v(12);
    for (int i = 0; i < 12; ++i) {
        const std::array<double, 3> ctr{10 * std::cos(2 * kPi * i / 12), 0, 10 * std::sin(2 * kPi * i / 12)};
        ideal_v[i] = {.rotation_w2c = {1, 0, 0, 0, 1, 0, 0, 0, 1}, .cam_center = ctr, .fx = 20, .fy = 20, .cx = 32, .cy = 32, .model = sky::kModelFisheye, .has_distortion = true, .width = 64, .height = 64, .rgb_hwc = fold_img};
        cal_v[i] = {.rotation_w2c = {1, 0, 0, 0, 1, 0, 0, 0, 1}, .cam_center = ctr, .fx = 20, .fy = 20, .cx = 32, .cy = 32, .model = sky::kModelFisheye, .has_distortion = true, .width = 64, .height = 64, .rgb_hwc = fold_img, .distortion = {-0.5f}, .num_distortion = 1, .fisheye_radial_limit = flim};
    }
    ASSERT_FALSE(ibg.fit_parallax_prior_from_views(ideal_v, false).closed_scene || cbg.fit_parallax_prior_from_views(cal_v, false).closed_scene);
    EXPECT_GT(count_prior_only_bins(BackgroundSHTestAccess::prior_frame(ibg), BackgroundSHTestAccess::prior_probability(ibg), BackgroundSHTestAccess::prior_probability(cbg), 64, 64, 20.0, 53, 59, 21, 27), 0u);

    const ScopedTmpDir tmp("lfs_parallax_native_domain");
    const auto png = tmp.path / "ring.png";
    ASSERT_TRUE(save_rgb_png(sky_ring(56, 64), 64, 64, png));
    const auto ring = [&](CameraModelType m, const std::vector<float>& tang) {
        std::vector<std::shared_ptr<Camera>> cs;
        for (int i = 0; i < 12; ++i)
            cs.push_back(make_eye_cam(m, 64, 64, 16.f, i, {}, tang, {static_cast<float>(-10 * std::cos(2 * kPi * i / 12)), 0, static_cast<float>(-10 * std::sin(2 * kPi * i / 12))}, png));
        return cs;
    };
    const auto prism = ring(CameraModelType::THIN_PRISM_FISHEYE, {0, 0, -0.3f, -0.3f}), eq = ring(CameraModelType::FISHEYE, {});
    const auto pl = lfs::training::resolve_fastgs_lens(*prism.front()), el = lfs::training::resolve_fastgs_lens(*eq.front());
    ASSERT_TRUE(pl && pl->domain_limit < 1.2f && el && el->domain_limit > 0.99f * static_cast<float>(kPi));
    for (const auto& [cs, l] : {std::pair{&prism, &*pl}, std::pair{&eq, &*el}}) {
        for (const auto& v : BackgroundSHTestAccess::parallax_views(fast_bg, *cs))
            EXPECT_TRUE(v.native_lens_domain && v.fisheye_radial_limit == l->domain_limit && std::equal(v.distortion.begin(), v.distortion.end(), std::begin(l->distortion)));
        for (const auto& v : BackgroundSHTestAccess::parallax_views(gut_bg, *cs))
            EXPECT_FALSE(v.native_lens_domain);
    }
    EXPECT_GT(BackgroundSHTestAccess::parallax_views(gut_bg, prism).front().fisheye_radial_limit, 3.0f);
    ASSERT_FALSE(gut_bg.fit_parallax_prior(eq, false).closed_scene || fast_bg.fit_parallax_prior(eq, false).closed_scene);
    EXPECT_GT(count_prior_only_bins(BackgroundSHTestAccess::prior_frame(fast_bg), BackgroundSHTestAccess::prior_probability(fast_bg), BackgroundSHTestAccess::prior_probability(gut_bg), 64, 64, 16.0, 56, 64, 20, 28), 0u);

    ParallaxViewInput src{.fx = 15, .fy = 15, .cx = 24, .cy = 20, .model = sky::kModelFisheye, .has_distortion = true, .width = 48, .height = 40, .rgb_hwc = std::vector<float>(48u * 40u * 3u), .distortion = {0.08f, -0.01f}, .num_distortion = 4, .photograph_uid = 17};
    src.fisheye_radial_limit = static_cast<float>(lfs::core::fisheye_radial_limit(src.distortion.data()));
    for (int i = 0; i < 48 * 40; ++i) {
        src.rgb_hwc[i * 3] = (i % 48 + 0.25f) / 48.f;
        src.rgb_hwc[i * 3 + 1] = (i / 48 + 0.5f) / 40.f;
        src.rgb_hwc[i * 3 + 2] = 0.5f;
    }
    for (int f = 0; f < 3; ++f) {
        const float c = std::cos(f == 0 ? 0.f : (f == 1 ? 0.2f : -0.2f)), s = std::sin(f == 0 ? 0.f : (f == 1 ? 0.2f : -0.2f));
        src.thumbnail_faces.push_back({.rotation_w2c = {c, 0, -s, 0, 1, 0, s, 0, c}, .source_from_face = {c, 0, s, 0, 1, 0, -s, 0, c}, .fx = 12, .fy = 12, .cx = 8, .cy = 6, .width = 16, .height = 12});
    }
    const auto ths = BackgroundSHTestAccess::populate_thumbnails(tb, {src});
    ASSERT_TRUE(ths.cameras.size() == 3u && ths.cameras.front().pad == 18u);
    for (const auto [x, y] : std::array<std::pair<int, int>, 2>{{{3, 3}, {12, 8}}}) {
        float px = 0, py = 0;
        lfs::core::detail::project_fisheye_ray((x + 0.5f - 8.f) / 12.f, (y + 0.5f - 6.f) / 12.f, 1.f, CameraModelType::FISHEYE, src.distortion.data(), 4, px, py);
        const size_t po = ths.cameras.front().rgb_offset + static_cast<size_t>(y * 16 + x) * sky_kernels::kSfmThumbChannels;
        EXPECT_TRUE(ths.rgb[po + 3u] == sky_kernels::kSfmThumbValid && std::abs(ths.rgb[po] / 255.f - (px * 15.f + 23.75f) / 48.f) < 0.002f && std::abs(ths.rgb[po + 1] / 255.f - (py * 15.f + 20.0f) / 40.f) < 0.002f);
    }
}

TEST(BackgroundShTest, CalibratedNativeSkyFloaterVotes) {
    constexpr size_t W = 128, H = 128;
    const std::array<float, 3> cap{0, 0, 0};
    const auto seal = Tensor::full({H, W}, -2.f, Device::CUDA, DataType::Float32);
    const auto run_case = [&](const Camera& cam, const std::vector<float>& pts, float3 fg_p, float expected_d) {
        BackgroundSH sky_bg(3);
        sky_bg.set_gut_lens_domain(false);
        const auto view = BackgroundSHTestAccess::sky_camera(sky_bg, cam);
        EXPECT_TRUE(view.calibrated);
        float2 px{};
        float fd = 0;
        if (!sky_kernels::project_camera_point(view, fg_p, px, fd)) {
            ADD_FAILURE() << "project_camera_point failed";
            return std::array<std::vector<int>, 3>{};
        }
        if (expected_d > 0)
            EXPECT_NEAR(fd, expected_d, 1e-4f);
        std::vector<uint8_t> fg_bwd(W * H, 0u);
        std::vector<float> alpha(W * H, 0.1f), depth(W * H, 0.1f * 50.f);
        const int gx = static_cast<int>(std::floor(px.x)), gy = static_cast<int>(std::floor(px.y));
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx)
                if (gx + dx >= 0 && gx + dx < static_cast<int>(W) && gy + dy >= 0 && gy + dy < static_cast<int>(H)) {
                    const size_t idx = static_cast<size_t>(gy + dy) * W + static_cast<size_t>(gx + dx);
                    fg_bwd[idx] = 255u;
                    alpha[idx] = 0.9f;
                    depth[idx] = 0.9f * fd;
                }
        const size_t n = pts.size() / 3;
        auto vis = Tensor::zeros({n}, Device::CUDA, DataType::Int32), sv = Tensor::zeros({n}, Device::CUDA, DataType::Int32), fv = Tensor::zeros({n}, Device::CUDA, DataType::Int32);
        sky_bg.accumulate_sky_floater_votes(Tensor::from_vector(pts, {n, 3}, Device::CUDA), Tensor::full({n}, 2.f, Device::CUDA),
                                            Tensor{}, Tensor{}, cam, seal, Tensor::from_blob(fg_bwd.data(), {H, W}, Device::CPU, DataType::UInt8).cuda(),
                                            Tensor::from_vector(alpha, {H, W}, Device::CUDA), Tensor::from_vector(depth, {H, W}, Device::CUDA), cap, 0.f, vis, sv, fv);
        return std::array{vis.cpu().to_vector_int(), sv.cpu().to_vector_int(), fv.cpu().to_vector_int()};
    };
    const float sa = static_cast<float>(95.0 * kPi / 180.0), fa = static_cast<float>(40.0 * kPi / 180.0);
    const float3 p_fg{4.f, -10.f * std::sin(fa), 10.f * std::cos(fa)};
    const std::vector<float> fe_pts{0.f, -40.f * std::sin(sa), 40.f * std::cos(sa), p_fg.x, p_fg.y, p_fg.z, 12.f, -30.f * std::sin(fa), 30.f * std::cos(fa), 0.f, 0.f, -10.f};
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const auto [vis, sv, fv] = run_case(*native_fisheye(model), fe_pts, p_fg, 0.f);
        EXPECT_TRUE(vis == (std::vector<int>{1, 1, 0, 0}) && sv == (std::vector<int>{1, 0, 0, 0}) && fv == (std::vector<int>{0, 1, 0, 0}));
    }
    const auto ocv = make_eye_cam(CameraModelType::PINHOLE, static_cast<int>(W), static_cast<int>(H), 80.f, 0, {-0.12f, 0.03f}, {0.001f, -0.001f});
    const auto [vis, sv, fv] = run_case(*ocv, {-2.f, -6.f, 20.f, 3.f, -3.f, 10.f, 9.f, -9.f, 30.f}, make_float3(3.f, -3.f, 10.f), 10.f);
    EXPECT_TRUE(vis == (std::vector<int>{1, 1, 0}) && sv == (std::vector<int>{1, 0, 0}) && fv == (std::vector<int>{0, 1, 0}));
}

TEST(BackgroundShTest, GutFisheyeNearInflectionMonotonicPixelRemainsValid) {
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        auto cam = make_eye_cam(model, 1280, 1280, 500.f, 0, {-0.3f, 0.041f, 0.f, 0.f},
                                model == CameraModelType::THIN_PRISM_FISHEYE ? std::vector<float>{0.f, 0.f, 0.f, 0.f} : std::vector<float>{});
        BackgroundSH sky_bg(3);
        sky_bg.set_gut_lens_domain(true);
        const auto view = BackgroundSHTestAccess::sky_camera(sky_bg, *cam);
        EXPECT_TRUE(sky_kernels::gut_fisheye_unproject_valid(view, 980, 640));
    }
    // ThinPrismFisheye with tangential p2=0.02 pushing |uv| (0.7056) above pure-radial max_normalized_dist (0.6667):
    auto prism_cam = make_eye_cam(CameraModelType::THIN_PRISM_FISHEYE, 2048, 2048, 1250.f, 0,
                                  {-1.f / 3.f, 0.f, 0.f, 0.f}, {0.f, 0.02f, 0.f, 0.f});
    BackgroundSH prism_sky(3);
    prism_sky.set_gut_lens_domain(true);
    auto prism_view = BackgroundSHTestAccess::sky_camera(prism_sky, *prism_cam);
    prism_view.cx = 1024.5f;
    prism_view.cy = 1024.5f;
    EXPECT_TRUE(sky_kernels::gut_fisheye_unproject_valid(prism_view, 1906, 1024));

    // Exact 1D algebraic reduction parity on off-axis tangential-shifted ThinPrismFisheye roots:
    auto offaxis_cam = make_eye_cam(CameraModelType::THIN_PRISM_FISHEYE, 2048, 2048, 500.f, 0,
                                    {-0.2133f, 0.03304f, -0.001883f, 0.f}, {0.f, -0.02f, 0.f, 0.f});
    BackgroundSH offaxis_sky(3);
    offaxis_sky.set_gut_lens_domain(true);
    auto offaxis_view = BackgroundSHTestAccess::sky_camera(offaxis_sky, *offaxis_cam);
    offaxis_view.cx = 1024.5f;
    offaxis_view.cy = 1024.5f;
    struct OffAxisCase {
        int px;
        int py;
        float theta;
        float phi;
    };
    for (const auto& c : {OffAxisCase{1460, 1024, 2.2375038f, 0.0f},
                          OffAxisCase{1454, 1100, 2.0587582f, 0.1595285f},
                          OffAxisCase{1454, 948, 2.0587582f, -0.1595285f},
                          OffAxisCase{1449, 1130, 1.9999229f, 0.2241422f},
                          OffAxisCase{1449, 918, 1.9999229f, -0.2241422f}}) {
        float3 dir{};
        ASSERT_TRUE(sky_kernels::gut_fisheye_unproject(offaxis_view, c.px, c.py, dir));
        EXPECT_NEAR(std::acos(std::clamp(dir.z, -1.f, 1.f)), c.theta, 1e-4f);
        EXPECT_NEAR(std::atan2(dir.y, dir.x), c.phi, 1e-4f);
    }

    // Grazing extremum cancellation parity (reachable k4 accepted, k4 - 1 ULP rejected):
    const float k4_ok = 2.243021957407e-12f;
    const float k4_no = std::nextafter(k4_ok, -INFINITY);
    auto gx_ok_cam = make_eye_cam(CameraModelType::THIN_PRISM_FISHEYE, 2048, 2048, 500.f, 0,
                                  {-0.2133f, 0.03304f, -0.001883f, k4_ok}, {0.f, -0.03999934718013f, 0.059999018907547f, 0.f});
    BackgroundSH gx_ok_sky(3);
    gx_ok_sky.set_gut_lens_domain(true);
    auto gx_ok_view = BackgroundSHTestAccess::sky_camera(gx_ok_sky, *gx_ok_cam);
    gx_ok_view.cx = 1023.9078369140625f;
    gx_ok_view.cy = 1024.5f;
    float3 gx_dir{};
    ASSERT_TRUE(sky_kernels::gut_fisheye_unproject(gx_ok_view, 1460, 1024, gx_dir));
    EXPECT_NEAR(std::acos(std::clamp(gx_dir.z, -1.f, 1.f)), 2.3603835f, 1e-4f);

    auto gx_no_cam = make_eye_cam(CameraModelType::THIN_PRISM_FISHEYE, 2048, 2048, 500.f, 0,
                                  {-0.2133f, 0.03304f, -0.001883f, k4_no}, {0.f, -0.03999934718013f, 0.059999018907547f, 0.f});
    BackgroundSH gx_no_sky(3);
    gx_no_sky.set_gut_lens_domain(true);
    auto gx_no_view = BackgroundSHTestAccess::sky_camera(gx_no_sky, *gx_no_cam);
    gx_no_view.cx = 1023.9078369140625f;
    gx_no_view.cy = 1024.5f;
    EXPECT_FALSE(sky_kernels::gut_fisheye_unproject(gx_no_view, 1460, 1024, gx_dir));
}

TEST(BackgroundShTest, UnifiedFisheyeSfmSupportMasksAndResidual) {
    constexpr int W = 256, H = 256;
    constexpr float kF = 95.0f;
    constexpr float kK1 = -0.10f; // fold at ~104.6 deg (> 90 deg), max radius ~115.6 px inside 256x256
    constexpr float kShC0 = 0.28209479177387814f;
    constexpr std::array<float, 3> kSkyRgb{0.50f, 0.68f, 0.92f};

    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const std::vector<float> rad =
            (model == CameraModelType::THIN_PRISM_FISHEYE)
                ? std::vector<float>{kK1, 0.0f, 0.0f, 0.0f}
                : std::vector<float>{kK1, 0.0f, 0.0f, 0.0f};
        const std::vector<float> tang =
            (model == CameraModelType::THIN_PRISM_FISHEYE)
                ? std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}
                : std::vector<float>{};
        auto cam = make_eye_cam(model, W, H, kF, 7, rad, tang);
        const std::vector<std::shared_ptr<Camera>> cams{cam};

        // 1) Virtual tangent pinhole thumbnails are synthesized for native fisheye without split faces.
        BackgroundSH thumb_bg(3);
        ParallaxViewInput pv{};
        pv.rotation_w2c = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        pv.cam_center = {0, 0, 0};
        pv.fx = kF * 0.25;
        pv.fy = kF * 0.25;
        pv.cx = 32.0;
        pv.cy = 32.0;
        pv.model = static_cast<int>(model);
        pv.has_distortion = true;
        pv.width = 64;
        pv.height = 64;
        pv.rgb_hwc.assign(64u * 64u * 3u, 0.6f);
        pv.distortion[0] = kK1;
        pv.num_distortion = (model == CameraModelType::THIN_PRISM_FISHEYE) ? 8 : 4;
        pv.fisheye_radial_limit = static_cast<float>(lfs::core::fisheye_radial_limit(pv.distortion.data()));
        pv.photograph_uid = 7;
        const auto ths = BackgroundSHTestAccess::populate_thumbnails(thumb_bg, {pv});
        ASSERT_EQ(ths.cameras.size(), 5u);
        for (const auto& tc : ths.cameras)
            EXPECT_EQ(tc.pad, 8u);
        size_t valid_texels = 0;
        for (size_t p = 3; p < ths.rgb.size(); p += sky_kernels::kSfmThumbChannels)
            valid_texels += (ths.rgb[p] == sky_kernels::kSfmThumbValid) ? 1u : 0u;
        EXPECT_GT(valid_texels, 256u);

        // 2) Unified SfM support + geometric sky masks + 1024x512 complete-sphere residual under both
        //    FastGS native (gut=false) and GUT (gut=true), including theta > 90 deg (z < 0) support.
        for (const bool gut : {false, true}) {
            BackgroundSH sky(3);
            sky.set_gut_lens_domain(gut);
            std::vector<float> c_sky(3u * static_cast<size_t>(sky.num_coeffs()), 0.0f);
            c_sky[0] = (kSkyRgb[0] - sky::kColorOffset) / kShC0;
            c_sky[1] = (kSkyRgb[1] - sky::kColorOffset) / kShC0;
            c_sky[2] = (kSkyRgb[2] - sky::kColorOffset) / kShC0;
            sky.set_prior_anchor(c_sky, {0.0f, -1.0f, 0.0f});
            sky.set_coefficient_values(c_sky);

            // Lower-hemisphere ground landmarks (>= 2048 pts, strictly below horizon so upper sky stays
            // open) plus a sky-colored right-side vertical wall spanning theta up to 96 deg (z < 0).
            std::vector<float> pts;
            pts.reserve(3000u * 3u);
            for (int row = 0; row < 20; ++row) {
                const double se = -0.95 + 0.87 * (static_cast<double>(row) + 0.5) / 20.0; // [-0.95, -0.08]
                const double ce = std::sqrt(1.0 - se * se);
                for (int col = 0; col < 64; ++col) {
                    const double az = 2.0 * kPi * (static_cast<double>(col) + 0.5) / 64.0 - kPi;
                    for (const double r : {5.0, 6.0}) {
                        pts.push_back(static_cast<float>(r * ce * std::cos(az)));
                        pts.push_back(static_cast<float>(-r * se)); // +Y is down when up_axis = (0, -1, 0)
                        pts.push_back(static_cast<float>(r * ce * std::sin(az)));
                    }
                }
            }
            const auto view = BackgroundSHTestAccess::sky_camera(sky, *cam);
            ASSERT_TRUE(view.calibrated && view.radial_limit > 1.7f);
            std::vector<std::pair<int, int>> wall_pixels_past_90;
            for (int deg = 45; deg <= 96; deg += 3) {
                const float th = static_cast<float>(deg) * static_cast<float>(kPi / 180.0);
                for (int ey = -24; ey <= -4; ey += 3) {
                    const float el = static_cast<float>(ey) * static_cast<float>(kPi / 180.0);
                    const float d = 10.0f;
                    const float px = d * std::cos(el) * std::sin(th);
                    const float py = d * std::sin(el); // negative Y is up
                    const float pz = d * std::cos(el) * std::cos(th);
                    pts.insert(pts.end(), {px, py, pz, px, py, pz});
                    if (deg >= 92 && ey <= -8 && ey >= -16) {
                        float2 uv{};
                        float proj_d = 0.0f;
                        if (sky_kernels::project_camera_point(view, make_float3(px, py, pz), uv, proj_d) &&
                            uv.x >= 4.0f && uv.x < static_cast<float>(W - 4) &&
                            uv.y >= 4.0f && uv.y < static_cast<float>(H - 4)) {
                            wall_pixels_past_90.emplace_back(static_cast<int>(std::floor(uv.x)),
                                                             static_cast<int>(std::floor(uv.y)));
                        }
                    }
                }
            }
            ASSERT_FALSE(wall_pixels_past_90.empty());

            sky.set_sfm_support(cams, Tensor::from_vector(pts, {pts.size() / 3, 3}, Device::CUDA));
            ASSERT_TRUE(sky.has_sfm_support());
            ASSERT_FALSE(sky.is_sfm_enclosed());
            sky.enable_residual_map(/*use_prior_gate=*/false, /*width=*/1024, /*height=*/512,
                                    /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
            EXPECT_TRUE(sky.has_residual_map());

            // Uniform sky-colored photo across the entire frame (hardest case: wall matches sky RGB).
            std::vector<float> photo(static_cast<size_t>(3 * H * W));
            for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
                photo[0u * static_cast<size_t>(H * W) + k] = kSkyRgb[0];
                photo[1u * static_cast<size_t>(H * W) + k] = kSkyRgb[1];
                photo[2u * static_cast<size_t>(H * W) + k] = kSkyRgb[2];
            }
            const Tensor photo_t = Tensor::from_vector(photo, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
            Tensor fg_seal, fg_bwd, seal_depth;
            ASSERT_TRUE(sky.build_sfm_sky_masks(*cam, photo_t, fg_seal, fg_bwd, seal_depth));
            const auto sd_cpu = seal_depth.cpu().to_vector();
            const auto fs_cpu = fg_seal.cpu().to_vector_uint8();
            const auto fb_cpu = fg_bwd.cpu().to_vector_uint8();

            // Upper-left open sky (inside valid fisheye circle, above horizon, zero SfM support) -> -2.0f & fg_bwd == 0.
            int open_sky_px = 0;
            for (int y = 40; y < 88; ++y) {
                for (int x = 80; x < 136; ++x) {
                    const size_t idx = static_cast<size_t>(y * W + x);
                    if (sd_cpu[idx] < -1.5f && fb_cpu[idx] == 0u)
                        ++open_sky_px;
                }
            }
            EXPECT_GT(open_sky_px, 400);

            // Supported pale wall pixels past theta > 90 deg (z < 0) MUST stay protected from sky carving.
            for (const auto [wx, wy] : wall_pixels_past_90) {
                const size_t idx = static_cast<size_t>(wy * W + wx);
                EXPECT_GE(sd_cpu[idx], -1.5f);
                EXPECT_EQ(fb_cpu[idx], 255u);
            }

            // Out-of-lens-domain corner pixels MUST stay neutral (never sealed FG or carved sky).
            for (const auto [cx, cy] : std::array<std::pair<int, int>, 4>{{{4, 4}, {W - 5, 4}, {4, H - 5}, {W - 5, H - 5}}}) {
                float d_unused[3];
                ASSERT_FALSE(sky_kernels::calibrated_camera_ray(view, cx, cy, d_unused));
                const size_t idx = static_cast<size_t>(cy * W + cx);
                EXPECT_FLOAT_EQ(sd_cpu[idx], 0.0f);
                EXPECT_EQ(fs_cpu[idx], 0u);
                EXPECT_EQ(fb_cpu[idx], 255u);
            }
        }
    }
}

TEST(BackgroundShTest, SfmSkyEvidencePpispSymmetricExposureAndOpenSkyGuard) {
    BackgroundSH sky(3);
    constexpr float kShC0 = 0.28209479177387814f;
    constexpr size_t kCoeffs = static_cast<size_t>(sky::num_coeffs(3));
    std::vector<float> c_init(3u * kCoeffs, 0.0f);
    c_init[0] = (0.62f - sky::kColorOffset) / kShC0;
    c_init[1] = (0.68f - sky::kColorOffset) / kShC0;
    c_init[2] = (0.75f - sky::kColorOffset) / kShC0;
    sky.set_prior_anchor(c_init, {0.0f, -1.0f, 0.0f});
    sky.set_coefficient_values(c_init);

    constexpr int W = 32, H = 32;
    const auto R_up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -0.5, 1.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_up[i]);
    const auto cam = std::make_unique<Camera>(
        Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU),
        Tensor::zeros({3}, Device::CPU), 40.0f, 40.0f, W * 0.5f, H * 0.5f, Tensor{}, Tensor{},
        CameraModelType::PINHOLE, "ppisp_sky_evid", std::filesystem::path{},
        std::filesystem::path{}, W, H, 0);

    const auto means = Tensor::from_vector(std::vector<float>{0.0f, -5.0f, 10.0f}, {1, 3}, Device::CUDA);
    const auto op = Tensor::from_vector(std::vector<float>{2.0f}, {1}, Device::CUDA);
    const auto sd_sky = Tensor::full({H, W}, -2.0f, Device::CUDA, DataType::Float32);
    const auto fg_bwd_open = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    const auto alpha_opaque = Tensor::full({H, W}, 0.9f, Device::CUDA, DataType::Float32);
    const auto depth_front = Tensor::full({H, W}, 0.9f * 11.18f, Device::CUDA, DataType::Float32);
    const auto make_solid = [&](float r, float g, float b) {
        std::vector<float> p(static_cast<size_t>(3 * H * W));
        for (size_t k = 0; k < static_cast<size_t>(H * W); ++k) {
            p[0u * static_cast<size_t>(H * W) + k] = r;
            p[1u * static_cast<size_t>(H * W) + k] = g;
            p[2u * static_cast<size_t>(H * W) + k] = b;
        }
        return Tensor::from_vector(p, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    };

    // 1) PPISP exposure boost (~1.35x) on a sky floater slightly brighter than S(w) in raw space:
    //    PPISP-symmetric comparison MUST award sky_cnt += 1 (never fg_cnt += 1).
    auto vis = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto sky_c = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    auto fg_c = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
    ASSERT_TRUE(sky.accumulate_sfm_sky_evidence(
        means, op, *cam, make_solid(0.65f, 0.71f, 0.78f), make_solid(0.88f, 0.96f, 1.00f),
        make_solid(0.88f, 0.95f, 1.00f), sd_sky, Tensor{}, alpha_opaque, depth_front, vis, sky_c, fg_c, fg_bwd_open));
    EXPECT_EQ(sky_c.cpu().to_vector_int()[0], 1);
    EXPECT_EQ(fg_c.cpu().to_vector_int()[0], 0);

    // 2) Brighter cloud floater inside verified OPEN_SKY whose color still lies close to exposure-matched S(w):
    //    MUST NOT earn fg_cnt += 1.
    ASSERT_TRUE(sky.accumulate_sfm_sky_evidence(
        means, op, *cam, make_solid(0.68f, 0.74f, 0.81f), make_solid(0.92f, 0.99f, 1.00f),
        make_solid(0.91f, 0.97f, 1.00f), sd_sky, Tensor{}, alpha_opaque, depth_front, vis, sky_c, fg_c, fg_bwd_open));
    EXPECT_EQ(fg_c.cpu().to_vector_int()[0], 0);

    // 3) Genuine dark foreground structure inside misclassified OPEN_SKY (far from S(w)):
    //    MUST still earn fg_cnt += 1.
    const auto brick = make_solid(0.35f, 0.28f, 0.22f);
    ASSERT_TRUE(sky.accumulate_sfm_sky_evidence(
        means, op, *cam, brick, brick, brick, sd_sky, Tensor{}, alpha_opaque, depth_front, vis, sky_c, fg_c, fg_bwd_open));
    EXPECT_EQ(fg_c.cpu().to_vector_int()[0], 1);

    // A channel-dependent correction cannot be recovered from a scalar exposure.
    const auto corrected_sky = make_solid(0.24f, 0.70f, 0.96f);
    const auto before = sky_c.cpu().to_vector_int()[0];
    ASSERT_TRUE(sky.accumulate_sfm_sky_evidence(
        means, op, *cam, brick, corrected_sky, corrected_sky, sd_sky, Tensor{}, alpha_opaque,
        depth_front, vis, sky_c, fg_c, fg_bwd_open, corrected_sky));
    EXPECT_EQ(sky_c.cpu().to_vector_int()[0], before + 1);
}

TEST(BackgroundShTest, CombinedRadianceAndConfidenceAwareNadirMatchBakedSky) {
    constexpr size_t w = 32, h = 16;
    std::vector<float> residual(9 * w * h, 0.f);
    std::vector<float> confidence(w * h, 0.f);
    for (size_t i = 0; i < w * h; ++i) {
        residual[3 * i] = -0.9f;
        residual[3 * i + 1] = 0.42f;
        residual[3 * i + 2] = 1.2f;
        if (i >= w * h / 2)
            confidence[i] = 12.f;
    }
    BackgroundSH::State state;
    state.degree = 0;
    state.values = Tensor::zeros({3, 1, 3}, Device::CUDA);
    state.grad = Tensor::zeros({1, 3}, Device::CUDA);
    state.c_init = Tensor::zeros({1, 3}, Device::CUDA);
    state.res_width = w;
    state.res_height = h;
    state.res_el_min = -static_cast<float>(kPi / 2);
    state.res_state = Tensor::from_vector(residual, {3, h, w, 3}, Device::CUDA);
    state.confidence = Tensor::from_vector(confidence, {h, w}, Device::CUDA);
    BackgroundSH model(0);
    model.adopt(std::move(state));
    lfs::core::SkyboxSHSnapshot snapshot;
    snapshot.degree = 0;
    model.bake_residual_to_snapshot(snapshot);
    ASSERT_TRUE(snapshot.has_residual());
    const auto zenith = lfs::core::eval_skybox_sh_rgb(snapshot, 0.f, -1.f, 0.f);
    EXPECT_GT(zenith[0], 0.019f);
    EXPECT_LT(zenith[0], 0.08f);
    EXPECT_GT(zenith[2], 0.98f);
    EXPECT_LE(zenith[2], 1.05f);
    const auto nadir = lfs::core::eval_skybox_sh_rgb(snapshot, 0.f, 1.f, 0.f);
    for (float channel : nadir)
        EXPECT_NEAR(channel, 0.5f, 1e-5f);

    const auto cam = make_camera(test_rot());
    Tensor image;
    model.render(*cam, image);
    const auto pixels = image.cpu().to_vector();
    const auto dirs = host_directions(*cam);
    for (size_t i = 0; i < dirs.size(); ++i) {
        const auto d = dirs[i];
        const auto expected = lfs::core::eval_skybox_sh_rgb(snapshot, d.x, d.y, d.z);
        for (size_t c = 0; c < 3; ++c)
            EXPECT_NEAR(pixels[c * dirs.size() + i], expected[c], 2.e-5f);
    }
}

TEST(BackgroundShTest, CoarseRaysMasksAndGradientsMatchScaledCamera) {
    const auto rotation = test_rot();
    const auto cam = make_camera(rotation, 99, 73);
    BackgroundSH model(3);
    ASSERT_FALSE(model.fit_parallax_prior_from_views(make_outdoor_views(16, 48, 36)).closed_scene);
    std::vector<float> coeffs(48);
    for (size_t i = 0; i < coeffs.size(); ++i)
        coeffs[i] = 0.07f * std::sin(static_cast<float>(i));
    model.set_coefficient_values(coeffs);
    Tensor image, seal, blocked, depth;
    for (int factor : {4, 2, 1}) {
        const int w = 99 / factor, h = 73 / factor;
        const float sx = w / 99.f, sy = h / 73.f;
        Camera scaled(Tensor::from_vector(std::vector<float>(rotation.begin(), rotation.end()), {3, 3}, Device::CPU),
                      Tensor::from_vector(std::vector<float>{0.3f, -0.2f, 1.1f}, {3}, Device::CPU),
                      24.f * sx, 22.f * sy, 49.5f * sx, 36.5f * sy, Tensor{}, Tensor{},
                      CameraModelType::PINHOLE, "scaled", std::filesystem::path{}, std::filesystem::path{}, w, h, 0);
        model.render(*cam, image, nullptr, {}, std::nullopt, w, h);
        Tensor expected;
        model.render(scaled, expected);
        ASSERT_EQ(image.shape(), expected.shape());
        const auto pixels = image.cpu().to_vector();
        const auto target = expected.cpu().to_vector();
        for (size_t i = 0; i < pixels.size(); ++i)
            EXPECT_NEAR(pixels[i], target[i], 1.e-5f);
        const lfs::core::TensorShape hw{static_cast<size_t>(h), static_cast<size_t>(w)};
        const auto alpha = Tensor::full(hw, 0.25f, Device::CUDA);
        ASSERT_TRUE(model.build_sfm_sky_masks(*cam, image, seal, blocked, depth, Tensor::ones(hw, Device::CUDA)));
        EXPECT_EQ(seal.shape(), hw);
        EXPECT_EQ(blocked.shape(), hw);
        EXPECT_EQ(depth.shape(), hw);
        model.zero_grad();
        model.backward(*cam, image, alpha);
        const auto coarse_grad = model.grad().cpu().to_vector();
        model.zero_grad();
        model.backward(scaled, image, alpha);
        const auto expected_grad = model.grad().cpu().to_vector();
        ASSERT_GT(coarse_grad[0], 0.f);
        for (size_t i = 0; i < coarse_grad.size(); ++i)
            EXPECT_NEAR(coarse_grad[i], expected_grad[i], 1.e-3f + std::abs(expected_grad[i]) * 1.e-5f);
    }
}

TEST(BackgroundShTest, MultiviewApertureThumbsExcludeRollingShutterViews) {
    auto views = make_outdoor_views(6, 32, 24);
    BackgroundSH bg(3);

    // All global-shutter views populate secondary aperture thumbnails.
    const auto global_thumbs = BackgroundSHTestAccess::populate_thumbnails(bg, views);
    EXPECT_EQ(global_thumbs.cameras.size(), 6u);

    // Mixed capture: only global-shutter views participate as secondary reference thumbnails.
    views[0].has_rolling_shutter = true;
    views[2].has_rolling_shutter = true;
    const auto mixed_thumbs = BackgroundSHTestAccess::populate_thumbnails(bg, views);
    EXPECT_EQ(mixed_thumbs.cameras.size(), 4u);

    // Pure rolling-shutter capture: thumbnails stay disabled rather than using midpoint poses.
    for (auto& view : views)
        view.has_rolling_shutter = true;
    const auto rs_thumbs = BackgroundSHTestAccess::populate_thumbnails(bg, views);
    EXPECT_TRUE(rs_thumbs.cameras.empty());
}

TEST(BackgroundShTest, ForwardSkipOutsideCircleMatchesUnmaskedInsideAndZerosOutside) {
    constexpr int W = 64;
    constexpr int H = 48;
    const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
    auto cam = make_camera(test_rot(), W, H, CameraModelType::FISHEYE);
    BackgroundSH bg(3);
    bg.initialize_neutral_learnable({0.42f, 0.58f, 0.76f});
    // Populate non-zero SH coefficients across degrees 0..3 with per-channel variation so
    // the full SH3 basis is exercised rather than flat DC-only output.
    std::vector<float> sh3_coeffs(16 * 3, 0.0f);
    for (int k = 0; k < 16; ++k) {
        const float sign = (k % 2 == 0) ? 1.0f : -1.0f;
        sh3_coeffs[static_cast<size_t>(k) * 3 + 0] = (k == 0) ? 0.42f : sign * (0.04f + 0.005f * static_cast<float>(k));
        sh3_coeffs[static_cast<size_t>(k) * 3 + 1] = (k == 0) ? 0.58f : -sign * (0.03f + 0.004f * static_cast<float>(k));
        sh3_coeffs[static_cast<size_t>(k) * 3 + 2] = (k == 0) ? 0.76f : sign * (0.05f + 0.003f * static_cast<float>(k));
    }
    bg.set_coefficient_values(sh3_coeffs);

    constexpr float kCxNorm = 0.52f;
    constexpr float kCyNorm = 0.48f;
    constexpr float kRNorm = 0.42f;
    const float cx_px = kCxNorm * static_cast<float>(W);
    const float cy_px = kCyNorm * static_cast<float>(H);
    const float r_px = kRNorm * static_cast<float>(std::min(W, H));
    const float r2_px = r_px * r_px;

    const auto assert_bit_exact_skip = [&](const std::vector<float>& ref_px, const std::vector<float>& skip_px) {
        ASSERT_EQ(ref_px.size(), skip_px.size());
        size_t inside_count = 0;
        size_t outside_count = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                const float dx = static_cast<float>(x) + 0.5f - cx_px;
                const float dy = static_cast<float>(y) + 0.5f - cy_px;
                if (dx * dx + dy * dy <= r2_px) {
                    ++inside_count;
                    for (int c = 0; c < 3; ++c) {
                        const float got = skip_px[static_cast<size_t>(c) * n + idx];
                        const float exp = ref_px[static_cast<size_t>(c) * n + idx];
                        EXPECT_EQ(std::bit_cast<uint32_t>(got), std::bit_cast<uint32_t>(exp))
                            << "inside mismatch at (" << x << "," << y << ") ch=" << c;
                    }
                } else {
                    ++outside_count;
                    for (int c = 0; c < 3; ++c) {
                        const float got = skip_px[static_cast<size_t>(c) * n + idx];
                        EXPECT_EQ(std::bit_cast<uint32_t>(got), 0u)
                            << "outside non-zero at (" << x << "," << y << ") ch=" << c;
                    }
                }
            }
        }
        EXPECT_GT(inside_count, 0u);
        EXPECT_GT(outside_count, 0u);
    };

    // 1. Standalone skip_outside_circle (non-trivial SH3, matching the final 20% unsealed phase).
    Tensor full_out, skipped_out;
    bg.render(*cam, full_out);
    BackgroundSHMask skip_only;
    skip_only.skip_outside_circle = std::array<float, 3>{kCxNorm, kCyNorm, kRNorm};
    bg.render(*cam, skipped_out, &skip_only);
    const auto full_px = full_out.cpu().to_vector();
    assert_bit_exact_skip(full_px, skipped_out.cpu().to_vector());

    // 2. Combined kept seal mask + skip_outside_circle (matching the first 80% sealed phase).
    std::vector<uint8_t> seal_host(n, 0u);
    for (int y = 12; y < 36; ++y)
        for (int x = 16; x < 48; ++x)
            seal_host[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = 255u;
    Tensor seal_cpu = Tensor::empty({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CPU, DataType::UInt8);
    std::memcpy(seal_cpu.ptr<uint8_t>(), seal_host.data(), n);
    const auto seal_gpu = seal_cpu.cuda();
    const std::array<float, 3> kept_solid{0.9f, 0.9f, 0.9f};

    BackgroundSHMask seal_only{.mask = seal_gpu, .segment_and_ignore = false};
    BackgroundSHMask seal_and_skip{
        .mask = seal_gpu,
        .segment_and_ignore = false,
        .skip_outside_circle = std::array<float, 3>{kCxNorm, kCyNorm, kRNorm}};
    Tensor sealed_full_out, sealed_skip_out;
    bg.render(*cam, sealed_full_out, &seal_only, {}, kept_solid);
    bg.render(*cam, sealed_skip_out, &seal_and_skip, {}, kept_solid);
    assert_bit_exact_skip(sealed_full_out.cpu().to_vector(), sealed_skip_out.cpu().to_vector());

    // 3. Active directional residual map + skip_outside_circle.
    bg.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/16,
                           /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    for (int it = 0; it < 4; ++it) {
        bg.zero_grad();
        bg.backward(*cam,
                    Tensor::full({3, static_cast<size_t>(H), static_cast<size_t>(W)}, -2.0f, Device::CUDA),
                    Tensor::zeros({1, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA));
        bg.step();
    }
    ASSERT_GT(bg.residual_strength(), 0.9f);
    // Positive control with an ENABLED zero-valued residual map (same transfer function / shoulder)
    // and IDENTICAL post-step SH coefficients, so the delta comes purely from learned residual values.
    BackgroundSH res_zero_same_coeffs(3);
    res_zero_same_coeffs.initialize_neutral_learnable({0.42f, 0.58f, 0.76f});
    res_zero_same_coeffs.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/16,
                                             /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    res_zero_same_coeffs.zero_grad();
    res_zero_same_coeffs.step(); // advances step to 1 so residual_strength() == 1.0 with zero residual table
    ASSERT_GT(res_zero_same_coeffs.residual_strength(), 0.9f);
    res_zero_same_coeffs.set_coefficient_values(bg.coefficient_values());
    Tensor res_zero_out, res_full_out, res_skip_out;
    res_zero_same_coeffs.render(*cam, res_zero_out);
    bg.render(*cam, res_full_out);
    bg.render(*cam, res_skip_out, &skip_only);
    const auto res_zero_px = res_zero_out.cpu().to_vector();
    const auto res_full_px = res_full_out.cpu().to_vector();
    float max_res_delta = 0.0f;
    for (size_t i = 0; i < res_full_px.size(); ++i)
        max_res_delta = std::max(max_res_delta, std::abs(res_full_px[i] - res_zero_px[i]));
    EXPECT_GT(max_res_delta, 1e-4f);
    assert_bit_exact_skip(res_full_px, res_skip_out.cpu().to_vector());

    // 4. Rolling-shutter fisheye camera + active residual map + skip_outside_circle.
    cam->set_rolling_shutter(lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM,
                             /*omega_dt=*/{0.05f, -0.18f, 0.08f},
                             /*vel_dt=*/{0.02f, -0.01f, 0.03f});
    ASSERT_TRUE(cam->has_rolling_shutter());
    Tensor rs_full_out, rs_skip_out;
    bg.render(*cam, rs_full_out);
    bg.render(*cam, rs_skip_out, &skip_only);
    const auto rs_full_px = rs_full_out.cpu().to_vector();
    float max_rs_delta = 0.0f;
    for (size_t i = 0; i < rs_full_px.size(); ++i)
        max_rs_delta = std::max(max_rs_delta, std::abs(rs_full_px[i] - res_full_px[i]));
    EXPECT_GT(max_rs_delta, 1e-4f);
    assert_bit_exact_skip(rs_full_px, rs_skip_out.cpu().to_vector());
}

TEST(BackgroundShTest, ComputeFisheyeSkyboxSkipCircleAccountsForMarginAndCalibration) {
    using lfs::training::compute_fisheye_skybox_skip_circle;
    const std::array<float, 3> guard{0.5f, 0.5f, 0.48f};

    // Uncalibrated 512x512 adds the exact +9 px SSIM/rounding margin.
    const auto uncal = compute_fisheye_skybox_skip_circle(
        guard, /*render_w=*/512, /*render_h=*/512, /*calibration_active=*/false,
        /*solver_reach_frac=*/0.0f, /*loaded_displacement_px=*/0.0f);
    ASSERT_TRUE(uncal.has_value());
    EXPECT_FLOAT_EQ((*uncal)[0], 0.5f);
    EXPECT_FLOAT_EQ((*uncal)[1], 0.5f);
    EXPECT_NEAR((*uncal)[2], (0.48f * 512.0f + 9.0f) / 512.0f, 1e-6f);

    // Solver-dominant shared reach (0.0030 * 512 = 1.536 px) + 9 px margin.
    const auto shared_solver = compute_fisheye_skybox_skip_circle(
        guard, 512, 512, /*calibration_active=*/true,
        /*solver_reach_frac=*/0.0030f, /*loaded_displacement_px=*/0.0f);
    ASSERT_TRUE(shared_solver.has_value());
    EXPECT_NEAR((*shared_solver)[2], (0.48f * 512.0f + 0.0030f * 512.0f + 9.0f) / 512.0f, 1e-6f);
    EXPECT_GT((*shared_solver)[2], (*uncal)[2]);

    // Solver-dominant per-frame reach (0.05 * 512 = 25.6 px) + 9 px margin.
    const auto per_frame_solver = compute_fisheye_skybox_skip_circle(
        guard, 512, 512, /*calibration_active=*/true,
        /*solver_reach_frac=*/0.05f, /*loaded_displacement_px=*/0.0f);
    ASSERT_TRUE(per_frame_solver.has_value());
    EXPECT_NEAR((*per_frame_solver)[2], (0.48f * 512.0f + 0.05f * 512.0f + 9.0f) / 512.0f, 1e-6f);
    EXPECT_GT((*per_frame_solver)[2], (*shared_solver)[2]);

    // Loaded-dominant displacement (15 px > shared 1.536 px) + 9 px margin.
    const auto loaded = compute_fisheye_skybox_skip_circle(
        guard, 512, 512, /*calibration_active=*/true,
        /*solver_reach_frac=*/0.0030f, /*loaded_displacement_px=*/15.0f);
    ASSERT_TRUE(loaded.has_value());
    EXPECT_NEAR((*loaded)[2], (0.48f * 512.0f + 15.0f + 9.0f) / 512.0f, 1e-6f);
    EXPECT_GT((*loaded)[2], (*shared_solver)[2]);

    // Non-finite or negative loaded displacement / reach disables skipping conservatively.
    EXPECT_FALSE(compute_fisheye_skybox_skip_circle(
                     guard, 512, 512, true, 0.0030f, std::numeric_limits<float>::infinity())
                     .has_value());
    EXPECT_FALSE(compute_fisheye_skybox_skip_circle(
                     guard, 512, 512, true, std::numeric_limits<float>::quiet_NaN(), 0.0f)
                     .has_value());
    EXPECT_FALSE(compute_fisheye_skybox_skip_circle(
                     guard, 512, 512, true, 0.0030f, -1.0f)
                     .has_value());

    // Guard + margin reaching all corners leaves nothing to skip and returns nullopt.
    EXPECT_FALSE(compute_fisheye_skybox_skip_circle(
                     {0.5f, 0.5f, 0.70f}, 512, 512, false, 0.0f, 0.0f)
                     .has_value());
}

TEST(BackgroundShTest, CompleteSpherePreservesHighElevationCloudContrastAndSmoothNadir) {
    // Regression test for #4816: calibrated OPENCV_FISHEYE taking the unified SfM 1024x512
    // complete-sphere path must preserve high-elevation cloud contrast (no screened-diffusion
    // blur / consensus crush / missing cos(el) scaling), learn through explicit sky_fg_bwd_mask
    // when alpha < 0.65, match baked snapshots, and keep unobserved nadir smoothly neutral.
    constexpr int W = 512;
    constexpr int H = 384;
    // Camera looking straight up toward zenith (-Y in world coordinates: camera +Z = (0, -1, 0)).
    const std::array<float, 9> r_up = {
        1.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0.0f,
        -1.0f,
        0.0f,
    };
    const auto make_fisheye = [&](int uid) {
        return std::make_shared<Camera>(
            Tensor::from_vector(std::vector<float>(r_up.begin(), r_up.end()), {3, 3}, Device::CPU),
            Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 0.0f}, {3}, Device::CPU),
            180.0f, 180.0f, 0.5f * W, 0.5f * H,
            Tensor::from_vector(std::vector<float>{-0.05f, 0.01f, 0.0f, 0.0f}, {4}, Device::CPU),
            Tensor{}, CameraModelType::FISHEYE, "fisheye_sky_" + std::to_string(uid),
            std::filesystem::path{}, std::filesystem::path{}, W, H, uid);
    };
    const auto cam = make_fisheye(0);
    const std::vector<std::shared_ptr<Camera>> cams{
        cam, make_fisheye(1), make_fisheye(2), make_fisheye(3)};

    BackgroundSH sky(3);
    sky.set_gut_lens_domain(false);
    sky.initialize_neutral_learnable({0.5f, 0.65f, 0.85f});
    // Lower-hemisphere SfM support -> has_sfm_support() == true, enclosed == false.
    const auto pts = make_spherical_sfm_support(sky.up_axis(), /*zenith=*/false, /*frac=*/0.0);
    sky.set_sfm_support(cams, Tensor::from_vector(pts, {pts.size() / 3, 3}, Device::CUDA), /*refinement_horizon=*/20);
    ASSERT_TRUE(sky.has_sfm_support());
    ASSERT_FALSE(sky.is_sfm_enclosed());

    sky.enable_residual_map(/*use_prior_gate=*/false, /*width=*/1024, /*height=*/512,
                            /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    ASSERT_TRUE(sky.has_residual_map());

    // Build ground-truth cloudy upper sky directly in camera pixel space via calibrated fisheye rays.
    const auto cam_view = lfs::training::background_ray_camera(*cam, /*gut_lens_domain=*/false);
    std::vector<float> gt_chw(static_cast<size_t>(3 * H * W), 0.0f);
    std::vector<uint8_t> valid_high(static_cast<size_t>(H * W), 0u);
    std::vector<uint8_t> fg_bwd_open(static_cast<size_t>(H * W), 255u);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y * W + x);
            float local[3];
            if (!lfs::training::kernels::calibrated_camera_ray(cam_view, x, y, local))
                continue;
            // world_dir = R^T * local (r_up is row-major w2c).
            const float wx = r_up[0] * local[0] + r_up[3] * local[1] + r_up[6] * local[2];
            const float wy = r_up[1] * local[0] + r_up[4] * local[1] + r_up[7] * local[2];
            const float wz = r_up[2] * local[0] + r_up[5] * local[1] + r_up[8] * local[2];
            const float inv_n = 1.0f / std::max(std::sqrt(wx * wx + wy * wy + wz * wz), 1e-12f);
            const float dx = wx * inv_n, dy = wy * inv_n, dz = wz * inv_n;
            const float sin_el = -dy; // up_axis = (0, -1, 0)
            if (sin_el <= 0.10f)
                continue;
            // Multi-scale ~6 deg and ~3 deg clouds over Rayleigh blue sky.
            const float c1 = std::sin(36.0f * dx + 0.4f) * std::cos(36.0f * dz - 0.7f);
            const float c2 = std::cos(72.0f * dx - 1.1f) * std::sin(72.0f * dz + 0.3f);
            const float cloud = std::clamp(0.45f + 0.35f * c1 + 0.20f * c2, 0.0f, 1.0f);
            const float base_r = 0.34f + 0.12f * (1.0f - sin_el);
            const float base_g = 0.54f + 0.12f * (1.0f - sin_el);
            const float base_b = 0.84f + 0.05f * (1.0f - sin_el);
            const float mix = 0.65f * cloud;
            gt_chw[idx] = base_r * (1.0f - mix) + 0.94f * mix;
            gt_chw[static_cast<size_t>(H * W) + idx] = base_g * (1.0f - mix) + 0.94f * mix;
            gt_chw[static_cast<size_t>(2 * H * W) + idx] = base_b * (1.0f - mix) + 0.95f * mix;
            fg_bwd_open[idx] = 0u;
            if (sin_el >= 0.707f && sin_el <= 0.996f) // 45..85 deg elevation
                valid_high[idx] = 1u;
        }
    }

    const Tensor gt_gpu = Tensor::from_vector(gt_chw, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    auto fg_bwd_cpu = Tensor::empty({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CPU, DataType::UInt8);
    std::memcpy(fg_bwd_cpu.ptr<uint8_t>(), fg_bwd_open.data(), fg_bwd_open.size());
    const Tensor fg_bwd_gpu = fg_bwd_cpu.cuda();
    const Tensor alpha_translucent = Tensor::full({1, static_cast<size_t>(H), static_cast<size_t>(W)}, 0.25f, Device::CUDA);
    const Tensor alpha_clear = Tensor::zeros({1, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    BackgroundSHMask bwd_mask;
    bwd_mask.sky_fg_bwd_mask = fg_bwd_gpu;

    // 1) Train past bootstrap (so refinement_weight() > 0 engages consensus) and across multiple
    //    complete_sphere() refreshes, including translucent alpha = 0.25 on early steps.
    //    End on a multiple of 16 steps so complete_sphere() has just synchronized nadir with SH3.
    const float inv_3n = 1.0f / static_cast<float>(3 * H * W);
    Tensor pred;
    for (int iter = 0; iter < 192; ++iter) {
        sky.render(*cam, pred);
        const Tensor diff = pred - gt_gpu;
        const Tensor grad = (diff / (diff.abs() + 0.01f)) * (0.8f * inv_3n);
        sky.zero_grad();
        sky.backward(*cam, grad, iter < 40 ? alpha_translucent : alpha_clear, &bwd_mask);
        sky.step();
    }
    EXPECT_GT(sky.refinement_weight(), 0.8f);

    // 2) Verify high-elevation cloud fidelity (PSNR & contrast kept) in render().
    sky.render(*cam, pred);
    const auto pred_cpu = pred.cpu().to_vector();
    double sse = 0.0, sum_gt = 0.0, sum_gt2 = 0.0, sum_pr = 0.0, sum_pr2 = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < static_cast<size_t>(H * W); ++i) {
        if (!valid_high[i])
            continue;
        for (int c = 0; c < 3; ++c) {
            const double g = gt_chw[static_cast<size_t>(c) * H * W + i];
            const double p = pred_cpu[static_cast<size_t>(c) * H * W + i];
            const double d = p - g;
            sse += d * d;
            sum_gt += g;
            sum_gt2 += g * g;
            sum_pr += p;
            sum_pr2 += p * p;
            ++count;
        }
    }
    ASSERT_GT(count, 10000u);
    const double mse = sse / static_cast<double>(count);
    const double psnr = -10.0 * std::log10(std::max(mse, 1e-12));
    const double var_gt = sum_gt2 / static_cast<double>(count) - std::pow(sum_gt / static_cast<double>(count), 2);
    const double var_pr = sum_pr2 / static_cast<double>(count) - std::pow(sum_pr / static_cast<double>(count), 2);
    const double contrast_kept = std::sqrt(std::max(var_pr, 0.0) / std::max(var_gt, 1e-12));
    EXPECT_GT(psnr, 34.0) << "high-elevation clouds washed out (mse=" << mse << ")";
    EXPECT_GT(contrast_kept, 0.90) << "high-elevation cloud contrast degraded";

    // 3) Baked snapshot matches render() exactly, zenith is azimuth-invariant, and unobserved
    //    nadir remains smoothly anchored neutral.
    lfs::core::SkyboxSHSnapshot snap;
    snap.degree = sky.degree();
    const auto coeffs_vec = sky.coefficient_values();
    ASSERT_EQ(coeffs_vec.size(), snap.coeffs.size());
    std::copy(coeffs_vec.begin(), coeffs_vec.end(), snap.coeffs.begin());
    sky.bake_residual_to_snapshot(snap);
    ASSERT_TRUE(snap.has_residual());
    const auto z0 = lfs::core::eval_skybox_sh_rgb(snap, 1e-4f, -1.0f, 0.0f);
    const auto z1 = lfs::core::eval_skybox_sh_rgb(snap, -1e-4f, -1.0f, 0.0f);
    const auto z2 = lfs::core::eval_skybox_sh_rgb(snap, 0.0f, -1.0f, 1e-4f);
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(z0[c], z1[c], 2e-3f);
        EXPECT_NEAR(z0[c], z2[c], 2e-3f);
    }
    const auto nadir = lfs::core::eval_skybox_sh_rgb(snap, 0.0f, 1.0f, 0.0f);
    EXPECT_NEAR(nadir[0], nadir[1], 1e-3f);
    EXPECT_NEAR(nadir[1], nadir[2], 1e-3f);
    EXPECT_GT(nadir[0], 0.19f);
    EXPECT_LT(nadir[0], 0.56f);
}
