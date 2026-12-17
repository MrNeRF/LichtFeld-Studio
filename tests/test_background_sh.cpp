/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "training/components/background_sh.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/background_sh_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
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

    constexpr int W = 48, H = 48;
    const auto R_horiz = look_at_w2c(glm::dvec3(0.0, -1.0, 0.0), glm::dvec3(0.0, -1.0, 5.0));
    std::array<float, 9> r_f{};
    for (int i = 0; i < 9; ++i)
        r_f[i] = static_cast<float>(R_horiz[i]);
    // Use narrower vertical FOV (fy=60) so y=0..20 spans el_sin in [0.06, 0.37], well inside
    // make_outdoor_views' parallax-verified sky band [0.08, 0.40].
    auto rot_t = Tensor::from_vector(std::vector<float>(r_f.begin(), r_f.end()), {3, 3}, Device::CPU);
    auto t_t = Tensor::from_vector(std::vector<float>{0.0f, 1.0f, 0.0f}, {3}, Device::CPU);
    const auto cam = std::make_unique<Camera>(rot_t, t_t, 60.0f, 60.0f, W * 0.5f, H * 0.5f, Tensor{}, Tensor{},
                                              CameraModelType::PINHOLE, "sfm_mask", std::filesystem::path{},
                                              std::filesystem::path{}, W, H, 0);

    // Construct synthetic photo:
    // - Top rows (y < 16): smooth bright sky matching outdoor prior (0.78, 0.84, 0.92)
    // - Middle band (16 <= y < 32): dark textured mountain ridge (16 rows so consec_fg >= 16 triggers)
    // - Lower band (32 <= y < H): bright white valley cloud sea (0.90, 0.90, 0.92) BELOW the mountain!
    //   seal_below_mountains_column_kernel MUST seal the valley cloud sea as FG (-1.0f), never OPEN_SKY (-2.0f).
    std::vector<float> photo_f(static_cast<size_t>(3 * H * W));
    std::vector<uint8_t> photo_u8(static_cast<size_t>(3 * H * W));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float r, g, b;
            if (y < 16) {
                r = 0.78f;
                g = 0.84f;
                b = 0.92f;
            } else if (y < 32) {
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
            if (y >= 4 && y <= 11 && x >= 6 && x < W - 6 && sd_u8[idx] < -1.5f)
                ++sky_carve_top;
            if (y >= 36 && y < H - 4 && x >= 6 && x < W - 6) {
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

    // 6) Non-direct (fg_bwd_mask = 255) pixels never accumulate sky_cnt even if seal_depth == -2.
    const auto fg_bwd_blocked = Tensor::full({H, W}, static_cast<uint8_t>(255), Device::CUDA, DataType::UInt8);
    EXPECT_TRUE(sky.accumulate_sfm_sky_evidence(means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t,
                                                alpha_opaque, depth_front, vis, sky_c, fg_c, fg_bwd_blocked));
    EXPECT_EQ(sky_c.cpu().to_vector()[0], 1); // still 1, not incremented on propagated/blocked mask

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
        sky.accumulate_sfm_sky_evidence(
            means, op, *cam, sky_rgb, sky_rgb, sky_rgb, sd_sky, empty_t, alpha_clear, depth_far,
            vis_evid, sky_evid, fg_evid, fg_bwd);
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
    auto scratch = Tensor::zeros({static_cast<size_t>(9 * cols * rows)}, Device::CUDA, DataType::Float32);
    auto raw = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto clear = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto seal = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto blocked = Tensor::zeros({H, W}, Device::CUDA, DataType::UInt8);
    auto labels = Tensor::zeros({H, W}, Device::CUDA, DataType::Float32);

    bsh_kernels::launch_sfm_ray_labels(
        cam, make_float3(0.0f, -1.0f, 0.0f), pts_t.ptr<float>(), static_cast<int>(points.size() / 3),
        /*enclosed=*/false, scratch.ptr<float>(), photo_t.ptr<float>(), raw.ptr<uint8_t>(), clear.ptr<uint8_t>(),
        seal.ptr<uint8_t>(), blocked.ptr<uint8_t>(), labels.ptr<float>(), nullptr, /*refine=*/true);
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
    // Keep one dummy point behind camera so project_support runs cleanly with zero hits.
    auto dummy_pt = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, -10.0f}, {1, 3}, Device::CUDA);
    bsh_kernels::launch_sfm_ray_labels(
        cam, make_float3(0.0f, -1.0f, 0.0f), dummy_pt.ptr<float>(), 1,
        /*enclosed=*/false, scratch.ptr<float>(), photo2_t.ptr<float>(), raw.ptr<uint8_t>(), clear.ptr<uint8_t>(),
        seal.ptr<uint8_t>(), blocked.ptr<uint8_t>(), labels.ptr<float>(), nullptr, /*refine=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto labels2_cpu = labels.cpu().to_vector();
    const auto blocked2_cpu = blocked.cpu().to_vector_uint8();
    const size_t corner_idx = static_cast<size_t>(28 * W + 60);
    EXPECT_GE(labels2_cpu[corner_idx], -1.5f);
    EXPECT_EQ(blocked2_cpu[corner_idx], 255u);
}
