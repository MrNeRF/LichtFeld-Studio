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
#include "training/kernels/parent_projection.cuh"
#include "training/rasterization/fast_rasterizer.hpp"

#include "gut_camera_model_cuda.hpp"

#include <algorithm>
#include <array>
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

namespace {

    struct SfmGeomTestRun {
        int cols = 0, rows = 0, scols = 0, srows = 0;
        int scols_ex = 0, off_x = 0, off_y = 0;
        Tensor geom_u32, flags, plane_z, scratch, seal, labels, blocked, gain;

        bool has_flag(int sx, int sy, uint8_t bit) const {
            return (flags.ptr<uint8_t>()[sy * scols + sx] & bit) != 0u;
        }
        uint32_t support_count(int sx, int sy) const {
            const int index = (sy + off_y) * scols_ex + sx + off_x;
            return static_cast<uint32_t>(geom_u32.ptr<int32_t>()[index]);
        }
        // Landmarks counted in the off-frame band above (top) or below the image, per support column.
        uint32_t edge_hits(bool top, int sx) const {
            const int extended = scols_ex * (srows + 2 * off_y);
            return static_cast<uint32_t>(geom_u32.ptr<int32_t>()[2 * extended + (top ? 0 : scols) + sx]);
        }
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
        const float prior_p_val = -1.0f,
        const float max_finite_depth = 0.0f,
        const std::vector<uint8_t>* validity = nullptr) {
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
        SfmGeomTestRun result;
        result.cols = static_cast<int>(cols);
        result.rows = static_cast<int>(rows);
        result.scols = static_cast<int>(scols);
        result.srows = static_cast<int>(srows);
        result.scols_ex = static_cast<int>(scols + 2 * ox);
        result.off_x = static_cast<int>(ox);
        result.off_y = static_cast<int>(oy);
        result.geom_u32 = u32.cpu();
        result.flags = flags.cpu();
        result.plane_z = plane.cpu();
        result.scratch = scratch.cpu();
        result.seal = seal.cpu();
        result.labels = labels.cpu();
        result.blocked = blocked.cpu();
        result.gain = gain.cpu();
        return result;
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
    //    carves foreground floaters (-2.0f) so roof corners never grow white spikes, while photo_gain[1] > 1.22
    //    keeps fg_bwd blocked (255) so blown-out white never bakes blotches into R_sky.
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

TEST(BackgroundShTest, SfmGeometryCapsSupportAtTheProducer) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    const auto cam = make_upward_geom_cam(w2c, 256, 256);
    const auto photo = make_patch_rgb_photo(256, 256, [](int, int) {
        return std::array<float, 3>{0.72f, 0.78f, 0.86f};
    });

    std::vector<float> distant;
    add_support_cell_pts(distant, cam, 8, 8, 40.0f);
    // A consumer-only cap leaves these two distant hits in sup_count and incorrectly sets direct support.
    const auto capped_distant = run_sfm_geom_labels(
        cam, distant, photo, {0.72f, 0.78f, 0.86f}, 1, true, nullptr, -1.0f, 10.0f);
    EXPECT_EQ(capped_distant.support_count(8, 8), 0u);
    EXPECT_FALSE(capped_distant.has_flag(8, 8, 1u));

    std::vector<float> mixed;
    add_support_cell_pts(mixed, cam, 8, 8, 5.0f, 1, 1);
    add_support_cell_pts(mixed, cam, 8, 8, 40.0f, 1, 1);
    const auto capped_mixed = run_sfm_geom_labels(
        cam, mixed, photo, {0.72f, 0.78f, 0.86f}, 1, true, nullptr, -1.0f, 10.0f);
    EXPECT_EQ(capped_mixed.support_count(8, 8), 1u);
    EXPECT_TRUE(capped_mixed.has_flag(8, 8, 1u));

    const auto uncapped_zero = run_sfm_geom_labels(
        cam, distant, photo, {0.72f, 0.78f, 0.86f}, 1, true, nullptr, -1.0f, 0.0f);
    const auto uncapped_negative = run_sfm_geom_labels(
        cam, distant, photo, {0.72f, 0.78f, 0.86f}, 1, true, nullptr, -1.0f, -1.0f);
    EXPECT_EQ(uncapped_zero.support_count(8, 8), 2u);
    EXPECT_EQ(uncapped_negative.support_count(8, 8), 2u);
    EXPECT_TRUE(uncapped_zero.has_flag(8, 8, 1u));
    EXPECT_TRUE(uncapped_negative.has_flag(8, 8, 1u));
}

namespace {

    // Level 256x256 view whose horizon (el = 0, world up = -y) is image row 132: support row 7 spans
    // about +4.4 to +0.9 degrees (cell centre +2.7, still seeded), support row 8 about +0.9 to -2.6.
    lfs::training::kernels::BackgroundShCamera make_horizon_geom_cam(const Tensor& w2c) {
        auto cam = make_upward_geom_cam(w2c, 256, 256);
        cam.cy = 132.0f;
        return cam;
    }

    // Landmarks at `distance` from the camera, elevation `el_deg` above the horizon, in image column `u`.
    void add_landmarks_at_elevation(std::vector<float>& pts, const lfs::training::kernels::BackgroundShCamera& cam,
                                    const float u, const float el_deg, const float distance, const int count = 2) {
        const double el = static_cast<double>(el_deg) * 3.14159265358979323846 / 180.0;
        const double a = (static_cast<double>(u) - cam.cx) / cam.fx;
        const double z = std::cos(el) * distance / std::sqrt(1.0 + a * a);
        const float point[3] = {static_cast<float>(a * z), static_cast<float>(-std::sin(el) * distance),
                                static_cast<float>(z)};
        for (int i = 0; i < count; ++i)
            pts.insert(pts.end(), point, point + 3);
    }

    // Overcast sky above row 128, hazy distant terrain below: 0.69 grey sits 13.8% RMS (relative cost
    // 0.0189) from the 0.8 sky seeds, inside the band between the 12% foreground and 15% neutral limits.
    std::vector<float> make_hazy_horizon_photo() {
        return make_patch_rgb_photo(256, 256, [](int, int y) {
            const float v = y < 128 ? 0.8f : 0.69f;
            return std::array<float, 3>{v, v, v};
        });
    }

    constexpr uint8_t kLandscapeFlag = 16u;
    constexpr float kLandscapeMaxFiniteDepth = 10.0f; // 8 r_cap
    constexpr float kLandscapeRCap = kLandscapeMaxFiniteDepth / 8.0f;

} // namespace

TEST(BackgroundShTest, SfmGeometryDistantLandscapeTightensForegroundWithoutSupportPlanesOrSkyBlocking) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    const auto cam = make_horizon_geom_cam(w2c);
    const auto photo = make_hazy_horizon_photo();
    const std::array<float, 3> dome{0.8f, 0.8f, 0.8f};

    // A ridge of landmark pairs at 20 r_cap, +2 degrees (support row 7, open sky in the photo) and
    // -1 degree (support row 8, hazy terrain), across support columns 4..11.
    std::vector<float> pts;
    for (int sx = 4; sx < 12; ++sx) {
        const float u = (static_cast<float>(sx) + 0.5f) * static_cast<float>(lfs::training::kernels::kSupportPatch);
        add_landmarks_at_elevation(pts, cam, u, 2.0f, 20.0f * kLandscapeRCap);
        add_landmarks_at_elevation(pts, cam, u, -1.0f, 20.0f * kLandscapeRCap);
    }
    const auto base = run_sfm_geom_labels(cam, {0.0f, 0.0f, -1.0f}, photo, dome, 1, true, nullptr, -1.0f,
                                          kLandscapeMaxFiniteDepth);
    const auto land = run_sfm_geom_labels(cam, pts, photo, dome, 1, true, nullptr, -1.0f,
                                          kLandscapeMaxFiniteDepth);

    for (int sy = 0; sy < land.srows; ++sy) {
        for (int sx = 0; sx < land.scols; ++sx) {
            const bool ridge = sx >= 4 && sx < 12 && (sy == 7 || sy == 8);
            EXPECT_EQ(land.has_flag(sx, sy, kLandscapeFlag), ridge) << "cell (" << sx << "," << sy << ")";
            EXPECT_FALSE(base.has_flag(sx, sy, kLandscapeFlag));
            // No direct support, overhead, finite interior, aperture or plane comes from distant landmarks.
            const int cell = sy * land.scols + sx;
            EXPECT_EQ(land.flags.ptr<uint8_t>()[cell] & ~kLandscapeFlag, base.flags.ptr<uint8_t>()[cell]);
            EXPECT_EQ(land.plane_z.ptr<float>()[cell], base.plane_z.ptr<float>()[cell]);
            EXPECT_EQ(land.support_count(sx, sy), 0u);
        }
    }

    const auto* land_lbl = land.labels.ptr<float>();
    const auto* base_lbl = base.labels.ptr<float>();
    // Hazy terrain under the ridge: neutral (0) without the landmarks, sealed foreground (-1) with them.
    for (int y = 130; y < 142; ++y) {
        for (int x = 4 * 16 + 2; x < 12 * 16 - 2; ++x) {
            const size_t idx = static_cast<size_t>(y * 256 + x);
            EXPECT_FLOAT_EQ(base_lbl[idx], 0.0f) << "(" << x << "," << y << ")";
            EXPECT_FLOAT_EQ(land_lbl[idx], -1.0f) << "(" << x << "," << y << ")";
        }
    }
    // Open sky over the ridge stays open: every sky pixel keeps its label, including carved open sky
    // inside the landscape cells of support row 7.
    int open_in_ridge = 0;
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 256; ++x) {
            const size_t idx = static_cast<size_t>(y * 256 + x);
            EXPECT_EQ(land_lbl[idx], base_lbl[idx]) << "(" << x << "," << y << ")";
            open_in_ridge += (y >= 112 && x >= 4 * 16 && x < 12 * 16 && land_lbl[idx] == -2.0f) ? 1 : 0;
        }
    }
    EXPECT_GT(open_in_ridge, 0);
}

TEST(BackgroundShTest, SfmGeometryLandscapeRejectsHighElevationFarOutliersAndSingletons) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    const auto cam = make_horizon_geom_cam(w2c);
    const auto photo = make_hazy_horizon_photo();
    const std::array<float, 3> dome{0.8f, 0.8f, 0.8f};
    const auto column = [](int sx) {
        return (static_cast<float>(sx) + 0.5f) * static_cast<float>(lfs::training::kernels::kSupportPatch);
    };

    std::vector<float> pts;
    // +7 degrees at 20 r_cap (support row 6): past +5 degrees the reach is back to max_finite_depth.
    for (int sx = 2; sx < 6; ++sx)
        add_landmarks_at_elevation(pts, cam, column(sx), 7.0f, 20.0f * kLandscapeRCap);
    // On the horizon at 40 r_cap (support row 8): beyond the 4x max_finite_depth = 32 r_cap bound.
    for (int sx = 7; sx < 11; ++sx)
        add_landmarks_at_elevation(pts, cam, column(sx), 0.0f, 40.0f * kLandscapeRCap);
    // One landmark per cell on the horizon at 20 r_cap: two are required.
    for (int sx = 12; sx < 15; ++sx)
        add_landmarks_at_elevation(pts, cam, column(sx), 0.0f, 20.0f * kLandscapeRCap, 1);

    const auto base = run_sfm_geom_labels(cam, {0.0f, 0.0f, -1.0f}, photo, dome, 1, true, nullptr, -1.0f,
                                          kLandscapeMaxFiniteDepth);
    const auto run = run_sfm_geom_labels(cam, pts, photo, dome, 1, true, nullptr, -1.0f,
                                         kLandscapeMaxFiniteDepth);
    for (int cell = 0; cell < run.scols * run.srows; ++cell)
        EXPECT_EQ(run.flags.ptr<uint8_t>()[cell], base.flags.ptr<uint8_t>()[cell]) << "cell " << cell;
    const auto* lbl = run.labels.ptr<float>();
    const auto* base_lbl = base.labels.ptr<float>();
    for (size_t i = 0; i < 256u * 256u; ++i)
        EXPECT_EQ(lbl[i], base_lbl[i]) << "pixel " << i;
}

TEST(BackgroundShTest, SfmGeometryLandscapeReachFollowsWorldElevation) {
    const auto photo = make_hazy_horizon_photo();
    const std::array<float, 3> dome{0.8f, 0.8f, 0.8f};
    const auto column = [](int sx) {
        return (static_cast<float>(sx) + 0.5f) * static_cast<float>(lfs::training::kernels::kSupportPatch);
    };

    // +4 degrees is mid transition band, where the reach eases from 4x to 1x max_finite_depth and is 20 r_cap:
    // 18 r_cap counts there and 22 r_cap does not, both in support row 7.
    {
        const Tensor w2c = Tensor::from_vector(
            std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
        const auto cam = make_horizon_geom_cam(w2c);
        std::vector<float> pts;
        for (const int sx : {6, 7})
            add_landmarks_at_elevation(pts, cam, column(sx), 4.0f, 18.0f * kLandscapeRCap);
        for (const int sx : {8, 9})
            add_landmarks_at_elevation(pts, cam, column(sx), 4.0f, 22.0f * kLandscapeRCap);
        const auto run = run_sfm_geom_labels(cam, pts, photo, dome, 1, true, nullptr, -1.0f,
                                             kLandscapeMaxFiniteDepth);
        for (int sy = 0; sy < run.srows; ++sy)
            for (int sx = 0; sx < run.scols; ++sx)
                EXPECT_EQ(run.has_flag(sx, sy, kLandscapeFlag), sy == 7 && (sx == 6 || sx == 7))
                    << "cell (" << sx << "," << sy << ")";
    }

    // Elevation is measured from the world horizon, not the optical axis. Pitched up 8 degrees and turned
    // 30 degrees, this camera sees landmarks at 20 r_cap and +2 degrees six degrees below its axis and counts them,
    // and those at +7 degrees one degree below it and does not.
    {
        constexpr double deg = 3.14159265358979323846 / 180.0;
        const double cp = std::cos(8.0 * deg), sp = std::sin(8.0 * deg);
        const double cy = std::cos(30.0 * deg), sy = std::sin(30.0 * deg);
        // Camera to world R_y(yaw) R_x(pitch) with world up -y; world to camera is its transpose.
        const double c2w[3][3] = {{cy, sy * sp, sy * cp}, {0.0, cp, -sp}, {-sy, cy * sp, cy * cp}};
        std::vector<float> rows(16, 0.0f);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                rows[4 * r + c] = static_cast<float>(c2w[c][r]);
        rows[15] = 1.0f;
        const Tensor w2c = Tensor::from_vector(rows, {4, 4}, Device::CUDA);
        const auto cam = make_horizon_geom_cam(w2c);
        std::vector<float> pts;
        std::vector<std::pair<int, int>> counted;
        const auto add = [&](const double el_deg, const double heading_deg) {
            const double el = el_deg * deg, heading = heading_deg * deg, d = 20.0 * kLandscapeRCap;
            const double world[3] = {d * std::sin(heading) * std::cos(el), -d * std::sin(el),
                                     d * std::cos(heading) * std::cos(el)};
            double local[3] = {};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    local[r] += c2w[c][r] * world[c];
            const double u = cam.fx * local[0] / local[2] + cam.cx, v = cam.fy * local[1] / local[2] + cam.cy;
            const double side = lfs::training::kernels::kSupportPatch;
            ASSERT_TRUE(u > side && u < 256.0 - side && v > side && v < 256.0 - side) << u << ',' << v;
            ASSERT_GT(std::min({std::fmod(u, side), side - std::fmod(u, side), std::fmod(v, side),
                                side - std::fmod(v, side)}),
                      0.5)
                << "landmark within half a pixel of a cell edge at " << u << ',' << v;
            for (int i = 0; i < 2; ++i)
                for (const double w : world)
                    pts.push_back(static_cast<float>(w));
            if (el_deg < 3.0)
                counted.emplace_back(static_cast<int>(u / side), static_cast<int>(v / side));
        };
        add(2.0, 24.0);
        add(2.0, 27.0);
        add(7.0, 33.0);
        add(7.0, 36.0);
        ASSERT_EQ(counted.size(), 2u);
        const auto run = run_sfm_geom_labels(cam, pts, photo, dome, 1, true, nullptr, -1.0f,
                                             kLandscapeMaxFiniteDepth);
        for (int row = 0; row < run.srows; ++row)
            for (int col = 0; col < run.scols; ++col)
                EXPECT_EQ(run.has_flag(col, row, kLandscapeFlag),
                          std::ranges::find(counted, std::pair{col, row}) != counted.end())
                    << "cell (" << col << "," << row << ")";
    }
}

TEST(BackgroundShTest, SfmGeometryOffFrameDistantLandmarksStayOutOfEdgeBins) {
    // The horizon of this level view lies 40 pixels above its top edge, inside the off-frame band whose
    // landmarks vote for a roofline. Distant landmarks there count neither as landscape nor in that band;
    // near landmarks beside them still do.
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    auto cam = make_horizon_geom_cam(w2c);
    cam.cy = -40.0f;
    const auto column = [](int sx) {
        return (static_cast<float>(sx) + 0.5f) * static_cast<float>(lfs::training::kernels::kSupportPatch);
    };
    std::vector<float> pts;
    for (int sx = 2; sx < 6; ++sx)
        add_landmarks_at_elevation(pts, cam, column(sx), 0.0f, 20.0f * kLandscapeRCap);
    for (int sx = 10; sx < 14; ++sx)
        add_landmarks_at_elevation(pts, cam, column(sx), 0.0f, 0.6f * kLandscapeMaxFiniteDepth);
    const auto run = run_sfm_geom_labels(cam, pts, make_hazy_horizon_photo(), {0.8f, 0.8f, 0.8f}, 1, true, nullptr,
                                         -1.0f, kLandscapeMaxFiniteDepth);
    for (int sx = 0; sx < run.scols; ++sx) {
        const uint32_t near = sx >= 10 && sx < 14 ? 2u : 0u;
        EXPECT_EQ(run.edge_hits(true, sx), near) << "column " << sx;
        EXPECT_EQ(run.edge_hits(false, sx), 0u) << "column " << sx;
        // v = -40 is support row -3 of the extended grid.
        EXPECT_EQ(run.support_count(sx, -3), near) << "column " << sx;
        for (int sy = 0; sy < run.srows; ++sy)
            EXPECT_FALSE(run.has_flag(sx, sy, kLandscapeFlag)) << "cell (" << sx << "," << sy << ")";
    }
}

TEST(BackgroundShTest, SfmGeometryZenithViewSkipsDirectionalOverheadScan) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    lfs::training::kernels::BackgroundShCamera cam{};
    cam.world_to_camera = w2c.ptr<float>();
    cam.fx = cam.fy = 256.0f;
    cam.cx = cam.cy = 128.0f;
    cam.width = cam.height = 256;
    cam.model = sky::kModelPinhole;

    std::vector<float> wall_points;
    const auto add_wall_cell = [&](const int sx, const int sy) {
        constexpr float depth = 10.0f;
        const float x_cam = ((static_cast<float>(sx) + 0.5f) * 16.0f - cam.cx) / cam.fx * depth;
        const float y_cam = ((static_cast<float>(sy) + 0.5f) * 16.0f - cam.cy) / cam.fy * depth;
        for (int i = 0; i < 2; ++i)
            wall_points.insert(wall_points.end(), {x_cam, -depth, y_cam});
    };
    add_wall_cell(7, 2);
    add_wall_cell(8, 2);
    const auto photo = make_patch_rgb_photo(256, 256, [](int, int) {
        return std::array<float, 3>{0.50f, 0.68f, 0.92f};
    });
    const auto run = run_sfm_geom_labels(cam, wall_points, photo, {0.50f, 0.68f, 0.92f});

    // The old zero-difference fallback scanned top-down and marked the central zenith beneath this wall row.
    EXPECT_TRUE(run.has_flag(7, 2, 1u));
    EXPECT_TRUE(run.has_flag(8, 2, 1u));
    for (int sy = 6; sy <= 10; ++sy)
        for (int sx = 6; sx <= 10; ++sx)
            EXPECT_FALSE(run.has_flag(sx, sy, 2u)) << "open zenith marked overhead at (" << sx << "," << sy << ")";
}

TEST(BackgroundShTest, SfmGeometryValidityExcludesIgnoredPhotoContent) {
    const Tensor w2c = Tensor::from_vector(
        std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA);
    const auto cam = make_upward_geom_cam(w2c, 256, 256);
    std::vector<uint8_t> valid(256u * 256u, 255u);
    for (int y = 96; y < 160; ++y)
        for (int x = 96; x < 160; ++x)
            valid[static_cast<size_t>(y * 256 + x)] = 0u;

    const auto photo_a = make_patch_rgb_photo(256, 256, [](int x, int y) {
        return (x >= 96 && x < 160 && y >= 96 && y < 160)
                   ? std::array<float, 3>{1.0f, 0.0f, 0.0f}
                   : std::array<float, 3>{0.42f, 0.62f, 0.90f};
    });
    const auto photo_b = make_patch_rgb_photo(256, 256, [](int x, int y) {
        return (x >= 96 && x < 160 && y >= 96 && y < 160)
                   ? std::array<float, 3>{0.0f, 0.0f, 0.0f}
                   : std::array<float, 3>{0.42f, 0.62f, 0.90f};
    });
    const std::vector<float> behind_camera{0.0f, 0.0f, -1.0f};
    const auto masked_a = run_sfm_geom_labels(
        cam, behind_camera, photo_a, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f, 0.0f, &valid);
    const auto masked_b = run_sfm_geom_labels(
        cam, behind_camera, photo_b, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f, 0.0f, &valid);

    // Any ignored RGB read changes at least patch statistics, gain calibration, or crossing evidence here.
    const auto expect_bitwise_equal = [](const Tensor& lhs, const Tensor& rhs, const char* name) {
        if (lhs.bytes() != rhs.bytes()) {
            ADD_FAILURE() << name << " byte sizes differ";
            return;
        }
        EXPECT_EQ(std::memcmp(lhs.data_ptr(), rhs.data_ptr(), lhs.bytes()), 0) << name;
    };
    expect_bitwise_equal(masked_a.scratch, masked_b.scratch, "scratch");
    expect_bitwise_equal(masked_a.seal, masked_b.seal, "seal");
    expect_bitwise_equal(masked_a.blocked, masked_b.blocked, "blocked");
    expect_bitwise_equal(masked_a.labels, masked_b.labels, "labels");
    expect_bitwise_equal(masked_a.gain, masked_b.gain, "gain");

    const auto* seal = masked_a.seal.ptr<uint8_t>();
    const auto* blocked = masked_a.blocked.ptr<uint8_t>();
    const auto* labels = masked_a.labels.ptr<float>();
    int invalid_output_errors = 0;
    for (int y = 96; y < 160; ++y) {
        for (int x = 96; x < 160; ++x) {
            const size_t idx = static_cast<size_t>(y * 256 + x);
            invalid_output_errors += seal[idx] != 0u || blocked[idx] != 255u || labels[idx] != 0.0f ? 1 : 0;
        }
    }
    EXPECT_EQ(invalid_output_errors, 0);
    const size_t boundary_idx = static_cast<size_t>(94 * 256 + 128);
    EXPECT_EQ(seal[boundary_idx], 0u);
    EXPECT_EQ(blocked[boundary_idx], 255u);
    EXPECT_FLOAT_EQ(labels[boundary_idx], 0.0f);

    std::vector<uint8_t> all_valid(256u * 256u, 255u);
    const auto null_mask = run_sfm_geom_labels(
        cam, behind_camera, photo_a, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f);
    const auto explicit_all_valid = run_sfm_geom_labels(
        cam, behind_camera, photo_a, {0.42f, 0.62f, 0.90f}, 1, true, nullptr, 0.5f, 0.0f, &all_valid);
    expect_bitwise_equal(null_mask.scratch, explicit_all_valid.scratch, "all-valid scratch");
    expect_bitwise_equal(null_mask.seal, explicit_all_valid.seal, "all-valid seal");
    expect_bitwise_equal(null_mask.blocked, explicit_all_valid.blocked, "all-valid blocked");
    expect_bitwise_equal(null_mask.labels, explicit_all_valid.labels, "all-valid labels");
    expect_bitwise_equal(null_mask.gain, explicit_all_valid.gain, "all-valid gain");
}

namespace {

    std::shared_ptr<Camera> make_sfm_support_camera(const int uid) {
        return std::make_shared<Camera>(
            Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU),
            Tensor::zeros({3}, Device::CPU), 48.0f, 48.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
            CameraModelType::PINHOLE, "support_" + std::to_string(uid), std::filesystem::path{},
            std::filesystem::path{}, 64, 64, uid);
    }

    std::vector<float> make_spherical_sfm_support(const std::array<float, 3>& up_axis,
                                                  const bool include_zenith,
                                                  const double zenith_fraction = 1.0) {
        const glm::dvec3 u = glm::normalize(glm::dvec3(up_axis[0], up_axis[1], up_axis[2]));
        const glm::dvec3 reference = std::abs(u.y) < 0.9 ? glm::dvec3(0.0, 1.0, 0.0)
                                                         : glm::dvec3(1.0, 0.0, 0.0);
        const glm::dvec3 e1 = glm::normalize(glm::cross(reference, u));
        const glm::dvec3 e2 = glm::cross(u, e1);
        constexpr int kAzBins = 64;
        constexpr int kSinBins = 32;
        constexpr int kZenithRows = 4;
        const int zenith_az_limit = include_zenith
                                        ? std::clamp(static_cast<int>(std::lround(zenith_fraction * kAzBins)), 0, kAzBins)
                                        : 0;
        std::vector<float> points;
        points.reserve(static_cast<size_t>(kAzBins * kSinBins * 2 * 3));
        for (int y = 0; y < kSinBins; ++y) {
            const bool is_zenith = y >= kSinBins - kZenithRows;
            if (is_zenith && zenith_az_limit == 0)
                continue;
            const double sin_el = -1.0 + 2.0 * (static_cast<double>(y) + 0.5) / kSinBins;
            const double cos_el = std::sqrt(1.0 - sin_el * sin_el);
            for (int x = 0; x < kAzBins; ++x) {
                if (is_zenith && x >= zenith_az_limit)
                    continue;
                const double az = 2.0 * kPi * (static_cast<double>(x) + 0.5) / kAzBins - kPi;
                const glm::dvec3 direction =
                    cos_el * std::cos(az) * e1 + cos_el * std::sin(az) * e2 + sin_el * u;
                for (int copy = 0; copy < 2; ++copy) {
                    const double radius = 5.0 + copy;
                    points.push_back(static_cast<float>(radius * direction.x));
                    points.push_back(static_cast<float>(radius * direction.y));
                    points.push_back(static_cast<float>(radius * direction.z));
                }
            }
        }
        return points;
    }

} // namespace

TEST(BackgroundShTest, SplitFacesUseHorizonAwareBootstrapForRefinementRamp) {
    constexpr int kPhotographs = 6;
    constexpr int kFaces = 5;
    std::vector<std::shared_ptr<Camera>> cameras;
    cameras.reserve(kPhotographs * kFaces);
    int view_uid = 100;
    for (int photograph = 0; photograph < kPhotographs; ++photograph) {
        const auto source = make_sfm_support_camera(photograph);
        for (int face = 0; face < kFaces; ++face) {
            lfs::core::UndistortParams params{};
            params.src_fx = params.src_fy = params.dst_fx = params.dst_fy = 48.0f;
            params.src_cx = params.src_cy = params.dst_cx = params.dst_cy = 32.0f;
            params.src_width = params.src_height = params.dst_width = params.dst_height = 64;
            params.model_type = CameraModelType::PINHOLE;
            params.view = true;
            cameras.push_back(source->make_pinhole_view(
                params, view_uid++, "face_" + std::to_string(photograph) + "_" + std::to_string(face)));
        }
    }

    // Small split scene (2 * faces <= horizon): bootstrap waits one full pass over all faces.
    BackgroundSH small_bg(3);
    const auto points = make_spherical_sfm_support(small_bg.up_axis(), /*include_zenith=*/false);
    const auto points_gpu = Tensor::from_vector(points, {points.size() / 3, 3}, Device::CUDA);
    small_bg.set_sfm_support(cameras, points_gpu, /*refinement_horizon=*/100);
    ASSERT_TRUE(small_bg.has_sfm_support());
    ASSERT_FALSE(small_bg.is_sfm_enclosed());
    small_bg.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/32,
                                 /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    for (int step = 0; step < 2 * kPhotographs; ++step) {
        small_bg.zero_grad();
        small_bg.step();
    }
    EXPECT_FLOAT_EQ(small_bg.refinement_weight(), 0.0f);
    for (int step = 2 * kPhotographs; step < 2 * kPhotographs * kFaces; ++step) {
        small_bg.zero_grad();
        small_bg.step();
    }
    EXPECT_FLOAT_EQ(small_bg.refinement_weight(), 0.5f);

    // Large split scene (2 * faces > horizon): bootstrap caps at min(photographs, horizon / 2).
    BackgroundSH large_bg(3);
    large_bg.set_sfm_support(cameras, points_gpu, /*refinement_horizon=*/24);
    ASSERT_TRUE(large_bg.has_sfm_support());
    large_bg.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/32,
                                 /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    for (int step = 0; step < 2 * kPhotographs; ++step) {
        large_bg.zero_grad();
        large_bg.step();
    }
    EXPECT_FLOAT_EQ(large_bg.refinement_weight(), 0.5f);

    // Extreme horizon (2 * photographs > horizon): bootstrap caps at horizon / 2 so refinement still engages.
    BackgroundSH short_bg(3);
    short_bg.set_sfm_support(cameras, points_gpu, /*refinement_horizon=*/8);
    ASSERT_TRUE(short_bg.has_sfm_support());
    short_bg.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/32,
                                 /*warmup_start_step=*/0, /*warmup_ramp_steps=*/1);
    for (int step = 0; step < 8; ++step) {
        short_bg.zero_grad();
        short_bg.step();
    }
    EXPECT_FLOAT_EQ(short_bg.refinement_weight(), 0.5f);

    // Live refinement-horizon edit must match a fresh initialization / resume with the updated horizon.
    small_bg.update_sfm_refinement_horizon(24);
    EXPECT_FLOAT_EQ(small_bg.refinement_weight(), 1.0f - static_cast<float>(kPhotographs) / static_cast<float>(2 * kPhotographs * kFaces));
}

TEST(BackgroundShTest, ZenithCoverageDistinguishesCourtyardRoomAndAcceptedSkyPrior) {
    const std::vector<std::shared_ptr<Camera>> cameras{make_sfm_support_camera(0)};

    BackgroundSH courtyard(3);
    const auto courtyard_points = make_spherical_sfm_support(courtyard.up_axis(), /*include_zenith=*/false);
    courtyard.set_sfm_support(
        cameras, Tensor::from_vector(courtyard_points, {courtyard_points.size() / 3, 3}, Device::CUDA));
    ASSERT_TRUE(courtyard.has_sfm_support());
    EXPECT_FALSE(courtyard.is_sfm_enclosed());

    BackgroundSH room(3);
    const auto room_points = make_spherical_sfm_support(room.up_axis(), /*include_zenith=*/true);
    room.set_sfm_support(
        cameras, Tensor::from_vector(room_points, {room_points.size() / 3, 3}, Device::CUDA));
    ASSERT_TRUE(room.has_sfm_support());
    EXPECT_TRUE(room.is_sfm_enclosed());

    // Partial zenith cover boundary (> 25%): sparse overhang stays open, roofed tunnel stays enclosed.
    BackgroundSH sparse_zenith(3);
    const auto sparse_pts = make_spherical_sfm_support(sparse_zenith.up_axis(), /*include_zenith=*/true, 0.15);
    sparse_zenith.set_sfm_support(
        cameras, Tensor::from_vector(sparse_pts, {sparse_pts.size() / 3, 3}, Device::CUDA));
    ASSERT_TRUE(sparse_zenith.has_sfm_support());
    EXPECT_FALSE(sparse_zenith.is_sfm_enclosed());

    BackgroundSH tunnel_zenith(3);
    const auto tunnel_pts = make_spherical_sfm_support(tunnel_zenith.up_axis(), /*include_zenith=*/true, 0.38);
    tunnel_zenith.set_sfm_support(
        cameras, Tensor::from_vector(tunnel_pts, {tunnel_pts.size() / 3, 3}, Device::CUDA));
    ASSERT_TRUE(tunnel_zenith.has_sfm_support());
    EXPECT_TRUE(tunnel_zenith.is_sfm_enclosed());

    BackgroundSH prior_veto(3);
    const auto summary = prior_veto.fit_parallax_prior_from_views(make_outdoor_views(24, 48, 36));
    ASSERT_FALSE(summary.closed_scene);
    ASSERT_TRUE(prior_veto.has_sky_prior());
    const auto prior_points = make_spherical_sfm_support(prior_veto.up_axis(), /*include_zenith=*/true);
    prior_veto.set_sfm_support(
        cameras, Tensor::from_vector(prior_points, {prior_points.size() / 3, 3}, Device::CUDA));
    ASSERT_TRUE(prior_veto.has_sfm_support());

    // Hemisphere-only enclosure would accept both the courtyard and the prior-backed capture.
    EXPECT_FALSE(prior_veto.is_sfm_enclosed());
}

TEST(BackgroundShTest, PruningBelowMinimumClearsSfmSupport) {
    const std::vector<std::shared_ptr<Camera>> cameras{make_sfm_support_camera(0)};
    BackgroundSH sky_bg(3);
    const auto points = make_spherical_sfm_support(sky_bg.up_axis(), /*include_zenith=*/true);
    sky_bg.set_sfm_support(
        cameras, Tensor::from_vector(points, {points.size() / 3, 3}, Device::CUDA));
    ASSERT_TRUE(sky_bg.has_sfm_support());
    ASSERT_TRUE(sky_bg.is_sfm_enclosed());

    const size_t point_count = points.size() / 3;
    std::vector<float> opacity(point_count, -10.0f);
    std::fill_n(opacity.begin(), 1024, 0.0f);
    sky_bg.prune_sfm_support_by_opacity(
        Tensor::from_vector(opacity, {point_count, 1}, Device::CUDA), &cameras);

    // Retaining stale support here would keep both public predicates true.
    EXPECT_FALSE(sky_bg.has_sfm_support());
    EXPECT_FALSE(sky_bg.is_sfm_enclosed());
}

TEST(BackgroundShTest, NativeDistortedPerspectivesKeepTheSphericalPrior) {
    // The per-view support classifier projects landmarks through ideal pinhole intrinsics and skips the views FastGS
    // renders through a calibrated lens. A distorted pinhole FastGS renders natively therefore builds no support, whose
    // seed rejection and disabled nullspace regularization would come without its protection; under GUT, which keeps
    // its ideal rays, it does, as plain pinholes do.
    const auto distorted = [](const int uid) {
        return std::make_shared<Camera>(
            Tensor::from_vector(std::vector<float>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, Device::CPU),
            Tensor::zeros({3}, Device::CPU), 48.0f, 48.0f, 32.0f, 32.0f,
            Tensor::from_vector(std::vector<float>{-0.12f, 0.03f}, {2}, Device::CPU), Tensor{},
            CameraModelType::PINHOLE, "distorted_" + std::to_string(uid), std::filesystem::path{},
            std::filesystem::path{}, 64, 64, uid);
    };
    const std::vector<std::shared_ptr<Camera>> native{distorted(0), distorted(1)};
    const std::vector<std::shared_ptr<Camera>> mixed{make_sfm_support_camera(0), distorted(1)};
    const std::vector<std::shared_ptr<Camera>> plain{make_sfm_support_camera(0), make_sfm_support_camera(1)};
    ASSERT_TRUE(lfs::training::renders_through_calibrated_lens(*native.front()));

    const auto support = [](const std::vector<std::shared_ptr<Camera>>& cameras, const bool gut) {
        BackgroundSH sky(3);
        sky.set_gut_lens_domain(gut);
        const auto points = make_spherical_sfm_support(sky.up_axis(), /*include_zenith=*/false);
        sky.set_sfm_support(cameras, Tensor::from_vector(points, {points.size() / 3, 3}, Device::CUDA));
        return sky.has_sfm_support();
    };
    EXPECT_FALSE(support(native, false));
    EXPECT_FALSE(support(mixed, false));
    EXPECT_TRUE(support(plain, false));
    EXPECT_TRUE(support(native, true));
}

TEST(BackgroundShTest, PriorAgreementModeDisablesBrightnessOnlySkyFallback) {
    BackgroundSH sky_bg(3);
    const float position[3] = {0.0f, -10.0f, 0.0f};
    const float pale_rgb[3] = {0.9f, 0.9f, 0.9f};
    constexpr std::array<float, 3> kOrigin{0.0f, 0.0f, 0.0f};

    ASSERT_TRUE(sky_bg.is_sky_prior_point(position, pale_rgb, kOrigin, 1.0f));
    // The stricter reseeding path must not reject pale geometry without a probable prior bin.
    EXPECT_FALSE(sky_bg.is_sky_prior_point(
        position, pale_rgb, kOrigin, 1.0f, /*require_prior_agreement=*/true));
}

TEST(BackgroundShTest, SkyInitFilterUsesNearestCameraAndSkipsSuppressedPoints) {
    BackgroundSH sky_bg(3);
    const auto summary = sky_bg.fit_parallax_prior_from_views(make_outdoor_views(24, 48, 36));
    ASSERT_FALSE(summary.closed_scene);
    ASSERT_TRUE(sky_bg.has_sky_prior());

    const std::vector<std::array<float, 3>> centers{{0.0f, 0.0f, 0.0f}, {0.0f, -100.0f, 0.0f}};
    const std::array<float, 3> position{0.0f, -1.71f, 4.70f};
    const float pale_rgb[3] = {0.9f, 0.9f, 0.9f};
    ASSERT_TRUE(sky_bg.is_sky_prior_point(
        position.data(), pale_rgb, centers.front(), 4.0f, /*require_prior_agreement=*/true));

    const std::vector<float> means{
        position[0], position[1], position[2],
        position[0], position[1], position[2]};
    constexpr float kShC0 = 0.28209479177387814f;
    const float dc = (0.9f - 0.5f) / kShC0;
    const std::vector<float> sh0(6, dc);
    Tensor opacity = Tensor::from_vector(std::vector<float>{-10.0f, 0.0f}, {2, 1}, Device::CUDA);
    const size_t rejected = sky_bg.filter_sfm_sky_init_points(
        Tensor::from_vector(means, {2, 3}, Device::CUDA),
        Tensor::from_vector(sh0, {2, 1, 3}, Device::CUDA), opacity, centers,
        /*capture_radius=*/1.0f);

    // The path centroid is below this point; centroid-based direction would retain both rows.
    EXPECT_EQ(rejected, 1u);
    EXPECT_EQ(opacity.cpu().to_vector(), (std::vector<float>{-10.0f, -10.0f}));
}

namespace lfs::training {

    struct BackgroundSHTestAccess {
        struct ThumbnailSnapshot {
            std::vector<kernels::SfmThumbCamera> cameras;
            std::vector<uint8_t> rgb;
        };

        struct PriorFrame {
            std::array<float, 3> e1;
            std::array<float, 3> e2;
            std::array<float, 3> up;
        };

        static ThumbnailSnapshot populate_thumbnails(BackgroundSH& background,
                                                     const std::vector<ParallaxViewInput>& views) {
            background.populate_multiview_thumbs(views);
            return thumbnails(background);
        }

        static ThumbnailSnapshot thumbnails(const BackgroundSH& background) {
            ThumbnailSnapshot snapshot;
            if (background.mv_thumb_count_ == 0)
                return snapshot;
            const Tensor camera_words = background.mv_thumb_cams_.cpu().contiguous();
            snapshot.cameras.resize(static_cast<size_t>(background.mv_thumb_count_));
            std::memcpy(snapshot.cameras.data(), camera_words.ptr<int32_t>(),
                        snapshot.cameras.size() * sizeof(kernels::SfmThumbCamera));
            const Tensor rgb = background.mv_thumb_rgb_.cpu().contiguous();
            snapshot.rgb.resize(rgb.numel());
            std::memcpy(snapshot.rgb.data(), rgb.ptr<uint8_t>(), snapshot.rgb.size());
            return snapshot;
        }

        static std::vector<float> prior_probability(const BackgroundSH& background) {
            return background.sky_prior_p_cpu_;
        }

        static kernels::BackgroundShCamera sky_camera(const BackgroundSH& background, const lfs::core::Camera& camera) {
            return background.sky_camera(camera);
        }

        static std::vector<ParallaxViewInput> parallax_views(
            const BackgroundSH& background, const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
            return background.decode_parallax_views(cameras);
        }

        static PriorFrame prior_frame(const BackgroundSH& background) {
            return {background.sky_frame_e1_, background.sky_frame_e2_, background.sky_frame_u_};
        }

        static std::vector<float> sfm_support_points(const BackgroundSH& background) {
            return background.sfm_points_.is_valid() ? background.sfm_points_.cpu().contiguous().to_vector()
                                                     : std::vector<float>{};
        }
    };

} // namespace lfs::training

namespace {

    using lfs::training::SourceMaskPolicy;

    constexpr int kCrownRows = 12;
    constexpr int kCrownCols = 24;

    // The upper left of every make_outdoor_views view is open sky; masked tree crowns hide it here.
    std::vector<ParallaxViewInput> with_crowns(std::vector<ParallaxViewInput> views, const bool foliage,
                                               const bool masked) {
        for (auto& view : views) {
            if (masked)
                view.valid.assign(static_cast<size_t>(view.width * view.height), 1u);
            for (int y = 0; y < kCrownRows; ++y)
                for (int x = 0; x < kCrownCols; ++x) {
                    const size_t pixel = static_cast<size_t>(y * view.width + x);
                    if (masked)
                        view.valid[pixel] = 0u;
                    if (foliage) {
                        const float tex = ((x ^ y) & 1) ? 0.07f : -0.07f;
                        view.rgb_hwc[pixel * 3 + 0] = 0.20f + tex;
                        view.rgb_hwc[pixel * 3 + 1] = 0.24f + tex;
                        view.rgb_hwc[pixel * 3 + 2] = 0.18f + tex;
                    }
                }
        }
        return views;
    }

    struct FittedPrior {
        std::vector<float> probability;
        std::vector<float> coefficients;
        int views_used = 0;
    };

    FittedPrior fitted(const BackgroundSH& sky, const lfs::training::ParallaxFitSummary& summary) {
        return {lfs::training::BackgroundSHTestAccess::prior_probability(sky), sky.coefficient_values(),
                summary.views_used};
    }

    FittedPrior fit_views(const std::vector<ParallaxViewInput>& views) {
        BackgroundSH sky(3);
        const auto summary = sky.fit_parallax_prior_from_views(views);
        return fitted(sky, summary);
    }

    std::shared_ptr<Camera> camera_on_disk(const ParallaxViewInput& view, const std::filesystem::path& image,
                                           const std::filesystem::path& mask, const int uid) {
        std::vector<float> rotation(view.rotation_w2c.begin(), view.rotation_w2c.end());
        std::vector<float> translation(3);
        for (int r = 0; r < 3; ++r)
            translation[r] = -static_cast<float>(view.rotation_w2c[r * 3 + 0] * view.cam_center[0] +
                                                 view.rotation_w2c[r * 3 + 1] * view.cam_center[1] +
                                                 view.rotation_w2c[r * 3 + 2] * view.cam_center[2]);
        return std::make_shared<Camera>(
            Tensor::from_vector(rotation, {3, 3}, Device::CPU), Tensor::from_vector(translation, {3}, Device::CPU),
            static_cast<float>(view.fx), static_cast<float>(view.fy), static_cast<float>(view.cx),
            static_cast<float>(view.cy), Tensor{}, Tensor{}, CameraModelType::PINHOLE, image.filename().string(), image,
            mask, view.width, view.height, uid);
    }

    void save_rgb(const ParallaxViewInput& view, const std::filesystem::path& path) {
        std::vector<uint8_t> bytes(view.rgb_hwc.size());
        for (size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<uint8_t>(std::lround(std::clamp(view.rgb_hwc[i], 0.0f, 1.0f) * 255.0f));
        ASSERT_TRUE(lfs::core::save_png(path, bytes.data(), view.width, view.height, 3, 8, 1));
    }

} // namespace

// Catches ignored source pixels that vote in the parallax prior: masked foliage must leave the prior exactly as
// the masked sky behind it does.
TEST(BackgroundShTest, ParallaxPriorNeverReadsIgnoredSourcePixels) {
    const auto views = make_outdoor_views(60, 48, 36);
    const auto masked_sky = fit_views(with_crowns(views, /*foliage=*/false, /*masked=*/true));
    const auto masked_foliage = fit_views(with_crowns(views, /*foliage=*/true, /*masked=*/true));
    ASSERT_FALSE(masked_sky.probability.empty());
    EXPECT_EQ(masked_foliage.probability, masked_sky.probability);
    EXPECT_EQ(masked_foliage.coefficients, masked_sky.coefficients);

    // Control: unmasked, the same foliage changes the prior.
    const auto open_sky = fit_views(views);
    const auto open_foliage = fit_views(with_crowns(views, /*foliage=*/true, /*masked=*/false));
    EXPECT_TRUE(open_foliage.probability != open_sky.probability ||
                open_foliage.coefficients != open_sky.coefficients);
}

TEST(BackgroundShTest, ParallaxPriorReadsIgnoreMasksFromFilesAndMemory) {
    const auto views = make_outdoor_views(60, 48, 36);
    const auto foliage = with_crowns(views, /*foliage=*/true, /*masked=*/false);
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_sky_prior_mask_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    const int w = views.front().width, h = views.front().height;
    std::vector<uint8_t> kept(static_cast<size_t>(w * h), 255u);
    for (int y = 0; y < kCrownRows; ++y)
        for (int x = 0; x < kCrownCols; ++x)
            kept[static_cast<size_t>(y * w + x)] = 0u;
    const auto mask_path = tmp / "crowns.png";
    ASSERT_TRUE(lfs::core::save_png(mask_path, kept.data(), w, h, 1, 8, 1));
    const auto broken_mask_path = tmp / "broken.png";
    std::ofstream(broken_mask_path, std::ios::binary) << "not an image";
    auto ignored = Tensor::empty({static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CPU, DataType::UInt8);
    for (size_t i = 0; i < kept.size(); ++i)
        ignored.ptr<uint8_t>()[i] = static_cast<uint8_t>(255u - kept[i]);

    std::vector<std::shared_ptr<Camera>> sky_files, foliage_files, foliage_memory, broken_masks;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto sky_image = tmp / ("sky_" + std::to_string(i) + ".png");
        const auto foliage_image = tmp / ("foliage_" + std::to_string(i) + ".png");
        ASSERT_NO_FATAL_FAILURE(save_rgb(views[i], sky_image));
        ASSERT_NO_FATAL_FAILURE(save_rgb(foliage[i], foliage_image));
        const int uid = static_cast<int>(i);
        sky_files.push_back(camera_on_disk(views[i], sky_image, mask_path, uid));
        foliage_files.push_back(camera_on_disk(foliage[i], foliage_image, mask_path, uid));
        foliage_memory.push_back(camera_on_disk(foliage[i], foliage_image, {}, uid));
        foliage_memory.back()->set_mask_tensor(ignored);
        broken_masks.push_back(camera_on_disk(foliage[i], foliage_image, broken_mask_path, uid));
    }

    const SourceMaskPolicy ignore{.ignored_below = 0.5f};
    const auto fit_cameras = [](const std::vector<std::shared_ptr<Camera>>& cameras, const SourceMaskPolicy& masks) {
        BackgroundSH sky(3);
        const auto summary = sky.fit_parallax_prior(cameras, /*retain_mv_thumbs=*/true, masks);
        return fitted(sky, summary);
    };
    const auto file_sky = fit_cameras(sky_files, ignore);
    const auto file_foliage = fit_cameras(foliage_files, ignore);
    const auto memory_foliage = fit_cameras(foliage_memory, {.ignored_below = 0.5f, .invert = true});
    const auto broken = fit_cameras(broken_masks, ignore);
    const auto unmasked_foliage = fit_cameras(foliage_files, {});
    std::filesystem::remove_all(tmp);

    ASSERT_EQ(file_sky.views_used, static_cast<int>(views.size()));
    EXPECT_EQ(file_foliage.probability, file_sky.probability);
    EXPECT_EQ(file_foliage.coefficients, file_sky.coefficients);
    EXPECT_EQ(memory_foliage.probability, file_sky.probability);
    EXPECT_EQ(memory_foliage.coefficients, file_sky.coefficients);
    EXPECT_EQ(broken.views_used, 0) << "a view whose mask fails to load is dropped, not trusted unmasked";
    EXPECT_TRUE(unmasked_foliage.probability != file_sky.probability ||
                unmasked_foliage.coefficients != file_sky.coefficients);
}

// The 160 -> 128 preview blends source columns 81 and 82 into preview column 65. Ignoring source columns 0..81 must
// void preview column 65, or 62.5% ignored foliage votes there and feeds the gradient of column 66.
TEST(BackgroundShTest, ParallaxPreviewValidityCoversEveryResampledSourcePixel) {
    using lfs::training::BackgroundSHTestAccess;
    constexpr int kSide = 160;
    constexpr int kPreviewSide = 128;
    constexpr int kIgnoredColumns = 82;
    const auto views = make_outdoor_views(60, kSide, kSide);
    auto foliage = views;
    for (auto& view : foliage)
        for (int y = 0; y < kSide; ++y)
            for (int x = 0; x < kIgnoredColumns; ++x) {
                const size_t pixel = static_cast<size_t>(y * kSide + x);
                const float tex = ((x ^ y) & 1) ? 0.07f : -0.07f;
                view.rgb_hwc[pixel * 3 + 0] = 0.20f + tex;
                view.rgb_hwc[pixel * 3 + 1] = 0.24f + tex;
                view.rgb_hwc[pixel * 3 + 2] = 0.18f + tex;
            }

    const auto tmp = std::filesystem::temp_directory_path() / "lfs_sky_prior_resampled_mask_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    std::vector<uint8_t> kept(static_cast<size_t>(kSide * kSide), 255u);
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kIgnoredColumns; ++x)
            kept[static_cast<size_t>(y * kSide + x)] = 0u;
    const auto mask_path = tmp / "left_columns.png";
    ASSERT_TRUE(lfs::core::save_png(mask_path, kept.data(), kSide, kSide, 1, 8, 1));
    std::vector<std::shared_ptr<Camera>> sky_files, foliage_files;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto sky_image = tmp / ("sky_" + std::to_string(i) + ".png");
        const auto foliage_image = tmp / ("foliage_" + std::to_string(i) + ".png");
        ASSERT_NO_FATAL_FAILURE(save_rgb(views[i], sky_image));
        ASSERT_NO_FATAL_FAILURE(save_rgb(foliage[i], foliage_image));
        sky_files.push_back(camera_on_disk(views[i], sky_image, mask_path, static_cast<int>(i)));
        foliage_files.push_back(camera_on_disk(foliage[i], foliage_image, mask_path, static_cast<int>(i)));
    }

    const SourceMaskPolicy ignore{.ignored_below = 0.5f};
    BackgroundSH sky_bank(3);
    BackgroundSH foliage_bank(3);
    const auto masked_sky =
        fitted(sky_bank, sky_bank.fit_parallax_prior(sky_files, /*retain_mv_thumbs=*/true, ignore));
    const auto masked_foliage =
        fitted(foliage_bank, foliage_bank.fit_parallax_prior(foliage_files, /*retain_mv_thumbs=*/true, ignore));
    std::filesystem::remove_all(tmp);

    ASSERT_EQ(masked_sky.views_used, static_cast<int>(views.size()));
    EXPECT_EQ(masked_foliage.probability, masked_sky.probability);
    EXPECT_EQ(masked_foliage.coefficients, masked_sky.coefficients);

    const auto thumbnails = BackgroundSHTestAccess::thumbnails(foliage_bank);
    ASSERT_FALSE(thumbnails.cameras.empty());
    constexpr auto kChannels = static_cast<size_t>(lfs::training::kernels::kSfmThumbChannels);
    for (const auto& camera : thumbnails.cameras) {
        ASSERT_EQ(camera.width, kPreviewSide);
        ASSERT_EQ(camera.height, kPreviewSide);
        const auto alpha = [&](const int x, const int y) {
            return thumbnails.rgb[camera.rgb_offset + static_cast<size_t>(y * kPreviewSide + x) * kChannels + 3u];
        };
        for (int y = 0; y < kPreviewSide; ++y) {
            EXPECT_EQ(alpha(64, y), 0u);
            EXPECT_EQ(alpha(65, y), 0u) << "row " << y << " blends 62.5% of ignored source column 81";
            EXPECT_EQ(alpha(66, y), lfs::training::kernels::kSfmThumbValid) << "row " << y;
        }
    }
}

TEST(BackgroundShTest, SplitFisheyeThumbnailsSampleCalibratedSourcePreview) {
    using lfs::training::BackgroundSHTestAccess;
    using lfs::training::ParallaxThumbnailFace;
    constexpr int src_width = 48;
    constexpr int src_height = 40;
    ParallaxViewInput source{};
    source.fx = 15.0;
    source.fy = 15.0;
    source.cx = 24.0;
    source.cy = 20.0;
    source.model = sky::kModelFisheye;
    source.has_distortion = true;
    source.width = src_width;
    source.height = src_height;
    source.distortion[0] = 0.08f;
    source.distortion[1] = -0.01f;
    source.num_distortion = 4;
    source.fisheye_radial_limit =
        static_cast<float>(lfs::core::fisheye_radial_limit(source.distortion.data()));
    source.photograph_uid = 17;
    source.rgb_hwc.resize(static_cast<size_t>(src_width * src_height * 3));
    for (int y = 0; y < src_height; ++y) {
        for (int x = 0; x < src_width; ++x) {
            const size_t offset = static_cast<size_t>(y * src_width + x) * 3u;
            source.rgb_hwc[offset + 0u] = (static_cast<float>(x) + 0.25f) / src_width;
            source.rgb_hwc[offset + 1u] = (static_cast<float>(y) + 0.5f) / src_height;
            source.rgb_hwc[offset + 2u] =
                (static_cast<float>(x + 2 * y) + 0.75f) / (src_width + 2.0f * src_height);
        }
    }

    const float c = std::cos(0.2f);
    const float s = std::sin(0.2f);
    const std::array<std::array<float, 9>, 3> source_from_faces{{
        {1, 0, 0, 0, 1, 0, 0, 0, 1},
        {c, 0, s, 0, 1, 0, -s, 0, c},
        {c, 0, -s, 0, 1, 0, s, 0, c},
    }};
    for (const auto& source_from_face : source_from_faces) {
        ParallaxThumbnailFace face{};
        face.source_from_face = source_from_face;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                face.rotation_w2c[static_cast<size_t>(row * 3 + col)] =
                    source_from_face[static_cast<size_t>(col * 3 + row)];
        face.fx = face.fy = 12.0;
        face.cx = 8.0;
        face.cy = 6.0;
        face.width = 16;
        face.height = 12;
        source.thumbnail_faces.push_back(face);
    }

    BackgroundSH background(3);
    const auto thumbnails = BackgroundSHTestAccess::populate_thumbnails(background, {source});
    ASSERT_EQ(thumbnails.cameras.size(), source.thumbnail_faces.size());
    ASSERT_FALSE(thumbnails.rgb.empty());
    for (const auto& camera : thumbnails.cameras) {
        EXPECT_EQ(camera.pad, 18u);
        EXPECT_EQ(camera.width, 16);
        EXPECT_EQ(camera.height, 12);
    }

    const auto& camera = thumbnails.cameras.front();
    const auto& face = source.thumbnail_faces.front();
    const auto sample_expected = [&](const float x, const float y, const int channel) {
        const int x0 = static_cast<int>(std::floor(x));
        const int y0 = static_cast<int>(std::floor(y));
        const int x1 = std::min(x0 + 1, src_width - 1);
        const int y1 = std::min(y0 + 1, src_height - 1);
        const float tx = x - static_cast<float>(x0);
        const float ty = y - static_cast<float>(y0);
        const auto value = [&](const int sx, const int sy) {
            return source.rgb_hwc[(static_cast<size_t>(sy * src_width + sx) * 3u) +
                                  static_cast<size_t>(channel)];
        };
        return std::lerp(std::lerp(value(x0, y0), value(x1, y0), tx),
                         std::lerp(value(x0, y1), value(x1, y1), tx), ty);
    };
    for (const auto [x, y] : std::array<std::pair<int, int>, 3>{{{3, 3}, {8, 6}, {12, 8}}}) {
        const float nx = (static_cast<float>(x) + 0.5f - camera.cx) / camera.fx;
        const float ny = (static_cast<float>(y) + 0.5f - camera.cy) / camera.fy;
        const auto& r = face.source_from_face;
        const float dx = r[0] * nx + r[1] * ny + r[2];
        const float dy = r[3] * nx + r[4] * ny + r[5];
        const float dz = r[6] * nx + r[7] * ny + r[8];
        float projected_x = 0.0f;
        float projected_y = 0.0f;
        lfs::core::detail::project_fisheye_ray(
            dx, dy, dz, CameraModelType::FISHEYE, source.distortion.data(), source.num_distortion,
            projected_x, projected_y);
        const float sx = projected_x * static_cast<float>(source.fx) + static_cast<float>(source.cx) - 0.5f;
        const float sy = projected_y * static_cast<float>(source.fy) + static_cast<float>(source.cy) - 0.5f;
        ASSERT_GE(sx, 0.0f);
        ASSERT_LT(sx, static_cast<float>(src_width - 1));
        ASSERT_GE(sy, 0.0f);
        ASSERT_LT(sy, static_cast<float>(src_height - 1));
        const size_t pixel_offset = camera.rgb_offset +
                                    static_cast<size_t>(y * camera.width + x) * lfs::training::kernels::kSfmThumbChannels;
        EXPECT_EQ(thumbnails.rgb[pixel_offset + 3u], lfs::training::kernels::kSfmThumbValid);
        for (int channel = 0; channel < 3; ++channel) {
            const float actual = thumbnails.rgb[pixel_offset + static_cast<size_t>(channel)] / 255.0f;
            EXPECT_NEAR(actual, sample_expected(sx, sy, channel), 0.5f / 255.0f + 1e-6f);
        }
    }
}

TEST(BackgroundShTest, CalibratedFisheyeBinningRejectsFoldedIdealPixels) {
    using lfs::training::BackgroundSHTestAccess;
    constexpr int width = 64;
    constexpr int height = 64;
    constexpr double focal = 20.0;
    std::vector<ParallaxViewInput> ideal_views;
    ideal_views.reserve(12);
    for (int view_idx = 0; view_idx < 12; ++view_idx) {
        const double angle = 2.0 * kPi * view_idx / 12.0;
        ParallaxViewInput view{};
        view.rotation_w2c = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        view.cam_center = {10.0 * std::cos(angle), 0.0, 10.0 * std::sin(angle)};
        view.fx = view.fy = focal;
        view.cx = view.cy = 32.0;
        view.model = sky::kModelFisheye;
        view.has_distortion = true;
        view.width = width;
        view.height = height;
        view.rgb_hwc.resize(static_cast<size_t>(width * height * 3));
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const bool central_sky = x >= 20 && x < 44 && y >= 22 && y < 32;
                const bool folded_sky = x >= 52 && x < 60 && y >= 20 && y < 28;
                const std::array<float, 3> rgb = central_sky || folded_sky
                                                     ? std::array<float, 3>{0.82f, 0.86f, 0.92f}
                                                     : std::array<float, 3>{0.12f, 0.16f, 0.14f};
                const size_t offset = static_cast<size_t>(y * width + x) * 3u;
                std::copy(rgb.begin(), rgb.end(), view.rgb_hwc.begin() + static_cast<std::ptrdiff_t>(offset));
            }
        }
        ideal_views.push_back(std::move(view));
    }

    auto calibrated_views = ideal_views;
    for (auto& view : calibrated_views) {
        view.distortion[0] = -0.5f;
        view.num_distortion = 1;
        view.fisheye_radial_limit =
            static_cast<float>(lfs::core::fisheye_radial_limit(view.distortion.data()));
    }

    lfs::core::UndistortParams lens{};
    lens.src_fx = lens.src_fy = static_cast<float>(focal);
    lens.src_cx = lens.src_cy = 32.0f;
    lens.src_width = width;
    lens.src_height = height;
    lens.model_type = CameraModelType::FISHEYE;
    lens.distortion[0] = -0.5f;
    lens.num_distortion = 1;
    float3 rejected_direction{};
    const float target_x = 55.5f;
    const float target_y = 23.5f;
    const float ideal_u = (target_x - lens.src_cx) / lens.src_fx;
    const float ideal_v = (target_y - lens.src_cy) / lens.src_fy;
    ASSERT_LT(std::hypot(ideal_u, ideal_v), static_cast<float>(0.49 * kPi));
    ASSERT_FALSE(lfs::training::parent::unproject(
        lens, target_x, target_y, calibrated_views.front().fisheye_radial_limit, rejected_direction));

    BackgroundSH ideal_background(3);
    BackgroundSH calibrated_background(3);
    const auto ideal_summary = ideal_background.fit_parallax_prior_from_views(ideal_views, false);
    const auto calibrated_summary = calibrated_background.fit_parallax_prior_from_views(calibrated_views, false);
    ASSERT_FALSE(ideal_summary.closed_scene);
    ASSERT_FALSE(calibrated_summary.closed_scene);
    const auto ideal_prior = BackgroundSHTestAccess::prior_probability(ideal_background);
    const auto calibrated_prior = BackgroundSHTestAccess::prior_probability(calibrated_background);
    ASSERT_EQ(ideal_prior.size(), 64u * 32u);
    ASSERT_EQ(calibrated_prior.size(), ideal_prior.size());

    const auto frame = BackgroundSHTestAccess::prior_frame(ideal_background);
    std::vector<size_t> folded_bins;
    for (int y = 21; y <= 26; ++y) {
        for (int x = 53; x <= 58; ++x) {
            double camera_direction[3];
            sky::camera_ray<double>(sky::kModelFisheye, x, y, width, height, focal, focal, 32.0, 32.0,
                                    camera_direction);
            const glm::dvec3 direction = glm::normalize(glm::dvec3(
                camera_direction[0], camera_direction[1], camera_direction[2]));
            const glm::dvec3 e1(frame.e1[0], frame.e1[1], frame.e1[2]);
            const glm::dvec3 e2(frame.e2[0], frame.e2[1], frame.e2[2]);
            const glm::dvec3 up(frame.up[0], frame.up[1], frame.up[2]);
            const double elevation = std::asin(std::clamp(glm::dot(direction, up), -1.0, 1.0));
            const double azimuth = std::atan2(glm::dot(direction, e2), glm::dot(direction, e1));
            const int elevation_bin = std::clamp(
                static_cast<int>(std::floor((elevation + 0.5 * kPi) / kPi * 32.0)), 0, 31);
            const int azimuth_bin = std::clamp(
                static_cast<int>(std::floor((azimuth + kPi) / (2.0 * kPi) * 64.0)), 0, 63);
            folded_bins.push_back(static_cast<size_t>(elevation_bin * 64 + azimuth_bin));
        }
    }
    std::sort(folded_bins.begin(), folded_bins.end());
    folded_bins.erase(std::unique(folded_bins.begin(), folded_bins.end()), folded_bins.end());
    const size_t ideal_only_bins = static_cast<size_t>(std::count_if(
        folded_bins.begin(), folded_bins.end(), [&](const size_t bin) {
            return ideal_prior[bin] > 0.0f && calibrated_prior[bin] == 0.0f;
        }));
    EXPECT_GT(ideal_only_bins, 0u);
}

namespace {

    struct VerificationThumbnail {
        glm::dvec3 center;
        uint32_t photograph = 0u;
        std::array<uint8_t, 3> rgb{};
        bool covered = true;
        glm::dvec3 look_offset{0.0};
    };

    // A bright finite wall at 10 m behind support cell (8, 8), seen by thumbnails that all pass the
    // same-side, distance and projection tests, so only their colour, coverage and photograph decide each vote.
    class FiniteWallVerification {
    public:
        FiniteWallVerification()
            : w2c_(Tensor::from_vector(
                  std::vector<float>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {4, 4}, Device::CUDA)),
              camera_(make_upward_geom_cam(w2c_, 256, 256)),
              photo_(make_patch_rgb_photo(256, 256, [](int, int) {
                  return std::array<float, 3>{0.82f, 0.84f, 0.86f};
              })) {
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx)
                    if (std::abs(dx) == 2 || std::abs(dy) == 2)
                        add_support_cell_pts(points_, camera_, 8 + dx, 8 + dy, 10.0f);
            target_ = {((8.5 * 16.0) - camera_.cx) / camera_.fx * 10.0,
                       ((8.5 * 16.0) - camera_.cy) / camera_.fy * 10.0, 10.0};
        }

        SfmGeomTestRun run() const {
            return run_sfm_geom_labels(camera_, points_, photo_, {0.82f, 0.84f, 0.86f}, 1, true);
        }

        SfmGeomTestRun run(const std::vector<VerificationThumbnail>& thumbnails) const {
            namespace bsh_kernels = lfs::training::kernels;
            constexpr int kSide = 32;
            lfs::training::BackgroundSHTestAccess::ThumbnailSnapshot bank;
            auto& cameras = bank.cameras;
            auto& rgba = bank.rgb;
            for (const auto& thumbnail : thumbnails) {
                const auto rotation = look_at_w2c(thumbnail.center, target_ + thumbnail.look_offset);
                bsh_kernels::SfmThumbCamera camera{};
                for (int j = 0; j < 9; ++j)
                    camera.r[j] = static_cast<float>(rotation[static_cast<size_t>(j)]);
                camera.c[0] = static_cast<float>(thumbnail.center.x);
                camera.c[1] = static_cast<float>(thumbnail.center.y);
                camera.c[2] = static_cast<float>(thumbnail.center.z);
                camera.fx = camera.fy = 24.0f;
                camera.cx = camera.cy = 16.0f;
                camera.width = camera.height = kSide;
                camera.rgb_offset = static_cast<uint32_t>(rgba.size());
                camera.pad = thumbnail.photograph;
                cameras.push_back(camera);
                const uint8_t alpha = thumbnail.covered ? bsh_kernels::kSfmThumbValid : uint8_t{0};
                for (int pixel = 0; pixel < kSide * kSide; ++pixel)
                    rgba.insert(rgba.end(), {thumbnail.rgb[0], thumbnail.rgb[1], thumbnail.rgb[2], alpha});
            }
            return run(bank);
        }

        SfmGeomTestRun run(const lfs::training::BackgroundSHTestAccess::ThumbnailSnapshot& thumbnails) const {
            namespace bsh_kernels = lfs::training::kernels;
            const auto& cameras = thumbnails.cameras;
            const auto& rgba = thumbnails.rgb;
            std::vector<int32_t> words(cameras.size() * (sizeof(bsh_kernels::SfmThumbCamera) / sizeof(int32_t)));
            std::memcpy(words.data(), cameras.data(), cameras.size() * sizeof(bsh_kernels::SfmThumbCamera));
            const Tensor camera_tensor = Tensor::from_vector(words, {words.size()}, Device::CUDA).contiguous();
            Tensor rgba_cpu = Tensor::empty({rgba.size()}, Device::CPU, DataType::UInt8);
            std::memcpy(rgba_cpu.ptr<uint8_t>(), rgba.data(), rgba.size());
            const Tensor rgba_tensor = rgba_cpu.cuda().contiguous();
            const bsh_kernels::SfmMultiViewThumbs bank{
                .cams = reinterpret_cast<const bsh_kernels::SfmThumbCamera*>(camera_tensor.ptr<int32_t>()),
                .rgb = rgba_tensor.ptr<uint8_t>(),
                .count = static_cast<int>(cameras.size()),
            };
            return run_sfm_geom_labels(camera_, points_, photo_, {0.82f, 0.84f, 0.86f}, 1, true, &bank);
        }

        const glm::dvec3& target() const { return target_; }

        static bool finite(const SfmGeomTestRun& run) { return run.has_flag(8, 8, 4u); }
        static bool open_aperture(const SfmGeomTestRun& run) { return run.has_flag(8, 8, 8u); }

    private:
        Tensor w2c_;
        lfs::training::kernels::BackgroundShCamera camera_;
        std::vector<float> photo_;
        std::vector<float> points_;
        glm::dvec3 target_{0.0};
    };

    constexpr std::array<uint8_t, 3> kFoliage{30, 50, 30};
    constexpr std::array<uint8_t, 3> kWall{210, 214, 220};
    constexpr std::array<uint8_t, 3> kUncoveredBlack{0, 0, 0};
    const std::array<glm::dvec3, 5> kVerificationCenters{{
        {-3.0, -5.0, 1.0},
        {3.0, -5.0, 1.0},
        {0.0, -3.0, 1.0},
        {-2.0, -4.0, 1.0},
        {2.0, -4.0, 1.0},
    }};

} // namespace

TEST(BackgroundShTest, SiblingThumbnailFacesCastOnePhotographVote) {
    const FiniteWallVerification wall;
    ASSERT_TRUE(FiniteWallVerification::finite(wall.run()));

    const auto& c = kVerificationCenters;
    const auto one_vote = wall.run({
        {c[0], 21u, kFoliage},
        {c[0], 21u, kFoliage, true, {0.3, 0.0, 0.0}},
        {c[1], 22u, kFoliage},
        {c[2], 23u, kWall},
    });
    EXPECT_TRUE(FiniteWallVerification::finite(one_vote));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(one_vote));

    // Distinct IDs are the broken-dedupe control: the same four valid samples cross the aperture threshold.
    const auto four_votes = wall.run({
        {c[0], 20u, kFoliage},
        {c[0], 21u, kFoliage, true, {0.3, 0.0, 0.0}},
        {c[1], 22u, kFoliage},
        {c[2], 23u, kWall},
    });
    EXPECT_FALSE(FiniteWallVerification::finite(four_votes));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(four_votes));
}

// Catches a verifier that reads uncovered texels (black where the lens or source preview had no sample) as
// disagreement, and one that lets an uncovered sibling face consume its photograph's vote.
TEST(BackgroundShTest, UncoveredThumbnailTexelsCastNoVote) {
    const FiniteWallVerification wall;
    ASSERT_TRUE(FiniteWallVerification::finite(wall.run()));
    const auto& c = kVerificationCenters;

    const auto uncovered = wall.run({
        {c[0], 20u, kUncoveredBlack, false},
        {c[1], 21u, kUncoveredBlack, false},
        {c[2], 22u, kUncoveredBlack, false},
        {c[3], 23u, kWall},
    });
    EXPECT_TRUE(FiniteWallVerification::finite(uncovered));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(uncovered));

    // Control: the same black samples flip the wall once they are real measurements.
    const auto covered_black = wall.run({
        {c[0], 20u, kUncoveredBlack},
        {c[1], 21u, kUncoveredBlack},
        {c[2], 22u, kUncoveredBlack},
        {c[3], 23u, kWall},
    });
    EXPECT_FALSE(FiniteWallVerification::finite(covered_black));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(covered_black));

    // Photograph 20's uncovered face must leave its covered sibling free to vote: four votes, three disagree.
    const auto sibling = wall.run({
        {c[0], 20u, kUncoveredBlack, false},
        {c[0], 20u, kFoliage, true, {0.3, 0.0, 0.0}},
        {c[1], 21u, kFoliage},
        {c[2], 22u, kFoliage},
        {c[3], 23u, kWall},
    });
    EXPECT_FALSE(FiniteWallVerification::finite(sibling));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(sibling));
}

// Catches deduplication that only remembers the previous photograph: A, B, A, C would count A twice and
// reach four votes with three disagreeing.
TEST(BackgroundShTest, InterleavedPhotographFacesCastOneVoteEach) {
    const FiniteWallVerification wall;
    ASSERT_TRUE(FiniteWallVerification::finite(wall.run()));
    const auto& c = kVerificationCenters;

    const auto interleaved = wall.run({
        {c[0], 31u, kFoliage},
        {c[1], 32u, kFoliage},
        {c[0], 31u, kFoliage, true, {0.3, 0.0, 0.0}},
        {c[2], 33u, kWall},
    });
    EXPECT_TRUE(FiniteWallVerification::finite(interleaved));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(interleaved));

    const auto distinct = wall.run({
        {c[0], 31u, kFoliage},
        {c[1], 32u, kFoliage},
        {c[0], 34u, kFoliage, true, {0.3, 0.0, 0.0}},
        {c[2], 33u, kWall},
    });
    EXPECT_FALSE(FiniteWallVerification::finite(distinct));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(distinct));
}

// Catches any vote cap (such as stopping after 16 photographs) that makes the majority vote order-dependent:
// 9 disagreeing + 11 matching photographs must preserve a finite wall regardless of thumbnail ordering.
TEST(BackgroundShTest, MajorityVoteBeyondSixteenPhotographsIsOrderIndependent) {
    const FiniteWallVerification wall;
    ASSERT_TRUE(FiniteWallVerification::finite(wall.run()));
    const auto& c = kVerificationCenters;

    std::vector<VerificationThumbnail> dis_first;
    std::vector<VerificationThumbnail> match_first;
    for (uint32_t i = 0; i < 9u; ++i)
        dis_first.push_back({c[i % c.size()], 100u + i, kFoliage});
    for (uint32_t i = 0; i < 11u; ++i)
        dis_first.push_back({c[i % c.size()], 200u + i, kWall});

    for (uint32_t i = 0; i < 11u; ++i)
        match_first.push_back({c[i % c.size()], 200u + i, kWall});
    for (uint32_t i = 0; i < 9u; ++i)
        match_first.push_back({c[i % c.size()], 100u + i, kFoliage});

    const auto run_dis_first = wall.run(dis_first);
    const auto run_match_first = wall.run(match_first);
    EXPECT_TRUE(FiniteWallVerification::finite(run_dis_first));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(run_dis_first));
    EXPECT_TRUE(FiniteWallVerification::finite(run_match_first));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(run_match_first));

    // Control: 12 disagreeing + 8 matching photographs must open the aperture in either order.
    std::vector<VerificationThumbnail> maj_dis_first;
    std::vector<VerificationThumbnail> maj_match_first;
    for (uint32_t i = 0; i < 12u; ++i)
        maj_dis_first.push_back({c[i % c.size()], 300u + i, kFoliage});
    for (uint32_t i = 0; i < 8u; ++i)
        maj_dis_first.push_back({c[i % c.size()], 400u + i, kWall});

    for (uint32_t i = 0; i < 8u; ++i)
        maj_match_first.push_back({c[i % c.size()], 400u + i, kWall});
    for (uint32_t i = 0; i < 12u; ++i)
        maj_match_first.push_back({c[i % c.size()], 300u + i, kFoliage});

    const auto open_dis_first = wall.run(maj_dis_first);
    const auto open_match_first = wall.run(maj_match_first);
    EXPECT_FALSE(FiniteWallVerification::finite(open_dis_first));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(open_dis_first));
    EXPECT_FALSE(FiniteWallVerification::finite(open_match_first));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(open_match_first));
}

// Catches sibling selection that lets thumbnail array order decide which overlapping face of a photograph
// votes: the most front-facing valid sibling (and deterministic tie-breaker) must win under any permutation.
TEST(BackgroundShTest, ConflictingOverlappingSiblingFacesVoteDeterministically) {
    const FiniteWallVerification wall;
    ASSERT_TRUE(FiniteWallVerification::finite(wall.run()));
    const auto& c = kVerificationCenters;

    // Straight-on sibling matches the wall; oblique sibling disagrees. With 2 other disagreeing and 1 other
    // matching photograph (4 total), the front-facing sibling must win in either order -> 2 dis / 2 match -> finite.
    const VerificationThumbnail front_wall{c[0], 501u, kWall, true, {0.0, 0.0, 0.0}};
    const VerificationThumbnail oblique_foliage{c[0], 501u, kFoliage, true, {1.2, 0.0, 0.0}};
    const auto front_first = wall.run({front_wall, oblique_foliage, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}});
    const auto oblique_first = wall.run({oblique_foliage, front_wall, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}});
    EXPECT_TRUE(FiniteWallVerification::finite(front_first));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(front_first));
    EXPECT_TRUE(FiniteWallVerification::finite(oblique_first));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(oblique_first));

    // Reversed roles: straight-on disagrees, oblique matches -> 3 dis / 1 match -> open aperture in either order.
    const VerificationThumbnail front_foliage{c[0], 505u, kFoliage, true, {0.0, 0.0, 0.0}};
    const VerificationThumbnail oblique_wall{c[0], 505u, kWall, true, {1.2, 0.0, 0.0}};
    const auto open_front_first = wall.run({front_foliage, oblique_wall, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}});
    const auto open_oblique_first = wall.run({oblique_wall, front_foliage, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}});
    EXPECT_FALSE(FiniteWallVerification::finite(open_front_first));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(open_front_first));
    EXPECT_FALSE(FiniteWallVerification::finite(open_oblique_first));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(open_oblique_first));

    // Exact geometric tie (same center and orientation, conflicting RGB): both orders must agree identically.
    const VerificationThumbnail tie_wall{c[0], 506u, kWall, true, {0.0, 0.0, 0.0}};
    const VerificationThumbnail tie_foliage{c[0], 506u, kFoliage, true, {0.0, 0.0, 0.0}};
    const auto tie_ab = wall.run({tie_wall, tie_foliage, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}});
    const auto tie_ba = wall.run({tie_foliage, tie_wall, {c[1], 502u, kFoliage}, {c[2], 503u, kFoliage}, {c[3], 504u, kWall}});
    EXPECT_EQ(FiniteWallVerification::finite(tie_ab), FiniteWallVerification::finite(tie_ba));
    EXPECT_EQ(FiniteWallVerification::open_aperture(tie_ab), FiniteWallVerification::open_aperture(tie_ba));
}

// A fresh start used to prune the support with the model's own logits: init_opacity 0.01 (logit -4.595) sits
// below the -4.5 prune threshold, so one rejected seed cleared the support that a resume kept.
TEST(BackgroundShTest, SfmSeedRejectionRebuildsIdenticalSupportForFreshStartAndResumeAtLowInitOpacity) {
    using lfs::training::BackgroundSHTestAccess;
    const std::vector<std::shared_ptr<Camera>> cameras{make_sfm_support_camera(0)};
    const std::vector<std::array<float, 3>> centers{{0.0f, 0.0f, 0.0f}};
    constexpr float kUnresolvedRadius = 20.0f;
    const float init_logit = std::log(0.01f / 0.99f);
    ASSERT_LT(init_logit, -4.5f);

    BackgroundSH fresh(3);
    auto points = make_spherical_sfm_support(fresh.up_axis(), /*include_zenith=*/false);
    points.insert(points.end(), {0.0f, 400.0f, 0.0f});
    const size_t count = points.size() / 3;
    const Tensor means = Tensor::from_vector(points, {count, 3}, Device::CUDA);

    {
        BackgroundSH pruned_by_model_logits(3);
        pruned_by_model_logits.set_sfm_support(cameras, means);
        ASSERT_TRUE(pruned_by_model_logits.has_sfm_support());
        pruned_by_model_logits.prune_sfm_support_by_opacity(
            Tensor::full({count, 1}, init_logit, Device::CUDA, DataType::Float32), &cameras);
        EXPECT_FALSE(pruned_by_model_logits.has_sfm_support());
    }

    Tensor model_opacity = Tensor::full({count, 1}, init_logit, Device::CUDA, DataType::Float32);
    fresh.set_sfm_support(cameras, means);
    ASSERT_TRUE(fresh.has_sfm_support());
    const auto fresh_rejected =
        fresh.reject_sfm_seeds(cameras, means, Tensor{}, centers, kUnresolvedRadius, &model_opacity);

    BackgroundSH resume(3);
    resume.set_sfm_support(cameras, means);
    ASSERT_TRUE(resume.has_sfm_support());
    const auto resume_rejected = resume.reject_sfm_seeds(cameras, means, Tensor{}, centers, kUnresolvedRadius);

    EXPECT_EQ(fresh_rejected.unresolved, 1u);
    EXPECT_EQ(resume_rejected.unresolved, 1u);
    ASSERT_TRUE(fresh.has_sfm_support());
    ASSERT_TRUE(resume.has_sfm_support());
    const auto fresh_support = BackgroundSHTestAccess::sfm_support_points(fresh);
    EXPECT_EQ(fresh_support.size(), (count - 1) * 3);
    EXPECT_EQ(fresh_support, BackgroundSHTestAccess::sfm_support_points(resume));
    EXPECT_EQ(fresh.is_sfm_enclosed(), resume.is_sfm_enclosed());

    const auto logits = model_opacity.cpu().to_vector();
    ASSERT_EQ(logits.size(), count);
    EXPECT_FLOAT_EQ(logits.back(), -10.0f);
    EXPECT_EQ(std::count(logits.begin(), logits.end() - 1, init_logit), static_cast<std::ptrdiff_t>(count - 1));
}

// Catches ignored photograph pixels that vote in the multiview aperture check: foliage a mask hides in three
// photographs must not open a finite wall, on whole photographs or on the faces of a split one.
TEST(BackgroundShTest, IgnoredSourcePixelsCastNoThumbnailVote) {
    using lfs::training::BackgroundSHTestAccess;
    const FiniteWallVerification wall;
    ASSERT_TRUE(FiniteWallVerification::finite(wall.run()));
    const auto views = [&](const uint8_t foliage_kept) {
        constexpr int kSide = 32;
        std::vector<ParallaxViewInput> result;
        for (int i = 0; i < 4; ++i) {
            const auto& center = kVerificationCenters[static_cast<size_t>(i)];
            const auto& rgb = i < 3 ? kFoliage : kWall;
            ParallaxViewInput view{.rotation_w2c = look_at_w2c(center, wall.target()),
                                   .cam_center = {center.x, center.y, center.z},
                                   .fx = 24.0,
                                   .fy = 24.0,
                                   .cx = 16.0,
                                   .cy = 16.0,
                                   .model = sky::kModelPinhole,
                                   .width = kSide,
                                   .height = kSide};
            for (int pixel = 0; pixel < kSide * kSide; ++pixel)
                for (const uint8_t channel : rgb)
                    view.rgb_hwc.push_back(static_cast<float>(channel) / 255.0f);
            view.valid.assign(static_cast<size_t>(kSide * kSide), i < 3 ? foliage_kept : uint8_t{1});
            view.photograph_uid = 20 + i;
            if (i == 0)
                view.thumbnail_faces.push_back({.rotation_w2c = view.rotation_w2c,
                                                .cam_center = view.cam_center,
                                                .fx = 24.0,
                                                .fy = 24.0,
                                                .cx = 16.0,
                                                .cy = 16.0,
                                                .width = kSide,
                                                .height = kSide});
            result.push_back(std::move(view));
        }
        return result;
    };

    BackgroundSH ignored_bank(3);
    const auto ignored = wall.run(BackgroundSHTestAccess::populate_thumbnails(ignored_bank, views(0u)));
    EXPECT_TRUE(FiniteWallVerification::finite(ignored));
    EXPECT_FALSE(FiniteWallVerification::open_aperture(ignored));

    // Control: kept, the same foliage opens the wall.
    BackgroundSH kept_bank(3);
    const auto kept = wall.run(BackgroundSHTestAccess::populate_thumbnails(kept_bank, views(1u)));
    EXPECT_FALSE(FiniteWallVerification::finite(kept));
    EXPECT_TRUE(FiniteWallVerification::open_aperture(kept));
}

// Catches a fresh start and a resume that take the SfM support from different landmarks: the max_cap seed sample
// can fall on either side of the 2048 support points the whole reconstruction has. A resume also keeps the
// residual and Adam moments it restored, whatever the rebuilt support decides.
TEST(BackgroundShTest, ResumeRebuildsFreshSupportAndKeepsRestoredResidual) {
    using lfs::training::BackgroundSHTestAccess;
    const std::vector<std::shared_ptr<Camera>> cameras{make_sfm_support_camera(0)};
    const std::vector<std::array<float, 3>> centers{{0.0f, 0.0f, 0.0f}};
    constexpr float kUnresolvedRadius = 20.0f;

    BackgroundSH fresh(3);
    ASSERT_FALSE(fresh.fit_parallax_prior_from_views(make_outdoor_views(16, 48, 36)).closed_scene);
    auto cloud = make_spherical_sfm_support(fresh.up_axis(), /*include_zenith=*/false);
    cloud.insert(cloud.end(), {0.0f, 400.0f, 0.0f});
    const size_t cloud_rows = cloud.size() / 3;
    ASSERT_GT(cloud_rows, 2048u);
    const Tensor reconstruction = Tensor::from_vector(cloud, {cloud_rows, 3}, Device::CUDA);
    const auto seed_sample = [&](const size_t rows) {
        std::vector<float> sample;
        for (size_t j = 0; j < rows; ++j) {
            const auto row = cloud.begin() + static_cast<std::ptrdiff_t>(3 * (j * cloud_rows / rows));
            sample.insert(sample.end(), row, row + 3);
        }
        return Tensor::from_vector(sample, {rows, 3}, Device::CUDA);
    };
    for (const size_t rows : {size_t{2047}, size_t{2048}}) {
        BackgroundSH sampled(3);
        sampled.set_sfm_support(cameras, seed_sample(rows));
        EXPECT_EQ(sampled.has_sfm_support(), rows >= 2048) << rows;
    }

    // Fresh start: the reconstruction prunes its own support; the model's seeds only lose their logits.
    fresh.set_sfm_support(cameras, reconstruction);
    ASSERT_TRUE(fresh.has_sfm_support());
    EXPECT_EQ(fresh.reject_sfm_seeds(cameras, reconstruction, Tensor{}, centers, kUnresolvedRadius).unresolved, 1u);
    const auto support = BackgroundSHTestAccess::sfm_support_points(fresh);
    EXPECT_EQ(support.size(), (cloud_rows - 1) * 3);
    const Tensor seeds = seed_sample(2047);
    Tensor seed_opacity = Tensor::zeros({2047, 1}, Device::CUDA, DataType::Float32);
    (void)fresh.reject_sfm_seeds(cameras, seeds, Tensor{}, centers, kUnresolvedRadius, &seed_opacity,
                                 /*prune_support=*/false);
    EXPECT_EQ(BackgroundSHTestAccess::sfm_support_points(fresh), support);

    fresh.enable_residual_map(/*use_prior_gate=*/false, /*width=*/64, /*height=*/32, /*warmup_start_step=*/0,
                              /*warmup_ramp_steps=*/1);
    ASSERT_TRUE(fresh.has_residual_map());
    const auto up = look_at_w2c(glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(0.0, -1.0, 1.0));
    std::array<float, 9> up_rotation{};
    for (size_t i = 0; i < up_rotation.size(); ++i)
        up_rotation[i] = static_cast<float>(up[i]);
    const auto sky_camera = make_camera(up_rotation, kW, kH);
    for (int it = 0; it < 3; ++it) {
        fresh.zero_grad();
        fresh.backward(*sky_camera,
                       Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -2.0f, Device::CUDA),
                       Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA));
        fresh.step();
    }
    std::stringstream saved(std::ios::in | std::ios::out | std::ios::binary);
    fresh.serialize(saved);
    const auto checkpoint = saved.str();

    BackgroundSH resumed(3);
    std::istringstream restore(checkpoint, std::ios::binary);
    resumed.adopt(BackgroundSH::deserialize(restore));
    resumed.set_sfm_support(cameras, reconstruction);
    (void)resumed.reject_sfm_seeds(cameras, reconstruction, Tensor{}, centers, kUnresolvedRadius);
    resumed.build_multiview_thumbs(cameras);
    EXPECT_EQ(BackgroundSHTestAccess::sfm_support_points(resumed), support);
    EXPECT_EQ(resumed.is_sfm_enclosed(), fresh.is_sfm_enclosed());
    std::stringstream resaved(std::ios::in | std::ios::out | std::ios::binary);
    resumed.serialize(resaved);
    EXPECT_EQ(resaved.str(), checkpoint) << "the restored residual must survive the rebuilt support";
}

namespace {

    namespace sky_kernels = lfs::training::kernels;

    constexpr std::array<float, 4> kNativeRadial{0.02f, -0.004f, 0.0003f, 0.00001f};

    // A 220 degree lens at the origin looking along +Z, image down = world down: 110 degrees off axis reach the
    // edge of its 128 px sensor.
    std::shared_ptr<Camera> native_fisheye(const CameraModelType model) {
        Tensor tangential;
        if (model == CameraModelType::THIN_PRISM_FISHEYE)
            tangential = Tensor::from_vector(std::vector<float>{0.002f, -0.001f, 0.0015f, -0.001f}, {4}, Device::CPU);
        const double reach = 110.0 * kPi / 180.0, t2 = reach * reach;
        const auto& k = kNativeRadial;
        const auto focal = static_cast<float>(64.0 / (reach * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))));
        return std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), focal, focal, 64.0f,
                                        64.0f, Tensor::from_vector(std::vector<float>(k.begin(), k.end()), {4}, Device::CPU),
                                        tangential, model, "native_fisheye", std::filesystem::path{},
                                        std::filesystem::path{}, 128, 128, 0);
    }

    // A lens that folds 46.8 degrees off axis, inside its sensor: pixels past the fold have no ray.
    sky_kernels::BackgroundShCamera folded_lens(const int model, const float* w2c) {
        sky_kernels::BackgroundShCamera camera{};
        camera.world_to_camera = w2c;
        camera.fx = camera.fy = 20.0f;
        camera.cx = camera.cy = 32.0f;
        camera.width = camera.height = 64;
        camera.model = model;
        camera.distortion[0] = -0.5f;
        camera.num_distortion = 1;
        if (model == sky::kModelThinPrismFisheye) {
            camera.distortion[4] = 0.004f;
            camera.distortion[6] = -0.003f;
            camera.distortion[8] = 0.002f;
            camera.num_distortion = 9;
        }
        camera.radial_limit = static_cast<float>(lfs::core::fisheye_radial_limit(camera.distortion));
        camera.gut_max_angle = camera.radial_limit;
        camera.calibrated = true;
        return camera;
    }

} // namespace

TEST(BackgroundShTest, CalibratedFisheyeRaysRoundTripBehindTheOpticalPlane) {
    using lfs::training::BackgroundSHTestAccess;
    BackgroundSH background(3);
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const auto camera = native_fisheye(model);
        const auto view = BackgroundSHTestAccess::sky_camera(background, *camera);
        ASSERT_EQ(view.model, static_cast<int>(model));
        ASSERT_TRUE(view.calibrated);
        // Thin-prism p1, p2, sx1, sy1 occupy slots 4, 5, 6 and 8.
        ASSERT_EQ(view.num_distortion, model == CameraModelType::FISHEYE ? 4 : 9);
        EXPECT_FLOAT_EQ(view.distortion[0], kNativeRadial[0]);
        // The lens never folds, so GUT's limit holds: the sensor corner over the focal length, 161 degrees.
        EXPECT_FLOAT_EQ(static_cast<float>(lfs::core::fisheye_radial_limit(view.distortion)), static_cast<float>(kPi));
        EXPECT_FLOAT_EQ(view.radial_limit, std::hypot(64.0f, 64.0f) / view.fx);
        int behind = 0;
        for (int py = 0; py < view.height; py += 3) {
            for (int px = 0; px < view.width; px += 3) {
                if (std::hypot(px + 0.5 - view.cx, py + 0.5 - view.cy) > 63.0)
                    continue;
                float dir[3];
                ASSERT_TRUE(sky_kernels::calibrated_camera_ray(view, px, py, dir)) << px << " " << py;
                EXPECT_NEAR(std::hypot(dir[0], dir[1], dir[2]), 1.0f, 1e-5f);
                behind += dir[2] <= 0.0f;
                float2 pixel;
                float depth;
                ASSERT_TRUE(sky_kernels::project_camera_point(
                    view, make_float3(3.0f * dir[0], 3.0f * dir[1], 3.0f * dir[2]), pixel, depth));
                EXPECT_NEAR(depth, 3.0f, 1e-4f);
                EXPECT_NEAR(pixel.x, px + 0.5f, 0.02f);
                EXPECT_NEAR(pixel.y, py + 0.5f, 0.02f);
            }
        }
        EXPECT_GT(behind, 100);

        // 95 degrees off axis: behind the optical plane, at its ray distance, and back to the same direction.
        const auto theta = static_cast<float>(95.0 * kPi / 180.0);
        float2 pixel;
        float depth;
        ASSERT_TRUE(sky_kernels::project_camera_point(
            view, make_float3(0.0f, -2.0f * std::sin(theta), 2.0f * std::cos(theta)), pixel, depth));
        EXPECT_NEAR(depth, 2.0f, 1e-5f);
        float dir[3];
        ASSERT_TRUE(sky_kernels::calibrated_camera_ray(view, static_cast<int>(std::floor(pixel.x)),
                                                       static_cast<int>(std::floor(pixel.y)), dir));
        EXPECT_LT(dir[2], 0.0f);
        EXPECT_NEAR(std::acos(dir[2]), theta, 0.03f);
        EXPECT_FALSE(sky_kernels::project_camera_point(view, make_float3(0.0f, 0.0f, -1.0f), pixel, depth));

        // Split views of the lens stay ideal pinholes.
        lfs::core::UndistortParams face{};
        face.src_fx = face.src_fy = camera->focal_x();
        face.src_cx = face.src_cy = 64.0f;
        face.src_width = face.src_height = 128;
        face.dst_fx = face.dst_fy = 8.0f;
        face.dst_cx = face.dst_cy = 8.0f;
        face.dst_width = face.dst_height = 16;
        face.model_type = model;
        face.view = true;
        const auto split = BackgroundSHTestAccess::sky_camera(background, *camera->make_pinhole_view(face, 5, "face"));
        EXPECT_EQ(split.model, sky::kModelPinhole);
        EXPECT_FALSE(split.calibrated);
        EXPECT_EQ(split.num_distortion, 0);
        EXPECT_EQ(split.radial_limit, 0.0f);
    }

    // Past the fold of a lens there is no ray, only the finite ideal one, and no projection.
    const auto folded = folded_lens(sky::kModelFisheye, nullptr);
    float dir[3];
    float2 pixel;
    float depth;
    EXPECT_TRUE(sky_kernels::calibrated_camera_ray(folded, 32, 32, dir));
    EXPECT_FALSE(sky_kernels::calibrated_camera_ray(folded, 63, 63, dir));
    for (const float d : dir)
        EXPECT_TRUE(std::isfinite(d));
    EXPECT_FALSE(sky_kernels::project_camera_point(folded, make_float3(std::sin(1.2f), 0.0f, std::cos(1.2f)), pixel, depth));

    // A pinhole keeps camera z as depth and sees nothing behind its plane.
    sky_kernels::BackgroundShCamera pinhole{};
    pinhole.fx = pinhole.fy = 40.0f;
    pinhole.cx = pinhole.cy = 16.0f;
    pinhole.width = pinhole.height = 32;
    ASSERT_TRUE(sky_kernels::project_camera_point(pinhole, make_float3(0.5f, -0.25f, 2.0f), pixel, depth));
    EXPECT_FLOAT_EQ(depth, 2.0f);
    EXPECT_FLOAT_EQ(pixel.x, 26.0f);
    EXPECT_FLOAT_EQ(pixel.y, 11.0f);
    EXPECT_FALSE(sky_kernels::project_camera_point(pinhole, make_float3(0.5f, -0.25f, -2.0f), pixel, depth));
}

TEST(BackgroundShTest, CalibratedFisheyeShForwardBackwardShareRaysAndSkipFoldedPixels) {
    constexpr int W = 64, H = 64, n = W * H;
    constexpr int kDegree = 3;
    constexpr int K = sky::num_coeffs(kDegree);
    const auto w2c = Tensor::eye(4, Device::CUDA);
    std::vector<float> coeffs(3 * K, 0.0f);
    for (int i = 3; i < 3 * K; ++i)
        coeffs[static_cast<size_t>(i)] = 0.04f * std::sin(1.7f * static_cast<float>(i));
    const auto coeffs_dev = Tensor::from_vector(coeffs, {static_cast<size_t>(K), 3}, Device::CUDA);
    const auto alpha = Tensor::zeros({H, W}, Device::CUDA);
    for (const int model : {sky::kModelFisheye, sky::kModelThinPrismFisheye}) {
        const auto camera = folded_lens(model, w2c.ptr<float>());
        // Host reference from the same rays: the calibrated one inside the fold, the ideal one past it.
        std::vector<bool> valid(n);
        std::vector<std::array<float, K>> basis(n);
        std::vector<float> expected(3 * n), ideal(3 * n);
        int valid_count = 0;
        for (int i = 0; i < n; ++i) {
            float dir[3], ideal_dir[3];
            valid[i] = sky_kernels::calibrated_camera_ray(camera, i % W, i / W, dir);
            valid_count += valid[i];
            sky::camera_ray<float>(model, i % W, i / W, W, H, camera.fx, camera.fy, camera.cx, camera.cy, ideal_dir);
            std::array<float, K> ideal_basis{};
            sky::eval_basis<kDegree, float>(dir[0], dir[1], dir[2], basis[i].data());
            sky::eval_basis<kDegree, float>(ideal_dir[0], ideal_dir[1], ideal_dir[2], ideal_basis.data());
            for (int c = 0; c < 3; ++c) {
                float raw = sky::kColorOffset, raw_ideal = sky::kColorOffset;
                for (int k = 0; k < K; ++k) {
                    raw += coeffs[3 * k + c] * basis[i][k];
                    raw_ideal += coeffs[3 * k + c] * ideal_basis[k];
                }
                expected[c * n + i] = std::max(raw, 0.0f);
                ideal[c * n + i] = std::max(raw_ideal, 0.0f);
            }
        }
        ASSERT_GT(valid_count, 100);
        ASSERT_LT(valid_count, n / 2);

        auto out = Tensor::zeros({3, H, W}, Device::CUDA);
        sky_kernels::launch_background_sh_forward(coeffs_dev.ptr<float>(), kDegree, camera, {}, nullptr, out.ptr<float>());
        const auto rendered = out.cpu().to_vector();
        int calibrated = 0;
        for (int i = 0; i < 3 * n; ++i) {
            ASSERT_TRUE(std::isfinite(rendered[i]));
            EXPECT_NEAR(rendered[i], expected[i], 2e-4f) << i;
            calibrated += valid[i % n] && std::abs(expected[i] - ideal[i]) > 1e-3f;
        }
        EXPECT_GT(calibrated, 0);

        // dL/dc_k = sum over pixels of the basis on their ray; pixels past the fold add nothing, to the coefficients
        // or to the residual map, which every elevation reaches here.
        const auto res_rgb = Tensor::zeros({8, 16, 3}, Device::CUDA);
        const sky_kernels::SkyResidualGrid residual{
            .res_rgb = res_rgb.ptr<float>(),
            .width = 16,
            .height = 8,
            .el_min = -2.0f,
            .strength = 1.0f};
        const auto backward = [&](const bool on_valid) {
            std::vector<float> g(3 * n);
            for (int i = 0; i < 3 * n; ++i)
                g[i] = valid[i % n] == on_valid ? 1.0f : 0.0f;
            const auto grad_image = Tensor::from_vector(g, {3, H, W}, Device::CUDA);
            auto grad = Tensor::zeros({static_cast<size_t>(K), 3}, Device::CUDA);
            auto grad_residual = Tensor::zeros({8, 16, 3}, Device::CUDA);
            auto hits = Tensor::zeros({8, 16}, Device::CUDA);
            sky_kernels::launch_background_sh_backward(coeffs_dev.ptr<float>(), kDegree, camera, {},
                                                       grad_image.ptr<float>(), alpha.ptr<float>(), grad.ptr<float>(),
                                                       true, nullptr, &residual, grad_residual.ptr<float>(),
                                                       hits.ptr<float>());
            return std::array{grad.cpu().to_vector(), grad_residual.cpu().to_vector(), hits.cpu().to_vector()};
        };
        const auto folded = backward(false);
        for (const float g : folded[0])
            EXPECT_EQ(g, 0.0f);
        for (const float g : folded[1])
            EXPECT_EQ(g, 0.0f);
        for (const float h : folded[2])
            EXPECT_EQ(h, 0.0f);
        const auto seen = backward(true);
        EXPECT_GT(std::ranges::max(seen[1]), 0.0f);
        EXPECT_GT(std::ranges::max(seen[2]), 0.0f);
        const auto& grad = seen[0];
        for (int k = 0; k < K; ++k) {
            double reference = 0.0;
            for (int i = 0; i < n; ++i)
                reference += valid[i] ? basis[i][k] : 0.0f;
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(grad[3 * k + c], reference, 1e-3 * (1.0 + std::abs(reference))) << k << " " << c;
        }
    }
}

TEST(BackgroundShTest, NativeFisheyeSkyVotesUseRayDistanceBehindTheOpticalPlane) {
    using lfs::training::BackgroundSHTestAccess;
    constexpr float kShC0 = 0.28209479177387814f;
    constexpr size_t kCoeffs = static_cast<size_t>(sky::num_coeffs(3));
    constexpr size_t W = 128, H = 128;
    const std::array<float, 3> sky_rgb{0.31f, 0.49f, 0.66f}, forest_rgb{0.15f, 0.18f, 0.12f};
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        BackgroundSH sky_bg(3);
        std::vector<float> c_init(3u * kCoeffs, 0.0f);
        for (int c = 0; c < 3; ++c)
            c_init[static_cast<size_t>(c)] = (sky_rgb[static_cast<size_t>(c)] - sky::kColorOffset) / kShC0;
        sky_bg.set_prior_anchor(c_init, {0.0f, -1.0f, 0.0f});
        sky_bg.set_coefficient_values(c_init);
        const auto camera = native_fisheye(model);
        const auto view = BackgroundSHTestAccess::sky_camera(sky_bg, *camera);

        // 0: distant sky floater 95 degrees off axis, above the horizon and behind the optical plane.
        // 1: foreground splat 70 degrees off axis below the horizon, on the rendered surface 10 m away.
        // 2: splat 30 m away on the same ray, hidden behind that surface.
        const float up = static_cast<float>(95.0 * kPi / 180.0), down = static_cast<float>(70.0 * kPi / 180.0);
        const float3 sky_dir{0.0f, -std::sin(up), std::cos(up)}, ground_dir{0.0f, std::sin(down), std::cos(down)};
        const auto means = Tensor::from_vector(
            std::vector<float>{40.0f * sky_dir.x, 40.0f * sky_dir.y, 40.0f * sky_dir.z,
                               10.0f * ground_dir.x, 10.0f * ground_dir.y, 10.0f * ground_dir.z,
                               30.0f * ground_dir.x, 30.0f * ground_dir.y, 30.0f * ground_dir.z},
            {3, 3}, Device::CUDA);
        auto op = Tensor::from_vector(std::vector<float>{2.0f, 2.0f, 2.0f}, {3}, Device::CUDA);
        float2 sky_pixel, ground_pixel;
        float depth;
        ASSERT_TRUE(sky_kernels::project_camera_point(view, make_float3(40.0f * sky_dir.x, 40.0f * sky_dir.y, 40.0f * sky_dir.z),
                                                      sky_pixel, depth));
        ASSERT_TRUE(sky_kernels::project_camera_point(view, make_float3(10.0f * ground_dir.x, 10.0f * ground_dir.y, 10.0f * ground_dir.z),
                                                      ground_pixel, depth));
        ASSERT_GE(sky_pixel.y, 2.0f);
        ASSERT_LT(ground_pixel.y, static_cast<float>(H - 2));

        // Open sky everywhere, with an opaque forest surface 10 m away around splat 1.
        std::vector<float> photo(3 * W * H), alpha(W * H, 0.2f), rendered_depth(W * H, 0.2f * 50.0f);
        const int gx = static_cast<int>(std::floor(ground_pixel.x)), gy = static_cast<int>(std::floor(ground_pixel.y));
        for (size_t i = 0; i < W * H; ++i) {
            const bool surface = std::abs(static_cast<int>(i % W) - gx) <= 2 && std::abs(static_cast<int>(i / W) - gy) <= 2;
            for (size_t c = 0; c < 3; ++c)
                photo[c * W * H + i] = surface ? forest_rgb[c] : sky_rgb[c];
            if (surface) {
                alpha[i] = 0.9f;
                rendered_depth[i] = 0.9f * 10.0f;
            }
        }
        const auto photo_t = Tensor::from_vector(photo, {3, H, W}, Device::CUDA);
        const auto alpha_t = Tensor::from_vector(alpha, {H, W}, Device::CUDA);
        const auto depth_t = Tensor::from_vector(rendered_depth, {H, W}, Device::CUDA);
        const auto seal = Tensor::full({H, W}, -2.0f, Device::CUDA, DataType::Float32);
        auto vis = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
        auto sky_votes = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
        auto fg_votes = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
        for (int pass = 0; pass < 4; ++pass)
            ASSERT_TRUE(sky_bg.accumulate_sfm_sky_evidence(means, op, *camera, photo_t, photo_t, photo_t, seal, Tensor{},
                                                           alpha_t, depth_t, vis, sky_votes, fg_votes));
        EXPECT_EQ(vis.cpu().to_vector_int(), (std::vector<int>{4, 4, 0}));
        EXPECT_EQ(sky_votes.cpu().to_vector_int(), (std::vector<int>{4, 0, 0}));
        EXPECT_EQ(fg_votes.cpu().to_vector_int(), (std::vector<int>{0, 4, 0}));

        EXPECT_EQ(sky_bg.suppress_sfm_sky_redundant(op, vis, sky_votes, fg_votes, /*min_vis=*/4, /*min_sky_hits=*/3,
                                                    /*min_sky_to_fg_ratio=*/3),
                  1u);
        const auto opacity = op.cpu().to_vector();
        EXPECT_LT(opacity[0], -9.0f);
        EXPECT_GT(opacity[1], 1.5f);
        EXPECT_GT(opacity[2], 1.5f);
    }
}

TEST(BackgroundShTest, CalibratedFisheyeSeesOnlyRaysGutRenders) {
    using lfs::training::BackgroundSHTestAccess;
    namespace gut = gut_camera_model_test;
    constexpr float kShC0 = 0.28209479177387814f;
    constexpr int W = 100, H = 100;
    const std::array<float, 4> radial{-0.05f, 0.0f, 0.0f, 0.0f};
    // The lens folds at 2.582 rad, but GUT stops at the angle of the sensor corner, 70.7 px / 50 px = 1.414 rad. A
    // diagonal ray at 1.45 rad still lands inside the image, at (95.876, 4.124).
    const float theta = 1.45f;
    const std::vector<float> ray{std::sin(theta) / std::sqrt(2.0f), -std::sin(theta) / std::sqrt(2.0f), std::cos(theta)};
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        const bool prism = model == CameraModelType::THIN_PRISM_FISHEYE;
        const auto camera = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 50.0f, 50.0f, 50.0f, 50.0f,
            Tensor::from_vector(std::vector<float>(radial.begin(), radial.end()), {4}, Device::CPU),
            prism ? Tensor::zeros({4}, Device::CPU) : Tensor{}, model, "gut_limit", std::filesystem::path{},
            std::filesystem::path{}, W, H, 0);
        BackgroundSH sky_bg(3);
        const auto view = BackgroundSHTestAccess::sky_camera(sky_bg, *camera);
        ASSERT_TRUE(view.calibrated);
        EXPECT_NEAR(lfs::core::fisheye_radial_limit(view.distortion), 2.582, 1e-3);
        EXPECT_FLOAT_EQ(view.radial_limit, std::sqrt(2.0f));
        const auto gut_project = [&](const std::vector<float>& rays) {
            return prism ? gut::project(gut::ThinPrismCamera{{50.0f, 50.0f}, {50.0f, 50.0f}, {W, H}, radial, {}}, rays)
                         : gut::project(gut::OpenCvFisheyeCamera{{50.0f, 50.0f}, {50.0f, 50.0f}, {W, H}, radial}, rays);
        };
        const auto gut_unproject = [&](const std::vector<float>& points) {
            return prism ? gut::unproject(gut::ThinPrismCamera{{50.0f, 50.0f}, {50.0f, 50.0f}, {W, H}, radial, {}}, points)
                         : gut::unproject(gut::OpenCvFisheyeCamera{{50.0f, 50.0f}, {50.0f, 50.0f}, {W, H}, radial}, points);
        };

        const auto point = gut_project(ray);
        EXPECT_NEAR(point[0], 95.0f, 1e-2f);
        EXPECT_NEAR(point[1], 5.0f, 1e-2f);
        EXPECT_EQ(point[2], 0.0f);
        float2 pixel;
        float depth;
        EXPECT_FALSE(sky_kernels::project_camera_point(view, make_float3(ray[0], ray[1], ray[2]), pixel, depth));

        // Every pixel centre with a ray here has the same ray in GUT. Centres within 1e-4 rad of the limit are left
        // to rounding.
        std::vector<float> centres;
        for (int i = 0; i < W * H; ++i)
            centres.insert(centres.end(), {static_cast<float>(i % W) + 0.5f, static_cast<float>(i / W) + 0.5f});
        const auto gut_rays = gut_unproject(centres);
        int seen = 0, only_here = 0, only_gut = 0, differ = 0;
        for (int i = 0; i < W * H; ++i) {
            float dir[3];
            const bool here = sky_kernels::calibrated_camera_ray(view, i % W, i / W, dir);
            const bool there = gut_rays[4 * i + 3] != 0.0f;
            const float z = here ? dir[2] : there ? gut_rays[4 * i + 2]
                                                  : -2.0f;
            if (std::abs(std::acos(std::clamp(z, -1.0f, 1.0f)) - view.radial_limit) < 1e-4f)
                continue;
            seen += here && there;
            only_here += here && !there;
            only_gut += there && !here;
            if (here && there)
                for (int c = 0; c < 3; ++c)
                    differ += std::abs(dir[c] - gut_rays[4 * i + c]) > 1e-4f;
        }
        EXPECT_GT(seen, 9000);
        EXPECT_EQ(only_here, 0);
        EXPECT_EQ(only_gut, 0);
        EXPECT_EQ(differ, 0);

        // Astra counterexamples: nonzero thin-prism sx1 at (96, 6) and nonzero k4 at (96, 50) where GUT's fixed-point
        // / Newton inverse rejects rays that an unconstrained joint solver would accept.
        if (prism) {
            const std::array<float, 4> prism_coeffs{0.0f, 0.0f, 0.005f, 0.0f};
            const auto prism_cam = std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 50.0f, 50.0f, 50.0f, 50.0f,
                Tensor::from_vector(std::vector<float>(radial.begin(), radial.end()), {4}, Device::CPU),
                Tensor::from_vector(std::vector<float>(prism_coeffs.begin(), prism_coeffs.end()), {4}, Device::CPU),
                CameraModelType::THIN_PRISM_FISHEYE, "gut_prism_edge", std::filesystem::path{},
                std::filesystem::path{}, W, H, 1);
            const auto prism_view = BackgroundSHTestAccess::sky_camera(sky_bg, *prism_cam);
            const auto gut_edge = gut::unproject(
                gut::ThinPrismCamera{{50.0f, 50.0f}, {50.0f, 50.0f}, {W, H}, radial, prism_coeffs}, {96.5f, 6.5f});
            float edge_dir[3];
            EXPECT_EQ(gut_edge[3], 0.0f);
            EXPECT_FALSE(sky_kernels::calibrated_camera_ray(prism_view, 96, 6, edge_dir));
        } else {
            const std::array<float, 4> k4_radial{0.0f, 0.0f, 0.0f, -0.000025f};
            const auto k4_cam = std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 20.0f, 20.0f, 50.0f, 50.0f,
                Tensor::from_vector(std::vector<float>(k4_radial.begin(), k4_radial.end()), {4}, Device::CPU),
                Tensor{}, CameraModelType::FISHEYE, "gut_k4_edge", std::filesystem::path{},
                std::filesystem::path{}, W, H, 2);
            const auto k4_view = BackgroundSHTestAccess::sky_camera(sky_bg, *k4_cam);
            const auto gut_k4 = gut::unproject(
                gut::OpenCvFisheyeCamera{{20.0f, 20.0f}, {50.0f, 50.0f}, {W, H}, k4_radial}, {96.5f, 50.5f});
            float k4_dir[3];
            EXPECT_EQ(gut_k4[3], 0.0f);
            EXPECT_FALSE(sky_kernels::calibrated_camera_ray(k4_view, 96, 50, k4_dir));
        }

        // Splat 0 lies inside the limit, but the centre of its pixel (96, 6) lies 0.001 rad past it: that pixel is
        // held, so the splat casts neither a sky nor a surface vote. Splat 1 is well inside and casts both.
        float3 held_dir, seen_dir;
        ASSERT_TRUE(lfs::training::parent::unproject(sky_kernels::calibrated_lens(view), 96.05f, 6.95f,
                                                     view.radial_limit, held_dir));
        ASSERT_TRUE(lfs::training::parent::unproject(sky_kernels::calibrated_lens(view), 80.3f, 20.3f,
                                                     view.radial_limit, seen_dir));
        float dir[3];
        ASSERT_FALSE(sky_kernels::calibrated_camera_ray(view, 96, 6, dir));
        ASSERT_TRUE(sky_kernels::calibrated_camera_ray(view, 80, 20, dir));
        const std::array<float, 3> sky_rgb{0.31f, 0.49f, 0.66f};
        std::vector<float> c_init(3u * static_cast<size_t>(sky::num_coeffs(3)), 0.0f);
        for (size_t c = 0; c < 3; ++c)
            c_init[c] = (sky_rgb[c] - sky::kColorOffset) / kShC0;
        sky_bg.set_prior_anchor(c_init, {0.0f, -1.0f, 0.0f});
        sky_bg.set_coefficient_values(c_init);
        const auto means = Tensor::from_vector(
            std::vector<float>{10.0f * held_dir.x, 10.0f * held_dir.y, 10.0f * held_dir.z,
                               10.0f * seen_dir.x, 10.0f * seen_dir.y, 10.0f * seen_dir.z},
            {2, 3}, Device::CUDA);
        auto op = Tensor::from_vector(std::vector<float>{2.0f, 2.0f}, {2}, Device::CUDA);
        std::vector<float> photo(3 * W * H);
        for (size_t i = 0; i < photo.size(); ++i)
            photo[i] = sky_rgb[i / (W * H)];
        const auto photo_t = Tensor::from_vector(photo, {3, H, W}, Device::CUDA);
        auto vis = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
        auto sky_votes = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
        auto fg_votes = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
        // Open sky; then an opaque surface 10 m away that the render matches.
        for (const bool surface : {false, true}) {
            const auto seal = Tensor::full({H, W}, surface ? 0.0f : -2.0f, Device::CUDA, DataType::Float32);
            const auto alpha = Tensor::full({H, W}, surface ? 0.9f : 0.2f, Device::CUDA, DataType::Float32);
            const auto rendered_depth = Tensor::full({H, W}, surface ? 9.0f : 10.0f, Device::CUDA, DataType::Float32);
            ASSERT_TRUE(sky_bg.accumulate_sfm_sky_evidence(means, op, *camera, photo_t, photo_t, photo_t, seal, Tensor{},
                                                           alpha, rendered_depth, vis, sky_votes, fg_votes));
        }
        EXPECT_EQ(vis.cpu().to_vector_int(), (std::vector<int>{0, 2}));
        EXPECT_EQ(sky_votes.cpu().to_vector_int(), (std::vector<int>{0, 1}));
        EXPECT_EQ(fg_votes.cpu().to_vector_int(), (std::vector<int>{0, 1}));
    }

    // Degenerate intrinsics give the axis and no ray, a calibrated lens without a limit sees nothing, and a pinhole
    // sees nothing at infinite depth.
    sky_kernels::BackgroundShCamera camera{};
    camera.width = camera.height = 32;
    camera.cx = camera.cy = 16.0f;
    camera.fy = 40.0f;
    float dir[3] = {1.0f, 1.0f, 1.0f};
    float2 pixel;
    float depth;
    EXPECT_FALSE(sky_kernels::calibrated_camera_ray(camera, 3, 7, dir));
    EXPECT_EQ(dir[0], 0.0f);
    EXPECT_EQ(dir[1], 0.0f);
    EXPECT_EQ(dir[2], 1.0f);
    EXPECT_FALSE(sky_kernels::project_camera_point(camera, make_float3(0.1f, 0.1f, 2.0f), pixel, depth));
    camera.fx = 40.0f;
    EXPECT_TRUE(sky_kernels::calibrated_camera_ray(camera, 3, 7, dir));
    EXPECT_FALSE(sky_kernels::project_camera_point(
        camera, make_float3(0.1f, 0.1f, std::numeric_limits<float>::infinity()), pixel, depth));
    camera.model = sky::kModelFisheye;
    camera.calibrated = true;
    EXPECT_FALSE(sky_kernels::calibrated_camera_ray(camera, 16, 16, dir));
    EXPECT_FALSE(sky_kernels::project_camera_point(camera, make_float3(0.0f, 0.0f, 2.0f), pixel, depth));
    camera.radial_limit = 1.0f;
    camera.gut_max_angle = 1.0f;
    EXPECT_TRUE(sky_kernels::calibrated_camera_ray(camera, 16, 16, dir));
    EXPECT_TRUE(sky_kernels::project_camera_point(camera, make_float3(0.0f, 0.0f, 2.0f), pixel, depth));
}

TEST(BackgroundShTest, FastGSFisheyeSkySharesTheNativeLensDomain) {
    using lfs::training::BackgroundSHTestAccess;
    // k1 = -0.08 folds at 2.0412 rad. GUT stops at the sensor corner, 1.4142 rad; FastGS projects up to the fold and
    // its sky sees the same rays: the ray 1.6 rad off the axis lands at (949.83, 949.83).
    constexpr int size = 1000;
    const auto camera = std::make_shared<Camera>(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 500.0f, 500.0f, 500.0f, 500.0f,
        Tensor::from_vector(std::vector<float>{-0.08f}, {1}, Device::CPU), Tensor{}, CameraModelType::FISHEYE,
        "native_sky", std::filesystem::path{}, std::filesystem::path{}, size, size, 0);
    const auto lens = lfs::training::resolve_fastgs_lens(*camera);
    ASSERT_TRUE(lens.has_value());
    const float theta = 1.6f, azimuth = static_cast<float>(kPi / 4.0);
    const float3 ray = make_float3(std::sin(theta) * std::cos(azimuth), std::sin(theta) * std::sin(azimuth),
                                   std::cos(theta));
    float2 pixel;
    float depth;

    BackgroundSH gut_sky(3);
    const auto gut_view = BackgroundSHTestAccess::sky_camera(gut_sky, *camera);
    EXPECT_FALSE(gut_view.native_lens_domain);
    EXPECT_NEAR(gut_view.radial_limit, std::sqrt(2.0f), 1e-6f);
    EXPECT_FALSE(sky_kernels::project_camera_point(gut_view, ray, pixel, depth));

    BackgroundSH fast_sky(3);
    fast_sky.set_gut_lens_domain(false);
    const auto view = BackgroundSHTestAccess::sky_camera(fast_sky, *camera);
    ASSERT_TRUE(view.calibrated);
    EXPECT_TRUE(view.native_lens_domain);
    EXPECT_EQ(view.radial_limit, lens->domain_limit);
    ASSERT_TRUE(sky_kernels::project_camera_point(view, make_float3(2.0f * ray.x, 2.0f * ray.y, 2.0f * ray.z), pixel,
                                                  depth));
    EXPECT_NEAR(pixel.x, 949.833f, 1e-3f);
    EXPECT_NEAR(pixel.y, 949.833f, 1e-3f);
    EXPECT_NEAR(depth, 2.0f, 1e-5f);

    // A pixel has a sky ray exactly where FastGS's validity mask has one; centres within half a pixel of the image
    // radius at the limit are left to rounding.
    const auto validity = lfs::training::native_lens_validity(*camera, *lens, nullptr).cpu().to_vector_uint8();
    const double limit = lens->domain_limit;
    const double edge = 500.0 * limit * (1.0 + static_cast<double>(lens->distortion[0]) * limit * limit);
    int differ = 0, unreached = 0;
    for (int y = 0; y < size; y += 3) {
        for (int x = 0; x < size; x += 3) {
            if (std::abs(std::hypot(x + 0.5 - 500.0, y + 0.5 - 500.0) - edge) < 0.5)
                continue;
            float dir[3];
            const bool here = sky_kernels::calibrated_camera_ray(view, x, y, dir);
            differ += here != (validity[static_cast<size_t>(y) * size + x] != 0);
            unreached += !here;
        }
    }
    EXPECT_EQ(differ, 0);
    EXPECT_GT(unreached, 100);
}

TEST(BackgroundShTest, ParallaxFittingSharesTheFastGSLensDomain) {
    using lfs::training::BackgroundSHTestAccess;
    // Twelve views on a ring through a coefficient-free equidistant lens, f = 16 px. Their wide sky patch lies
    // 1.56 to 2.1 rad off the axis: past the 0.49 pi the uncalibrated GUT binning keeps, inside the FastGS lens.
    constexpr int width = 64;
    constexpr int height = 64;
    constexpr float focal = 16.0f;
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_parallax_native_lens_domain";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    std::vector<uint8_t> rgb(static_cast<size_t>(width * height * 3));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const bool central_sky = x >= 20 && x < 44 && y >= 22 && y < 32;
            const bool wide_sky = x >= 56 && y >= 20 && y < 28;
            const std::array<uint8_t, 3> color = central_sky || wide_sky ? std::array<uint8_t, 3>{209, 219, 235}
                                                                         : std::array<uint8_t, 3>{31, 41, 36};
            std::copy(color.begin(), color.end(), rgb.begin() + static_cast<std::ptrdiff_t>((y * width + x) * 3));
        }
    }
    const auto path = tmp / "ring.png";
    ASSERT_TRUE(lfs::core::save_png(path, rgb.data(), width, height, 3, 8, 1));
    const auto ring = [&](const CameraModelType model, const std::vector<float>& tangential) {
        std::vector<std::shared_ptr<Camera>> cameras;
        for (int i = 0; i < 12; ++i) {
            const double angle = 2.0 * kPi * i / 12.0;
            const std::vector<float> t = {static_cast<float>(-10.0 * std::cos(angle)), 0.0f,
                                          static_cast<float>(-10.0 * std::sin(angle))};
            cameras.push_back(std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::from_vector(t, {3}, Device::CPU), focal, focal, 32.0f, 32.0f,
                Tensor{},
                tangential.empty() ? Tensor{} : Tensor::from_vector(tangential, {tangential.size()}, Device::CPU),
                model, "ring_" + std::to_string(i), path, std::filesystem::path{}, width, height, i));
        }
        return cameras;
    };
    BackgroundSH gut_sky(3);
    BackgroundSH fast_sky(3);
    fast_sky.set_gut_lens_domain(false);

    // The sx1 = sy1 = -0.3 prism folds near 1.18 rad (det J_D = 1 - 0.6 (u + v)), far inside its radial pi.
    const auto prism = ring(CameraModelType::THIN_PRISM_FISHEYE, {0.0f, 0.0f, -0.3f, -0.3f});
    const auto prism_lens = lfs::training::resolve_fastgs_lens(*prism.front());
    ASSERT_TRUE(prism_lens.has_value());
    ASSERT_LT(prism_lens->domain_limit, 1.2f);
    const auto equidistant = ring(CameraModelType::FISHEYE, {});
    const auto equidistant_lens = lfs::training::resolve_fastgs_lens(*equidistant.front());
    ASSERT_TRUE(equidistant_lens.has_value());
    ASSERT_GT(equidistant_lens->domain_limit, 0.99f * static_cast<float>(kPi));
    for (const auto& [cameras, lens] : {std::pair{&prism, &*prism_lens}, std::pair{&equidistant, &*equidistant_lens}}) {
        const auto views = BackgroundSHTestAccess::parallax_views(fast_sky, *cameras);
        ASSERT_EQ(views.size(), cameras->size());
        for (const auto& view : views) {
            EXPECT_TRUE(view.native_lens_domain);
            EXPECT_EQ(view.fisheye_radial_limit, lens->domain_limit);
            EXPECT_EQ(view.num_distortion, lens->num_distortion);
            EXPECT_TRUE(std::equal(view.distortion.begin(), view.distortion.end(), std::begin(lens->distortion)));
        }
        for (const auto& view : BackgroundSHTestAccess::parallax_views(gut_sky, *cameras))
            EXPECT_FALSE(view.native_lens_domain);
    }
    EXPECT_GT(BackgroundSHTestAccess::parallax_views(gut_sky, prism).front().fisheye_radial_limit, 3.0f);

    ASSERT_FALSE(gut_sky.fit_parallax_prior(equidistant, false).closed_scene);
    ASSERT_FALSE(fast_sky.fit_parallax_prior(equidistant, false).closed_scene);
    std::filesystem::remove_all(tmp);
    const auto gut_prior = BackgroundSHTestAccess::prior_probability(gut_sky);
    const auto fast_prior = BackgroundSHTestAccess::prior_probability(fast_sky);
    ASSERT_EQ(fast_prior.size(), 64u * 32u);
    ASSERT_EQ(gut_prior.size(), fast_prior.size());
    const auto frame = BackgroundSHTestAccess::prior_frame(fast_sky);
    const glm::dvec3 e1(frame.e1[0], frame.e1[1], frame.e1[2]);
    const glm::dvec3 e2(frame.e2[0], frame.e2[1], frame.e2[2]);
    const glm::dvec3 up(frame.up[0], frame.up[1], frame.up[2]);
    std::vector<size_t> wide_bins;
    for (int y = 20; y < 28; ++y) {
        for (int x = 56; x < width; ++x) {
            double camera_direction[3];
            sky::camera_ray<double>(sky::kModelFisheye, x, y, width, height, focal, focal, 32.0, 32.0,
                                    camera_direction);
            const glm::dvec3 direction =
                glm::normalize(glm::dvec3(camera_direction[0], camera_direction[1], camera_direction[2]));
            const double elevation = std::asin(std::clamp(glm::dot(direction, up), -1.0, 1.0));
            const double azimuth = std::atan2(glm::dot(direction, e2), glm::dot(direction, e1));
            const int elevation_bin =
                std::clamp(static_cast<int>(std::floor((elevation + 0.5 * kPi) / kPi * 32.0)), 0, 31);
            const int azimuth_bin =
                std::clamp(static_cast<int>(std::floor((azimuth + kPi) / (2.0 * kPi) * 64.0)), 0, 63);
            wide_bins.push_back(static_cast<size_t>(elevation_bin * 64 + azimuth_bin));
        }
    }
    std::sort(wide_bins.begin(), wide_bins.end());
    wide_bins.erase(std::unique(wide_bins.begin(), wide_bins.end()), wide_bins.end());
    const auto fast_only = std::count_if(wide_bins.begin(), wide_bins.end(), [&](const size_t bin) {
        return fast_prior[bin] > 0.0f && gut_prior[bin] == 0.0f;
    });
    EXPECT_GT(fast_only, 0);
}

TEST(BackgroundShTest, CalibratedNativeSkyFloaterVotes) {
    using lfs::training::BackgroundSHTestAccess;
    constexpr size_t W = 128, H = 128;
    const std::array<float, 3> cap_center{0.0f, 0.0f, 0.0f};
    const auto seal = Tensor::full({H, W}, -2.0f, Device::CUDA, DataType::Float32);

    // 1) Calibrated FISHEYE and THIN_PRISM_FISHEYE: 95 deg behind-plane sky floater, above-horizon
    //    FG splat, occluded splat behind rendered radial depth, and rear-axis abstention.
    for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE}) {
        BackgroundSH sky_bg(3);
        sky_bg.set_gut_lens_domain(false);
        const auto camera = native_fisheye(model);
        const auto view = BackgroundSHTestAccess::sky_camera(sky_bg, *camera);
        ASSERT_TRUE(view.calibrated);

        const float sky_ang = static_cast<float>(95.0 * kPi / 180.0);
        const float fg_ang = static_cast<float>(40.0 * kPi / 180.0);
        const float3 p_sky{0.0f, -40.0f * std::sin(sky_ang), 40.0f * std::cos(sky_ang)};
        const float3 p_fg{4.0f, -10.0f * std::sin(fg_ang), 10.0f * std::cos(fg_ang)};
        const float3 p_occ{12.0f, -30.0f * std::sin(fg_ang), 30.0f * std::cos(fg_ang)};
        float2 fg_px{};
        float fg_depth = 0.0f;
        ASSERT_TRUE(sky_kernels::project_camera_point(view, p_fg, fg_px, fg_depth));
        const int gx = static_cast<int>(std::floor(fg_px.x));
        const int gy = static_cast<int>(std::floor(fg_px.y));

        std::vector<uint8_t> fg_bwd(W * H, 0u);
        std::vector<float> alpha(W * H, 0.2f), depth(W * H, 0.2f * 50.0f);
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                const int x = gx + dx, y = gy + dy;
                if (x >= 0 && x < static_cast<int>(W) && y >= 0 && y < static_cast<int>(H)) {
                    const size_t idx = static_cast<size_t>(y) * W + static_cast<size_t>(x);
                    fg_bwd[idx] = 255u;
                    alpha[idx] = 0.9f;
                    depth[idx] = 0.9f * fg_depth;
                }
            }
        }
        const auto means = Tensor::from_vector(
            std::vector<float>{p_sky.x, p_sky.y, p_sky.z, p_fg.x, p_fg.y, p_fg.z, p_occ.x, p_occ.y, p_occ.z, 0.0f, 0.0f, -10.0f},
            {4, 3}, Device::CUDA);
        const auto op = Tensor::from_vector(std::vector<float>{2.0f, 2.0f, 2.0f, 2.0f}, {4}, Device::CUDA);
        const auto fg_t = Tensor::from_blob(fg_bwd.data(), {H, W}, Device::CPU, DataType::UInt8).cuda();
        const auto alpha_t = Tensor::from_vector(alpha, {H, W}, Device::CUDA);
        const auto depth_t = Tensor::from_vector(depth, {H, W}, Device::CUDA);
        auto vis = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        auto sky_v = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        auto fg_v = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        sky_bg.accumulate_sky_floater_votes(means, op, Tensor{}, Tensor{}, *camera, seal, fg_t, alpha_t, depth_t,
                                            cap_center, 0.0f, vis, sky_v, fg_v);
        EXPECT_EQ(vis.cpu().to_vector_int(), (std::vector<int>{1, 1, 0, 0}));
        EXPECT_EQ(sky_v.cpu().to_vector_int(), (std::vector<int>{1, 0, 0, 0}));
        EXPECT_EQ(fg_v.cpu().to_vector_int(), (std::vector<int>{0, 1, 0, 0}));
    }

    // 2) Calibrated DistortedPerspective (OpenCV pinhole under FastGS): sky vote, FG vote, and z-depth occlusion.
    BackgroundSH p_sky_bg(3);
    p_sky_bg.set_gut_lens_domain(false);
    auto opencv_cam = std::make_shared<Camera>(
        Tensor::eye(3, Device::CUDA), Tensor::zeros({3}, Device::CUDA), 80.0f, 80.0f, 64.0f, 64.0f,
        Tensor::from_vector(std::vector<float>{-0.12f, 0.03f}, {2}, Device::CPU),
        Tensor::from_vector(std::vector<float>{0.001f, -0.001f}, {2}, Device::CPU),
        CameraModelType::PINHOLE, "opencv_sky_votes", "", std::filesystem::path{}, static_cast<int>(W),
        static_cast<int>(H), 0);
    const auto p_view = BackgroundSHTestAccess::sky_camera(p_sky_bg, *opencv_cam);
    ASSERT_TRUE(p_view.calibrated && p_view.model == sky::kModelPinhole);
    const float3 ps{-2.0f, -6.0f, 20.0f}, pf{3.0f, -3.0f, 10.0f}, po{9.0f, -9.0f, 30.0f};
    float2 pfg_px{};
    float pfg_z = 0.0f;
    ASSERT_TRUE(sky_kernels::project_camera_point(p_view, pf, pfg_px, pfg_z));
    EXPECT_NEAR(pfg_z, 10.0f, 1e-4f);
    std::vector<uint8_t> fg_bwd(W * H, 0u);
    std::vector<float> alpha(W * H, 0.1f), depth(W * H, 0.1f * 50.0f);
    const int px0 = static_cast<int>(std::floor(pfg_px.x)), py0 = static_cast<int>(std::floor(pfg_px.y));
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int x = px0 + dx, y = py0 + dy;
            if (x >= 0 && x < static_cast<int>(W) && y >= 0 && y < static_cast<int>(H)) {
                const size_t idx = static_cast<size_t>(y) * W + static_cast<size_t>(x);
                fg_bwd[idx] = 255u;
                alpha[idx] = 0.9f;
                depth[idx] = 0.9f * pfg_z;
            }
        }
    }
    const auto means = Tensor::from_vector(
        std::vector<float>{ps.x, ps.y, ps.z, pf.x, pf.y, pf.z, po.x, po.y, po.z}, {3, 3}, Device::CUDA);
    const auto op = Tensor::from_vector(std::vector<float>{2.0f, 2.0f, 2.0f}, {3}, Device::CUDA);
    auto vis = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
    auto sky_v = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
    auto fg_v = Tensor::zeros({3}, Device::CUDA, DataType::Int32);
    p_sky_bg.accumulate_sky_floater_votes(means, op, Tensor{}, Tensor{}, *opencv_cam, seal,
                                          Tensor::from_blob(fg_bwd.data(), {H, W}, Device::CPU, DataType::UInt8).cuda(),
                                          Tensor::from_vector(alpha, {H, W}, Device::CUDA),
                                          Tensor::from_vector(depth, {H, W}, Device::CUDA),
                                          cap_center, 0.0f, vis, sky_v, fg_v);
    EXPECT_EQ(vis.cpu().to_vector_int(), (std::vector<int>{1, 1, 0}));
    EXPECT_EQ(sky_v.cpu().to_vector_int(), (std::vector<int>{1, 0, 0}));
    EXPECT_EQ(fg_v.cpu().to_vector_int(), (std::vector<int>{0, 1, 0}));
}
