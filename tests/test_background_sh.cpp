/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/components/background_sh.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/background_sh_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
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
