/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Equirectangular training background: the panorama a training camera sees at pixel (x, y) is the one the viewport
// environment shows at the same pixel when it looks through that camera, and the yaw estimate recovers a known
// rotation.

#include "core/camera.hpp"
#include "core/tensor.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/environment_math.hpp"
#include "training/components/equirect_yaw.hpp"
#include "training/kernels/background_equirect.hpp"
#include "training/kernels/background_equirect_math.hpp"

#include <array>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <glm/glm.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <vector>

namespace {

    using lfs::core::Camera;
    using lfs::core::CameraModelType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    namespace envmath = lfs::rendering::envmath;
    namespace eqr = lfs::training::background_equirect;
    namespace sky = lfs::training::background_sh;

    constexpr float kPi = 3.14159265358979323846f;

    // Row-major world-to-camera rotation: yaw about +Y (dataset down axis), then pitch about camera X.
    std::array<float, 9> rotation(const float yaw, const float pitch) {
        const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
        return {cy, 0.0f, -sy, sp * sy, cp, sp * cy, cp * sy, -sp, cp * cy};
    }

    std::array<float, 12> w2c_rows(const std::array<float, 9>& r) {
        return {r[0], r[1], r[2], 0.0f, r[3], r[4], r[5], 0.0f, r[6], r[7], r[8], 0.0f};
    }

    float wrap01(const float u) { return u - std::floor(u); }

    // A smooth, non-symmetric test panorama [3, H, W].
    std::vector<float> make_panorama(const int w, const int h) {
        std::vector<float> pano(static_cast<size_t>(3 * w * h));
        const size_t plane = static_cast<size_t>(w) * h;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const float lon = 2.0f * kPi * (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                const float lat = kPi * (0.5f - (static_cast<float>(y) + 0.5f) / static_cast<float>(h));
                const float base = 0.45f + 0.2f * std::sin(lon + 0.7f) * std::cos(lat) +
                                   0.12f * std::sin(3.0f * lon - 1.3f + 2.0f * lat) +
                                   0.08f * std::cos(5.0f * lon + 0.4f) * std::cos(3.0f * lat);
                const size_t i = static_cast<size_t>(y) * w + x;
                pano[i] = base;
                pano[plane + i] = 0.9f * base + 0.05f;
                pano[2 * plane + i] = 1.1f * base - 0.03f;
            }
        return pano;
    }

} // namespace

TEST(BackgroundEquirect, UvMatchesViewportEnvironmentForSameCamera) {
    // The viewport displays a dataset camera with visualizerCameraPoseFromDataWorldToCamera and samples its
    // environment with environmentWorldDirection, rotateAroundY and equirectUvForDirection. Training must land on
    // the same panorama texel for every pixel and rotation.
    const int w = 40, h = 30;
    const float fx = 33.0f, fy = 31.0f, cx = 19.0f, cy = 16.5f;
    for (const auto [yaw, pitch] : {std::pair{0.0f, 0.0f}, std::pair{0.9f, -0.3f}, std::pair{-2.4f, 0.6f}}) {
        const auto r = rotation(yaw, pitch);
        const auto w2c = w2c_rows(r);
        const glm::mat3 data_w2c(r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]); // column-major of rows r
        const auto pose = lfs::rendering::visualizerCameraPoseFromDataWorldToCamera(
            data_w2c, glm::vec3(0.4f, -0.2f, 1.3f), lfs::rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f)));
        for (const float env_rotation_deg : {0.0f, -18.0f, 137.5f}) {
            const float rad = env_rotation_deg * kPi / 180.0f;
            for (int y = 0; y < h; y += 3)
                for (int x = 0; x < w; x += 3) {
                    float dir[3];
                    eqr::pixel_data_direction(w2c.data(), sky::kModelPinhole, x, y, w, h, fx, fy, cx, cy, dir);
                    const auto train_uv = eqr::uv_for_data_direction(dir[0], dir[1], dir[2], std::cos(rad),
                                                                     std::sin(rad));

                    const auto view_dir = envmath::environmentWorldDirection(
                        static_cast<float>(x), static_cast<float>(y), static_cast<float>(w), static_cast<float>(h),
                        false, fx, fy, cx, cy, &pose.rotation[0][0]);
                    const auto view_uv =
                        envmath::equirectUvForDirection(envmath::normalized(envmath::rotateAroundY(view_dir, rad)));

                    const float du = std::fabs(wrap01(train_uv.u - view_uv.u + 0.5f) - 0.5f);
                    EXPECT_LT(du, 1e-4f) << "x=" << x << " y=" << y << " yaw=" << yaw << " rot=" << env_rotation_deg;
                    EXPECT_NEAR(train_uv.v, view_uv.v, 1e-4f);
                }
        }
    }
}

TEST(BackgroundEquirect, DatasetDownIsPanoramaBottom) {
    // Dataset +Y points down; the panorama's bottom row (v = 1) is straight down.
    EXPECT_NEAR(eqr::uv_for_data_direction(0.0f, 1.0f, 0.0f, 1.0f, 0.0f).v, 1.0f, 1e-5f);
    EXPECT_NEAR(eqr::uv_for_data_direction(0.0f, -1.0f, 0.0f, 1.0f, 0.0f).v, 0.0f, 1e-5f);
    // Dataset +Z (camera forward at identity) is visualizer -Z, the panorama centre.
    const auto uv = eqr::uv_for_data_direction(0.0f, 0.0f, 1.0f, 1.0f, 0.0f);
    EXPECT_NEAR(uv.u, 0.5f, 1e-5f);
    EXPECT_NEAR(uv.v, 0.5f, 1e-5f);
}

TEST(BackgroundEquirect, YawShiftMatchesRotation) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (int i = 0; i < 200; ++i) {
        const envmath::Vec3 d = envmath::normalized({unit(rng), unit(rng), unit(rng)});
        const float yaw = unit(rng) * kPi;
        const auto rotated = eqr::uv_for_data_direction(d.x, d.y, d.z, std::cos(yaw), std::sin(yaw));
        const auto base = eqr::uv_for_data_direction(d.x, d.y, d.z, 1.0f, 0.0f);
        const float du = std::fabs(wrap01(eqr::shift_u_for_yaw(base.u, yaw) - rotated.u + 0.5f) - 0.5f);
        EXPECT_LT(du, 1e-4f);
        EXPECT_NEAR(base.v, rotated.v, 1e-5f);
    }
}

TEST(BackgroundEquirect, EstimatesKnownYaw) {
    const int pw = 256, ph = 128;
    const auto pano = make_panorama(pw, ph);
    const lfs::training::EquirectPanoramaView view{.chw = pano.data(), .width = pw, .height = ph};

    const float true_yaw_deg = -18.0f;
    const float true_yaw = true_yaw_deg * kPi / 180.0f;
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.02f);
    std::vector<lfs::training::EquirectYawFrame> frames;
    for (int f = 0; f < 8; ++f) {
        const auto r = rotation(2.0f * kPi * f / 8.0f, 0.2f * (unit(rng) - 0.5f));
        const auto w2c = w2c_rows(r);
        const float gain = 0.6f + 0.8f * unit(rng), offset = 0.1f * unit(rng); // exposure differs per photo
        lfs::training::EquirectYawFrame frame;
        for (int k = 0; k < 600; ++k) {
            const int x = static_cast<int>(unit(rng) * 64.0f), y = static_cast<int>(unit(rng) * 48.0f);
            float dir[3];
            eqr::pixel_data_direction(w2c.data(), sky::kModelPinhole, x, y, 64, 48, 40.0f, 40.0f, 32.0f, 24.0f, dir);
            const auto uv = eqr::uv_for_data_direction(dir[0], dir[1], dir[2], std::cos(true_yaw), std::sin(true_yaw));
            const auto rgb = eqr::sample_chw(pano.data(), pw, ph, uv.u, uv.v);
            frame.directions.insert(frame.directions.end(), {dir[0], dir[1], dir[2]});
            frame.luminance.push_back(gain * (rgb.x + rgb.y + rgb.z) / 3.0f + offset + noise(rng));
        }
        frames.push_back(std::move(frame));
    }

    const auto estimate = lfs::training::estimate_equirect_yaw(view, frames);
    ASSERT_TRUE(estimate.has_value());
    EXPECT_TRUE(estimate->confident);
    EXPECT_NEAR(estimate->degrees, true_yaw_deg, 0.3f);
    EXPECT_GT(estimate->score, 0.8f);
    EXPECT_EQ(estimate->frames, 8);
}

TEST(BackgroundEquirect, FlatPanoramaIsNotConfident) {
    const int pw = 64, ph = 32;
    const std::vector<float> pano(static_cast<size_t>(3 * pw * ph), 0.5f);
    const lfs::training::EquirectPanoramaView view{.chw = pano.data(), .width = pw, .height = ph};
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    lfs::training::EquirectYawFrame frame;
    for (int k = 0; k < 500; ++k) {
        const auto d = envmath::normalized({unit(rng), unit(rng), unit(rng)});
        frame.directions.insert(frame.directions.end(), {d.x, d.y, d.z});
        frame.luminance.push_back(0.5f + 0.3f * unit(rng));
    }
    const std::vector frames{frame};
    const auto estimate = lfs::training::estimate_equirect_yaw(view, frames);
    ASSERT_TRUE(estimate.has_value());
    EXPECT_FALSE(estimate->confident);

    EXPECT_FALSE(lfs::training::estimate_equirect_yaw(view, {}).has_value());
}

TEST(BackgroundEquirect, KernelMatchesHostSampling) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "no CUDA device";
    const int pw = 96, ph = 48, w = 32, h = 24;
    const auto pano = make_panorama(pw, ph);
    const auto r = rotation(0.8f, -0.25f);
    auto rot = Tensor::from_vector(std::vector<float>(r.begin(), r.end()), {3, 3}, Device::CPU);
    auto t = Tensor::from_vector(std::vector<float>{0.3f, -0.2f, 1.1f}, {3}, Device::CPU);
    const Camera cam(rot, t, 24.0f, 22.0f, w * 0.5f, h * 0.5f, Tensor{}, Tensor{}, CameraModelType::PINHOLE, "eqr",
                     std::filesystem::path{}, std::filesystem::path{}, w, h, 0);

    const auto pano_gpu = Tensor::from_vector(pano, {3, static_cast<size_t>(ph), static_cast<size_t>(pw)}, Device::CUDA);
    auto out = Tensor::empty({3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const auto [fx, fy, cx, cy] = cam.get_intrinsics();
    const lfs::training::kernels::BackgroundShCamera view{.world_to_camera = cam.world_view_transform_ptr(),
                                                          .fx = fx,
                                                          .fy = fy,
                                                          .cx = cx,
                                                          .cy = cy,
                                                          .width = w,
                                                          .height = h,
                                                          .model = sky::kModelPinhole};
    const float yaw_deg = 33.0f;
    lfs::training::kernels::launch_equirect_background(pano_gpu.ptr<float>(), pw, ph, view, yaw_deg,
                                                       out.ptr<float>(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = out.cpu().to_vector();
    const auto w2c = cam.world_view_transform().cpu().to_vector();
    const float yaw = yaw_deg * kPi / 180.0f;
    const size_t n = static_cast<size_t>(w) * h;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            float dir[3];
            eqr::pixel_data_direction(w2c.data(), sky::kModelPinhole, x, y, w, h, fx, fy, cx, cy, dir);
            const auto uv = eqr::uv_for_data_direction(dir[0], dir[1], dir[2], std::cos(yaw), std::sin(yaw));
            const auto rgb = eqr::sample_chw(pano.data(), pw, ph, uv.u, uv.v);
            const size_t i = static_cast<size_t>(y) * w + x;
            EXPECT_NEAR(got[i], rgb.x, 2e-3f);
            EXPECT_NEAR(got[n + i], rgb.y, 2e-3f);
            EXPECT_NEAR(got[2 * n + i], rgb.z, 2e-3f);
        }
}
