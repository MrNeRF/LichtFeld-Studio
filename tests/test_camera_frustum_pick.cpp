/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/camera_lens_geometry.hpp"
#include "io/formats/colmap.hpp"
#include "rendering/camera_interaction_service.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering.hpp"
#include "scene/scene_manager.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <span>
#include <tuple>
#include <vector>

namespace {
    using lfs::core::Camera;
    using lfs::rendering::CameraFrustumPickRequest;
    using lfs::rendering::RenderingEngine;

    class CameraFrustumPickTest : public ::testing::Test {
    protected:
        void SetUp() override {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
                GTEST_SKIP() << "requires CUDA";
            const auto model = std::filesystem::path(PROJECT_ROOT_PATH) / "data" / "bicycle" / "sparse" / "0";
            if (!std::filesystem::exists(model))
                GTEST_SKIP() << "missing data/bicycle/sparse/0";
            auto loaded = lfs::io::read_colmap_cameras_only(model);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
            owned_cameras = std::move(std::get<0>(*loaded));
            ASSERT_GT(owned_cameras.size(), 100u);
            cameras.assign(owned_cameras.begin(), owned_cameras.end());

            // The first camera becomes the origin, three units ahead of the viewer, so the rig fills the view.
            auto rotation = owned_cameras.front()->R().cpu();
            auto translation = owned_cameras.front()->T().cpu();
            auto r = rotation.accessor<float, 2>();
            auto t = translation.accessor<float, 1>();
            glm::mat4 world_to_camera(1.0f);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col)
                    world_to_camera[col][row] = r(row, col);
                world_to_camera[3][row] = t(row);
            }
            request.scene_transform =
                glm::inverse(glm::inverse(world_to_camera) * lfs::rendering::DATA_TO_VISUALIZER_CAMERA_AXES_4);
            request.viewport_size = {1600.0f, 1000.0f};
            request.viewport.size = {1600, 1000};
            request.viewport.rotation = glm::mat3(1.0f);
            request.viewport.translation = {0.0f, 0.0f, 3.0f};
            request.scale = 0.4f;
        }

        std::vector<int> pickGrid(RenderingEngine& engine) {
            std::vector<int> picks;
            for (float y = 0.0f; y < request.viewport_size.y; y += 16.0f) {
                for (float x = 0.0f; x < request.viewport_size.x; x += 16.0f) {
                    request.mouse_pos = {x, y};
                    const auto picked = engine.pickCameraFrustum(cameras, request);
                    EXPECT_TRUE(picked.has_value());
                    picks.push_back(picked.value_or(-2));
                }
            }
            return picks;
        }

        std::vector<int> uncachedPickGrid() {
            const auto engine = RenderingEngine::create();
            return pickGrid(*engine);
        }

        std::vector<std::shared_ptr<Camera>> owned_cameras;
        std::vector<std::shared_ptr<const Camera>> cameras;
        CameraFrustumPickRequest request;
    };

    // A frustum cache that misses any of these inputs returns the picks of the previous state.
    TEST_F(CameraFrustumPickTest, CachedFrustumsFollowEveryInputChange) {
        const auto engine = RenderingEngine::create();
        const auto initial = pickGrid(*engine);
        EXPECT_GT(std::count_if(initial.begin(), initial.end(), [](const int uid) { return uid >= 0; }), 100);
        EXPECT_EQ(pickGrid(*engine), initial);

        const auto expect_changed_and_uncached = [&] {
            const auto picks = pickGrid(*engine);
            EXPECT_NE(picks, initial);
            EXPECT_EQ(picks, uncachedPickGrid());
        };

        request.scale = 0.6f;
        expect_changed_and_uncached();
        request.scale = 0.4f;

        std::vector<glm::mat4> moved(cameras.size(), request.scene_transform);
        for (size_t i = 0; i < moved.size(); i += 2)
            moved[i] = glm::translate(glm::mat4(1.0f), glm::vec3(0.3f, 0.0f, 0.0f)) * moved[i];
        request.scene_transforms = moved;
        expect_changed_and_uncached();
        request.scene_transforms = {};

        cameras.resize(cameras.size() / 2);
        expect_changed_and_uncached();
        cameras.assign(owned_cameras.begin(), owned_cameras.end());

        // Undistortion rewrites the calibration of the scene's own camera objects.
        for (const auto& camera : owned_cameras) {
            lfs::core::UndistortParams params{};
            params.dst_fx = camera->focal_x();
            params.dst_fy = camera->focal_y();
            params.dst_cx = camera->center_x() * 0.5f;
            params.dst_cy = camera->center_y() * 0.5f;
            params.dst_width = camera->camera_width() / 2;
            params.dst_height = camera->camera_height() / 2;
            camera->adopt_undistortion(params);
            camera->prepare_undistortion();
        }
        expect_changed_and_uncached();
    }

    namespace {
        std::shared_ptr<Camera> makeSyntheticCamera(
            const lfs::core::CameraModelType model,
            const int width,
            const int height,
            const float fx,
            const float fy,
            const std::vector<float>& radial,
            const std::vector<float>& tangential,
            const int uid) {
            auto r = lfs::core::Tensor::eye(3, lfs::core::Device::CPU);
            auto t = lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU);
            auto rad = radial.empty()
                           ? lfs::core::Tensor::empty({0}, lfs::core::Device::CPU, lfs::core::DataType::Float32)
                           : lfs::core::Tensor::from_vector(radial, {radial.size()}, lfs::core::Device::CPU);
            auto tan = tangential.empty()
                           ? lfs::core::Tensor::empty({0}, lfs::core::Device::CPU, lfs::core::DataType::Float32)
                           : lfs::core::Tensor::from_vector(tangential, {tangential.size()}, lfs::core::Device::CPU);
            return std::make_shared<Camera>(
                r, t, fx, fy, width * 0.5f, height * 0.5f,
                std::move(rad), std::move(tan), model,
                "cam_" + std::to_string(uid), std::filesystem::path{}, std::filesystem::path{},
                width, height, uid);
        }
    } // namespace

    TEST(CameraLensGeometryTest, AllLensModelsProduceDistinctOpticallyAccurateShapes) {
        using namespace lfs::core;
        constexpr float kPi = std::numbers::pi_v<float>;

        const auto lensSpec = [](const CameraModelType model, const int width, const int height,
                                 const float fx, const float fy,
                                 const std::vector<float>& radial = {}, const std::vector<float>& tangential = {}) {
            std::array<float, 12> distortion{};
            const int count = packCameraDistortion(model, radial, tangential, std::span<float, 12>(distortion));
            return computeCameraLensSpec(model, width, height, fx, fy, width * 0.5f, height * 0.5f,
                                         distortion.data(), count);
        };

        // 1. Anisotropic pinhole respects both FoVx and FoVy.
        const auto pinhole_spec = lensSpec(CameraModelType::PINHOLE, 1600, 900, 800.0f, 900.0f);
        EXPECT_EQ(pinhole_spec.shape, CameraLensShape::Pinhole);
        EXPECT_EQ(cameraLensEdgeCount(pinhole_spec.shape), kPinholeLensEdgeCount);
        EXPECT_NEAR(pinhole_spec.half_width, 1.0f, 1e-3f);
        EXPECT_NEAR(pinhole_spec.half_height, 0.5f, 1e-3f);

        // 2. Orthographic produces parallel box prism (front and back faces identical size).
        const auto ortho_spec = lensSpec(CameraModelType::ORTHO, 1600, 800, 800.0f, 800.0f);
        EXPECT_EQ(ortho_spec.shape, CameraLensShape::Orthographic);
        EXPECT_EQ(cameraLensEdgeCount(ortho_spec.shape), kOrthoLensEdgeCount);
        glm::vec3 front_a{}, front_b{}, back_a{}, back_b{};
        bool is_arrow = false;
        ASSERT_TRUE(cameraLensEdgeLocal(ortho_spec, 0, front_a, front_b, is_arrow));
        ASSERT_TRUE(cameraLensEdgeLocal(ortho_spec, 4, back_a, back_b, is_arrow));
        EXPECT_FLOAT_EQ(front_a.x, back_a.x);
        EXPECT_FLOAT_EQ(front_a.y, back_a.y);
        EXPECT_FLOAT_EQ(front_a.z, -1.0f);
        EXPECT_FLOAT_EQ(back_a.z, 0.0f);

        // 3. Super-hemispherical 200-degree circular fisheye wraps past equator (z > 0 at rim).
        // Equidistant: half_px / f = theta_rad -> 1440 / 825 = 1.745 rad (~100 deg half-FOV, 200 deg full FOV).
        const auto fe200_spec = lensSpec(CameraModelType::FISHEYE, 2880, 2880, 825.0f, 825.0f, {0.0f, 0.0f, 0.0f, 0.0f});
        EXPECT_EQ(fe200_spec.shape, CameraLensShape::Fisheye);
        EXPECT_EQ(cameraLensEdgeCount(fe200_spec.shape), kFisheyeLensEdgeCount);
        EXPECT_GT(fe200_spec.theta_x, kPi * 0.5f);
        EXPECT_NEAR(fe200_spec.theta_x, 1440.0f / 825.0f, 1e-2f);
        EXPECT_NEAR(fe200_spec.theta_y, 1440.0f / 825.0f, 1e-2f);
        const glm::vec3 rim_pt = fisheyeDomePointLocal(1.0f, 0.0f, fe200_spec.theta_x, fe200_spec.theta_y);
        EXPECT_GT(rim_pt.z, 0.0f); // Super-hemispherical rim curves behind optical center plane!
        EXPECT_NEAR(glm::length(rim_pt), kFisheyeDomeRadius, 1e-4f);

        // 4. Wide 16:10 thin-prism fisheye produces an elliptical spherical cap (theta_x > theta_y).
        const auto tp_spec = lensSpec(CameraModelType::THIN_PRISM_FISHEYE, 1920, 1200, 720.0f, 720.0f,
                                      {-0.03f, 0.005f, 0.0f, 0.0f}, {0.001f, -0.001f, 0.0f, 0.0f});
        EXPECT_EQ(tp_spec.shape, CameraLensShape::Fisheye);
        EXPECT_GT(tp_spec.theta_x, tp_spec.theta_y + 0.25f);

        // 5. Equirectangular produces a UNIFORM 360-degree sphere (no 2:1 ellipsoid stretch).
        const auto eq_spec = lensSpec(CameraModelType::EQUIRECTANGULAR, 4096, 2048, 20.0f, 20.0f);
        EXPECT_EQ(eq_spec.shape, CameraLensShape::Equirectangular);
        EXPECT_EQ(cameraLensEdgeCount(eq_spec.shape), kEquirectLensEdgeCount);
        const glm::mat4 eq_model = cameraLensModelMatrix(eq_spec, glm::mat4(1.0f), 1.0f);
        EXPECT_NEAR(glm::length(glm::vec3(eq_model[0])), 1.0f, 1e-5f);
        EXPECT_NEAR(glm::length(glm::vec3(eq_model[1])), 1.0f, 1e-5f);
        EXPECT_NEAR(glm::length(glm::vec3(eq_model[2])), 1.0f, 1e-5f);
        float max_x = 0.0f, max_y = 0.0f, max_z = 0.0f;
        for (uint32_t e = 0; e < kEquirectLensRingSegments * 3u; ++e) {
            glm::vec3 a{}, b{};
            ASSERT_TRUE(cameraLensEdgeLocal(eq_spec, e, a, b, is_arrow));
            EXPECT_NEAR(glm::length(a), kEquirectSphereRadius, 1e-4f);
            max_x = std::max(max_x, std::abs(a.x));
            max_y = std::max(max_y, std::abs(a.y));
            max_z = std::max(max_z, std::abs(a.z));
        }
        EXPECT_NEAR(max_x, kEquirectSphereRadius, 1e-3f);
        EXPECT_NEAR(max_y, kEquirectSphereRadius, 1e-3f);
        EXPECT_NEAR(max_z, kEquirectSphereRadius, 1e-3f);
    }

    TEST(CameraLensGeometryTest, HalfFovFollowsTheCalibratedLens) {
        using namespace lfs::core;
        constexpr float kPi = std::numbers::pi_v<float>;
        constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
        constexpr float kInf = std::numeric_limits<float>::infinity();

        const auto half_fov = [](const CameraModelType model, const int width, const int height,
                                 const float fx, const float fy,
                                 const std::vector<float>& radial = {}, const std::vector<float>& tangential = {}) {
            std::array<float, 12> distortion{};
            const int count = packCameraDistortion(model, radial, tangential, std::span<float, 12>(distortion));
            return computeCameraHalfFov(model, width, height, fx, fy, width * 0.5f, height * 0.5f,
                                        distortion.data(), count);
        };
        // Angle at which increasing(theta) reaches the normalized image edge.
        const auto edge_angle = [](const double edge, const auto& increasing) {
            double lo = 0.0, hi = 0.5 * std::numbers::pi;
            for (int i = 0; i < 60; ++i) {
                const double mid = 0.5 * (lo + hi);
                (increasing(mid) < edge ? lo : hi) = mid;
            }
            return static_cast<float>(lo);
        };

        // Pinhole: the wider axis decides, in either orientation, down to the one-degree minimum.
        EXPECT_NEAR(half_fov(CameraModelType::PINHOLE, 1600, 900, 800.0f, 900.0f), 0.25f * kPi, 1e-6f);
        EXPECT_NEAR(half_fov(CameraModelType::PINHOLE, 900, 1600, 900.0f, 800.0f), 0.25f * kPi, 1e-6f);
        EXPECT_FLOAT_EQ(half_fov(CameraModelType::PINHOLE, 100, 100, 1e6f, 1e6f), kPi / 180.0f);

        // A panorama sees the whole sphere. Its loaders store a placeholder focal length.
        EXPECT_FLOAT_EQ(half_fov(CameraModelType::EQUIRECTANGULAR, 4096, 2048, 20.0f, 20.0f), kPi);
        EXPECT_FLOAT_EQ(half_fov(CameraModelType::EQUIRECTANGULAR, 4096, 2048, 0.0f, 0.0f), kPi);

        // Fisheye: the image edge lies at radius 1, which is also its angle only without distortion.
        const auto fisheye = [&](const std::vector<float>& radial) {
            return half_fov(CameraModelType::FISHEYE, 1600, 1200, 800.0f, 800.0f, radial);
        };
        EXPECT_NEAR(fisheye({}), 1.0f, 1e-5f);
        for (const double k1 : {0.1, -0.05}) {
            const float expected = edge_angle(1.0, [k1](const double t) { return t * (1.0 + k1 * t * t); });
            EXPECT_GT(std::abs(expected - 1.0f), 0.05f);
            EXPECT_NEAR(fisheye({static_cast<float>(k1)}), expected, 1e-5f);
            EXPECT_NEAR(half_fov(CameraModelType::THIN_PRISM_FISHEYE, 1600, 1200, 800.0f, 800.0f,
                                 {static_cast<float>(k1), 0.0f, 0.0f, 0.0f}),
                        expected, 1e-5f);
        }
        // Prism terms shift the two ends of an axis apart; the half angle is their mean.
        const float right = edge_angle(1.0, [](const double t) { return t + 0.05 * t * t; });
        const float left = edge_angle(1.0, [](const double t) { return t - 0.05 * t * t; });
        EXPECT_NEAR(half_fov(CameraModelType::THIN_PRISM_FISHEYE, 1600, 1200, 800.0f, 800.0f, {},
                             {0.0f, 0.0f, 0.05f, 0.0f}),
                    0.5f * (left + right), 1e-5f);
        // A 200-degree lens counts as a hemisphere.
        EXPECT_FLOAT_EQ(half_fov(CameraModelType::FISHEYE, 2880, 2880, 825.0f, 825.0f), 0.5f * kPi);

        // Undistortion leaves the model name and coefficients of the source lens beside pinhole intrinsics.
        for (const auto model : {CameraModelType::FISHEYE, CameraModelType::THIN_PRISM_FISHEYE,
                                 CameraModelType::PINHOLE}) {
            EXPECT_EQ(calibratedCameraModel(model, false), model);
            EXPECT_EQ(calibratedCameraModel(model, true), CameraModelType::PINHOLE);
            const std::array<float, 4> source_distortion{0.1f, 0.0f, 0.0f, 0.0f};
            EXPECT_NEAR(computeCameraHalfFov(calibratedCameraModel(model, true), 1600, 1200, 800.0f, 800.0f,
                                             800.0f, 600.0f, source_distortion.data(), 4),
                        0.25f * kPi, 1e-6f);
        }

        // Unusable intrinsics give the minimum, unusable coefficients and principal points a finite angle.
        for (const auto model : {CameraModelType::PINHOLE, CameraModelType::FISHEYE,
                                 CameraModelType::THIN_PRISM_FISHEYE, CameraModelType::ORTHO}) {
            for (const float focal : {0.0f, -800.0f, kNan, kInf}) {
                EXPECT_FLOAT_EQ(half_fov(model, 1600, 1200, focal, 800.0f), kPi / 180.0f);
                EXPECT_FLOAT_EQ(half_fov(model, 1600, 1200, 800.0f, focal), kPi / 180.0f);
            }
            EXPECT_FLOAT_EQ(half_fov(model, 0, 1200, 800.0f, 800.0f), kPi / 180.0f);
            EXPECT_FLOAT_EQ(half_fov(model, 1600, -1, 800.0f, 800.0f), kPi / 180.0f);
        }
        EXPECT_NEAR(fisheye({kNan, kInf}), 1.0f, 1e-5f);
        EXPECT_NEAR(computeCameraHalfFov(CameraModelType::FISHEYE, 1600, 1200, 800.0f, 800.0f, kNan, kNan, nullptr, 0),
                    1.0f, 1e-5f);
    }

    TEST(CameraLensGeometryTest, UndistortedFisheyeCameraHasThePinholeHalfFov) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "requires CUDA";

        using namespace lfs::core;
        const auto camera = makeSyntheticCamera(
            CameraModelType::FISHEYE, 1600, 1200, 800.0f, 800.0f, {0.1f, 0.0f, 0.0f, 0.0f}, {}, 1);
        const float native = computeCameraHalfFov(*camera);
        EXPECT_NEAR(native * (1.0f + 0.1f * native * native), 1.0f, 1e-4f);

        UndistortParams params{};
        params.src_fx = params.src_fy = 800.0f;
        params.src_cx = 800.0f;
        params.src_cy = 600.0f;
        params.src_width = 1600;
        params.src_height = 1200;
        params.dst_fx = params.dst_fy = 500.0f;
        params.dst_cx = 500.0f;
        params.dst_cy = 400.0f;
        params.dst_width = 1000;
        params.dst_height = 800;
        params.model_type = CameraModelType::FISHEYE;
        camera->adopt_undistortion(params, Camera::UndistortDestination::Explicit);
        EXPECT_FLOAT_EQ(computeCameraHalfFov(*camera), native);
        camera->prepare_undistortion();
        ASSERT_TRUE(camera->is_undistort_prepared());
        ASSERT_EQ(camera->camera_model_type(), CameraModelType::FISHEYE);
        EXPECT_NEAR(computeCameraHalfFov(*camera), std::atan(1.0f), 1e-6f);
    }

    TEST(CameraLensPickTest, PickingMatchesRenderedLensGeometryAcrossAllModels) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "requires CUDA";

        using namespace lfs::core;
        const auto engine = RenderingEngine::create();

        // Viewer at (0, 0, 4) looking along -Z toward origin.
        CameraFrustumPickRequest req;
        req.viewport_size = {1280.0f, 720.0f};
        req.viewport.size = {1280, 720};
        req.viewport.rotation = glm::mat3(1.0f);
        req.viewport.translation = {0.0f, 0.0f, 4.0f};
        req.viewport.focal_length_mm = 35.0f;
        req.scale = 1.0f;

        const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(req.viewport.size, req.viewport.focal_length_mm);
        const auto project_world = [&](const glm::vec3& world) -> glm::vec2 {
            const glm::vec3 v = world - req.viewport.translation;
            return {
                req.viewport_size.x * 0.5f + v.x * fx / -v.z,
                req.viewport_size.y * 0.5f - v.y * fy / -v.z,
            };
        };

        // 1. 200-deg circular fisheye: rim wraps behind z = 0 (z = +r*sin(10 deg)), radius = 0.75 at scale=1.
        const auto fe_cam = makeSyntheticCamera(
            CameraModelType::FISHEYE, 2880, 2880, 825.0f, 825.0f, {0.0f, 0.0f, 0.0f, 0.0f}, {}, 10);
        const auto fe_spec = computeCameraLensSpec(*fe_cam);
        const glm::vec3 fe_rim = fisheyeDomePointLocal(1.0f, 0.0f, fe_spec.theta_x, fe_spec.theta_y);
        req.mouse_pos = project_world(fe_rim);
        auto picked = engine->pickCameraFrustum({fe_cam}, req);
        ASSERT_TRUE(picked.has_value());
        EXPECT_EQ(*picked, 10);

        // 2. Orthographic camera: picking its back sensor rectangle edge (z = 0, y = +half_h) hits it.
        const auto ortho_cam = makeSyntheticCamera(
            CameraModelType::ORTHO, 1600, 800, 800.0f, 800.0f, {}, {}, 20);
        const auto ortho_spec = computeCameraLensSpec(*ortho_cam);
        req.mouse_pos = project_world({0.0f, ortho_spec.half_height, 0.0f});
        picked = engine->pickCameraFrustum({ortho_cam}, req);
        ASSERT_TRUE(picked.has_value());
        EXPECT_EQ(*picked, 20);

        // 3. Equirectangular 360 camera: picking exact sphere equator (x = +kEquirectSphereRadius, y = 0, z = 0) hits it,
        // and picking well outside the uniform sphere radius misses it.
        const auto eq_cam = makeSyntheticCamera(
            CameraModelType::EQUIRECTANGULAR, 4096, 2048, 20.0f, 20.0f, {}, {}, 30);
        req.mouse_pos = project_world({kEquirectSphereRadius, 0.0f, 0.0f});
        picked = engine->pickCameraFrustum({eq_cam}, req);
        ASSERT_TRUE(picked.has_value());
        EXPECT_EQ(*picked, 30);

        req.mouse_pos = project_world({kEquirectSphereRadius * 2.2f, 0.0f, 0.0f});
        picked = engine->pickCameraFrustum({eq_cam}, req);
        ASSERT_TRUE(picked.has_value());
        EXPECT_EQ(*picked, -1);
    }

    TEST(CameraFrustumPickGeometryTest, ClickBypassThrottleResolvesImmediateSecondPick) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "requires CUDA";

        const auto engine = RenderingEngine::create();
        lfs::vis::SceneManager scene_manager;

        auto cam_a = makeSyntheticCamera(
            lfs::core::CameraModelType::PINHOLE, 1280, 720, 640.0f, 640.0f, {}, {}, 101);
        auto cam_b = makeSyntheticCamera(
            lfs::core::CameraModelType::PINHOLE, 1280, 720, 640.0f, 640.0f, {}, {}, 202);
        auto& scene = scene_manager.getScene();
        const auto cam_a_id = scene.addCamera("cam_a", lfs::core::NULL_NODE, std::move(cam_a));
        const auto cam_b_id = scene.addCamera("cam_b", lfs::core::NULL_NODE, std::move(cam_b));
        scene.setNodeTransform("cam_a", glm::translate(glm::mat4(1.0f), glm::vec3(-1.2f, 0.0f, 0.0f)));
        scene.setNodeTransform("cam_b", glm::translate(glm::mat4(1.0f), glm::vec3(1.2f, 0.0f, 0.0f)));
        ASSERT_NE(cam_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(cam_b_id, lfs::core::NULL_NODE);

        lfs::vis::ViewportInteractionContext ctx;
        ctx.scene_manager = &scene_manager;
        ctx.pick_context_valid = true;
        ctx.panel_count = 1;
        ctx.panels[0].viewport_pos = {0.0f, 0.0f};
        ctx.panels[0].viewport_size = {1280.0f, 720.0f};
        ctx.panels[0].viewport_data.size = {1280, 720};
        ctx.panels[0].viewport_data.rotation = glm::mat3(1.0f);
        ctx.panels[0].viewport_data.translation = {0.0f, 0.0f, 5.0f};
        ctx.panels[0].viewport_data.focal_length_mm = 35.0f;

        lfs::vis::RenderSettings settings;
        settings.show_camera_frustums = true;
        settings.camera_frustum_scale = 1.0f;

        const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(
            ctx.panels[0].viewport_data.size, ctx.panels[0].viewport_data.focal_length_mm);
        const auto project_world = [&](const glm::vec3& world) -> glm::vec2 {
            const glm::vec3 v = world - ctx.panels[0].viewport_data.translation;
            return {
                ctx.panels[0].viewport_size.x * 0.5f + v.x * fx / -v.z,
                ctx.panels[0].viewport_size.y * 0.5f - v.y * fy / -v.z,
            };
        };

        const glm::vec2 pos_a = project_world(
            glm::vec3(lfs::rendering::dataWorldTransformToVisualizerWorld(
                          glm::translate(glm::mat4(1.0f), glm::vec3(-1.2f, 0.0f, 0.0f)))[3]));
        const glm::vec2 pos_b = project_world(
            glm::vec3(lfs::rendering::dataWorldTransformToVisualizerWorld(
                          glm::translate(glm::mat4(1.0f), glm::vec3(1.2f, 0.0f, 0.0f)))[3]));

        // Warm up CUDA pick kernels so the subsequent throttle check is not skewed by first-launch JIT.
        lfs::vis::CameraInteractionService warmup_service;
        bool hover_changed = false;
        ASSERT_EQ(warmup_service.pickCameraFrustum(
                      engine.get(), &scene_manager, ctx, settings, pos_a, hover_changed, /*bypass_throttle=*/true),
                  101);

        lfs::vis::CameraInteractionService service;
        const auto pick_start = std::chrono::steady_clock::now();
        const int first_pick = service.pickCameraFrustum(
            engine.get(), &scene_manager, ctx, settings, pos_a, hover_changed, /*bypass_throttle=*/false);
        EXPECT_EQ(first_pick, 101);
        EXPECT_TRUE(hover_changed);

        // Immediately picking cam_b within the 8 ms hover throttle returns the cached cam_a id.
        const int throttled_pick = service.pickCameraFrustum(
            engine.get(), &scene_manager, ctx, settings, pos_b, hover_changed, /*bypass_throttle=*/false);
        if (std::chrono::steady_clock::now() - pick_start < lfs::vis::CameraInteractionService::PICK_THROTTLE_INTERVAL) {
            EXPECT_EQ(throttled_pick, 101);
            EXPECT_FALSE(hover_changed);
        }

        // Bypassing the hover throttle (as on click press) immediately resolves cam_b.
        const int click_pick = service.pickCameraFrustum(
            engine.get(), &scene_manager, ctx, settings, pos_b, hover_changed, /*bypass_throttle=*/true);
        EXPECT_EQ(click_pick, 202);
        EXPECT_EQ(hover_changed, throttled_pick != 202);

        // Bypassed click pick outside any valid panel returns -1 instead of stale cached hover.
        const int outside_click_pick = service.pickCameraFrustum(
            engine.get(), &scene_manager, ctx, settings, {-50.0f, -50.0f}, hover_changed, /*bypass_throttle=*/true);
        EXPECT_EQ(outside_click_pick, -1);
    }

} // namespace
