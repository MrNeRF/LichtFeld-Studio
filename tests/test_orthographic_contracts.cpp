/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/crop_polygon.hpp"
#include "core/mesh_data.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "gui/bounds_gizmo.hpp"
#include "gui/gizmo_ray_utils.hpp"
#include "gui/line_renderer.hpp"
#include "gui/scale_gizmo.hpp"
#include "internal/viewport.hpp"
#include "operator/ops/align_ops.hpp"
#include "project/session_state.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "rendering/render_constants.hpp"
#include "rendering/render_pass.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/rendering_types.hpp"
#include "rendering/scene_overlay_params.hpp"
#include "rendering/selection_ops.hpp"
#include "rendering/viewport_artifact_service.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "rendering/vksplat_viewport_renderer.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen_service.hpp"
#include "test_view_targets.hpp"
#include "tools/selection_tool.hpp"
#include "visualizer_cuda_test_utils.hpp"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <optional>

namespace lfs::vis {
    namespace {
        constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
        constexpr float kInf = std::numeric_limits<float>::infinity();

        // Camera yawed and pitched so that no world axis lines up with a view axis.
        [[nodiscard]] glm::mat3 tiltedRotation() {
            return lfs::rendering::makeVisualizerLookAtRotation({3.0f, 2.0f, 5.0f}, glm::vec3(0.0f));
        }
    } // namespace

    // Orthographic depth is signed: the eye setback draws surfaces at and behind the eye
    // plane, so -2, -1 and 0 are hits there and never a failure code.
    TEST(OrthographicDepthContract, SignedDepthsAreHitsOnlyInOrthographic) {
        using lfs::rendering::DepthSample;
        using lfs::rendering::DepthStatus;
        for (const float depth : {-2.0f, -1.0f, 0.0f}) {
            SCOPED_TRACE(depth);
            const auto ortho = DepthSample::fromViewDepth(depth, true);
            EXPECT_TRUE(ortho.hit());
            EXPECT_FALSE(ortho.pending());
            EXPECT_FLOAT_EQ(ortho.view_depth, depth);
            EXPECT_TRUE(lfs::rendering::isValidViewDepth(depth, true));

            const auto perspective = DepthSample::fromViewDepth(depth, false);
            EXPECT_EQ(perspective.status, DepthStatus::Background);
            EXPECT_FALSE(lfs::rendering::isValidViewDepth(depth, false));
        }
        for (const bool orthographic : {false, true}) {
            SCOPED_TRACE(orthographic);
            const auto hit = DepthSample::fromViewDepth(3.5f, orthographic);
            EXPECT_TRUE(hit.hit());
            EXPECT_FLOAT_EQ(hit.view_depth, 3.5f);
            for (const float empty : {lfs::rendering::MAX_VALID_VIEW_DEPTH, 2.0e9f, kInf, -kInf, kNaN}) {
                EXPECT_EQ(DepthSample::fromViewDepth(empty, orthographic).status, DepthStatus::Background);
            }
        }
        EXPECT_EQ(DepthSample::fromViewDepth(-lfs::rendering::MAX_VALID_VIEW_DEPTH, true).status,
                  DepthStatus::Background);
    }

    TEST(OrthographicDepthContract, StatusKeepsBackgroundPendingAndUnavailableApart) {
        using lfs::rendering::DepthSample;
        using lfs::rendering::DepthStatus;
        EXPECT_EQ(DepthSample{}.status, DepthStatus::Unavailable);
        EXPECT_FALSE(DepthSample::unavailable().hit());
        EXPECT_FALSE(DepthSample::unavailable().pending());
        EXPECT_FALSE(DepthSample::background().hit());
        EXPECT_FALSE(DepthSample::background().pending());
        EXPECT_TRUE(DepthSample::pendingSample().pending());
        EXPECT_FALSE(DepthSample::pendingSample().hit());

        // A signed hit never aliases a status code.
        const auto behind_eye = DepthSample::makeHit(-2.0f);
        EXPECT_TRUE(behind_eye.hit());
        EXPECT_FALSE(behind_eye.pending());
        EXPECT_FLOAT_EQ(behind_eye.view_depth, -2.0f);
    }

    TEST(ArtifactPixelGeometryContract, MapsPixelCentersAtRequiredScales) {
        using lfs::rendering::ArtifactPixelGeometry;
        using lfs::rendering::mapPixelCenterToArtifact;

        constexpr glm::ivec2 source_size{1600, 1000};
        for (const float scale : {0.5f, 0.75f, 1.0f, 1.5f}) {
            SCOPED_TRACE(scale);
            const glm::ivec2 raster_size{
                static_cast<int>(source_size.x * scale),
                static_cast<int>(source_size.y * scale)};
            const ArtifactPixelGeometry artifact{
                .storage_size = raster_size,
                .full_raster_size = raster_size,
            };
            const auto center = mapPixelCenterToArtifact({800, 500}, source_size, artifact);
            ASSERT_TRUE(center);
            EXPECT_EQ(*center, glm::ivec2(static_cast<int>(800 * scale),
                                          static_cast<int>(500 * scale)));

            const auto first = mapPixelCenterToArtifact({0, 0}, source_size, artifact);
            const auto last = mapPixelCenterToArtifact(source_size - 1, source_size, artifact);
            ASSERT_TRUE(first);
            ASSERT_TRUE(last);
            EXPECT_EQ(*first, glm::ivec2(0));
            EXPECT_EQ(*last, raster_size - 1);
        }

        const ArtifactPixelGeometry half{
            .storage_size = {800, 500},
            .full_raster_size = {800, 500},
        };
        const auto audit_case = mapPixelCenterToArtifact({800, 500}, source_size, half);
        ASSERT_TRUE(audit_case);
        EXPECT_EQ(*audit_case, glm::ivec2(400, 250));
    }

    TEST(ArtifactPixelGeometryContract, AppliesStorageOriginAfterFullRasterMapping) {
        using lfs::rendering::ArtifactPixelGeometry;
        using lfs::rendering::mapPixelCenterToArtifact;

        const ArtifactPixelGeometry right_crop{
            .storage_size = {500, 500},
            .full_raster_size = {800, 500},
            .storage_origin = {300, 0},
        };
        EXPECT_FALSE(mapPixelCenterToArtifact({599, 500}, {1600, 1000}, right_crop));
        const auto first = mapPixelCenterToArtifact({600, 500}, {1600, 1000}, right_crop);
        ASSERT_TRUE(first);
        EXPECT_EQ(*first, glm::ivec2(0, 250));
        const auto last = mapPixelCenterToArtifact({1599, 999}, {1600, 1000}, right_crop);
        ASSERT_TRUE(last);
        EXPECT_EQ(*last, glm::ivec2(499, 499));
    }

    TEST(ArtifactPixelGeometryContract, RejectsInvalidSourceAndArtifactCoordinates) {
        using lfs::rendering::ArtifactPixelGeometry;
        using lfs::rendering::mapPixelCenterToArtifact;

        const ArtifactPixelGeometry valid{
            .storage_size = {800, 500},
            .full_raster_size = {800, 500},
        };
        EXPECT_FALSE(mapPixelCenterToArtifact({0, 0}, {0, 1000}, valid));
        EXPECT_FALSE(mapPixelCenterToArtifact({-1, 0}, {1600, 1000}, valid));
        EXPECT_FALSE(mapPixelCenterToArtifact({1600, 999}, {1600, 1000}, valid));
        EXPECT_FALSE(mapPixelCenterToArtifact({0, 0}, {1600, 1000}, ArtifactPixelGeometry{}));
    }

    // The stored zoom is on-screen pixels per world unit. A raster target of another
    // height shows the same world extent.
    TEST(OrthographicScaleContract, RasterHeightKeepsTheVisibleWorldExtent) {
        constexpr float kStored = 80.0f;
        constexpr int kScreenHeight = 600;
        const float extent = static_cast<float>(kScreenHeight) / kStored;
        for (const int raster_height : {150, 300, 600, 900, 1200}) {
            SCOPED_TRACE(raster_height);
            const float scale = lfs::rendering::orthoScaleForRasterHeight(kStored, raster_height, kScreenHeight);
            EXPECT_NEAR(static_cast<float>(raster_height) / scale, extent, 1e-4f);
        }
        EXPECT_FLOAT_EQ(lfs::rendering::orthoScaleForRasterHeight(kStored, 0, kScreenHeight), kStored);
        EXPECT_FLOAT_EQ(lfs::rendering::orthoScaleForRasterHeight(kStored, 300, 0), kStored);
        EXPECT_FLOAT_EQ(lfs::rendering::sanitizeOrthoScale(0.0f), lfs::rendering::DEFAULT_ORTHO_SCALE);
        EXPECT_FLOAT_EQ(lfs::rendering::sanitizeOrthoScale(kNaN), lfs::rendering::DEFAULT_ORTHO_SCALE);
        EXPECT_FLOAT_EQ(lfs::rendering::sanitizeOrthoScale(-4.0f), lfs::rendering::DEFAULT_ORTHO_SCALE);
        EXPECT_FLOAT_EQ(lfs::rendering::sanitizeOrthoScale(0.5f), 0.5f);
    }

    TEST(OrthographicScaleContract, PanelAndViewportResolveTheSameRasterScale) {
        Viewport viewport(800, 600);
        EXPECT_FLOAT_EQ(viewport.effectiveOrthoScale(80.0f), 80.0f);
        EXPECT_FLOAT_EQ(viewport.rasterOrthoScale(80.0f, 300, 600.0f), 40.0f);
        viewport.ortho_scale_override = 120.0f;
        EXPECT_FLOAT_EQ(viewport.effectiveOrthoScale(80.0f), 120.0f);
        EXPECT_FLOAT_EQ(viewport.rasterOrthoScale(80.0f, 300, 600.0f), 60.0f);
        EXPECT_FLOAT_EQ(viewport.rasterOrthoScale(80.0f, 600, 600.0f), 120.0f);

        RenderingManager::ViewerPanelInfo panel{
            .panel = SplitViewPanelId::Left,
            .viewport = &viewport,
            .x = 0.0f,
            .y = 0.0f,
            .width = 800.0f,
            .height = 600.0f,
            .render_width = 400,
            .render_height = 300,
        };
        EXPECT_FLOAT_EQ(panel.renderOrthoScale(80.0f), 60.0f);
        panel.render_width = 1600;
        panel.render_height = 1200;
        EXPECT_FLOAT_EQ(panel.renderOrthoScale(80.0f), 240.0f);
        panel.raster_ortho_scale = 1.0e-5f;
        EXPECT_FLOAT_EQ(panel.renderOrthoScale(80.0f), 1.0e-5f);
    }

    TEST(ArtifactPixelGeometryContract, FrameUnprojectionUsesRasterPixelCenters) {
        lfs::rendering::FrameView perspective{
            .translation = {0.0f, 0.0f, 5.0f},
            .size = {100, 80},
            .intrinsics_override = lfs::rendering::CameraIntrinsics{
                .focal_x = 100.0f,
                .focal_y = 120.0f,
                .center_x = 25.0f,
                .center_y = 30.0f,
            },
        };
        EXPECT_EQ(
            perspective.unprojectRasterPixel({24.5f, 29.5f}, 5.0f),
            glm::vec3(0.0f));

        lfs::rendering::FrameView orthographic{
            .translation = {0.0f, 0.0f, 5.0f},
            .size = {100, 80},
            .orthographic = true,
            .ortho_scale = 4.0f,
        };
        EXPECT_EQ(
            orthographic.unprojectRasterPixel({49.5f, 39.5f}, 5.0f),
            glm::vec3(0.0f));
    }

    // Render scale, upscaling and interactive resize change the raster size only. The
    // frame keeps its world extent, so framing, gizmos and picking stay where they were.
    TEST(OrthographicScaleContract, FrameViewFramingIsIndependentOfTheRenderScale) {
        Viewport viewport(800, 600);
        RenderSettings settings;
        settings.orthographic = true;
        settings.ortho_scale = 80.0f;
        const float extent = 600.0f / 80.0f;
        for (const float render_scale : {0.25f, 0.5f, 1.0f, 1.5f, 2.0f}) {
            SCOPED_TRACE(render_scale);
            const glm::ivec2 render_size{static_cast<int>(std::lround(800.0f * render_scale)),
                                         static_cast<int>(std::lround(600.0f * render_scale))};
            const FrameContext context{.viewport = viewport,
                                       .settings = settings,
                                       .render_size = render_size,
                                       .ortho_reference_height = 600};
            const auto frame_view = context.makeFrameView();
            ASSERT_TRUE(frame_view.orthographic);
            EXPECT_NEAR(static_cast<float>(render_size.y) / frame_view.ortho_scale, extent, 1e-4f);
        }
    }

    TEST(OrthographicPickRay, RaysAreParallelAndOffsetByThePixel) {
        const glm::mat3 rotation = tiltedRotation();
        const glm::vec3 eye{3.0f, 2.0f, 5.0f};
        const glm::ivec2 size{400, 200};
        constexpr float kScale = 50.0f;
        const glm::vec3 forward = lfs::rendering::cameraForward(rotation);

        const auto [center_origin, center_direction] =
            lfs::rendering::computePickRay(rotation, eye, size, 200.0f, 100.0f, 35.0f, true, kScale);
        EXPECT_LT(glm::length(center_origin - eye), 1e-5f);
        EXPECT_LT(glm::length(center_direction - forward), 1e-6f);

        // 100 px right and 50 px up of the centre at 50 px per world unit.
        const auto [origin, direction] =
            lfs::rendering::computePickRay(rotation, eye, size, 300.0f, 50.0f, 35.0f, true, kScale);
        EXPECT_LT(glm::length(direction - forward), 1e-6f);
        const glm::vec3 offset = origin - eye;
        EXPECT_NEAR(glm::dot(offset, rotation[0]), 2.0f, 1e-5f);
        EXPECT_NEAR(glm::dot(offset, rotation[1]), 1.0f, 1e-5f);
        EXPECT_NEAR(glm::dot(offset, forward), 0.0f, 1e-5f);

        // The ray passes through the world point that projects to the pixel, at any depth.
        for (const float depth : {-3.0f, 0.0f, 7.0f}) {
            const glm::vec3 point = lfs::rendering::unprojectScreenPoint(
                rotation, eye, size, 300.0f, 50.0f, depth, 35.0f, true, kScale);
            const glm::vec3 to_point = point - origin;
            EXPECT_LT(glm::length(to_point - direction * glm::dot(to_point, direction)), 1e-4f) << depth;
            EXPECT_NEAR(lfs::rendering::axialViewDepth(rotation, eye, point), depth, 1e-4f);
        }

        // An unusable zoom resolves like every projection consumer resolves it.
        const auto [fallback_origin, fallback_direction] =
            lfs::rendering::computePickRay(rotation, eye, size, 300.0f, 100.0f, 35.0f, true, 0.0f);
        EXPECT_NEAR(glm::dot(fallback_origin - eye, rotation[0]),
                    100.0f / lfs::rendering::DEFAULT_ORTHO_SCALE, 1e-5f);
        EXPECT_LT(glm::length(fallback_direction - forward), 1e-6f);
    }

    TEST(OrthographicPickRay, PerspectiveRaysLeaveTheEye) {
        const glm::mat3 rotation = tiltedRotation();
        const glm::vec3 eye{3.0f, 2.0f, 5.0f};
        const auto [origin, direction] =
            lfs::rendering::computePickRay(rotation, eye, {400, 200}, 300.0f, 50.0f, 35.0f, false, 50.0f);
        EXPECT_EQ(origin, eye);
        EXPECT_LT(glm::length(direction - lfs::rendering::computePickRayDirection(
                                              rotation, {400, 200}, 300.0f, 50.0f, 35.0f)),
                  1e-6f);
        EXPECT_GT(glm::dot(direction, rotation[0]), 0.0f);
    }

    // An orthographic image does not depend on the pivot distance: the scene follows the
    // pointer one to one.
    TEST(OrthographicCameraMotion, PanFollowsThePointerAtAnyPivotDistance) {
        for (const float distance : {0.5f, 5.0f, 500.0f}) {
            SCOPED_TRACE(distance);
            Viewport viewport(400, 200);
            auto& camera = viewport.camera;
            camera.R = tiltedRotation();
            camera.pivot = glm::vec3(0.0f);
            camera.t = camera.pivot + lfs::rendering::cameraBackward(camera.R) * distance;
            const glm::vec3 eye = camera.t;
            const glm::vec3 pivot = camera.pivot;

            camera.setPanProjection(200, 35, 50.0f);
            camera.startPan({100.0f, 100.0f}, 0.0f);
            camera.translate({200.0f, 75.0f});

            const glm::vec3 moved = camera.t - eye;
            EXPECT_NEAR(glm::dot(moved, camera.R[0]), -2.0f, 1e-4f);
            EXPECT_NEAR(glm::dot(moved, camera.R[1]), -0.5f, 1e-4f);
            EXPECT_NEAR(glm::dot(moved, lfs::rendering::cameraForward(camera.R)), 0.0f, 1e-4f);
            EXPECT_LT(glm::length((camera.pivot - pivot) - moved), 1e-4f);
        }
    }

    TEST(OrthographicCameraMotion, PanScaleIsDroppedForPerspectiveAndInvalidZoom) {
        const auto pan = [](const std::optional<float> scale, const float distance) {
            Viewport viewport(400, 200);
            auto& camera = viewport.camera;
            camera.R = glm::mat3(1.0f);
            camera.pivot = glm::vec3(0.0f);
            camera.t = {0.0f, 0.0f, distance};
            const glm::vec3 eye = camera.t;
            camera.setPanProjection(200, 35, 50.0f);
            camera.setPanProjection(200, 35, scale);
            camera.startPan({0.0f, 0.0f}, 0.0f);
            camera.translate({100.0f, 0.0f});
            return glm::length(camera.t - eye);
        };
        // Perspective pan is proportional to the working distance again.
        EXPECT_GT(pan(std::nullopt, 50.0f), pan(std::nullopt, 5.0f) * 2.0f);
        EXPECT_FLOAT_EQ(pan(0.0f, 5.0f), pan(std::nullopt, 5.0f));
        EXPECT_FLOAT_EQ(pan(kNaN, 5.0f), pan(std::nullopt, 5.0f));
    }

    TEST(OrthographicCameraMotion, FocusOnBoundsFitsByZoomAndKeepsOrientation) {
        Viewport viewport(400, 200);
        auto& camera = viewport.camera;
        camera.R = glm::mat3(1.0f);
        camera.t = {40.0f, -3.0f, 2.0f};
        camera.pivot = {40.0f, -3.0f, 0.0f};
        const glm::vec3 bounds_min{9.0f, 4.5f, -1.0f};
        const glm::vec3 bounds_max{11.0f, 5.5f, 1.0f};

        const auto scale = camera.focusOnBoundsOrthographic(bounds_min, bounds_max, {400, 200});
        ASSERT_TRUE(scale.has_value());
        // 2 x 1 world units into 400 x 200 px with the default 1.2 padding.
        EXPECT_NEAR(*scale, 200.0f / 1.2f, 1e-3f);
        EXPECT_EQ(camera.R, glm::mat3(1.0f));
        const glm::vec3 center{10.0f, 5.0f, 0.0f};
        EXPECT_LT(glm::length(camera.pivot - center), 1e-5f);
        EXPECT_NEAR(camera.t.x, center.x, 1e-5f);
        EXPECT_NEAR(camera.t.y, center.y, 1e-5f);
        // The whole box stays in front of the eye plane.
        EXPECT_GT(lfs::rendering::axialViewDepth(camera.R, camera.t, {center.x, center.y, bounds_max.z}), 0.0f);

        // A narrower panel is limited by its width.
        const auto narrow = camera.focusOnBoundsOrthographic(bounds_min, bounds_max, {100, 200});
        ASSERT_TRUE(narrow.has_value());
        EXPECT_NEAR(*narrow, 100.0f / (2.0f * 1.2f), 1e-3f);

        // A tilted camera fits the extents along its own right and up axes.
        camera.R = tiltedRotation();
        const auto tilted = camera.focusOnBoundsOrthographic(bounds_min, bounds_max, {400, 200});
        ASSERT_TRUE(tilted.has_value());
        EXPECT_LT(*tilted, 200.0f / 1.2f);
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 point{(corner & 1) ? bounds_max.x : bounds_min.x,
                                  (corner & 2) ? bounds_max.y : bounds_min.y,
                                  (corner & 4) ? bounds_max.z : bounds_min.z};
            EXPECT_LE(std::abs(glm::dot(point - camera.pivot, camera.R[0])) * *tilted, 200.0f + 1e-2f);
            EXPECT_LE(std::abs(glm::dot(point - camera.pivot, camera.R[1])) * *tilted, 100.0f + 1e-2f);
            EXPECT_GT(lfs::rendering::axialViewDepth(camera.R, camera.t, point), 0.0f);
        }
    }

    TEST(OrthographicCameraMotion, FocusOnDegenerateBoundsChangesNothing) {
        Viewport viewport(400, 200);
        auto& camera = viewport.camera;
        const glm::vec3 eye = camera.t;
        const glm::vec3 pivot = camera.pivot;
        EXPECT_FALSE(camera.focusOnBoundsOrthographic(glm::vec3(1.0f), glm::vec3(1.0f), {400, 200}));
        EXPECT_FALSE(camera.focusOnBoundsOrthographic(glm::vec3(0.0f), glm::vec3(1.0f), {0, 200}));
        EXPECT_FALSE(camera.focusOnBoundsOrthographic(glm::vec3(0.0f), glm::vec3(kNaN), {400, 200}));
        EXPECT_FALSE(camera.focusOnBoundsOrthographic(glm::vec3(0.0f), glm::vec3(1.0f), {400, 200}, 0.0f));
        EXPECT_EQ(camera.t, eye);
        EXPECT_EQ(camera.pivot, pivot);
    }

    // Wheel zoom leaves the pose untouched in orthographic projection, so the home view
    // carries its framing as a world extent.
    TEST(OrthographicHome, SavedExtentIsKeptValidatedAndCleared) {
        Viewport viewport(400, 200);
        auto& camera = viewport.camera;
        EXPECT_FALSE(camera.home_ortho_extent_world.has_value());
        camera.saveHomePosition(2.5f);
        ASSERT_TRUE(camera.home_ortho_extent_world.has_value());
        EXPECT_FLOAT_EQ(*camera.home_ortho_extent_world, 2.5f);
        for (const float invalid : {0.0f, -1.0f, kNaN, kInf}) {
            camera.saveHomePosition(invalid);
            EXPECT_FALSE(camera.home_ortho_extent_world.has_value()) << invalid;
        }
        camera.saveHomePosition(2.5f);
        camera.saveHomePosition();
        EXPECT_FALSE(camera.home_ortho_extent_world.has_value());
        camera.saveHomePosition(2.5f);
        camera.resetHomePosition();
        EXPECT_FALSE(camera.home_ortho_extent_world.has_value());
    }

    TEST(OrthographicHome, ExtentSurvivesProjectSaveAndLoad) {
        Viewport source(400, 200);
        source.camera.R = tiltedRotation();
        source.camera.t = {3.0f, 2.0f, 5.0f};
        source.camera.pivot = glm::vec3(0.0f);
        source.camera.saveHomePosition(2.5f);
        source.ortho_scale_override = 64.0f;

        const auto captured = project::capturePanelCameraProjectState(source);
        ASSERT_TRUE(captured.home_ortho_extent_world.has_value());
        EXPECT_FLOAT_EQ(*captured.home_ortho_extent_world, 2.5f);

        const auto json = project::panelCameraProjectStateToJson("primary", captured);
        ASSERT_TRUE(json.contains("home_ortho_extent_world"));
        const auto parsed = project::panelCameraProjectStateFromJson(json);
        ASSERT_TRUE(parsed.has_value());
        EXPECT_EQ(*parsed, captured);

        Viewport restored(400, 200);
        ViewSettings restored_settings;
        project::applyPanelCameraProjectState(restored, restored_settings, *parsed);
        ASSERT_TRUE(restored.camera.home_ortho_extent_world.has_value());
        EXPECT_FLOAT_EQ(*restored.camera.home_ortho_extent_world, 2.5f);
        EXPECT_EQ(restored.camera.home_t, source.camera.home_t);
    }

    TEST(OrthographicHome, HomeWithoutExtentStaysWithoutAndBadExtentIsRejected) {
        Viewport source(400, 200);
        source.camera.saveHomePosition();
        const auto captured = project::capturePanelCameraProjectState(source);
        EXPECT_FALSE(captured.home_ortho_extent_world.has_value());
        auto json = project::panelCameraProjectStateToJson("primary", captured);
        EXPECT_FALSE(json.contains("home_ortho_extent_world"));
        const auto parsed = project::panelCameraProjectStateFromJson(json);
        ASSERT_TRUE(parsed.has_value());
        EXPECT_FALSE(parsed->home_ortho_extent_world.has_value());

        // Applying a state without an extent clears one the panel carried before.
        Viewport restored(400, 200);
        restored.camera.saveHomePosition(4.0f);
        ViewSettings restored_settings;
        project::applyPanelCameraProjectState(restored, restored_settings, *parsed);
        EXPECT_FALSE(restored.camera.home_ortho_extent_world.has_value());

        for (const double invalid : {0.0, -2.0}) {
            json["home_ortho_extent_world"] = invalid;
            EXPECT_FALSE(project::panelCameraProjectStateFromJson(json).has_value()) << invalid;
        }
    }

    // The filter frame looks down -Z, so a box runs from -far to -near. The default box of a view
    // stands for a range nobody set.
    TEST(DepthFilterContract, BoxHoldsTheRangeAlongNegativeZ) {
        const RenderSettings defaults;
        EXPECT_FALSE(tools::depthFilterRangeOfBox(defaults.depth_filter_min, defaults.depth_filter_max).has_value());

        const auto range = tools::depthFilterRangeOfBox({-2.0f, -1.0f, -7.25f}, {2.0f, 1.0f, -1.5f});
        ASSERT_TRUE(range.has_value());
        EXPECT_FLOAT_EQ(range->depth_near, 1.5f);
        EXPECT_FLOAT_EQ(range->depth_far, 7.25f);
    }

    TEST(DepthFilterContract, NearDepthIsSignedOnlyInOrthographic) {
        const auto perspective = clampDepthFilterRange(-2.0f, 4.0f, false);
        EXPECT_FLOAT_EQ(perspective.depth_near, 0.0f);
        EXPECT_FLOAT_EQ(perspective.depth_far, 4.0f);

        const auto orthographic = clampDepthFilterRange(-2.0f, 4.0f, true);
        EXPECT_FLOAT_EQ(orthographic.depth_near, -2.0f);
        EXPECT_FLOAT_EQ(orthographic.depth_far, 4.0f);

        // Far never collapses onto near, in front of or behind the eye plane.
        const auto behind = clampDepthFilterRange(-5.0f, -8.0f, true);
        EXPECT_FLOAT_EQ(behind.depth_near, -5.0f);
        EXPECT_FLOAT_EQ(behind.depth_far, -5.0f + kDepthFilterMinRange);

        const auto invalid = clampDepthFilterRange(kNaN, kInf, true);
        EXPECT_FLOAT_EQ(invalid.depth_near, 0.0f);
        EXPECT_FLOAT_EQ(invalid.depth_far, kDefaultDepthFilterFar);
        const auto huge = clampDepthFilterRange(-1.0e6f, 1.0e6f, true);
        EXPECT_FLOAT_EQ(huge.depth_near, -kDepthFilterMaxDistance);
        EXPECT_FLOAT_EQ(huge.depth_far, kDepthFilterMaxDistance);
    }

    // 3-point align faces the plane toward the viewer. Orthographic rays are parallel, so
    // the camera position does not decide the side there.
    TEST(OrthographicTools, AlignNormalFacesAlongTheViewAxis) {
        const glm::vec3 center{0.0f, 0.0f, 0.0f};
        // The eye sits behind the plane; an orthographic view still shows its front.
        const op::AlignViewFacing ortho{.camera_pos = {0.0f, 0.0f, -4.0f},
                                        .camera_backward = {0.0f, 0.0f, 1.0f},
                                        .orthographic = true};
        for (const glm::vec3 start : {glm::vec3{0.0f, 0.0f, 1.0f}, glm::vec3{0.0f, 0.0f, -1.0f}}) {
            glm::vec3 normal = start;
            op::faceNormalTowardViewer(normal, center, ortho);
            EXPECT_GT(glm::dot(normal, ortho.camera_backward), 0.0f);
        }
        EXPECT_EQ(ortho.towardViewer({100.0f, -7.0f, 3.0f}), ortho.camera_backward);

        op::AlignViewFacing perspective = ortho;
        perspective.orthographic = false;
        glm::vec3 normal{0.0f, 0.0f, 1.0f};
        op::faceNormalTowardViewer(normal, center, perspective);
        EXPECT_LT(normal.z, 0.0f);
    }

    TEST(OrthographicTools, ProjectionKindIsReadFromTheMatrix) {
        const glm::mat4 ortho = lfs::rendering::createProjectionMatrix({400, 200}, 60.0f, true, 50.0f, 0.1f, 100.0f);
        const glm::mat4 perspective =
            lfs::rendering::createProjectionMatrix({400, 200}, 60.0f, false, 50.0f, 0.1f, 100.0f);
        EXPECT_TRUE(lfs::rendering::isOrthographicProjection(ortho));
        EXPECT_FALSE(lfs::rendering::isOrthographicProjection(perspective));
        EXPECT_TRUE(lfs::rendering::isOrthographicProjection(glm::ortho(-4.0f, 4.0f, -2.0f, 2.0f, 0.1f, 100.0f)));
        EXPECT_FALSE(lfs::rendering::isOrthographicProjection(glm::perspective(1.0f, 2.0f, 0.1f, 100.0f)));
        glm::mat4 flip(1.0f);
        flip[1][1] = -1.0f;
        EXPECT_TRUE(lfs::rendering::isOrthographicProjection(flip * ortho));
        EXPECT_FALSE(lfs::rendering::isOrthographicProjection(flip * perspective));
    }

    // A plane handle seen edge-on collapses onto the axis line it shares. It must not take
    // that axis handle's hover, and comes back once it has a usable screen area.
    TEST(OrthographicTools, ScaleGizmoRejectsPlanesSeenEdgeOn) {
        gui::cancelScaleGizmoDrag();
        const glm::mat4 projection = glm::ortho(-2.0f, 2.0f, -2.0f, 2.0f, 0.1f, 100.0f);
        constexpr float kPixelsPerWorld = 100.0f;
        const auto hovered = [&](const float yaw_degrees, const glm::vec3& handle_offset_px) {
            const glm::mat4 view = glm::translate(glm::mat4(1.0f), {0.0f, 0.0f, -10.0f}) *
                                   glm::rotate(glm::mat4(1.0f), glm::radians(yaw_degrees), {0.0f, 1.0f, 0.0f});
            const glm::vec4 clip = projection * view * glm::vec4(handle_offset_px / kPixelsPerWorld, 1.0f);
            gui::NativeOverlayDrawList draw_list;
            gui::ScaleGizmoConfig config;
            config.id = 7;
            config.viewport_size = {400.0f, 400.0f};
            config.view = view;
            config.projection = projection;
            config.draw_list = &draw_list;
            config.input.mouse_pos = {(clip.x * 0.5f + 0.5f) * 400.0f, (-clip.y * 0.5f + 0.5f) * 400.0f};
            return gui::drawScaleGizmo(config).hovered_handle;
        };

        // Centre of the YZ plane handle, 36 px along both of its axes.
        const glm::vec3 yz_center{0.0f, 36.0f, 36.0f};
        EXPECT_EQ(hovered(30.0f, yz_center), gui::ScaleGizmoHandle::YZ);
        // Three degrees off edge-on the handle is about 1.3 px thick.
        EXPECT_EQ(hovered(3.0f, yz_center), gui::ScaleGizmoHandle::Y);
        EXPECT_EQ(hovered(0.0f, yz_center), gui::ScaleGizmoHandle::Y);
        // The plane facing the viewer is unaffected.
        EXPECT_EQ(hovered(3.0f, {36.0f, 36.0f, 0.0f}), gui::ScaleGizmoHandle::XY);
        gui::cancelScaleGizmoDrag();
    }

    // Orthographic rays are parallel: which faces of a box point at the viewer does not
    // depend on where the box sits in the view, so its handles do not either.
    TEST(OrthographicTools, BoundsGizmoHandlesDoNotDependOnTheBoxPosition) {
        gui::cancelBoundsGizmoDrag();
        const glm::mat4 projection = glm::ortho(-4.0f, 4.0f, -2.0f, 2.0f, 0.1f, 100.0f);
        const glm::mat4 view = glm::translate(glm::mat4(1.0f), {0.0f, 0.0f, -10.0f});
        const auto hovered = [&](const glm::vec3& center, const glm::vec2 offset_px) {
            gui::NativeOverlayDrawList draw_list;
            gui::BoundsGizmoConfig config;
            config.id = 9;
            config.viewport_size = {800.0f, 400.0f};
            config.view = view;
            config.projection = projection;
            config.center_world = center;
            config.half_extents_world = glm::vec3(0.5f);
            config.draw_list = &draw_list;
            config.input.mouse_pos = glm::vec2(400.0f + center.x * 100.0f, 200.0f - center.y * 100.0f) + offset_px;
            return gui::drawBoundsGizmo(config).hovered_handle;
        };

        int handles_hit = 0;
        for (int y = -72; y <= 72; y += 6) {
            for (int x = -72; x <= 72; x += 6) {
                const glm::vec2 offset{static_cast<float>(x), static_cast<float>(y)};
                const auto centered = hovered({0.0f, 0.0f, 0.0f}, offset);
                EXPECT_EQ(hovered({2.5f, 1.0f, 0.0f}, offset), centered) << x << "," << y;
                EXPECT_EQ(hovered({-2.5f, -1.0f, -3.0f}, offset), centered) << x << "," << y;
                handles_hit += centered != gui::BoundsGizmoHandle::None;
            }
        }
        EXPECT_GT(handles_hit, 0);
        gui::cancelBoundsGizmoDrag();
    }

    // Crop polygons are drawn on a plane through the orbit pivot. An orthographic view
    // also shows what lies behind the logical eye, so the pivot may be there too.
    TEST(OrthographicTools, CropPolygonPlaneAcceptsAPivotBehindTheEye) {
        namespace cp = lfs::core::crop_polygon;
        const glm::vec3 eye{0.0f, 0.0f, 0.0f};
        const glm::vec3 forward{0.0f, 0.0f, -1.0f};
        const glm::vec3 behind{0.5f, 0.25f, 3.0f};
        const glm::vec3 front{0.5f, 0.25f, -3.0f};

        EXPECT_TRUE(cp::pivotPlaneIsUsable(eye, forward, front, false));
        EXPECT_TRUE(cp::pivotPlaneIsUsable(eye, forward, front, true));
        EXPECT_FALSE(cp::pivotPlaneIsUsable(eye, forward, behind, false));
        EXPECT_TRUE(cp::pivotPlaneIsUsable(eye, forward, behind, true));
        EXPECT_FALSE(cp::pivotPlaneIsUsable(eye, forward, glm::vec3(kNaN), true));

        const glm::vec3 first_click{0.0f, 0.0f, -8.0f};
        const auto ortho_plane = cp::makeDrawingPlane(eye, forward, behind, first_click, true);
        ASSERT_TRUE(ortho_plane.has_value());
        EXPECT_NEAR(ortho_plane->point.z, behind.z, 1e-6f);
        const auto perspective_plane = cp::makeDrawingPlane(eye, forward, behind, first_click, false);
        ASSERT_TRUE(perspective_plane.has_value());
        EXPECT_NEAR(perspective_plane->point.z, first_click.z, 1e-6f);

        // An orthographic pixel is a whole line: its vertex on a plane behind the ray
        // origin is as valid as one in front.
        const cp::Ray ray{.origin = {1.0f, 2.0f, 0.0f}, .direction = forward};
        EXPECT_FALSE(cp::intersect(ray, *ortho_plane).has_value());
        const auto vertex = cp::intersect(ray, *ortho_plane, false);
        ASSERT_TRUE(vertex.has_value());
        EXPECT_LT(glm::length(*vertex - glm::vec3(1.0f, 2.0f, 3.0f)), 1e-5f);
        // Rays parallel to the plane still have no intersection.
        EXPECT_FALSE(cp::intersect({.origin = eye, .direction = {1.0f, 0.0f, 0.0f}}, *ortho_plane, false).has_value());
    }

    // Shared signed orthographic clipping interval maps behind-eye, eye-plane, and
    // front depths strictly inside [0, 1) in monotonic NDC order across projections.
    TEST(OrthographicDepthContract, SharedSignedOrthoClippingMapsBehindEyeInsideNdc) {
        const glm::mat4 proj = lfs::rendering::createProjectionMatrix({800, 600}, 60.0f, true, 50.0f);
        lfs::rendering::ViewportData vp_data{
            .rotation = glm::mat3(1.0f),
            .translation = glm::vec3(0.0f),
            .size = {800, 600},
            .orthographic = true,
            .ortho_scale = 50.0f,
        };
        EXPECT_EQ(proj, vp_data.getProjectionMatrix());

        lfs::rendering::FrameView fv{
            .size = {800, 600},
            .orthographic = true,
            .ortho_scale = 50.0f,
        };
        EXPECT_EQ(proj, fv.getProjectionMatrix());

        float prev_ndc = -1.0f;
        for (const float depth : {-1000.0f, -10.0f, -2.0f, -1.0f, 0.0f, 0.1f, 10.0f, 1000.0f}) {
            const glm::vec4 clip = proj * glm::vec4(0.0f, 0.0f, -depth, 1.0f);
            const float ndc = clip.z / clip.w;
            EXPECT_GT(ndc, 0.0f) << depth;
            EXPECT_LT(ndc, 1.0f) << depth;
            EXPECT_GT(ndc, prev_ndc) << depth;
            prev_ndc = ndc;
        }
    }

    TEST(OrthographicScaleContract, PositiveRasterScaleBelowLogicalMinimumIsPreserved) {
        const float logical = 2.0e-5f;
        ASSERT_TRUE(lfs::rendering::isValidOrthoScale(logical));
        const float raster = lfs::rendering::orthoScaleForRasterHeight(logical, 500, 1000);
        EXPECT_FLOAT_EQ(raster, 1.0e-5f);
        EXPECT_TRUE(lfs::rendering::isValidRasterOrthoScale(raster));

        lfs::rendering::FrameView fv{
            .size = {800, 500},
            .orthographic = true,
            .ortho_scale = raster,
        };
        const auto intr = fv.getCameraIntrinsics();
        EXPECT_FLOAT_EQ(intr.focal_x, raster);
        EXPECT_FLOAT_EQ(intr.focal_y, raster);
        const glm::mat4 proj = fv.getProjectionMatrix();
        EXPECT_NEAR(proj[0][0], 2.0f * raster / 800.0f, 1e-10f);
    }

    // Overlays use an explicit depth_test flag rather than ViewDepth != 0.0 so world-space
    // primitives at genuine orthographic view_depth == 0.0 still depth-test against surfaces at -1.0.
    TEST(OverlayDepthContract, ExplicitDepthTestFlagAllowsGenuineZeroOrthoDepth) {
        VulkanViewportShapeOverlayVertex ui_vertex{};
        EXPECT_FLOAT_EQ(ui_vertex.view_depth, 0.0f);
        EXPECT_FLOAT_EQ(ui_vertex.depth_test, 0.0f);

        VulkanViewportShapeOverlayVertex world_zero_vertex{};
        world_zero_vertex.view_depth = 0.0f;
        world_zero_vertex.depth_test = 1.0f;
        EXPECT_FLOAT_EQ(world_zero_vertex.view_depth, 0.0f);
        EXPECT_FLOAT_EQ(world_zero_vertex.depth_test, 1.0f);

        VulkanViewportTexturedOverlayVertex tex_ui{};
        EXPECT_FLOAT_EQ(tex_ui.depth_test, 0.0f);
        VulkanViewportTexturedOverlayVertex tex_world_zero{.view_depth = 0.0f, .depth_test = 1.0f};
        EXPECT_FLOAT_EQ(tex_world_zero.view_depth, 0.0f);
        EXPECT_FLOAT_EQ(tex_world_zero.depth_test, 1.0f);
    }

    TEST(OrthographicDepthContract, DepthViewRangeAllowsSignedBoundsOnlyInOrthographic) {
        RenderSettings ortho;
        ortho.orthographic = true;
        ortho.depth_view_min = -10.0f;
        ortho.depth_view_max = -2.0f;
        sanitizeDepthViewSettings(ortho);
        EXPECT_FLOAT_EQ(ortho.depth_view_min, -10.0f);
        EXPECT_FLOAT_EQ(ortho.depth_view_max, -2.0f);

        RenderSettings persp = ortho;
        persp.orthographic = false;
        sanitizeDepthViewSettings(persp);
        EXPECT_FLOAT_EQ(persp.depth_view_min, 0.0f);
        EXPECT_GT(persp.depth_view_max, persp.depth_view_min);
    }

    TEST(DepthFilterContract, SignedRangeOfADisabledFilterRoundTripsThroughTheProject) {
        const project::SelectionToolProjectState saved{
            .brush_radius = 32.0f,
            .crop_filter = true,
            .depth_filter = false,
            .depth_near = -8.0f,
            .depth_far = -1.5f,
            .depth_range_configured = true,
            .restrict_to_selected_nodes = false,
        };
        EXPECT_EQ(project::selectionToolProjectStateFromJson(project::selectionToolProjectStateToJson(saved)), saved);
    }

    TEST(DepthFilterContract, RestoringWhollyNegativeRangeInPerspectiveNormalizesBothEndpoints) {
        const project::SelectionToolProjectState tool_state{
            .depth_filter = true,
            .depth_near = -10.0f,
            .depth_far = -2.0f,
            .depth_range_configured = true,
        };

        RenderSettings saved_persp;
        saved_persp.orthographic = false;
        saved_persp.depth_filter_enabled = true;
        const auto restored_persp =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_persp, tool_state);
        EXPECT_LT(restored_persp.depth_filter_min.z, restored_persp.depth_filter_max.z);
        const auto persp_range =
            tools::depthFilterRangeOfBox(restored_persp.depth_filter_min, restored_persp.depth_filter_max);
        ASSERT_TRUE(persp_range.has_value());
        EXPECT_FLOAT_EQ(persp_range->depth_near, 0.0f);
        EXPECT_FLOAT_EQ(persp_range->depth_far, kDepthFilterMinRange);

        RenderSettings saved_ortho;
        saved_ortho.orthographic = true;
        saved_ortho.depth_filter_enabled = true;
        const auto restored_ortho =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_ortho, tool_state);
        const auto ortho_range =
            tools::depthFilterRangeOfBox(restored_ortho.depth_filter_min, restored_ortho.depth_filter_max);
        ASSERT_TRUE(ortho_range.has_value());
        EXPECT_FLOAT_EQ(ortho_range->depth_near, -10.0f);
        EXPECT_FLOAT_EQ(ortho_range->depth_far, -2.0f);
    }

    // The lateral extent is the screen window at the far depth. An explicit half width only
    // describes the box until the window is applied again.
    TEST(DepthFilterContract, WindowGivesTheLateralExtentInPerspectiveAndOrthographic) {
        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        Viewport vp(1600, 900);
        auto settings = rm.getSettings();
        settings.depth_filter_scale_x = 0.5f;
        settings.depth_filter_scale_y = 0.25f;
        rm.updateSettings(settings);
        TestViewTargets views(vp);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        tool.setDepthFilterRange(true, 0.5f, 8.0f);
        const auto perspective = rm.getSettings();
        EXPECT_TRUE(perspective.depth_filter_enabled);
        const auto [focal_x, focal_y] =
            lfs::rendering::computePixelFocalLengths({1600, 900}, perspective.focal_length_mm);
        EXPECT_NEAR(perspective.depth_filter_max.x, 0.5f * 0.5f * 1600.0f * 8.0f / focal_x, 1e-4f);
        EXPECT_NEAR(perspective.depth_filter_max.y, 0.5f * 0.25f * 900.0f * 8.0f / focal_y, 1e-4f);
        EXPECT_FLOAT_EQ(perspective.depth_filter_min.x, -perspective.depth_filter_max.x);
        EXPECT_FLOAT_EQ(perspective.depth_filter_min.y, -perspective.depth_filter_max.y);
        EXPECT_FLOAT_EQ(perspective.depth_filter_min.z, -8.0f);
        EXPECT_FLOAT_EQ(perspective.depth_filter_max.z, -0.5f);

        tool.setDepthFilterRange(true, 0.5f, 8.0f, 2.0f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.x, 2.0f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, 2.0f * 900.0f / 1600.0f);
        tool.syncFiltersBeforeRender();
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.x, perspective.depth_filter_max.x);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, perspective.depth_filter_max.y);

        settings = rm.getSettings();
        settings.orthographic = true;
        settings.ortho_scale = 200.0f;
        rm.updateSettings(settings);
        tool.setDepthFilterRange(true, -3.0f, 5.0f);
        const auto orthographic = rm.getSettings();
        const float pixels_per_world = vp.effectiveOrthoScale(orthographic.ortho_scale);
        EXPECT_NEAR(orthographic.depth_filter_max.x, 0.5f * 0.5f * 1600.0f / pixels_per_world, 1e-4f);
        EXPECT_NEAR(orthographic.depth_filter_max.y, 0.5f * 0.25f * 900.0f / pixels_per_world, 1e-4f);
        EXPECT_FLOAT_EQ(orthographic.depth_filter_min.z, -5.0f);
        EXPECT_FLOAT_EQ(orthographic.depth_filter_max.z, 3.0f);
        tool.shutdown();
    }

    TEST(DepthFilterContract, OlderProjectsRestoreTheirRangeAndRespondToEdits) {
        // Projects written while the tool still kept a world-space box carry keys nobody reads
        // any more. Their near and far depth stay.
        const project::SessionJson older_json{
            {"brush_radius", 20.0f},
            {"crop_filter", false},
            {"depth_filter", false},
            {"depth_near", 1.5f},
            {"depth_far", 7.25f},
            {"depth_box_half_width", 0.0f},
            {"filter_panel", "left"},
            {"restrict_to_selected_nodes", true},
        };
        const auto older = project::selectionToolProjectStateFromJson(older_json);
        EXPECT_FLOAT_EQ(older.depth_near, 1.5f);
        EXPECT_FLOAT_EQ(older.depth_far, 7.25f);
        EXPECT_TRUE(older.depth_range_configured);

        // A disabled filter still puts its range into the render settings, where the getters of
        // an inactive tool read it. A volume an API caller enabled without the tool stays as saved.
        const auto restored =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, RenderSettings{}, older);
        const auto restored_range =
            tools::depthFilterRangeOfBox(restored.depth_filter_min, restored.depth_filter_max);
        ASSERT_TRUE(restored_range.has_value());
        EXPECT_FLOAT_EQ(restored_range->depth_near, 1.5f);
        EXPECT_FLOAT_EQ(restored_range->depth_far, 7.25f);

        RenderSettings saved_independent;
        saved_independent.depth_filter_enabled = true;
        saved_independent.depth_filter_min = {-2.0f, -2.0f, -9.5f};
        saved_independent.depth_filter_max = {2.0f, 2.0f, -0.75f};
        const auto restored_independent =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_independent, older);
        EXPECT_EQ(restored_independent.depth_filter_min, saved_independent.depth_filter_min);
        EXPECT_EQ(restored_independent.depth_filter_max, saved_independent.depth_filter_max);

        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        Viewport vp(1600, 900);
        TestViewTargets views(vp);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        // Loading a project while the tool is already enabled arms the "keep the restored state"
        // guard. It must not swallow the edits that follow.
        tool.restoreProjectPreferences(
            older.brush_radius, older.crop_filter, older.depth_filter, older.restrict_to_selected_nodes);
        tool.restoreDepthFilterRange(older.depth_near, older.depth_far, older.depth_range_configured);
        tool.setDepthFilterRange(true, 1.5f, 7.25f);
        const auto applied = rm.getSettings();
        EXPECT_TRUE(applied.depth_filter_enabled);
        EXPECT_FLOAT_EQ(applied.depth_filter_min.z, -7.25f);
        EXPECT_FLOAT_EQ(applied.depth_filter_max.z, -1.5f);
        tool.setDepthFilterRange(false, 1.5f, 7.25f);
        EXPECT_FALSE(rm.getSettings().depth_filter_enabled);

        // Projects without depth_near and depth_far only have the box, first along +Z, later
        // along -Z.
        tool.restoreDepthFilterBox({-50.0f, -50.0f, 2.0f}, {50.0f, 50.0f, 8.0f});
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 2.0f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 8.0f);
        tool.restoreDepthFilterBox({-1.0e9f, -1.0e9f, -9.0f}, {1.0e9f, 1.0e9f, -1.25f});
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 1.25f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 9.0f);
        tool.setDepthFilterEnabled(true);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_min.z, -9.0f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.z, -1.25f);
        EXPECT_LT(rm.getSettings().depth_filter_max.x, 100.0f);
        tool.shutdown();
    }

    // The near edit moves only the near face. The far edit keeps the window on the screen, so
    // the lateral extent grows in proportion to the far depth, from macro to aerial scale.
    TEST(DepthFilterContract, NearAndFarEditsKeepTheWindowOnTheScreen) {
        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        Viewport vp(2210, 1440);
        auto settings = rm.getSettings();
        settings.focal_length_mm = 22.0f;
        rm.updateSettings(settings);
        TestViewTargets views(vp);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 2210.0f, 1440.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        tool.setDepthFilterRange(true, 2.78f, 3.26f);
        const auto start = rm.getSettings();
        const glm::vec2 slope = glm::vec2(start.depth_filter_max) / 3.26f;
        EXPECT_GT(slope.x, 0.0f);
        EXPECT_GT(slope.y, 0.0f);
        for (const float far_depth : {0.08f, 3.0f, 6.15f, 14.2f, 200.0f, 10.5f}) {
            SCOPED_TRACE(far_depth);
            const float near_depth = std::min(2.78f, 0.5f * far_depth);
            tool.setDepthFilterRange(true, near_depth, far_depth);
            const auto edited = rm.getSettings();
            EXPECT_NEAR(edited.depth_filter_max.x, slope.x * far_depth, 1e-4f * far_depth);
            EXPECT_NEAR(edited.depth_filter_max.y, slope.y * far_depth, 1e-4f * far_depth);
            EXPECT_FLOAT_EQ(edited.depth_filter_min.z, -far_depth);
            EXPECT_FLOAT_EQ(edited.depth_filter_max.z, -near_depth);
        }

        const auto before_scroll = rm.getSettings();
        tool.adjustDepthFar(1.5f);
        const auto after_scroll = rm.getSettings();
        EXPECT_FLOAT_EQ(after_scroll.depth_filter_max.z, before_scroll.depth_filter_max.z);
        EXPECT_LT(after_scroll.depth_filter_min.z, before_scroll.depth_filter_min.z);
        EXPECT_NEAR(after_scroll.depth_filter_max.x, slope.x * tool.getDepthFar(), 1e-3f);

        tool.setDepthFilterRange(true, 1.0f, 60.0f);
        const auto far_60 = rm.getSettings();
        for (const float near_depth : {4.04f, 1.5f, 18.5f, 50.0f, 2.88f}) {
            SCOPED_TRACE(near_depth);
            tool.setDepthFilterRange(true, near_depth, 60.0f);
            const auto edited = rm.getSettings();
            EXPECT_EQ(edited.depth_filter_min, far_60.depth_filter_min);
            EXPECT_FLOAT_EQ(edited.depth_filter_max.x, far_60.depth_filter_max.x);
            EXPECT_FLOAT_EQ(edited.depth_filter_max.y, far_60.depth_filter_max.y);
            EXPECT_FLOAT_EQ(edited.depth_filter_max.z, -near_depth);
        }
        tool.shutdown();
    }

    // Enabling depth mode on a fresh scene starts at a sane focus-aware distance across macro,
    // indoor room, and aerial scales; once edited or restored, toggling off/on preserves it until
    // a new scene resets the tool.
    TEST(DepthFilterContract, FreshEnableUsesSaneFocusDistanceAndPreservesExplicitEdits) {
        EXPECT_FLOAT_EQ(defaultDepthFilterFar(0.12f), 0.15f);
        EXPECT_FLOAT_EQ(defaultDepthFilterFar(2.0f), 2.5f);
        EXPECT_FLOAT_EQ(defaultDepthFilterFar(100.0f), 130.0f);
        EXPECT_FLOAT_EQ(defaultDepthFilterFar(0.0f), kDefaultDepthFilterFar);

        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        Viewport vp(1600, 900);
        TestViewTargets views(vp);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        // Indoor room framing (2.4 m focus): enabling picks ~3.0 m Far instead of hardcoded 6 m.
        vp.camera.home_pivot = vp.camera.pivot = {0.0f, 0.0f, 0.0f};
        vp.camera.home_t = vp.camera.t = {0.0f, 0.0f, 2.4f};
        EXPECT_NEAR(tool.getDepthFilterReferenceDistance(), 2.4f, 1e-4f);
        tool.toggleDepthFilter();
        EXPECT_TRUE(tool.isDepthFilterEnabled());
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.0f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 3.0f);

        // Moving closer before making an explicit edit re-fits cleanly on the next fresh enable.
        tool.toggleDepthFilter();
        vp.camera.t = {0.0f, 0.0f, 0.16f};
        tool.toggleDepthFilter();
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 0.20f);

        // Explicit edit locks the range across disable/enable even if the camera moves far away.
        tool.setDepthFilterRange(true, 0.5f, 4.2f);
        tool.setDepthFilterEnabled(false);
        vp.camera.home_t = vp.camera.t = {0.0f, 0.0f, 120.0f};
        tool.setDepthFilterEnabled(true);
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.5f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 4.2f);

        // New scene reset disables an active depth filter, resets render-side depth geometry/transform
        // back to defaults, and unlocks fresh focus-aware initialization on the next enable.
        ASSERT_TRUE(tool.isDepthFilterEnabled());
        tool.setDepthFilterRange(true, 100.0f, 150.0f);
        tool.resetDepthFilterForNewScene();
        EXPECT_FALSE(tool.isDepthFilterEnabled());
        {
            const RenderSettings defaults{};
            const auto after_reset = rm.getSettings();
            EXPECT_FALSE(after_reset.depth_filter_enabled);
            EXPECT_EQ(after_reset.depth_filter_min, defaults.depth_filter_min);
            EXPECT_EQ(after_reset.depth_filter_max, defaults.depth_filter_max);
            EXPECT_EQ(after_reset.depth_filter_transform.getTranslation(),
                      defaults.depth_filter_transform.getTranslation());
            EXPECT_EQ(after_reset.depth_filter_transform.getRotation(),
                      defaults.depth_filter_transform.getRotation());
        }
        EXPECT_NEAR(tool.getDepthFilterReferenceDistance(), 120.0f, 1e-3f);
        tool.setEnabled(false);
        tool.setEnabled(true);
        EXPECT_FALSE(rm.getSettings().depth_filter_enabled);
        tool.toggleDepthFilter();
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.0f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 150.0f);

        // Restoring a project without saved depth_near/depth_far leaves auto-init unlocked.
        tool.setDepthFilterEnabled(false);
        tool.restoreDepthFilterRange(0.0f, kDefaultDepthFilterFar, /*configured=*/false);
        vp.camera.home_t = vp.camera.t = {0.0f, 0.0f, 0.16f};
        tool.toggleDepthFilter();
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 0.20f);

        // Inactive-tool enable + syncDepthFilterToRenderSettings updates RenderSettings without
        // marking the range explicitly configured, and preserves explicit transform when requested.
        tool.resetDepthFilterForNewScene();
        tool.setEnabled(false);
        vp.camera.home_t = vp.camera.t = {0.0f, 0.0f, 2.4f};
        {
            auto seeded = rm.getSettings();
            seeded.depth_filter_transform =
                lfs::geometry::EuclideanTransform(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(10.0f, 20.0f, 30.0f));
            rm.updateSettings(seeded);
        }
        tool.toggleDepthFilter();
        tool.syncDepthFilterToRenderSettings(/*update_transform=*/false);
        EXPECT_TRUE(rm.getSettings().depth_filter_enabled);
        EXPECT_FLOAT_EQ(-rm.getSettings().depth_filter_min.z, 3.0f);
        EXPECT_EQ(rm.getSettings().depth_filter_transform.getTranslation(), glm::vec3(10.0f, 20.0f, 30.0f));
        EXPECT_FALSE(tool.isDepthRangeConfigured());

        tool.syncDepthFilterToRenderSettings(/*update_transform=*/true);
        EXPECT_EQ(rm.getSettings().depth_filter_transform.getTranslation(), vp.camera.t);

        // Untouched project serialization preserves depth_range_configured = false across save/reopen,
        // while legacy JSON with saved depth_near/far and no depth_range_configured stays configured.
        {
            const auto untouched_json = project::selectionToolProjectStateToJson(
                project::SelectionToolProjectState{.depth_range_configured = false});
            const auto restored = project::selectionToolProjectStateFromJson(untouched_json);
            EXPECT_FALSE(restored.depth_range_configured);

            const auto configured_json = project::selectionToolProjectStateToJson(
                project::SelectionToolProjectState{
                    .depth_near = 1.0f,
                    .depth_far = 5.0f,
                    .depth_range_configured = true});
            EXPECT_TRUE(project::selectionToolProjectStateFromJson(configured_json).depth_range_configured);

            auto legacy_json = configured_json;
            legacy_json.erase("depth_range_configured");
            EXPECT_TRUE(project::selectionToolProjectStateFromJson(legacy_json).depth_range_configured);
        }

        tool.shutdown();
    }

    // Whatever moves the camera, resizes the window or changes the lens after the tool ran, the
    // box drawn with the next frame follows. Dragging the window on the screen holds it still.
    TEST(DepthFilterContract, BoxFollowsTheCameraRightBeforeTheFrame) {
        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        Viewport viewport(1600, 900);
        TestViewTargets views(viewport);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);
        tool.setDepthFilterRange(true, 0.5f, 8.0f);
        const auto before = rm.getSettings();

        const glm::vec3 moved{1.0f, 2.0f, 3.0f};
        viewport.camera.t = moved;
        tool.setDepthWindowDragInProgress(true);
        tool.syncFiltersBeforeRender();
        EXPECT_EQ(rm.getSettings().depth_filter_transform.getTranslation(),
                  before.depth_filter_transform.getTranslation());
        tool.setDepthWindowDragInProgress(false);
        tool.syncFiltersBeforeRender();
        EXPECT_EQ(rm.getSettings().depth_filter_transform.getTranslation(), moved);

        auto settings = rm.getSettings();
        settings.depth_filter_scale_x = 0.5f * before.depth_filter_scale_x;
        rm.updateSettings(settings);
        tool.syncFiltersBeforeRender();
        EXPECT_NEAR(rm.getSettings().depth_filter_max.x, 0.5f * before.depth_filter_max.x, 1e-3f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, before.depth_filter_max.y);

        settings = rm.getSettings();
        settings.focal_length_mm = 2.0f * before.focal_length_mm;
        rm.updateSettings(settings);
        tool.syncFiltersBeforeRender();
        EXPECT_NEAR(rm.getSettings().depth_filter_max.y, 0.5f * before.depth_filter_max.y, 1e-3f);
        tool.shutdown();
    }

    TEST(DepthFilterContract, BoxUsesTheDatasetCameraOnScreenInAGTComparison) {
        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        Viewport primary(1600, 900);
        primary.camera.t = {9.0f, 0.0f, 0.0f};
        rm.restoreSplitViewMode(SplitViewMode::GTComparison, primary);
        auto settings = rm.getSettings();
        settings.orthographic = true;
        rm.updateSettings(settings);
        constexpr glm::ivec2 kImage{800, 600};
        const glm::vec3 eye{1.0f, 2.0f, 3.0f};
        const glm::mat3 rotation(glm::rotate(glm::mat4(1.0f), 0.5f, glm::vec3(0.0f, 1.0f, 0.0f)));
        // 300 px of focal length over a 600 px high image; 4:3 in 1600x900 letterboxes to 1200x900.
        auto& view_state = rm.viewState(rm.activeViewId());
        view_state.gt_guide_camera = GTPresentedView{
            .camera = {.rotation = rotation,
                       .translation = eye,
                       .intrinsics = lfs::rendering::CameraIntrinsics{300.0f, 300.0f, 400.0f, 300.0f}},
            .size = kImage};
        view_state.gt_composite_extent = {1600, 900};
        view_state.gt_composite_rect = {200, 0, 1200, 900};
        TestViewTargets views(primary);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        // Fresh enable in GT comparison initializes Far from the displayed dataset camera,
        // not from primary.camera.t = {9, 0, 0}.
        {
            primary.camera.home_pivot = primary.camera.pivot = {0.0f, 0.0f, 0.0f};
            const glm::vec3 forward = lfs::rendering::cameraForward(rotation);
            const float expected_depth = glm::dot(primary.camera.home_pivot - eye, forward);
            ASSERT_GT(expected_depth, 0.0f);
            tool.toggleDepthFilter();
            EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.0f);
            EXPECT_FLOAT_EQ(tool.getDepthFar(), defaultDepthFilterFar(expected_depth));
            tool.resetDepthFilterForNewScene();
        }

        tool.setDepthFilterRange(true, 0.5f, 100.0f);

        const auto applied = rm.getSettings();
        EXPECT_EQ(applied.depth_filter_transform.getTranslation(), eye);
        const glm::mat4 box = applied.depth_filter_transform.toMat4();
        for (int column = 0; column < 3; ++column)
            EXPECT_LT(glm::distance(glm::vec3(box[column]), rotation[column]), 1e-5f);
        const auto panel = rm.resolveViewerPanel(rm.activeViewId(), std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 900.0f});
        ASSERT_TRUE(panel);
        EXPECT_FLOAT_EQ(panel->x, 200.0f);
        EXPECT_FLOAT_EQ(panel->y, 0.0f);
        EXPECT_FLOAT_EQ(panel->width, 1200.0f);
        EXPECT_FLOAT_EQ(panel->height, 900.0f);

        // Even with global orthographic=true, the perspective GT dataset camera clamps negative near to 0.
        tool.setDepthFilterRange(true, -5.0f, 12.0f);
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.0f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 12.0f);
        tool.shutdown();
    }

    TEST(DepthFilterContract, SignedDepthScrollIsInvertibleAcrossNegativeZeroAndPositive) {
        constexpr float kUp = 1.1f;
        constexpr float kDown = 1.0f / kUp;
        for (const float start : {-50.0f, -10.0f, -1.0f, -0.05f, 0.0f, 0.05f, 1.0f, 10.0f}) {
            SCOPED_TRACE(start);
            const float up = stepSignedDepth(start, kUp);
            const float down = stepSignedDepth(start, kDown);
            EXPECT_GT(up, start);
            EXPECT_LT(down, start);
            EXPECT_NEAR(stepSignedDepth(up, kDown), start, 1e-5f * std::max(1.0f, std::abs(start)));
            EXPECT_NEAR(stepSignedDepth(down, kUp), start, 1e-5f * std::max(1.0f, std::abs(start)));
        }

        // Verify through SelectionTool::adjustDepthFar in orthographic mode as well.
        screen::ScreenService rm_views;
        RenderingManager rm(rm_views);
        auto settings = rm.getSettings();
        settings.orthographic = true;
        rm.updateSettings(settings);
        Viewport vp(800, 600);
        TestViewTargets views(vp);
        ToolContext ctx(&rm, nullptr, &views, nullptr);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.restoreDepthFilterRange(-5.0f, -1.0f);
        tool.adjustDepthFar(kUp);
        const float stepped = tool.getDepthFar();
        EXPECT_GT(stepped, -1.0f);
        tool.adjustDepthFar(kDown);
        EXPECT_NEAR(tool.getDepthFar(), -1.0f, 1e-5f);
        tool.shutdown();
    }

    TEST(OrthographicTools, SharedGizmoUnprojectionPreservesPrecisionAtHighZoom) {
        const glm::mat4 view = lfs::rendering::makeViewMatrix(tiltedRotation(), {3.0f, 2.0f, 5.0f});
        const glm::mat4 proj = lfs::rendering::createProjectionMatrix({800, 600}, 60.0f, true, 5000.0f);
        const glm::vec3 pivot{0.5f, -0.25f, 0.75f};
        const glm::vec4 pivot_clip = proj * (view * glm::vec4(pivot, 1.0f));
        const glm::vec2 pivot_screen{
            (pivot_clip.x * 0.5f + 0.5f) * 800.0f,
            (0.5f - pivot_clip.y * 0.5f) * 600.0f};

        glm::vec3 origin(0.0f);
        glm::vec3 dir(0.0f);
        ASSERT_TRUE(gui::unprojectGizmoRay(view, proj, {0.0f, 0.0f}, {800.0f, 600.0f}, pivot, pivot_screen, origin, dir));
        EXPECT_LT(glm::length(origin - pivot), 1e-5f);
        EXPECT_LT(glm::length(dir - gui::gizmoCameraForward(view)), 1e-6f);

        // 100 px right at 5000 px/unit = 0.02 world units.
        glm::vec3 offset_origin(0.0f);
        ASSERT_TRUE(gui::unprojectGizmoRay(
            view, proj, {0.0f, 0.0f}, {800.0f, 600.0f}, pivot, pivot_screen + glm::vec2(100.0f, 0.0f),
            offset_origin, dir));
        EXPECT_NEAR(glm::dot(offset_origin - pivot, gui::gizmoCameraRight(view)), 0.02f, 1e-5f);
    }

    // Cached mesh BVH ray intersection must match brute-force Möller-Trumbore across
    // axis-aligned orthographic rays, oblique rays, multi-layer hits, and misses.
    TEST(MeshBvhContract, CachedMeshBvhMatchesBruteForceRayIntersection) {
        constexpr int kGrid = 16; // 16x16x2 = 512 triangles per layer, 2 layers = 1024 triangles
        std::vector<float> verts;
        std::vector<int32_t> indices;
        auto add_layer = [&](const float z_plane, const float tilt_x, const float y_offset) {
            const int32_t base = static_cast<int32_t>(verts.size() / 3);
            for (int iy = 0; iy <= kGrid; ++iy) {
                for (int ix = 0; ix <= kGrid; ++ix) {
                    const float x = -2.0f + 4.0f * static_cast<float>(ix) / kGrid;
                    const float y = -2.0f + 4.0f * static_cast<float>(iy) / kGrid + y_offset;
                    const float z = z_plane + tilt_x * x + 0.1f * std::sin(x * 2.0f) * std::cos(y * 2.0f);
                    verts.insert(verts.end(), {x, y, z});
                }
            }
            const int stride = kGrid + 1;
            for (int iy = 0; iy < kGrid; ++iy) {
                for (int ix = 0; ix < kGrid; ++ix) {
                    const int32_t v00 = base + iy * stride + ix;
                    const int32_t v10 = v00 + 1;
                    const int32_t v01 = v00 + stride;
                    const int32_t v11 = v01 + 1;
                    indices.insert(indices.end(), {v00, v10, v11, v00, v11, v01});
                }
            }
        };
        add_layer(1.5f, 0.2f, 0.0f);
        add_layer(-1.5f, -0.15f, 0.25f);

        auto mesh = std::make_shared<core::MeshData>();
        mesh->vertices = core::Tensor::from_vector(verts, {verts.size() / 3, std::size_t{3}}, core::Device::CPU);
        mesh->indices = core::Tensor::from_vector(indices, {indices.size() / 3, std::size_t{3}}, core::Device::CPU);

        SceneManager scene_manager;
        ASSERT_NE(scene_manager.getScene().addMesh("BvhTestMesh", mesh), core::NULL_NODE);

        glm::vec3 bounds_min(0.0f);
        glm::vec3 bounds_max(0.0f);
        ASSERT_TRUE(scene_manager.computeVisibleMeshWorldBounds(bounds_min, bounds_max, false));
        EXPECT_LT(bounds_min.x, bounds_max.x);
        EXPECT_LT(bounds_min.z, bounds_max.z);

        // Reference brute-force Möller-Trumbore in visualizer world space (data -> vis flips Y and Z).
        const auto brute_force = [&](const glm::vec3& origin, const glm::vec3& dir) -> std::optional<glm::vec3> {
            const glm::vec3 ndir = glm::normalize(dir);
            float closest = std::numeric_limits<float>::max();
            const size_t nf = indices.size() / 3;
            const auto v_world = [&](int32_t idx) {
                return lfs::rendering::visualizerWorldPointFromDataWorld(
                    {verts[idx * 3 + 0], verts[idx * 3 + 1], verts[idx * 3 + 2]});
            };
            for (size_t f = 0; f < nf; ++f) {
                const glm::vec3 v0 = v_world(indices[f * 3 + 0]);
                const glm::vec3 v1 = v_world(indices[f * 3 + 1]);
                const glm::vec3 v2 = v_world(indices[f * 3 + 2]);
                constexpr float kEps = 1e-7f;
                const glm::vec3 e1 = v1 - v0;
                const glm::vec3 e2 = v2 - v0;
                const glm::vec3 h = glm::cross(ndir, e2);
                const float a = glm::dot(e1, h);
                if (std::abs(a) < kEps)
                    continue;
                const float inv_a = 1.0f / a;
                const glm::vec3 s = origin - v0;
                const float u = inv_a * glm::dot(s, h);
                if (u < 0.0f || u > 1.0f)
                    continue;
                const glm::vec3 q = glm::cross(s, e1);
                const float v = inv_a * glm::dot(ndir, q);
                if (v < 0.0f || u + v > 1.0f)
                    continue;
                const float t = inv_a * glm::dot(e2, q);
                if (t > kEps && t < closest) {
                    closest = t;
                }
            }
            if (closest < std::numeric_limits<float>::max()) {
                return origin + ndir * closest;
            }
            return std::nullopt;
        };

        const std::vector<std::pair<glm::vec3, glm::vec3>> rays{
            // Axis-aligned orthographic rays (zero X and Y direction components).
            {{0.0f, 0.0f, 10.0f}, {0.0f, 0.0f, -1.0f}},
            {{0.73f, -0.41f, 10.0f}, {0.0f, 0.0f, -1.0f}},
            {{-1.2f, 1.1f, -10.0f}, {0.0f, 0.0f, 1.0f}},
            // Oblique rays hitting both layers and misses.
            {{3.0f, 2.0f, 5.0f}, glm::normalize(glm::vec3(-3.0f, -2.0f, -5.0f))},
            {{-2.5f, -1.5f, 4.0f}, glm::normalize(glm::vec3(2.0f, 1.5f, -4.5f))},
            {{5.0f, 5.0f, 10.0f}, {0.0f, 0.0f, -1.0f}}, // clean miss
            {{0.0f, 0.0f, 10.0f}, {0.0f, 0.0f, 1.0f}},  // pointing away
        };

        int hit_count = 0;
        for (const auto& [origin, dir] : rays) {
            const auto expected = brute_force(origin, dir);
            const auto actual = scene_manager.pickMeshPointByRay(origin, dir, false);
            ASSERT_EQ(actual.has_value(), expected.has_value());
            if (expected) {
                ++hit_count;
                EXPECT_LT(glm::length(*actual - *expected), 1e-4f);
            }
        }
        EXPECT_GE(hit_count, 5);
        ASSERT_TRUE(scene_manager.clear());
    }

    namespace {
        std::unique_ptr<core::SplatData> makeMinimalTestSplat(const std::vector<float>& xyz) {
            const size_t count = xyz.size() / 3;
            auto means = core::Tensor::from_vector(xyz, {count, size_t{3}}, core::Device::CUDA).to(core::DataType::Float32);
            auto sh0 = core::Tensor::zeros({count, size_t{1}, size_t{3}}, core::Device::CUDA, core::DataType::Float32);
            auto shN = core::Tensor::zeros({count, size_t{3}, size_t{3}}, core::Device::CUDA, core::DataType::Float32);
            auto scaling = core::Tensor::zeros({count, size_t{3}}, core::Device::CUDA, core::DataType::Float32);
            std::vector<float> rot(count * 4, 0.0f);
            for (size_t i = 0; i < count; ++i)
                rot[i * 4] = 1.0f;
            auto rotation = core::Tensor::from_vector(rot, {count, size_t{4}}, core::Device::CUDA).to(core::DataType::Float32);
            auto opacity = core::Tensor::zeros({count, size_t{1}}, core::Device::CUDA, core::DataType::Float32);
            return std::make_unique<core::SplatData>(
                1, std::move(means), std::move(sh0), std::move(shN),
                std::move(scaling), std::move(rotation), std::move(opacity), 1.0f);
        }

        // Mesh vertices live in data coordinates; DATA_TO_VISUALIZER_WORLD_AXES flips Y and Z.
        std::shared_ptr<core::MeshData> makeQuadMeshAtWorldZ(const float world_z, const float half = 2.0f) {
            const float data_z = -world_z;
            auto mesh = std::make_shared<core::MeshData>();
            mesh->vertices = core::Tensor::from_vector(
                {-half, -half, data_z, half, -half, data_z, half, half, data_z, -half, half, data_z},
                {size_t{4}, size_t{3}}, core::Device::CPU);
            mesh->indices = core::Tensor::from_vector(
                std::vector<int32_t>{0, 1, 2, 0, 2, 3}, {size_t{2}, size_t{3}}, core::Device::CPU);
            return mesh;
        }
    } // namespace

    TEST(OrthographicDepthContract, ComparisonSelectionScopeRestrictsRenderStateAndMeshPicking) {
        if (!lfs::vis::test::cuda_device_available())
            GTEST_SKIP() << "CUDA device unavailable";

        SceneManager scene_manager;
        screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager(rendering_manager_views);
        auto& scene = scene_manager.getScene();
        const auto left_id = scene.addSplat("left_splat", makeMinimalTestSplat({0.0f, 0.0f, -2.0f}));
        const auto right_id = scene.addSplat("right_splat", makeMinimalTestSplat({0.0f, 0.0f, -5.0f}));
        const auto near_mesh_id = scene.addMesh("near_mesh", makeQuadMeshAtWorldZ(-2.0f));
        const auto far_mesh_id = scene.addMesh("far_mesh", makeQuadMeshAtWorldZ(-5.0f));

        auto settings = rendering_manager.getSettings();
        settings.split_view_mode = SplitViewMode::NodeComparison;
        settings.split_view_left_node_id = left_id;
        settings.split_view_right_node_id = right_id;
        rendering_manager.updateSettings(settings);

        EXPECT_EQ(rendering_manager.resolveComparisonPanelNodeId(scene, SplitViewPanelId::Left), left_id);
        EXPECT_EQ(rendering_manager.resolveComparisonPanelNodeId(scene, SplitViewPanelId::Right), right_id);

        const auto left_state = rendering_manager.buildSelectionRenderState(
            scene_manager, true, SplitViewPanelId::Left);
        const auto right_state = rendering_manager.buildSelectionRenderState(
            scene_manager, true, SplitViewPanelId::Right);
        ASSERT_NE(left_state.combined_model, nullptr);
        ASSERT_NE(right_state.combined_model, nullptr);
        EXPECT_EQ(left_state.combined_model->size(), 2u);
        EXPECT_EQ(right_state.combined_model->size(), 2u);
        EXPECT_EQ(left_state.node_visibility_mask, (std::vector<bool>{true, false}));
        EXPECT_EQ(right_state.node_visibility_mask, (std::vector<bool>{false, true}));

        // Switch Right panel to far_mesh and Left panel to near_mesh: mesh picking scoped
        // to Right must hit far_mesh at z=-5 and ignore nearer near_mesh at z=-2.
        settings.split_view_left_node_id = near_mesh_id;
        settings.split_view_right_node_id = far_mesh_id;
        rendering_manager.updateSettings(settings);
        const auto right_panel_scope = rendering_manager.resolvePanelRayPickScope(scene, SplitViewPanelId::Right);
        ASSERT_TRUE(right_panel_scope.has_value());
        EXPECT_TRUE(right_panel_scope->allows(far_mesh_id));
        EXPECT_FALSE(right_panel_scope->allows(near_mesh_id));
        const auto hit = scene_manager.pickMeshPointByRay(
            {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, true, right_panel_scope);
        ASSERT_TRUE(hit.has_value());
        EXPECT_NEAR(hit->z, -5.0f, 1e-4f);

        // When a comparison panel holds a splat (not a mesh), scoped mesh picking must miss
        // and splat panel mask for a mesh panel must disallow every splat slot.
        const auto mesh_panel_splat_mask =
            rendering_manager.panelSelectionNodeMask(scene_manager, SplitViewPanelId::Right);
        ASSERT_TRUE(mesh_panel_splat_mask.has_value());
        EXPECT_EQ(*mesh_panel_splat_mask, (std::vector<bool>{false, false}));
        EXPECT_FALSE(scene_manager.pickMeshPointByRay(
                                      {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, true, RayPickScope::onlyNode(left_id))
                         .has_value());
        ASSERT_TRUE(scene_manager.clear());
    }

    TEST(OrthographicDepthContract, SparseComparisonSlotsKeepHigherVisibleSlotsSelectable) {
        if (!lfs::vis::test::cuda_device_available())
            GTEST_SKIP() << "CUDA device unavailable";

        SceneManager scene_manager;
        screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager(rendering_manager_views);
        auto& scene = scene_manager.getScene();
        const auto slot0_id = scene.addSplat("slot0", makeMinimalTestSplat({0.0f, 0.0f, -2.0f}));
        const auto slot1_id = scene.addSplat("slot1", makeMinimalTestSplat({0.0f, 0.0f, -4.0f}));
        const auto slot2_id = scene.addSplat("slot2", makeMinimalTestSplat({0.0f, 0.0f, -6.0f}));

        // Consolidate all three slots so hiding slot 0 preserves sparse slot indices
        // ([1, 2]) while the combined slot domain remains size 3.
        ASSERT_EQ(scene.consolidateNodeModels(), 3u);
        scene.setNodeVisibility(slot0_id, false);
        const auto visible_slots = scene.getVisibleSplatNodeSlots();
        ASSERT_EQ(visible_slots.size(), 2u);
        EXPECT_EQ(visible_slots[0].slot_index, 1u);
        EXPECT_EQ(visible_slots[1].slot_index, 2u);

        auto settings = rendering_manager.getSettings();
        settings.split_view_mode = SplitViewMode::NodeComparison;
        settings.split_view_left_node_id = slot1_id;
        settings.split_view_right_node_id = slot2_id;
        rendering_manager.updateSettings(settings);

        const auto left_mask = rendering_manager.panelSelectionNodeMask(scene_manager, SplitViewPanelId::Left);
        const auto right_mask = rendering_manager.panelSelectionNodeMask(scene_manager, SplitViewPanelId::Right);
        ASSERT_TRUE(left_mask.has_value());
        ASSERT_TRUE(right_mask.has_value());
        ASSERT_EQ(left_mask->size(), 3u);
        ASSERT_EQ(right_mask->size(), 3u);
        EXPECT_EQ(*left_mask, (std::vector<bool>{false, true, false}));
        EXPECT_EQ(*right_mask, (std::vector<bool>{false, false, true}));

        const auto right_state = rendering_manager.buildSelectionRenderState(
            scene_manager, true, SplitViewPanelId::Right);
        ASSERT_GE(right_state.node_visibility_mask.size(), 3u);
        EXPECT_FALSE(right_state.node_visibility_mask[0]);
        EXPECT_FALSE(right_state.node_visibility_mask[1]);
        EXPECT_TRUE(right_state.node_visibility_mask[2]);
        ASSERT_TRUE(scene_manager.clear());
    }

    TEST(OrthographicDepthContract, IndependentPanelRayPickRespectsVisibilityAndTransformOverrides) {
        SceneManager scene_manager;
        screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager(rendering_manager_views);
        auto& scene = scene_manager.getScene();
        const auto mesh_a_id = scene.addMesh("mesh_a", makeQuadMeshAtWorldZ(-2.0f));
        const auto mesh_b_id = scene.addMesh("mesh_b", makeQuadMeshAtWorldZ(-5.0f));
        const auto* mesh_a = scene.getNodeById(mesh_a_id);
        const auto* mesh_b = scene.getNodeById(mesh_b_id);
        ASSERT_NE(mesh_a, nullptr);
        ASSERT_NE(mesh_b, nullptr);

        auto settings = rendering_manager.getSettings();
        settings.split_view_mode = SplitViewMode::IndependentDual;
        rendering_manager.updateSettings(settings);

        RenderingManager::IndependentSplitOverrides overrides{};
        overrides.panels[0].visible_nodes = {mesh_a->uuid};
        overrides.panels[1].visible_nodes = {mesh_b->uuid};
        overrides.panels[1].transforms.emplace_back(
            mesh_b->uuid, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -4.0f)));
        rendering_manager.setIndependentPanelOverrides(overrides);

        const auto left_scope = rendering_manager.resolvePanelRayPickScope(scene, SplitViewPanelId::Left);
        const auto right_scope = rendering_manager.resolvePanelRayPickScope(scene, SplitViewPanelId::Right);
        ASSERT_TRUE(left_scope.has_value());
        ASSERT_TRUE(right_scope.has_value());

        const auto left_hit = scene_manager.pickMeshPointByRay(
            {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, true, left_scope);
        ASSERT_TRUE(left_hit.has_value());
        EXPECT_NEAR(left_hit->z, -2.0f, 1e-4f);
        EXPECT_EQ(scene_manager.pickNodeByRay({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, left_scope), "mesh_a");

        // Right panel hides mesh_a (at z=-2) and translates mesh_b from z=-5 to z=-9.
        const auto right_hit = scene_manager.pickMeshPointByRay(
            {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, true, right_scope);
        ASSERT_TRUE(right_hit.has_value());
        EXPECT_NEAR(right_hit->z, -9.0f, 1e-4f);
        EXPECT_EQ(scene_manager.pickNodeByRay({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, right_scope), "mesh_b");

        glm::vec3 bounds_min(0.0f), bounds_max(0.0f);
        ASSERT_TRUE(scene_manager.computeVisibleMeshWorldBounds(bounds_min, bounds_max, true, right_scope));
        EXPECT_NEAR(bounds_min.z, -9.0f, 1e-4f);
        EXPECT_NEAR(bounds_max.z, -9.0f, 1e-4f);
        ASSERT_TRUE(scene_manager.clear());
    }

    TEST(OrthographicDepthContract, SplitPointCloudExactDepthPreservesRightGtAndIndependentOwnership) {
        if (!lfs::vis::test::cuda_device_available())
            GTEST_SKIP() << "CUDA device unavailable";

        ViewportArtifactService artifacts;
        auto right_depth = core::Tensor::full({size_t{1}, size_t{1}, size_t{4}}, -3.5f, core::Device::CUDA, core::DataType::Float32);
        auto left_depth = core::Tensor::full({size_t{1}, size_t{1}, size_t{4}}, 7.25f, core::Device::CUDA, core::DataType::Float32);

        // GT comparison: Left has no depth, Right owns exact CUDA point-cloud depth.
        lfs::rendering::FrameMetadata gt_meta{
            .depth_panels = {
                lfs::rendering::FramePanelMetadata{
                    .depth = nullptr,
                    .start_position = 0.0f,
                    .end_position = 0.5f,
                    .exact_depth = false,
                },
                lfs::rendering::FramePanelMetadata{
                    .depth = std::make_shared<core::Tensor>(right_depth),
                    .start_position = 0.5f,
                    .end_position = 1.0f,
                    .pixel_geometry = {.storage_size = {4, 1}, .full_raster_size = {4, 1}},
                    .orthographic = true,
                    .depth_is_ndc = false,
                    .exact_depth = true,
                },
            },
            .depth_panel_count = 2,
            .valid = true,
            .orthographic = true,
        };
        artifacts.updateFromImageOutput(nullptr, gt_meta, {8, 1}, true);
        EXPECT_FALSE(artifacts.panelHasExactCachedDepth(SplitViewPanelId::Left));
        EXPECT_TRUE(artifacts.panelHasExactCachedDepth(SplitViewPanelId::Right));
        EXPECT_EQ(artifacts.sampleLinearDepth({1, 0}, {4, 1}, SplitViewPanelId::Left).status,
                  lfs::rendering::DepthStatus::Unavailable);
        const auto gt_right = artifacts.sampleLinearDepth({1, 0}, {4, 1}, SplitViewPanelId::Right);
        ASSERT_TRUE(gt_right.hit());
        EXPECT_FLOAT_EQ(gt_right.view_depth, -3.5f);

        // Independent split: both panels own exact CUDA point-cloud depth tensors.
        gt_meta.depth_panels[0].depth = std::make_shared<core::Tensor>(left_depth);
        gt_meta.depth_panels[0].pixel_geometry = {.storage_size = {4, 1}, .full_raster_size = {4, 1}};
        gt_meta.depth_panels[0].orthographic = true;
        gt_meta.depth_panels[0].exact_depth = true;
        artifacts.updateFromImageOutput(nullptr, gt_meta, {8, 1}, true);
        EXPECT_TRUE(artifacts.panelHasExactCachedDepth(SplitViewPanelId::Left));
        EXPECT_TRUE(artifacts.panelHasExactCachedDepth(SplitViewPanelId::Right));
        EXPECT_FLOAT_EQ(artifacts.sampleLinearDepth({1, 0}, {4, 1}, SplitViewPanelId::Left).view_depth, 7.25f);
        EXPECT_FLOAT_EQ(artifacts.sampleLinearDepth({1, 0}, {4, 1}, SplitViewPanelId::Right).view_depth, -3.5f);
    }

    TEST(OrthographicDepthContract, ExpectedDepthCaptureModePublishesFullExactDepth) {
        lfs::rendering::ViewportRenderRequest req{};
        req.depth_view = false;
        req.normal_view = false;
        req.require_exact_depth = false;
        req.exact_depth_sample_mask.clear();
        EXPECT_FALSE(VksplatViewportRenderer::publishesFullExactDepth(req, false));
        EXPECT_TRUE(VksplatViewportRenderer::publishesFullExactDepth(req, true));

        req.exact_depth_sample_mask = {1u};
        EXPECT_FALSE(VksplatViewportRenderer::publishesFullExactDepth(req, true));
    }

    TEST(OrthographicDepthContract, MissingTransformIndicesFailClosedForMultiNodeSelection) {
        if (!lfs::vis::test::cuda_device_available())
            GTEST_SKIP() << "CUDA device unavailable";

        auto splat = makeMinimalTestSplat({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f});
        SceneRenderState state{};
        state.combined_model = splat.get();
        state.model_transforms = {glm::mat4(1.0f), glm::translate(glm::mat4(1.0f), {5.0f, 0.0f, 0.0f})};
        EXPECT_FALSE(RenderingManager::validateSelectionTransformMapping(state));

        // Differing node visibility also requires valid transform indices.
        state.model_transforms = {glm::mat4(1.0f), glm::mat4(1.0f)};
        state.node_visibility_mask = {true, false};
        EXPECT_FALSE(RenderingManager::validateSelectionTransformMapping(state));

        // Undersized and oversized transform indices must both fail closed.
        state.transform_indices = std::make_shared<core::Tensor>(
            core::Tensor::zeros({size_t{1}}, core::Device::CUDA, core::DataType::Int32));
        EXPECT_FALSE(RenderingManager::validateSelectionTransformMapping(state));
        state.transform_indices = std::make_shared<core::Tensor>(
            core::Tensor::zeros({size_t{3}}, core::Device::CUDA, core::DataType::Int32));
        EXPECT_FALSE(RenderingManager::validateSelectionTransformMapping(state));

        // filter_selection_by_node_mask must also fail closed and clear the mask on oversized indices.
        auto selection = core::Tensor::ones({size_t{2}}, core::Device::CUDA, core::DataType::Bool);
        EXPECT_FALSE(lfs::rendering::filter_selection_by_node_mask(
            selection, *state.transform_indices, {true, false}));
        const auto selection_cpu = selection.cpu().contiguous();
        const bool* const sel_ptr = selection_cpu.ptr<bool>();
        ASSERT_NE(sel_ptr, nullptr);
        EXPECT_FALSE(sel_ptr[0]);
        EXPECT_FALSE(sel_ptr[1]);

        // Exact-sized transform indices pass validation and filter accurately.
        state.transform_indices = std::make_shared<core::Tensor>(
            core::Tensor::from_vector(std::vector<int32_t>{0, 1}, {size_t{2}}, core::Device::CUDA));
        EXPECT_TRUE(RenderingManager::validateSelectionTransformMapping(state));
        selection = core::Tensor::ones({size_t{2}}, core::Device::CUDA, core::DataType::Bool);
        EXPECT_TRUE(lfs::rendering::filter_selection_by_node_mask(
            selection, *state.transform_indices, {true, false}));
        const auto filtered_cpu = selection.cpu().contiguous();
        EXPECT_TRUE(filtered_cpu.ptr<bool>()[0]);
        EXPECT_FALSE(filtered_cpu.ptr<bool>()[1]);
    }

    TEST(OrthographicDepthContract, GaussianOverlayParamsPropagateClipInterval) {
        lfs::rendering::ViewportRenderRequest req{};
        req.frame_view.orthographic = true;
        req.frame_view.near_plane = lfs::rendering::DEFAULT_NEAR_PLANE;
        req.frame_view.far_plane = 34.0f;
        const auto ortho_table = detail::buildOverlayParamsCpuFloats(req, false, false, false, 0, true);
        ASSERT_TRUE(ortho_table) << ortho_table.error();
        const auto& ortho_params = *ortho_table;
        const std::size_t vis_offset = static_cast<std::size_t>(detail::VisibilityFlags) * 4u;
        ASSERT_GE(ortho_params.size(), vis_offset + 4u);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 0u], 1.0f);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 1u], lfs::rendering::ORTHO_NEAR_PLANE);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 2u], 34.0f);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 3u], 1.0f);

        req.frame_view.orthographic = false;
        req.frame_view.near_plane = 0.25f;
        req.frame_view.far_plane = 42.0f;
        const auto persp_table = detail::buildOverlayParamsCpuFloats(req, false, false, false, 0, false);
        ASSERT_TRUE(persp_table) << persp_table.error();
        const auto& persp_params = *persp_table;
        ASSERT_GE(persp_params.size(), vis_offset + 4u);
        EXPECT_FLOAT_EQ(persp_params[vis_offset + 0u], 0.0f);
        EXPECT_FLOAT_EQ(persp_params[vis_offset + 1u], 0.25f);
        EXPECT_FLOAT_EQ(persp_params[vis_offset + 2u], 42.0f);
        EXPECT_FLOAT_EQ(persp_params[vis_offset + 3u], 1.0f);
    }

    TEST(OrthographicDepthContract, ScreenProjectionPropagatesClipInterval) {
        if (!lfs::vis::test::cuda_device_available())
            GTEST_SKIP() << "CUDA device unavailable";

        // CUDA screen-position projection rejects splats outside [near_clip, far_clip]
        // while keeping behind-eye orthographic splats inside the signed clip interval.
        const auto means = core::Tensor::from_vector(
            std::vector<float>{
                0.0f,
                0.0f,
                5.0f, // view_depth = -5 (behind eye, valid in ortho)
                0.0f,
                0.0f,
                -10.0f, // view_depth = +10 (inside far=20)
                0.0f,
                0.0f,
                -30.0f, // view_depth = +30 (beyond far=20, clipped)
            },
            {size_t{3}, size_t{3}}, core::Device::CUDA);
        const std::array<float, 9> identity_rot{1, 0, 0, 0, 1, 0, 0, 0, 1};
        const std::array<float, 3> origin{0.0f, 0.0f, 0.0f};
        const auto projected = lfs::rendering::project_screen_positions_tensor(
                                   means, 100, 100, identity_rot, origin, 50.0f, 50.0f, 50.0f, 50.0f,
                                   core::PointProjectionModel::Orthographic, 10.0f, nullptr, nullptr, {},
                                   -10.0f, 20.0f)
                                   .cpu()
                                   .contiguous();
        const float* const xy = projected.ptr<float>();
        ASSERT_NE(xy, nullptr);
        EXPECT_NEAR(xy[0], 49.5f, 1e-3f);
        EXPECT_NEAR(xy[2], 49.5f, 1e-3f);
        EXPECT_LT(xy[4], -1.0e5f);
    }

    TEST(OrthographicDepthContract, PointCloudExportPreservesSubMinimumRasterOrthoScale) {
        const float scaled = lfs::rendering::orthoScaleForRasterHeight(1.5e-5f, 500, 1000);
        EXPECT_NEAR(scaled, 7.5e-6f, 1e-9f);
        EXPECT_LT(scaled, lfs::rendering::MIN_VALID_ORTHO_SCALE);
        EXPECT_TRUE(lfs::rendering::isValidRasterOrthoScale(scaled));

        Viewport vp(500, 500);
        RenderSettings settings{};
        settings.orthographic = true;
        settings.ortho_scale = 1.5e-5f;
        FrameContext ctx{
            .viewport = vp,
            .settings = settings,
            .render_size = {500, 500},
        };
        const std::vector<glm::mat4> transforms{glm::mat4(1.0f)};
        auto pc_request = buildPointCloudRenderRequest(ctx, {500, 500}, transforms);
        pc_request.frame_view.ortho_scale = scaled;

        const glm::mat4 proj = lfs::rendering::createProjectionMatrix(
            pc_request.frame_view.size,
            lfs::rendering::focalLengthToVFov(pc_request.frame_view.focal_length_mm),
            pc_request.frame_view.orthographic,
            pc_request.frame_view.ortho_scale,
            lfs::rendering::effectiveNearPlane(true, pc_request.frame_view.near_plane),
            pc_request.frame_view.far_plane);
        // Orthographic X scale = 2 * ortho_scale / width (not clamped to DEFAULT_ORTHO_SCALE).
        EXPECT_NEAR(proj[0][0], 2.0f * scaled / 500.0f, 1e-10f);
    }

    TEST(OrthographicDepthContract, CustomDepthClipFarUnifiesProjectionAndRayPicking) {
        Viewport vp(800, 600);
        RenderSettings settings{};
        settings.orthographic = true;
        settings.ortho_scale = 20.0f;
        settings.depth_clip_enabled = true;
        settings.depth_clip_far = 100.0f;
        FrameContext ctx{
            .viewport = vp,
            .settings = settings,
            .render_size = {800, 600},
            .ortho_reference_height = 600,
        };
        const auto frame_view = ctx.makeFrameView();
        const auto vp_data = ctx.makeViewportData();
        EXPECT_FLOAT_EQ(frame_view.far_plane, 100.0f);
        EXPECT_FLOAT_EQ(vp_data.far_plane, 100.0f);
        const glm::mat4 p_frame = frame_view.getProjectionMatrix();
        const glm::mat4 p_vp = vp_data.getProjectionMatrix();
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                EXPECT_NEAR(p_frame[c][r], p_vp[c][r], 1e-6f);

        // With far=100, view-space depth 50 maps inside NDC while depth 200 maps beyond +1.
        const glm::vec4 clip_in = p_vp * glm::vec4(0.0f, 0.0f, -50.0f, 1.0f);
        const glm::vec4 clip_out = p_vp * glm::vec4(0.0f, 0.0f, -200.0f, 1.0f);
        EXPECT_LE(clip_in.z / clip_in.w, 1.0f);
        EXPECT_GT(clip_out.z / clip_out.w, 1.0f);

        // Ray picking (both mesh & node) rejects geometry beyond configured far plane.
        SceneManager scene_manager;
        (void)scene_manager.getScene().addMesh("far_mesh", makeQuadMeshAtWorldZ(-200.0f));
        const SceneManager::RayClipBounds clip{
            .camera_position = {0.0f, 0.0f, 0.0f},
            .camera_forward = {0.0f, 0.0f, -1.0f},
            .near_clip = lfs::rendering::ORTHO_NEAR_PLANE,
            .far_clip = 100.0f,
        };
        EXPECT_FALSE(scene_manager.pickMeshPointByRay(
                                      {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, true, std::nullopt, clip)
                         .has_value());
        EXPECT_TRUE(scene_manager.pickNodeByRay(
                                     {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, std::nullopt, clip)
                        .empty());

        (void)scene_manager.getScene().addMesh("near_mesh", makeQuadMeshAtWorldZ(-50.0f));
        const auto in_range_hit = scene_manager.pickMeshPointByRay(
            {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, true, std::nullopt, clip);
        ASSERT_TRUE(in_range_hit.has_value());
        EXPECT_NEAR(in_range_hit->z, -50.0f, 1e-4f);
        EXPECT_EQ(scene_manager.pickNodeByRay(
                      {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, std::nullopt, clip),
                  "near_mesh");
        ASSERT_TRUE(scene_manager.clear());
    }

} // namespace lfs::vis
