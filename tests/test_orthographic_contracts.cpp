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
#include "rendering/selection_ops.hpp"
#include "rendering/viewport_artifact_service.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "rendering/vksplat_overlay_params.hpp"
#include "rendering/vksplat_viewport_renderer.hpp"
#include "scene/scene_manager.hpp"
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
        project::applyPanelCameraProjectState(restored, *parsed);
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
        project::applyPanelCameraProjectState(restored, *parsed);
        EXPECT_FALSE(restored.camera.home_ortho_extent_world.has_value());

        for (const double invalid : {0.0, -2.0}) {
            json["home_ortho_extent_world"] = invalid;
            EXPECT_FALSE(project::panelCameraProjectStateFromJson(json).has_value()) << invalid;
        }
    }

    // Ordinary depth selection is a depth range across the whole viewport: the box is
    // unbounded in X and Y and runs from -far to -near along the -Z looking filter frame.
    TEST(DepthFilterContract, DefaultBoxSpansTheViewportAlongNegativeZ) {
        const RenderSettings settings;
        EXPECT_TRUE(depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max));
        EXPECT_FLOAT_EQ(settings.depth_filter_min.x, -kDepthFilterUnboundedExtent);
        EXPECT_FLOAT_EQ(settings.depth_filter_min.y, -kDepthFilterUnboundedExtent);
        EXPECT_FLOAT_EQ(settings.depth_filter_max.x, kDepthFilterUnboundedExtent);
        EXPECT_FLOAT_EQ(settings.depth_filter_max.y, kDepthFilterUnboundedExtent);
        EXPECT_FLOAT_EQ(settings.depth_filter_min.z, -kDefaultDepthFilterFar);
        EXPECT_FLOAT_EQ(settings.depth_filter_max.z, 0.0f);

        const auto range = depthFilterRangeOfBox(settings.depth_filter_min, settings.depth_filter_max);
        EXPECT_FLOAT_EQ(range.depth_near, 0.0f);
        EXPECT_FLOAT_EQ(range.depth_far, kDefaultDepthFilterFar);

        // A finite box, and a box unbounded along one axis only, is not a viewport range.
        EXPECT_FALSE(depthFilterSpansViewport({-50.0f, -1.0e4f, -6.0f}, {50.0f, 1.0e4f, 0.0f}));
        EXPECT_FALSE(depthFilterSpansViewport({-1.0e9f, -5.0f, -6.0f}, {1.0e9f, 5.0f, 0.0f}));
        EXPECT_FALSE(depthFilterSpansViewport({-1.0e9f, -1.0e9f, -6.0f}, {50.0f, 1.0e9f, 0.0f}));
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

    TEST(DepthFilterContract, FilterPanelPersistsAndOwnsGuideIndependentlyOfCameraPose) {
        project::SelectionToolProjectState saved{
            .brush_radius = 32.0f,
            .crop_filter = true,
            .depth_filter = false,
            .depth_near = -8.0f,
            .depth_far = -1.5f,
            .depth_box_half_width = 0.0f,
            .filter_panel = SplitViewPanelId::Right,
            .restrict_to_selected_nodes = false,
        };
        const auto json = project::selectionToolProjectStateToJson(saved);
        ASSERT_EQ(json.at("filter_panel"), "right");
        const auto parsed = project::selectionToolProjectStateFromJson(json);
        EXPECT_EQ(parsed, saved);

        // Two independent split panels with identical poses and different ortho zoom:
        // explicit panel identity selects ONLY the owning panel.
        const std::array<DepthFilterGuidePanel, 2> split_panels{{
            {.panel = SplitViewPanelId::Left, .has_camera_override = false},
            {.panel = SplitViewPanelId::Right, .has_camera_override = false},
        }};
        EXPECT_EQ(resolveDepthFilterGuideOwnerIndex(SplitViewPanelId::Right, split_panels), std::optional<std::size_t>{1});
        EXPECT_EQ(resolveDepthFilterGuideOwnerIndex(SplitViewPanelId::Left, split_panels), std::optional<std::size_t>{0});

        // Single-panel fallback when split view is exited while filter_panel was Right.
        const std::array<DepthFilterGuidePanel, 1> single_panel{{
            {.panel = SplitViewPanelId::Left, .has_camera_override = false},
        }};
        EXPECT_EQ(resolveDepthFilterGuideOwnerIndex(SplitViewPanelId::Right, single_panel), std::optional<std::size_t>{0});
    }

    TEST(DepthFilterContract, RestoringWhollyNegativeRangeInPerspectiveNormalizesBothEndpoints) {
        project::SelectionToolProjectState tool_state{
            .depth_filter = true,
            .depth_near = -10.0f,
            .depth_far = -2.0f,
            .depth_box_half_width = 0.0f,
            .depth_box_auto = false,
            .filter_panel = SplitViewPanelId::Right,
        };

        RenderSettings saved_persp;
        saved_persp.orthographic = false;
        saved_persp.depth_filter_enabled = true;
        const auto restored_persp =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_persp, tool_state);
        EXPECT_EQ(restored_persp.depth_filter_panel, SplitViewPanelId::Right);
        EXPECT_LT(restored_persp.depth_filter_min.z, restored_persp.depth_filter_max.z);
        const auto persp_range = depthFilterRangeOfBox(restored_persp.depth_filter_min, restored_persp.depth_filter_max);
        EXPECT_FLOAT_EQ(persp_range.depth_near, 0.0f);
        EXPECT_FLOAT_EQ(persp_range.depth_far, kDepthFilterMinRange);

        RenderSettings saved_ortho;
        saved_ortho.orthographic = true;
        saved_ortho.depth_filter_enabled = true;
        const auto restored_ortho =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_ortho, tool_state);
        EXPECT_EQ(restored_ortho.depth_filter_panel, SplitViewPanelId::Right);
        const auto ortho_range = depthFilterRangeOfBox(restored_ortho.depth_filter_min, restored_ortho.depth_filter_max);
        EXPECT_FLOAT_EQ(ortho_range.depth_near, -10.0f);
        EXPECT_FLOAT_EQ(ortho_range.depth_far, -2.0f);
    }

    TEST(DepthFilterContract, CentralizedVolumeBuildsConsistentFiniteBoxAndUnboundedSlab) {
        const auto slab = makeDepthFilterVolume(-3.0f, 5.0f, true, 0.0f, 1.6f, 0.5f);
        EXPECT_TRUE(depthFilterSpansViewport(slab.box_min, slab.box_max));
        EXPECT_FLOAT_EQ(slab.box_min.z, -5.0f);
        EXPECT_FLOAT_EQ(slab.box_max.z, 3.0f);

        const auto finite = makeDepthFilterVolume(-3.0f, 5.0f, false, 4.0f, 2.0f, 0.5f);
        EXPECT_FALSE(depthFilterSpansViewport(finite.box_min, finite.box_max));
        EXPECT_FLOAT_EQ(finite.box_max.x, 2.0f);
        EXPECT_FLOAT_EQ(finite.box_max.y, 2.0f);
        EXPECT_FLOAT_EQ(finite.box_min.z, -5.0f);
        EXPECT_FLOAT_EQ(finite.box_max.z, 0.0f);
    }

    TEST(DepthFilterContract, OwnerPerspectiveGuideBoxUsesClassicExtentsAndScalesWithHomeDistance) {
        constexpr float kAspect16x9 = 16.0f / 9.0f;

        // Default home distance: exact classic 1.35 m half-width so dragging near/far moves only
        // the edited plane in perspective.
        const auto standard = depthFilterAutoHalfExtents(kAspect16x9, kAspect16x9);
        EXPECT_NEAR(standard.x, kDefaultDepthFilterGuideHalfWidth, 1e-5f);
        EXPECT_NEAR(standard.y, kDefaultDepthFilterGuideHalfWidth / kAspect16x9, 1e-5f);

        // Split-view owning panel halves the panel width while keeping the same height.
        const auto split = depthFilterAutoHalfExtents(0.5f * kAspect16x9, kAspect16x9);
        EXPECT_NEAR(split.x, 0.5f * kDefaultDepthFilterGuideHalfWidth, 1e-5f);
        EXPECT_NEAR(split.y, kDefaultDepthFilterGuideHalfWidth / kAspect16x9, 1e-5f);

        // Macro home framing (0.5 m) scales down proportionally; aerial framing (100 m) scales up.
        const auto macro = depthFilterAutoHalfExtents(kAspect16x9, kAspect16x9, 0.5f);
        EXPECT_NEAR(macro.x, kDefaultDepthFilterGuideHalfWidth * (0.5f / kDefaultDepthFilterHomeDistance), 1e-5f);
        EXPECT_GT(macro.y, 0.0f);

        const auto aerial = depthFilterAutoHalfExtents(kAspect16x9, kAspect16x9, 100.0f);
        EXPECT_NEAR(aerial.x, kDefaultDepthFilterGuideHalfWidth * (100.0f / kDefaultDepthFilterHomeDistance), 1e-4f);

        // Degenerate home distance falls back cleanly to the classic 1.35 m half-width.
        const auto fallback = depthFilterAutoHalfExtents(kAspect16x9, kAspect16x9, 0.0f);
        EXPECT_NEAR(fallback.x, kDefaultDepthFilterGuideHalfWidth, 1e-5f);
    }

    TEST(DepthFilterContract, AutoDepthFilterVolumeMatchesFiniteBoxInPerspectiveAndOrthographic) {
        constexpr glm::vec2 kPanelSize{1600.0f, 900.0f};
        constexpr float kAspect = 16.0f / 9.0f;

        const auto persp = makeAutoDepthFilterVolume(
            0.0f, 6.0f, /*orthographic=*/false, /*equirectangular=*/false,
            kPanelSize, kAspect, 100.0f);
        EXPECT_FALSE(depthFilterSpansViewport(persp.box_min, persp.box_max));
        EXPECT_NEAR(persp.box_max.x, kDefaultDepthFilterGuideHalfWidth, 1e-4f);
        EXPECT_NEAR(persp.box_max.y, kDefaultDepthFilterGuideHalfWidth / kAspect, 1e-4f);
        EXPECT_FLOAT_EQ(persp.box_min.z, -6.0f);
        EXPECT_FLOAT_EQ(persp.box_max.z, 0.0f);

        const auto ortho = makeAutoDepthFilterVolume(
            -3.0f, 5.0f, /*orthographic=*/true, /*equirectangular=*/false,
            kPanelSize, kAspect, /*effective_ortho_scale=*/200.0f);
        EXPECT_FALSE(depthFilterSpansViewport(ortho.box_min, ortho.box_max));
        EXPECT_NEAR(ortho.box_max.x, (1600.0f - 6.0f) / 400.0f, 1e-4f);
        EXPECT_NEAR(ortho.box_max.y, (900.0f - 6.0f) / 400.0f, 1e-4f);
        EXPECT_FLOAT_EQ(ortho.box_min.z, -5.0f);
        EXPECT_FLOAT_EQ(ortho.box_max.z, 3.0f);

        // SelectionTool defaults to automatic finite sizing and preserves it through panel range edits.
        RenderingManager rm;
        Viewport vp(1600, 900);
        ToolContext ctx(&rm, nullptr, &vp, nullptr);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);
        EXPECT_TRUE(tool.usesAutoDepthBox());
        tool.setDepthFilterPanelRange(true, 0.5f, 8.0f);
        EXPECT_TRUE(tool.usesAutoDepthBox());
        const auto applied = rm.getSettings();
        EXPECT_TRUE(applied.depth_filter_enabled);
        EXPECT_FALSE(depthFilterSpansViewport(applied.depth_filter_min, applied.depth_filter_max));
        EXPECT_FLOAT_EQ(applied.depth_filter_min.z, -8.0f);
        EXPECT_FLOAT_EQ(applied.depth_filter_max.z, -0.5f);

        // Explicit API slab width (0.0f) still creates an unbounded viewport slab.
        tool.setDepthFilterRange(true, 0.5f, 8.0f, 0.0f);
        EXPECT_FALSE(tool.usesAutoDepthBox());
        EXPECT_TRUE(depthFilterSpansViewport(rm.getSettings().depth_filter_min, rm.getSettings().depth_filter_max));
        tool.shutdown();
    }

    TEST(DepthFilterContract, LegacyProjectDepthFilterRestoresAutoFiniteBoxAndRespondsToPanelEdits) {
        // Legacy .licht checkpoints saved before depth_box_auto existed wrote depth_box_half_width=0
        // without a depth_box_auto flag; they must restore automatic finite box mode rather than
        // trapping the GUI in an unbounded viewport slab.
        const project::SessionJson legacy_zero_json{
            {"brush_radius", 20.0f},
            {"crop_filter", false},
            {"depth_filter", false},
            {"depth_near", 1.5f},
            {"depth_far", 7.25f},
            {"depth_box_half_width", 0.0f},
            {"filter_panel", "left"},
            {"restrict_to_selected_nodes", true},
        };
        const auto legacy_zero = project::selectionToolProjectStateFromJson(legacy_zero_json);
        EXPECT_TRUE(legacy_zero.depth_box_auto);
        EXPECT_FLOAT_EQ(legacy_zero.depth_box_half_width, 0.0f);

        // Restoring a disabled legacy project with default [0, 6] render bounds must still
        // project the configured [1.5, 7.25] tool range onto RenderSettings so inactive-tool
        // getters and partial MCP updates read the authoritative near/far endpoints, while an
        // independently enabled render volume (depth_filter=false, depth_filter_enabled=true)
        // keeps its saved bounds intact.
        RenderSettings saved_default;
        const auto restored_legacy =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_default, legacy_zero);
        const auto restored_legacy_range =
            depthFilterRangeOfBox(restored_legacy.depth_filter_min, restored_legacy.depth_filter_max);
        EXPECT_FLOAT_EQ(restored_legacy_range.depth_near, 1.5f);
        EXPECT_FLOAT_EQ(restored_legacy_range.depth_far, 7.25f);

        RenderSettings saved_independent;
        saved_independent.depth_filter_enabled = true;
        saved_independent.depth_filter_min = {-2.0f, -2.0f, -9.5f};
        saved_independent.depth_filter_max = {2.0f, 2.0f, -0.75f};
        const auto restored_independent =
            project::restoreSelectionDepthFilterRenderSettings(RenderSettings{}, saved_independent, legacy_zero);
        EXPECT_EQ(restored_independent.depth_filter_min, saved_independent.depth_filter_min);
        EXPECT_EQ(restored_independent.depth_filter_max, saved_independent.depth_filter_max);

        // Legacy projects with an explicit positive half-width preserve that explicit box.
        project::SessionJson legacy_explicit_box_json = legacy_zero_json;
        legacy_explicit_box_json["depth_box_half_width"] = 2.5f;
        const auto legacy_explicit_box = project::selectionToolProjectStateFromJson(legacy_explicit_box_json);
        EXPECT_FALSE(legacy_explicit_box.depth_box_auto);
        EXPECT_FLOAT_EQ(legacy_explicit_box.depth_box_half_width, 2.5f);

        // Even projects re-saved with depth_box_auto=false and depth_box_half_width=0.0 (without
        // an explicit depth_box_mode="unbounded") heal back to automatic finite box sizing so
        // legacy/re-saved projects never stay trapped in a border-only slab.
        project::SessionJson poisoned_slab_json = legacy_zero_json;
        poisoned_slab_json["depth_box_auto"] = false;
        const auto poisoned_slab = project::selectionToolProjectStateFromJson(poisoned_slab_json);
        EXPECT_TRUE(poisoned_slab.depth_box_auto);
        EXPECT_FLOAT_EQ(poisoned_slab.depth_box_half_width, 0.0f);

        // Explicit API unbounded slabs serialize depth_box_mode="unbounded" and roundtrip cleanly
        // without being coerced into automatic finite box mode.
        const project::SelectionToolProjectState explicit_unbounded_state{
            .brush_radius = 20.0f,
            .crop_filter = false,
            .depth_filter = true,
            .depth_near = 1.5f,
            .depth_far = 7.25f,
            .depth_box_half_width = 0.0f,
            .depth_box_auto = false,
            .filter_panel = SplitViewPanelId::Left,
            .restrict_to_selected_nodes = true,
        };
        const auto explicit_unbounded_json = project::selectionToolProjectStateToJson(explicit_unbounded_state);
        EXPECT_EQ(explicit_unbounded_json.at("depth_box_mode"), "unbounded");
        const auto restored_unbounded = project::selectionToolProjectStateFromJson(explicit_unbounded_json);
        EXPECT_FALSE(restored_unbounded.depth_box_auto);
        EXPECT_FLOAT_EQ(restored_unbounded.depth_box_half_width, 0.0f);

        // Auto and explicit fixed states also roundtrip their depth_box_mode cleanly.
        project::SelectionToolProjectState auto_state = explicit_unbounded_state;
        auto_state.depth_box_auto = true;
        const auto auto_json = project::selectionToolProjectStateToJson(auto_state);
        EXPECT_EQ(auto_json.at("depth_box_mode"), "auto");
        EXPECT_TRUE(project::selectionToolProjectStateFromJson(auto_json).depth_box_auto);

        project::SelectionToolProjectState fixed_state = explicit_unbounded_state;
        fixed_state.depth_box_half_width = 2.5f;
        const auto fixed_json = project::selectionToolProjectStateToJson(fixed_state);
        EXPECT_EQ(fixed_json.at("depth_box_mode"), "fixed");
        const auto restored_fixed = project::selectionToolProjectStateFromJson(fixed_json);
        EXPECT_FALSE(restored_fixed.depth_box_auto);
        EXPECT_FLOAT_EQ(restored_fixed.depth_box_half_width, 2.5f);

        RenderingManager rm;
        Viewport vp(1600, 900);
        ToolContext ctx(&rm, nullptr, &vp, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        // Simulate loading a legacy .licht project while SelectionTool is already enabled:
        // restoreProjectPreferences arms preserve_restored_render_state_, which must not swallow
        // subsequent explicit user toggles or Near/Far edits.
        tool.restoreProjectPreferences(
            legacy_zero.brush_radius, legacy_zero.crop_filter, legacy_zero.depth_filter,
            legacy_zero.restrict_to_selected_nodes);
        tool.restoreDepthFilterRange(
            legacy_zero.depth_near, legacy_zero.depth_far,
            legacy_zero.depth_box_half_width, legacy_zero.depth_box_auto);
        EXPECT_TRUE(tool.usesAutoDepthBox());

        tool.setDepthFilterPanelRange(true, 1.5f, 7.25f);
        auto applied = rm.getSettings();
        EXPECT_TRUE(applied.depth_filter_enabled);
        EXPECT_FALSE(depthFilterSpansViewport(applied.depth_filter_min, applied.depth_filter_max));
        EXPECT_FLOAT_EQ(applied.depth_filter_min.z, -7.25f);
        EXPECT_FLOAT_EQ(applied.depth_filter_max.z, -1.5f);

        tool.setDepthFilterPanelRange(false, 1.5f, 7.25f);
        EXPECT_FALSE(rm.getSettings().depth_filter_enabled);

        // Very old .licht checkpoints (pre-depth_near/depth_far) stored an unbounded slab box;
        // restoring it keeps the near/far range while dropping the legacy unbounded lateral extents.
        tool.restoreDepthFilterBox(
            glm::vec3(-kDepthFilterUnboundedExtent, -kDepthFilterUnboundedExtent, -9.0f),
            glm::vec3(kDepthFilterUnboundedExtent, kDepthFilterUnboundedExtent, -1.25f));
        EXPECT_TRUE(tool.usesAutoDepthBox());
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 1.25f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 9.0f);

        // Even a project previously re-saved with explicit depth_box_auto=false, half_width=0.0
        // recovers automatic finite box sizing when toggled or edited in the GUI panel, while
        // explicit positive box widths remain preserved.
        tool.restoreDepthFilterRange(1.0f, 6.0f, 0.0f, /*auto_box=*/false);
        EXPECT_FALSE(tool.usesAutoDepthBox());
        tool.setDepthFilterPanelRange(true, 1.0f, 6.0f);
        EXPECT_TRUE(tool.usesAutoDepthBox());
        EXPECT_FALSE(depthFilterSpansViewport(rm.getSettings().depth_filter_min, rm.getSettings().depth_filter_max));

        tool.setDepthFilterRange(false, 1.0f, 6.0f, 0.0f);
        EXPECT_FALSE(tool.usesAutoDepthBox());
        tool.toggleDepthFilter();
        EXPECT_TRUE(tool.isDepthFilterEnabled());
        EXPECT_TRUE(tool.usesAutoDepthBox());
        EXPECT_FALSE(depthFilterSpansViewport(rm.getSettings().depth_filter_min, rm.getSettings().depth_filter_max));

        // Alt+scroll (adjustDepthFar) also recovers automatic finite box sizing from an explicit
        // 0.0f unbounded slab instead of leaving the viewport border stuck on screen.
        tool.setDepthFilterRange(true, 2.78f, 3.26f, 0.0f);
        EXPECT_FALSE(tool.usesAutoDepthBox());
        EXPECT_TRUE(depthFilterSpansViewport(rm.getSettings().depth_filter_min, rm.getSettings().depth_filter_max));
        tool.adjustDepthFar(1.1f);
        EXPECT_TRUE(tool.usesAutoDepthBox());
        EXPECT_FALSE(depthFilterSpansViewport(rm.getSettings().depth_filter_min, rm.getSettings().depth_filter_max));

        // Entering the selection tool after restoring an enabled auto-box project whose saved
        // RenderSettings still held a legacy unbounded slab upgrades immediately on enable.
        tool.setEnabled(false);
        auto legacy_render = rm.getSettings();
        legacy_render.depth_filter_enabled = true;
        legacy_render.depth_filter_min =
            glm::vec3(-kDepthFilterUnboundedExtent, -kDepthFilterUnboundedExtent, -3.26f);
        legacy_render.depth_filter_max =
            glm::vec3(kDepthFilterUnboundedExtent, kDepthFilterUnboundedExtent, -2.78f);
        rm.updateSettings(legacy_render);
        tool.restoreProjectPreferences(20.0f, false, true, true);
        tool.restoreDepthFilterRange(2.78f, 3.26f, 0.0f, /*auto_box=*/true);
        tool.setEnabled(true);
        EXPECT_FALSE(depthFilterSpansViewport(rm.getSettings().depth_filter_min, rm.getSettings().depth_filter_max));

        tool.setDepthFilterRange(true, 1.0f, 6.0f, 2.5f);
        EXPECT_FALSE(tool.usesAutoDepthBox());
        tool.setDepthFilterPanelRange(true, 1.5f, 7.0f);
        EXPECT_FALSE(tool.usesAutoDepthBox());
        EXPECT_FLOAT_EQ(tool.getDepthFrustumHalfWidth(), 2.5f);

        tool.resetDepthBoxToAuto();
        EXPECT_TRUE(tool.usesAutoDepthBox());
        tool.shutdown();
    }

    // Adjusting Far (slider or Alt+scroll) must move only the far plane while keeping the box's
    // lateral extents and near face rock-solid, and adjusting Near must move only the near plane.
    TEST(DepthFilterContract, NearAndFarEditsMoveOnlyTheirOwnFaceAcrossRoomAerialAndMacroScales) {
        RenderingManager rm;
        Viewport vp(2210, 1440);
        auto settings = rm.getSettings();
        settings.focal_length_mm = 22.0f;
        rm.updateSettings(settings);
        ToolContext ctx(&rm, nullptr, &vp, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 2210.0f, 1440.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);

        // Room scale (reproduces depth_bug.mp4): sweeping Far across the entire range keeps
        // lateral half-extents and near z bit-identical so only the orange far face moves.
        tool.setDepthFilterPanelRange(true, 2.78f, 3.26f);
        const auto room_start = rm.getSettings();
        EXPECT_FALSE(depthFilterSpansViewport(room_start.depth_filter_min, room_start.depth_filter_max));
        for (const float far_val : {3.0f, 6.15f, 9.21f, 12.30f, 14.20f, 23.48f, 200.0f, 10.50f}) {
            tool.setDepthFilterPanelRange(true, 2.78f, far_val);
            const auto s = rm.getSettings();
            EXPECT_FLOAT_EQ(s.depth_filter_max.x, room_start.depth_filter_max.x);
            EXPECT_FLOAT_EQ(s.depth_filter_max.y, room_start.depth_filter_max.y);
            EXPECT_FLOAT_EQ(s.depth_filter_max.z, -2.78f);
            EXPECT_FLOAT_EQ(s.depth_filter_min.z, -far_val);
        }
        tool.adjustDepthFar(1.5f);
        const auto after_scroll = rm.getSettings();
        EXPECT_FLOAT_EQ(after_scroll.depth_filter_max.x, room_start.depth_filter_max.x);
        EXPECT_FLOAT_EQ(after_scroll.depth_filter_max.y, room_start.depth_filter_max.y);
        EXPECT_FLOAT_EQ(after_scroll.depth_filter_max.z, -2.78f);
        EXPECT_LT(after_scroll.depth_filter_min.z, -10.50f);

        // Sweeping Near (even across 18.4 -> 18.5 m with Far=60 m) never rescales lateral extents.
        tool.setDepthFilterPanelRange(true, 1.0f, 60.0f);
        for (const float near_val : {4.04f, 1.50f, 18.4f, 18.5f, 50.0f, 2.88f}) {
            tool.setDepthFilterPanelRange(true, near_val, 60.0f);
            const auto s = rm.getSettings();
            EXPECT_FLOAT_EQ(s.depth_filter_max.x, room_start.depth_filter_max.x);
            EXPECT_FLOAT_EQ(s.depth_filter_max.y, room_start.depth_filter_max.y);
            EXPECT_FLOAT_EQ(s.depth_filter_min.z, -60.0f);
            EXPECT_FLOAT_EQ(s.depth_filter_max.z, -near_val);
        }

        // Aerial home framing (100 m): scales above classic 1.35 m, stays invariant across Near/Far
        // edits, and reproduces identically after a real JSON save/reopen into a fresh Viewport.
        vp.camera.home_pivot = {0.0f, 0.0f, 0.0f};
        vp.camera.home_t = {0.0f, 0.0f, 100.0f};
        tool.setDepthFilterPanelRange(true, 47.05f, 149.91f);
        const auto aerial = rm.getSettings();
        EXPECT_GT(aerial.depth_filter_max.y, 5.0f);
        tool.setDepthFilterPanelRange(true, 10.0f, 240.0f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.x, aerial.depth_filter_max.x);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, aerial.depth_filter_max.y);
        {
            const auto cam_json = project::panelCameraProjectStateToJson(
                "primary", project::capturePanelCameraProjectState(vp));
            const auto parsed_cam = project::panelCameraProjectStateFromJson(cam_json);
            ASSERT_TRUE(parsed_cam.has_value());
            Viewport reopened_vp(2210, 1440);
            project::applyPanelCameraProjectState(reopened_vp, *parsed_cam);
            RenderingManager reopened_rm;
            auto reopened_settings = reopened_rm.getSettings();
            reopened_settings.focal_length_mm = 22.0f;
            reopened_rm.updateSettings(reopened_settings);
            ToolContext reopened_ctx(&reopened_rm, nullptr, &reopened_vp, nullptr);
            reopened_ctx.updateViewportBounds(0.0f, 0.0f, 2210.0f, 1440.0f);
            tools::SelectionTool reopened_tool;
            ASSERT_TRUE(reopened_tool.initialize(reopened_ctx));
            reopened_tool.setEnabled(true);
            reopened_tool.restoreDepthFilterRange(10.0f, 240.0f, 0.0f, /*auto_box=*/true);
            reopened_tool.setDepthFilterEnabled(true);
            reopened_tool.syncFiltersBeforeRender();
            EXPECT_FLOAT_EQ(reopened_rm.getSettings().depth_filter_max.x, aerial.depth_filter_max.x);
            EXPECT_FLOAT_EQ(reopened_rm.getSettings().depth_filter_max.y, aerial.depth_filter_max.y);
            reopened_tool.shutdown();
        }

        // True macro home framing (0.12 m, Near=0.04, Far=0.08): scales down continuously so both
        // faces project cleanly inside the viewport, stays invariant across edits and equirectangular
        // mode switches, and roundtrips identically through JSON camera serialization.
        vp.camera.home_t = {0.0f, 0.0f, 0.12f};
        tool.setDepthFilterPanelRange(true, 0.04f, 0.08f);
        const auto macro = rm.getSettings();
        const float tan_half_fov = std::tan(lfs::rendering::focalLengthToVFovRad(22.0f) * 0.5f);
        EXPECT_GT(macro.depth_filter_max.y, 0.0f);
        EXPECT_LT(macro.depth_filter_max.y, 0.04f * tan_half_fov);
        EXPECT_LT(macro.depth_filter_max.y, 0.08f * tan_half_fov);
        tool.setDepthFilterPanelRange(true, 0.04f, 0.60f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.x, macro.depth_filter_max.x);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, macro.depth_filter_max.y);
        {
            const auto cam_json = project::panelCameraProjectStateToJson(
                "primary", project::capturePanelCameraProjectState(vp));
            const auto parsed_cam = project::panelCameraProjectStateFromJson(cam_json);
            ASSERT_TRUE(parsed_cam.has_value());
            Viewport reopened_vp(2210, 1440);
            project::applyPanelCameraProjectState(reopened_vp, *parsed_cam);
            RenderingManager reopened_rm;
            auto reopened_settings = reopened_rm.getSettings();
            reopened_settings.focal_length_mm = 22.0f;
            reopened_rm.updateSettings(reopened_settings);
            ToolContext reopened_ctx(&reopened_rm, nullptr, &reopened_vp, nullptr);
            reopened_ctx.updateViewportBounds(0.0f, 0.0f, 2210.0f, 1440.0f);
            tools::SelectionTool reopened_tool;
            ASSERT_TRUE(reopened_tool.initialize(reopened_ctx));
            reopened_tool.setEnabled(true);
            reopened_tool.restoreDepthFilterRange(0.04f, 0.60f, 0.0f, /*auto_box=*/true);
            reopened_tool.setDepthFilterEnabled(true);
            reopened_tool.syncFiltersBeforeRender();
            EXPECT_FLOAT_EQ(reopened_rm.getSettings().depth_filter_max.x, macro.depth_filter_max.x);
            EXPECT_FLOAT_EQ(reopened_rm.getSettings().depth_filter_max.y, macro.depth_filter_max.y);
            reopened_tool.shutdown();
        }
        auto equirect = rm.getSettings();
        equirect.equirectangular = true;
        rm.updateSettings(equirect);
        tool.syncFiltersBeforeRender();
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.x, macro.depth_filter_max.x);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, macro.depth_filter_max.y);

        // Extreme micro home_distance (5e-4 m) remains continuous with no jump back to 1.35 m.
        const auto micro = depthFilterAutoHalfExtents(16.0f / 9.0f, 16.0f / 9.0f, 5.0e-4f);
        const auto slightly_larger = depthFilterAutoHalfExtents(16.0f / 9.0f, 16.0f / 9.0f, 2.0e-3f);
        EXPECT_LE(micro.y, slightly_larger.y);
        EXPECT_LT(micro.x, 0.01f);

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

        RenderingManager rm;
        Viewport vp(1600, 900);
        ToolContext ctx(&rm, nullptr, &vp, nullptr);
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
        tool.setDepthFilterPanelRange(true, 0.5f, 4.2f);
        tool.setDepthFilterEnabled(false);
        vp.camera.home_t = vp.camera.t = {0.0f, 0.0f, 120.0f};
        tool.setDepthFilterEnabled(true);
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.5f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 4.2f);

        // New scene reset disables an active depth filter, resets render-side depth geometry/transform
        // back to defaults, and unlocks fresh focus-aware initialization on the next enable.
        ASSERT_TRUE(tool.isDepthFilterEnabled());
        tool.setDepthFilterRange(true, 100.0f, 150.0f, 0.0f);
        tool.resetDepthFilterForNewScene();
        EXPECT_FALSE(tool.isDepthFilterEnabled());
        {
            const RenderSettings defaults{};
            const auto after_reset = rm.getSettings();
            EXPECT_FALSE(after_reset.depth_filter_enabled);
            EXPECT_EQ(after_reset.depth_filter_panel, defaults.depth_filter_panel);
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
        tool.restoreDepthFilterRange(0.0f, kDefaultDepthFilterFar, 0.0f, /*auto_box=*/true, /*configured=*/false);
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

    // Whatever moves the owner camera, resizes its pane or changes the lens after the tool ran, the
    // box drawn with the next frame follows. The observer pane never moves it.
    TEST(DepthFilterContract, BoxFollowsTheOwnerPaneRightBeforeTheFrame) {
        RenderingManager rm;
        Viewport primary(1600, 900);
        rm.restoreSplitViewMode(SplitViewMode::IndependentDual, primary);
        ToolContext ctx(&rm, nullptr, &primary, nullptr);
        ctx.updateViewportBounds(0.0f, 0.0f, 1600.0f, 900.0f);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.setEnabled(true);
        // Enabling hands the box to the focused pane. Focusing the other one later does not move it.
        tool.setDepthFilterPanelRange(true, 0.5f, 8.0f);
        EXPECT_EQ(tool.getFilterPanel(), SplitViewPanelId::Left);
        rm.setFocusedSplitPanel(SplitViewPanelId::Right);
        tool.setDepthFilterPanelRange(true, 0.5f, 8.0f);
        EXPECT_EQ(tool.getFilterPanel(), SplitViewPanelId::Left);
        tool.setDepthFilterEnabled(false);
        tool.setDepthFilterEnabled(true);
        EXPECT_EQ(tool.getFilterPanel(), SplitViewPanelId::Right);
        const auto before = rm.getSettings();

        primary.camera.t = {9.0f, 0.0f, 0.0f};
        tool.syncFiltersBeforeRender();
        EXPECT_EQ(rm.getSettings().depth_filter_transform.getTranslation(),
                  before.depth_filter_transform.getTranslation());

        const glm::vec3 moved{1.0f, 2.0f, 3.0f};
        rm.projectSecondaryViewport().camera.t = moved;
        tool.syncFiltersBeforeRender();
        EXPECT_EQ(rm.getSettings().depth_filter_transform.getTranslation(), moved);

        auto settings = rm.getSettings();
        settings.split_position = 0.75f;
        rm.updateSettings(settings);
        tool.syncFiltersBeforeRender();
        EXPECT_NEAR(rm.getSettings().depth_filter_max.x, 0.5f * before.depth_filter_max.x, 1e-3f);
        EXPECT_FLOAT_EQ(rm.getSettings().depth_filter_max.y, before.depth_filter_max.y);
        tool.shutdown();
    }

    TEST(DepthFilterContract, BoxUsesTheDatasetCameraOnScreenInAGTComparison) {
        RenderingManager rm;
        Viewport primary(1600, 900);
        primary.camera.t = {9.0f, 0.0f, 0.0f};
        rm.restoreSplitViewMode(SplitViewMode::GTComparison, primary);
        auto settings = rm.getSettings();
        settings.orthographic = true;
        rm.updateSettings(settings);
        constexpr glm::ivec2 kImage{800, 600};
        const glm::vec3 eye{1.0f, 2.0f, 3.0f};
        const glm::mat3 rotation(glm::rotate(glm::mat4(1.0f), 0.5f, glm::vec3(0.0f, 1.0f, 0.0f)));
        rm.vulkan_mesh_frame_.gt_camera = RenderingManager::GTComparisonGuideCamera{
            .camera = {.rotation = rotation,
                       .translation = eye,
                       .intrinsics = lfs::rendering::CameraIntrinsics{300.0f, 300.0f, 400.0f, 300.0f}},
            .render_size = kImage};
        ToolContext ctx(&rm, nullptr, &primary, nullptr);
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

        tool.setDepthFilterPanelRange(true, 0.5f, 100.0f);

        const auto applied = rm.getSettings();
        EXPECT_EQ(applied.depth_filter_transform.getTranslation(), eye);
        const glm::mat4 box = applied.depth_filter_transform.toMat4();
        for (int column = 0; column < 3; ++column)
            EXPECT_LT(glm::distance(glm::vec3(box[column]), rotation[column]), 1e-5f);
        // 300 px of focal length over a 600 px high image is a 90 degree lens; 4:3 in 1600x900 letterboxes to 1200x900.
        const auto panel = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 900.0f});
        ASSERT_TRUE(panel);
        EXPECT_FLOAT_EQ(panel->x, 200.0f);
        EXPECT_FLOAT_EQ(panel->y, 0.0f);
        EXPECT_FLOAT_EQ(panel->width, 1200.0f);
        EXPECT_FLOAT_EQ(panel->height, 900.0f);
        const glm::vec2 expected =
            depthFilterAutoHalfExtents(1200.0f / 900.0f, 1600.0f / 900.0f);
        EXPECT_NEAR(applied.depth_filter_max.x, expected.x, 1e-3f);
        EXPECT_NEAR(applied.depth_filter_max.y, expected.y, 1e-3f);

        // Even with global orthographic=true, the perspective GT dataset camera clamps negative near to 0.
        tool.setDepthFilterPanelRange(true, -5.0f, 12.0f);
        EXPECT_FLOAT_EQ(tool.getDepthNear(), 0.0f);
        EXPECT_FLOAT_EQ(tool.getDepthFar(), 12.0f);

        // Reduced render scale with distinct GT display size vs raster size still letterboxes from content_size.
        rm.vulkan_mesh_frame_.gt_camera = RenderingManager::GTComparisonGuideCamera{
            .camera = {.rotation = rotation,
                       .translation = eye,
                       .intrinsics = lfs::rendering::CameraIntrinsics{150.0f, 150.0f, 200.0f, 150.0f}},
            .render_size = {450, 338},
            .content_size = {901, 675},
            .coordinate_extent = {1600, 901}};
        const auto odd_panel = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 901.0f});
        ASSERT_TRUE(odd_panel);
        EXPECT_FLOAT_EQ(odd_panel->width, 1203.0f);
        EXPECT_FLOAT_EQ(odd_panel->height, 901.0f);
        tool.shutdown();
    }

    // Pure CPU test of the shared GT display-image lookup & letterboxing state machine.
    TEST(DepthFilterContract, GTComparisonDisplaySizingMatchesVulkanStateMachine) {
        RenderingManager rm;
        const auto now = std::chrono::steady_clock::now();
        const auto retained_1x = std::make_shared<lfs::core::Tensor>(
            lfs::core::Tensor::zeros({3, 675, 900}, lfs::core::Device::CPU));
        rm.gt_comparison_image_cache_.push_back({.camera_uid = 7,
                                                 .camera_view_index = -1,
                                                 .mode = GTComparisonMode::RGB,
                                                 .image_path = "frame_7.jpg",
                                                 .image_size = {900, 675},
                                                 .image = retained_1x,
                                                 .last_used = now});

        const auto make_probe = [](const GTComparisonMode mode,
                                   const std::filesystem::path& path,
                                   const glm::ivec2 preview_size) {
            RenderingManager::GTComparisonImageJobRequest req{};
            req.camera_uid = 7;
            req.camera_view_index = -1;
            req.mode = mode;
            req.image_path = path;
            req.preview_max_dimension = std::max(preview_size.x, preview_size.y);
            req.image_size = preview_size;
            return req;
        };

        // 1. Fresh resize (901x675) while 900x675 is cached: peek and Vulkan both retain 900x675.
        const auto req_901 = make_probe(GTComparisonMode::RGB, "frame_7.jpg", {901, 675});
        const auto peek_901 = rm.peekGTComparisonImage(req_901);
        EXPECT_EQ(peek_901.status, RenderingManager::GTComparisonImageStatus::Loading);
        EXPECT_FALSE(peek_901.grace_elapsed);
        EXPECT_EQ(peek_901.stale_image, retained_1x);
        EXPECT_EQ(detail::resolveSplitCompositeContentRect({1600, 901}, true, {900, 675}).width, 1201);

        // 2. Consecutive async resize while 901 is active: probing 902 cannot queue, so both
        // peek and Vulkan evaluate grace_elapsed=true and fall back to the 902x676 placeholder (width 1204).
        rm.active_gt_comparison_image_request_ = req_901;
        rm.active_gt_comparison_image_request_->generation = 1;
        rm.active_gt_comparison_image_request_->queued_at = now;
        rm.gt_comparison_image_request_generation_ = 1;
        rm.active_gt_comparison_image_is_prefetch_ = false;
        const auto req_902 = make_probe(GTComparisonMode::RGB, "frame_7.jpg", {902, 676});
        const auto peek_902 = rm.peekGTComparisonImage(req_902);
        EXPECT_EQ(peek_902.status, RenderingManager::GTComparisonImageStatus::Loading);
        EXPECT_TRUE(peek_902.grace_elapsed);
        EXPECT_EQ(detail::resolveSplitCompositeContentRect({1600, 902}, true, {902, 676}).width, 1204);

        // 3. Expired grace period (>300ms) on the matching active request also falls back to placeholder.
        rm.active_gt_comparison_image_request_->queued_at = now - std::chrono::milliseconds(400);
        const auto peek_901_expired = rm.peekGTComparisonImage(req_901);
        EXPECT_EQ(peek_901_expired.status, RenderingManager::GTComparisonImageStatus::Loading);
        EXPECT_TRUE(peek_901_expired.grace_elapsed);

        // 4. Completed exact cache hit across RGB, Loss, Depth, and Normal modes returns Ready.
        rm.active_gt_comparison_image_request_.reset();
        for (const auto& [mode, path] : {
                 std::pair{GTComparisonMode::RGB, "frame_7.jpg"},
                 std::pair{GTComparisonMode::Loss, "frame_7.jpg"},
                 std::pair{GTComparisonMode::Depth, "depth_7.png"},
                 std::pair{GTComparisonMode::Normal, "normal_7.png"},
             }) {
            const auto ready_img = std::make_shared<lfs::core::Tensor>(
                lfs::core::Tensor::zeros({3, 676, 902}, lfs::core::Device::CPU));
            const auto req = make_probe(mode, path, {902, 676});
            rm.insertGTComparisonImageCacheEntry(req, ready_img, "", now);
            const auto hit = rm.peekGTComparisonImage(req);
            EXPECT_EQ(hit.status, RenderingManager::GTComparisonImageStatus::Ready);
            EXPECT_EQ(hit.image, ready_img);
        }

        // 5. Rejected scene-backed guide never resurrects when the live scene has no cameras.
        SceneManager empty_scene_manager;
        auto* const prev_scene_mgr = services().sceneOrNull();
        services().set(&empty_scene_manager);
        struct RestoreSceneService {
            SceneManager* prev;
            ~RestoreSceneService() { services().set(prev); }
        } restore{prev_scene_mgr};
        Viewport primary(1600, 900);
        rm.restoreSplitViewMode(SplitViewMode::GTComparison, primary);
        rm.vulkan_mesh_frame_.gt_camera = RenderingManager::GTComparisonGuideCamera{
            .render_size = {900, 675},
            .camera_uid = 7,
            .scene = &empty_scene_manager.getScene(),
            .camera_list_generation = empty_scene_manager.getScene().cameraListGeneration() + 1};
        EXPECT_FALSE(rm.resolveGTComparisonGuideCamera({1600, 900}).has_value());
    }

    TEST(DepthFilterContract, GTCameraTransitionTracksRetainedPreviewAndTransformChanges) {
        if (!lfs::vis::test::cuda_device_available()) {
            GTEST_SKIP() << "CUDA device unavailable";
        }
        SceneManager scene_manager;
        auto* const prev_scene_mgr = services().sceneOrNull();
        services().set(&scene_manager);
        struct RestoreSceneService {
            SceneManager* prev;
            ~RestoreSceneService() { services().set(prev); }
        } restore{prev_scene_mgr};

        auto& scene = scene_manager.getScene();
        const auto dataset = scene.addDataset("Dataset");
        const auto cameras = scene.addCameraGroup("Training (1)", dataset, 1);
        auto cam = std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
            lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            3024.0f, 3024.0f, 2016.0f, 1512.0f,
            lfs::core::Tensor(), lfs::core::Tensor(), lfs::core::CameraModelType::PINHOLE,
            "frame_7.jpg", std::filesystem::path("frame_7.jpg"), std::filesystem::path{},
            4032, 3024, 7);
        cam->set_has_image(true);
        const auto cam_node = scene.addCamera("frame_7.jpg", cameras, cam);
        ASSERT_NE(cam_node, lfs::core::NULL_NODE);

        RenderingManager rm;
        Viewport primary(1600, 900);
        rm.setCurrentCameraId(7);
        rm.restoreSplitViewMode(SplitViewMode::GTComparison, primary);

        // 1. Uncached live GT transition before Vulkan renders its first frame.
        ASSERT_FALSE(rm.getGTComparisonGuideCamera().has_value());
        const auto initial = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 900.0f});
        ASSERT_TRUE(initial);
        EXPECT_FLOAT_EQ(initial->x, 200.0f);
        EXPECT_FLOAT_EQ(initial->width, 1200.0f);
        EXPECT_FLOAT_EQ(initial->height, 900.0f);

        // 2. Asynchronous resize with a retained same-camera 900x675 preview in cache matches Vulkan.
        const auto preview_1x = std::make_shared<lfs::core::Tensor>(
            lfs::core::Tensor::zeros({3, 675, 900}, lfs::core::Device::CPU));
        rm.gt_comparison_image_cache_.push_back({.camera_uid = 7,
                                                 .camera_view_index = -1,
                                                 .mode = GTComparisonMode::RGB,
                                                 .image_path = "frame_7.jpg",
                                                 .image_size = {900, 675},
                                                 .image = preview_1x,
                                                 .last_used = std::chrono::steady_clock::now()});
        const auto resize_901 = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 901.0f});
        ASSERT_TRUE(resize_901);
        EXPECT_FLOAT_EQ(resize_901->x, 199.0f);
        EXPECT_FLOAT_EQ(resize_901->width, 1201.0f);
        const auto resize_902 = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 902.0f});
        ASSERT_TRUE(resize_902);
        EXPECT_FLOAT_EQ(resize_902->width, 1203.0f);

        // Reduced render scale (0.5) with retained 450x337 preview matches Vulkan on 1600x903.
        auto settings = rm.getSettings();
        settings.render_scale = 0.5f;
        rm.updateSettings(settings);
        const auto preview_half = std::make_shared<lfs::core::Tensor>(
            lfs::core::Tensor::zeros({3, 337, 450}, lfs::core::Device::CPU));
        rm.gt_comparison_image_cache_.push_back({.camera_uid = 7,
                                                 .camera_view_index = -1,
                                                 .mode = GTComparisonMode::RGB,
                                                 .image_path = "frame_7.jpg",
                                                 .image_size = {450, 337},
                                                 .image = preview_half,
                                                 .last_used = std::chrono::steady_clock::now() +
                                                              std::chrono::milliseconds(1)});
        const auto resize_half = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 903.0f});
        ASSERT_TRUE(resize_half);
        EXPECT_FLOAT_EQ(resize_half->width, 1208.0f);

        // 3. Cached GT guide camera invalidates immediately on direct AND ancestor transform changes.
        settings.render_scale = 1.0f;
        rm.updateSettings(settings);
        const auto resolved_before = rm.resolveGTComparisonGuideCamera({1600, 900});
        ASSERT_TRUE(resolved_before);
        rm.vulkan_mesh_frame_.gt_camera = resolved_before;
        const glm::vec3 pos_before = resolved_before->camera.translation;

        scene.setNodeTransform(cam_node, glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, 5.0f, 6.0f)));
        const auto resolved_after_node = rm.resolveGTComparisonGuideCamera({1600, 900});
        ASSERT_TRUE(resolved_after_node);
        EXPECT_GT(glm::distance(resolved_after_node->camera.translation, pos_before), 1.0f);

        rm.vulkan_mesh_frame_.gt_camera = resolved_after_node;
        const glm::vec3 pos_after_node = resolved_after_node->camera.translation;
        scene.setNodeTransform(cameras, glm::translate(glm::mat4(1.0f), glm::vec3(-3.0f, 2.0f, 1.0f)));
        const auto resolved_after_parent = rm.resolveGTComparisonGuideCamera({1600, 900});
        ASSERT_TRUE(resolved_after_parent);
        EXPECT_GT(glm::distance(resolved_after_parent->camera.translation, pos_after_node), 1.0f);

        // 4. Switching GT comparison mode (RGB -> Depth) re-evaluates retained Depth dimensions in O(1).
        const auto depth_file = std::filesystem::path(PROJECT_ROOT_PATH) / "CMakeLists.txt";
        cam->set_depth_path(depth_file);
        const auto now = std::chrono::steady_clock::now();
        const auto depth_retained = std::make_shared<lfs::core::Tensor>(
            lfs::core::Tensor::zeros({3, 675, 900}, lfs::core::Device::CPU));
        const auto rgb_ready = std::make_shared<lfs::core::Tensor>(
            lfs::core::Tensor::zeros({3, 676, 902}, lfs::core::Device::CPU));
        rm.gt_comparison_image_cache_.clear();
        rm.gt_comparison_image_cache_.push_back({.camera_uid = 7,
                                                 .camera_view_index = -1,
                                                 .mode = GTComparisonMode::Depth,
                                                 .image_path = depth_file,
                                                 .image_size = {900, 675},
                                                 .image = depth_retained,
                                                 .last_used = now});
        rm.gt_comparison_image_cache_.push_back({.camera_uid = 7,
                                                 .camera_view_index = -1,
                                                 .mode = GTComparisonMode::RGB,
                                                 .image_path = "frame_7.jpg",
                                                 .image_size = {902, 676},
                                                 .image = rgb_ready,
                                                 .last_used = now});
        settings.gt_comparison_mode = GTComparisonMode::RGB;
        rm.updateSettings(settings);
        const auto rgb_guide = rm.resolveGTComparisonGuideCamera({1600, 902});
        ASSERT_TRUE(rgb_guide);
        EXPECT_FALSE(rgb_guide->content_size_provisional);
        rm.vulkan_mesh_frame_.gt_camera = rgb_guide;
        const auto rgb_panel = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 902.0f});
        ASSERT_TRUE(rgb_panel);
        EXPECT_FLOAT_EQ(rgb_panel->width, 1204.0f);

        settings.gt_comparison_mode = GTComparisonMode::Depth;
        rm.updateSettings(settings);
        const auto depth_panel = rm.resolveViewerPanel(std::as_const(primary), {0.0f, 0.0f}, {1600.0f, 902.0f});
        ASSERT_TRUE(depth_panel);
        EXPECT_FLOAT_EQ(depth_panel->width, 1203.0f);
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
        RenderingManager rm;
        auto settings = rm.getSettings();
        settings.orthographic = true;
        rm.updateSettings(settings);
        Viewport vp(800, 600);
        ToolContext ctx(&rm, nullptr, &vp, nullptr);
        tools::SelectionTool tool;
        ASSERT_TRUE(tool.initialize(ctx));
        tool.restoreDepthFilterRange(-5.0f, -1.0f, 0.0f);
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
        RenderingManager rendering_manager;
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
        RenderingManager rendering_manager;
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
        RenderingManager rendering_manager;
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
        const auto ortho_params = vksplat_overlay::buildParams(req, false, false, false, 0, true);
        const std::size_t vis_offset = static_cast<std::size_t>(vksplat_overlay::VisibilityFlags) * 4u;
        ASSERT_GE(ortho_params.size(), vis_offset + 4u);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 0u], 1.0f);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 1u], lfs::rendering::ORTHO_NEAR_PLANE);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 2u], 34.0f);
        EXPECT_FLOAT_EQ(ortho_params[vis_offset + 3u], 1.0f);

        req.frame_view.orthographic = false;
        req.frame_view.near_plane = 0.25f;
        req.frame_view.far_plane = 42.0f;
        const auto persp_params = vksplat_overlay::buildParams(req, false, false, false, 0, false);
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
                                   means, 100, 100, identity_rot, origin, 50.0f, 50.0f,
                                   true, 10.0f, nullptr, nullptr, {}, {50.0f, 50.0f},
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

    TEST(DepthFilterContract, BoxLayoutUsesOwnerPanelWidthFractionInIndependentSplit) {
        RenderingManager rm;
        auto settings = rm.getSettings();
        settings.split_view_mode = SplitViewMode::IndependentDual;
        settings.split_position = 0.35f;
        rm.updateSettings(settings);

        Viewport primary(1000, 500);
        const auto [left_aspect, left_frac] = rm.resolveDepthFilterBoxLayout(
            primary, {0.0f, 0.0f}, {1000.0f, 500.0f}, SplitViewPanelId::Left);
        const auto [right_aspect, right_frac] = rm.resolveDepthFilterBoxLayout(
            primary, {0.0f, 0.0f}, {1000.0f, 500.0f}, SplitViewPanelId::Right);
        EXPECT_FLOAT_EQ(left_aspect, 2.0f);
        EXPECT_FLOAT_EQ(right_aspect, 2.0f);
        EXPECT_NEAR(left_frac, 0.35f, 1e-3f);
        EXPECT_NEAR(right_frac, 0.65f, 1e-3f);
    }
} // namespace lfs::vis
