/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/crop_polygon.hpp"
#include "gui/bounds_gizmo.hpp"
#include "gui/line_renderer.hpp"
#include "gui/scale_gizmo.hpp"
#include "internal/viewport.hpp"
#include "operator/ops/align_ops.hpp"
#include "project/session_state.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/render_constants.hpp"
#include "rendering/render_pass.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/rendering_types.hpp"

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

        // A hit at the pending code of the float contract stays a hit.
        const auto behind_eye = DepthSample::makeHit(DepthSample::LEGACY_PENDING);
        EXPECT_TRUE(behind_eye.hit());
        EXPECT_FALSE(behind_eye.pending());
        EXPECT_FLOAT_EQ(behind_eye.view_depth, -2.0f);
    }

    // Dedicated point-cloud samplers still speak floats: positive depth, -2 while pending.
    TEST(OrthographicDepthContract, FloatSamplerContractOnlyKnowsPositiveDepths) {
        using lfs::rendering::DepthSample;
        using lfs::rendering::DepthStatus;
        EXPECT_TRUE(DepthSample::fromLegacy(DepthSample::LEGACY_PENDING).pending());
        EXPECT_EQ(DepthSample::fromLegacy(-1.0f).status, DepthStatus::Background);
        EXPECT_EQ(DepthSample::fromLegacy(0.0f).status, DepthStatus::Background);
        EXPECT_EQ(DepthSample::fromLegacy(kNaN).status, DepthStatus::Background);
        const auto hit = DepthSample::fromLegacy(4.0f);
        EXPECT_TRUE(hit.hit());
        EXPECT_FLOAT_EQ(hit.view_depth, 4.0f);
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

            camera.setOrthographicPanScale(50.0f);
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
            camera.setOrthographicPanScale(50.0f);
            camera.setOrthographicPanScale(scale);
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
} // namespace lfs::vis
