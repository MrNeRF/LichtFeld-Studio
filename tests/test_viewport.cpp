/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "internal/viewport.hpp"
#include "rendering/rendering.hpp"
#include "visualizer/rendering/rendering_types.hpp"
#include "visualizer/rendering/viewport_request_builder.hpp"

#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace {

    struct TestRasterRequest {
        glm::mat3 view_rotation{1.0f};
        glm::vec3 view_translation{0.0f};
        glm::ivec2 viewport_size{128, 128};
        float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        glm::vec3 background_color{0.0f};
        float far_plane = 100.0f;
        bool orthographic = false;
        float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
    };

    TestRasterRequest makeTestRasterRequest() {
        TestRasterRequest request;
        request.view_rotation = glm::mat3(1.0f);
        request.view_translation = glm::vec3(0.0f);
        request.viewport_size = {128, 128};
        request.focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        request.background_color = glm::vec3(0.0f);
        request.far_plane = 100.0f;
        return request;
    }

    std::optional<glm::vec2> projectWithClipSpaceMatrices(const glm::mat3& rotation,
                                                          const glm::vec3& translation,
                                                          const glm::ivec2& viewport_size,
                                                          const glm::vec3& world_point,
                                                          const float focal_length_mm,
                                                          const bool orthographic = false,
                                                          const float ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE) {
        const glm::mat4 view = lfs::rendering::makeViewMatrix(rotation, translation);
        const glm::mat4 projection = lfs::rendering::createProjectionMatrixFromFocal(
            viewport_size,
            focal_length_mm,
            orthographic,
            ortho_scale);
        const glm::vec4 clip = projection * view * glm::vec4(world_point, 1.0f);
        if (!orthographic && clip.w <= 1e-6f) {
            return std::nullopt;
        }

        const glm::vec3 ndc = glm::vec3(clip) / clip.w;
        return glm::vec2(
            (ndc.x * 0.5f + 0.5f) * static_cast<float>(viewport_size.x),
            (1.0f - (ndc.y * 0.5f + 0.5f)) * static_cast<float>(viewport_size.y));
    }

} // namespace

TEST(ViewportTest, InvalidWorldPositionUsesNamedSentinel) {
    Viewport viewport(100, 100);

    const glm::vec3 invalid = viewport.unprojectPixel(50.0f, 50.0f, -1.0f);

    EXPECT_FALSE(Viewport::isValidWorldPosition(invalid));
    EXPECT_FLOAT_EQ(invalid.x, Viewport::INVALID_WORLD_POS);
    EXPECT_FLOAT_EQ(invalid.y, Viewport::INVALID_WORLD_POS);
    EXPECT_FLOAT_EQ(invalid.z, Viewport::INVALID_WORLD_POS);
}

TEST(ViewportTest, DefaultCameraStartsAboveWorldYAxis) {
    Viewport viewport(100, 100);

    EXPECT_GT(viewport.camera.t.y, 0.0f);
}

TEST(ViewportTest, NodeComparisonPanelLayoutKeepsMarginWithinCachedRects) {
    constexpr int width = 1000;
    constexpr float cached_split = 0.5f;
    const auto layouts = lfs::vis::makeNodeComparisonPanelLayouts(width, cached_split);

    EXPECT_EQ(layouts[0].panel.x, 0);
    EXPECT_EQ(layouts[0].panel.width, 625);
    EXPECT_EQ(layouts[1].panel.x, 375);
    EXPECT_EQ(layouts[1].panel.width, 625);
    EXPECT_NEAR(layouts[0].texcoord_scale.x, 1.6f, 1e-6f);
    EXPECT_NEAR(layouts[1].texcoord_scale.x, 1.6f, 1e-6f);
    EXPECT_NEAR(layouts[1].texcoord_offset.x, -0.6f, 1e-6f);
    EXPECT_NEAR(0.5f * layouts[0].texcoord_scale.x + layouts[0].texcoord_offset.x, 0.8f, 1e-6f);
    EXPECT_NEAR(0.5f * layouts[1].texcoord_scale.x + layouts[1].texcoord_offset.x, 0.2f, 1e-6f);

    EXPECT_TRUE(lfs::vis::nodeComparisonSplitterWithinMargin(width, cached_split, 0.6f));
    EXPECT_TRUE(lfs::vis::nodeComparisonSplitterWithinMargin(width, cached_split, 0.4f));
    EXPECT_FALSE(lfs::vis::nodeComparisonSplitterWithinMargin(width, cached_split, 0.7f));
    EXPECT_EQ(layouts[0].panel.width, 625);
    EXPECT_EQ(layouts[1].panel.width, 625);
}

TEST(ViewportTest, SplitViewPixelCentersDoNotStretchWithPanelWidth) {
    EXPECT_FLOAT_EQ(lfs::vis::splitViewPixelCenterUv(0, 0, 1000), 0.0005f);
    EXPECT_FLOAT_EQ(lfs::vis::splitViewPixelCenterUv(999, 0, 1000), 0.9995f);
    EXPECT_FLOAT_EQ(lfs::vis::splitViewPixelCenterUv(7, 7, 1), 0.5f);

    constexpr int full_width = 1000;
    constexpr int screen_pixel = 550;
    for (const float cached_split : {0.5f, 0.7f}) {
        const auto layouts = lfs::vis::makeNodeComparisonPanelLayouts(full_width, cached_split);
        for (const auto& layout : layouts) {
            if (screen_pixel < layout.panel.x ||
                screen_pixel >= layout.panel.x + layout.panel.width)
                continue;
            const float full_uv =
                lfs::vis::splitViewPixelCenterUv(screen_pixel, 0, full_width);
            const float panel_uv =
                full_uv * layout.texcoord_scale.x + layout.texcoord_offset.x;
            const float sampled_texel =
                panel_uv * static_cast<float>(layout.panel.width) - 0.5f;
            EXPECT_NEAR(sampled_texel,
                        static_cast<float>(screen_pixel - layout.panel.x),
                        1e-4f);
        }
    }
}

TEST(ViewportTest, OffAxisIntrinsicsReachTheSplatRequest) {
    constexpr glm::ivec2 size{1000, 600};
    Viewport viewport(size.x, size.y);
    const lfs::rendering::CameraIntrinsics off_axis{900.0f, 900.0f, 512.0f, 291.0f};
    lfs::vis::FrameContext ctx{.viewport = viewport, .settings = {}, .render_size = size};
    EXPECT_FALSE(lfs::vis::buildViewportRenderRequest(ctx, size).frame_view.intrinsics_override);
    ctx.intrinsics_override = off_axis;
    const auto intrinsics = lfs::vis::buildViewportRenderRequest(ctx, size).frame_view.getCameraIntrinsics();
    EXPECT_EQ(intrinsics.focal_x, off_axis.focal_x);
    EXPECT_EQ(intrinsics.focal_y, off_axis.focal_y);
    EXPECT_EQ(intrinsics.center_x, off_axis.center_x);
    EXPECT_EQ(intrinsics.center_y, off_axis.center_y);
}

TEST(ViewportTest, NodeComparisonClippedRequestKeepsFullViewportCamera) {
    constexpr glm::ivec2 full_size{1000, 600};
    constexpr float split_position = 0.5f;
    Viewport viewport(full_size.x, full_size.y);
    lfs::vis::RenderSettings settings;
    settings.focal_length_mm = 52.0f;
    const lfs::vis::FrameContext ctx{
        .viewport = viewport,
        .settings = settings,
        .render_size = full_size,
    };

    const auto full_request = lfs::vis::buildViewportRenderRequest(ctx, full_size);
    const auto layouts = lfs::vis::makeNodeComparisonPanelLayouts(full_size.x, split_position);
    const auto& left_layout = layouts[0].panel;
    const auto clipped_request = lfs::vis::buildViewportRenderRequest(
        ctx,
        {left_layout.width, full_size.y},
        &viewport,
        lfs::vis::SplitViewPanelId::Left,
        {left_layout.x, 0},
        full_size);

    EXPECT_EQ(clipped_request.frame_view.size, glm::ivec2(left_layout.width, full_size.y));
    EXPECT_EQ(clipped_request.frame_view.subregion_origin, glm::ivec2(left_layout.x, 0));
    EXPECT_EQ(clipped_request.frame_view.subregion_full_size, full_size);
    EXPECT_EQ(clipped_request.frame_view.cameraSize(), full_request.frame_view.cameraSize());

    const auto full_intrinsics = full_request.frame_view.getCameraIntrinsics();
    const auto clipped_intrinsics = clipped_request.frame_view.getCameraIntrinsics();
    EXPECT_FLOAT_EQ(clipped_intrinsics.focal_x, full_intrinsics.focal_x);
    EXPECT_FLOAT_EQ(clipped_intrinsics.focal_y, full_intrinsics.focal_y);
    EXPECT_FLOAT_EQ(clipped_intrinsics.center_x, full_intrinsics.center_x);
    EXPECT_FLOAT_EQ(clipped_intrinsics.center_y, full_intrinsics.center_y);

    const auto full_projection = full_request.frame_view.getProjectionMatrix();
    const auto clipped_projection = clipped_request.frame_view.getProjectionMatrix();
    for (int column = 0; column < 4; ++column) {
        for (int row = 0; row < 4; ++row) {
            EXPECT_FLOAT_EQ(clipped_projection[column][row], full_projection[column][row]);
        }
    }
}

TEST(ViewportTest, UnprojectPixelDependsOnScreenPixel) {
    Viewport viewport(100, 100);
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.t = glm::vec3(0.0f);

    const glm::vec3 center = viewport.unprojectPixel(50.0f, 50.0f, 10.0f);
    const glm::vec3 top_left = viewport.unprojectPixel(0.0f, 0.0f, 10.0f);

    ASSERT_TRUE(Viewport::isValidWorldPosition(center));
    ASSERT_TRUE(Viewport::isValidWorldPosition(top_left));
    EXPECT_NEAR(center.x, 0.0f, 1e-4f);
    EXPECT_NEAR(center.y, 0.0f, 1e-4f);
    EXPECT_NEAR(center.z, -10.0f, 1e-4f);
    EXPECT_LT(top_left.x, center.x);
    EXPECT_GT(top_left.y, center.y);
    EXPECT_NEAR(top_left.z, center.z, 1e-4f);
}

TEST(ViewportTest, ViewportDataViewMatrixMatchesViewport) {
    Viewport viewport(160, 90);
    viewport.camera.R = lfs::rendering::makeVisualizerLookAtRotation(
        glm::vec3(3.0f, 2.0f, 5.0f),
        glm::vec3(0.0f, 0.0f, 0.0f));
    viewport.camera.t = glm::vec3(3.0f, 2.0f, 5.0f);

    const lfs::rendering::ViewportData data{
        .rotation = viewport.getRotationMatrix(),
        .translation = viewport.getTranslation(),
        .size = viewport.windowSize,
    };

    const glm::mat4 expected = viewport.getViewMatrix();
    const glm::mat4 actual = data.getViewMatrix();
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            EXPECT_NEAR(actual[col][row], expected[col][row], 1e-5f);
        }
    }
}

TEST(ViewportTest, ProjectWorldPointUsesVisualizerConvention) {
    Viewport viewport(100, 100);
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.t = glm::vec3(0.0f);

    const auto center = lfs::rendering::projectWorldPoint(
        viewport.camera.R,
        viewport.camera.t,
        viewport.windowSize,
        glm::vec3(0.0f, 0.0f, -10.0f),
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);
    const auto behind = lfs::rendering::projectWorldPoint(
        viewport.camera.R,
        viewport.camera.t,
        viewport.windowSize,
        glm::vec3(0.0f, 0.0f, 10.0f),
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);

    ASSERT_TRUE(center.has_value());
    EXPECT_NEAR(center->x, 50.0f, 1e-4f);
    EXPECT_NEAR(center->y, 50.0f, 1e-4f);
    EXPECT_FALSE(behind.has_value());
}

TEST(ViewportTest, WasdAdvanceSupportsFlatAdditionalSpeedInVisualizerSpace) {
    Viewport viewport(100, 100);
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.t = glm::vec3(0.0f);
    viewport.camera.pivot = glm::vec3(0.0f);

    constexpr float dt = 0.1f;
    constexpr float bonus = 20.0f;
    const float base_speed = viewport.camera.getWasdSpeed();
    for (int i = 0; i < 100; ++i)
        viewport.camera.advanceWasd(dt, true, false, false, false, false, false, bonus);

    const glm::vec3 t_before = viewport.camera.t;
    const glm::vec3 pivot_before = viewport.camera.pivot;
    viewport.camera.advanceWasd(dt, true, false, false, false, false, false, bonus);
    const glm::vec3 t_step = viewport.camera.t - t_before;
    const glm::vec3 pivot_step = viewport.camera.pivot - pivot_before;

    // Once the inertial velocity saturates after the full hold ramp (x20), a
    // settled step advances along -Z at twice (wasdSpeed + bonus) units per
    // second, confirming the bonus is additive, not multiplicative.
    EXPECT_FLOAT_EQ(viewport.camera.getWasdSpeed(), base_speed);
    EXPECT_NEAR(t_step.x, 0.0f, 1e-5f);
    EXPECT_NEAR(t_step.y, 0.0f, 1e-5f);
    EXPECT_NEAR(t_step.z, -(base_speed + bonus) * 2.0f * dt, 1e-3f);
    EXPECT_NEAR(glm::length(pivot_step - t_step), 0.0f, 1e-5f);
}

// Catches WASD speed that follows the scene size, a wrong hold ramp, a reversal
// that loses the speed, and a ramp that does not restart after coming to rest.
TEST(ViewportTest, WasdSpeedRampsWithHoldTimeNotSceneSize) {
    constexpr float dt = 0.01f;
    const auto fly = [](Viewport& viewport, const float seconds, const bool forward, const bool backward) {
        for (int i = 0; i < static_cast<int>(seconds / dt + 0.5f); ++i)
            viewport.camera.advanceWasd(dt, forward, backward, false, false, false, false);
    };
    const auto speed = [](Viewport& viewport, const bool forward, const bool backward) {
        const glm::vec3 before = viewport.camera.t;
        viewport.camera.advanceWasd(dt, forward, backward, false, false, false, false);
        return glm::length(viewport.camera.t - before) / dt;
    };
    for (const float scene_radius : {0.0f, 0.5f, 50.0f, 5000.0f}) {
        Viewport viewport(100, 100);
        viewport.camera.R = glm::mat3(1.0f);
        viewport.camera.setSceneExtent(scene_radius);
        viewport.camera.setWasdSpeed(10.0f);

        fly(viewport, 1.0f, true, false);
        EXPECT_NEAR(speed(viewport, true, false), 5.8f, 0.6f) << "scene radius " << scene_radius;
        fly(viewport, 3.0f, true, false);
        EXPECT_NEAR(speed(viewport, true, false), 20.0f, 0.01f) << "scene radius " << scene_radius;

        fly(viewport, 0.5f, false, true);
        EXPECT_NEAR(speed(viewport, false, true), 20.0f, 0.5f) << "scene radius " << scene_radius;

        fly(viewport, 2.0f, false, false);
        fly(viewport, 1.0f, true, false);
        EXPECT_NEAR(speed(viewport, true, false), 5.8f, 0.6f) << "scene radius " << scene_radius;
    }
}

TEST(ViewportTest, OrbitDraggingRightMovesCameraLeftAroundPivot) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.setPivot(glm::vec3(0.0f));
    viewport.camera.R = glm::mat3(1.0f);

    viewport.camera.startRotateAroundCenter(glm::vec2(0.0f, 0.0f), 0.0f);
    viewport.camera.updateRotateAroundCenter(glm::vec2(100.0f, 0.0f), 0.0f);
    viewport.camera.endRotateAroundCenter();

    EXPECT_LT(viewport.camera.t.x, 0.0f);
    EXPECT_NEAR(glm::length(viewport.camera.t - viewport.camera.getPivot()), 5.0f, 1e-4f);
}

TEST(ViewportTest, RotateDraggingUpTiltsCameraUp) {
    Viewport viewport(100, 100);
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.initScreenPos(glm::vec2(0.0f, 0.0f));

    viewport.camera.rotate(glm::vec2(0.0f, -100.0f));

    EXPECT_GT(lfs::rendering::cameraForward(viewport.camera.R).y, 0.0f);
}

TEST(ViewportTest, FpvRotateKeepsPivotInFrontOfCamera) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.setPivot(glm::vec3(0.0f));
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.initScreenPos(glm::vec2(0.0f, 0.0f));

    viewport.camera.rotateFpv(glm::vec2(0.0f, -100.0f));

    const glm::vec3 forward = lfs::rendering::cameraForward(viewport.camera.R);
    const glm::vec3 to_pivot = glm::normalize(viewport.camera.getPivot() - viewport.camera.t);
    EXPECT_GT(forward.y, 0.0f);
    EXPECT_NEAR(glm::length(viewport.camera.getPivot() - viewport.camera.t), 5.0f, 1e-4f);
    EXPECT_NEAR(glm::dot(forward, to_pivot), 1.0f, 1e-4f);
}

TEST(ViewportTest, OrbitDraggingUpMovesCameraDownAroundPivot) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.setPivot(glm::vec3(0.0f));
    viewport.camera.R = glm::mat3(1.0f);

    viewport.camera.startRotateAroundCenter(glm::vec2(0.0f, 0.0f), 0.0f);
    viewport.camera.updateRotateAroundCenter(glm::vec2(0.0f, -100.0f), 0.0f);
    viewport.camera.endRotateAroundCenter();

    EXPECT_LT(viewport.camera.t.y, 0.0f);
    EXPECT_NEAR(glm::length(viewport.camera.t - viewport.camera.getPivot()), 5.0f, 1e-4f);
}

TEST(ViewportTest, OrbitDraggingDownMovesCameraUpAroundPivot) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.setPivot(glm::vec3(0.0f));
    viewport.camera.R = glm::mat3(1.0f);

    viewport.camera.startRotateAroundCenter(glm::vec2(0.0f, 0.0f), 0.0f);
    viewport.camera.updateRotateAroundCenter(glm::vec2(0.0f, 100.0f), 0.0f);
    viewport.camera.endRotateAroundCenter();

    EXPECT_GT(viewport.camera.t.y, 0.0f);
    EXPECT_NEAR(glm::length(viewport.camera.t - viewport.camera.getPivot()), 5.0f, 1e-4f);
}

TEST(ViewportTest, PanDraggingRightMovesCameraLeftAndDraggingUpMovesCameraDown) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.setPivot(glm::vec3(0.0f, 0.0f, 0.0f));
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.initScreenPos(glm::vec2(0.0f, 0.0f));

    viewport.camera.translate(glm::vec2(20.0f, -30.0f));

    EXPECT_LT(viewport.camera.t.x, 0.0f);
    EXPECT_LT(viewport.camera.t.y, 0.0f);
    EXPECT_LT(viewport.camera.getPivot().x, 0.0f);
    EXPECT_LT(viewport.camera.getPivot().y, 0.0f);
    EXPECT_NEAR(viewport.camera.t.z, 5.0f, 1e-4f);
    EXPECT_NEAR(viewport.camera.getPivot().z, 0.0f, 1e-4f);
}

TEST(ViewportTest, SettingTheSamePivotDoesNotRestartItsOverlayTimer) {
    Viewport viewport(100, 100);
    const glm::vec3 pivot(1.0f, 2.0f, 3.0f);
    viewport.camera.setPivot(pivot);
    const auto first_set_time = viewport.camera.pivot_set_time;

    viewport.camera.setPivot(pivot);

    EXPECT_EQ(viewport.camera.pivot_set_time, first_set_time);
}

TEST(ViewportTest, PanDraggingMovesProjectedContentWithCursorInVisualizerSpace) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(3.0f, 2.0f, 5.0f);
    viewport.camera.setPivot(glm::vec3(0.0f, 0.0f, 0.0f));
    viewport.camera.R = lfs::rendering::makeVisualizerLookAtRotation(
        viewport.camera.t, viewport.camera.getPivot());
    viewport.camera.initScreenPos(glm::vec2(0.0f, 0.0f));

    const glm::vec3 world_point(0.0f, 0.0f, 0.0f);
    const auto before = lfs::rendering::projectWorldPoint(
        viewport.camera.R,
        viewport.camera.t,
        viewport.windowSize,
        world_point,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);
    ASSERT_TRUE(before.has_value());

    viewport.camera.translate(glm::vec2(20.0f, -30.0f));

    const auto after = lfs::rendering::projectWorldPoint(
        viewport.camera.R,
        viewport.camera.t,
        viewport.windowSize,
        world_point,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);
    ASSERT_TRUE(after.has_value());

    EXPECT_NEAR(after->x - before->x, 12.0f, 1e-3f);
    EXPECT_NEAR(after->y - before->y, -18.0f, 1e-3f);
}

TEST(ViewportTest, ClipSpaceMatrixProjectionMatchesVisualizerProjectionWhenYawed) {
    const auto request = makeTestRasterRequest();
    const glm::mat3 rotation = lfs::rendering::makeVisualizerLookAtRotation(
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(1.0f, 0.25f, -5.0f));
    const glm::vec3 translation(0.0f, 0.0f, 0.0f);
    const glm::vec3 world_point(0.5f, -0.2f, -4.0f);

    const auto explicit_projection = lfs::rendering::projectWorldPoint(
        rotation, translation, request.viewport_size, world_point, request.focal_length_mm);
    const auto matrix_projection = projectWithClipSpaceMatrices(
        rotation, translation, request.viewport_size, world_point, request.focal_length_mm);

    ASSERT_TRUE(explicit_projection.has_value());
    ASSERT_TRUE(matrix_projection.has_value());
    EXPECT_NEAR(matrix_projection->x, explicit_projection->x, 1e-3f);
    EXPECT_NEAR(matrix_projection->y, explicit_projection->y, 1e-3f);
}

TEST(ViewportTest, OrthographicProjectionMatchesClipSpaceAndIgnoresDepth) {
    const auto request = makeTestRasterRequest();
    const glm::mat3 rotation = lfs::rendering::makeVisualizerLookAtRotation(
        glm::vec3(1.0f, 0.5f, 2.0f),
        glm::vec3(1.0f, 0.5f, -3.0f));
    const glm::vec3 translation(1.0f, 0.5f, 2.0f);
    constexpr float ortho_scale = 75.0f;

    const glm::vec3 near_point(1.5f, 0.8f, -4.0f);
    const glm::vec3 far_point(1.5f, 0.8f, -12.0f);

    const auto near_projection = lfs::rendering::projectWorldPoint(
        rotation, translation, request.viewport_size, near_point, request.focal_length_mm, true, ortho_scale);
    const auto far_projection = lfs::rendering::projectWorldPoint(
        rotation, translation, request.viewport_size, far_point, request.focal_length_mm, true, ortho_scale);
    const auto matrix_projection = projectWithClipSpaceMatrices(
        rotation, translation, request.viewport_size, near_point, request.focal_length_mm, true, ortho_scale);

    ASSERT_TRUE(near_projection.has_value());
    ASSERT_TRUE(far_projection.has_value());
    ASSERT_TRUE(matrix_projection.has_value());
    EXPECT_NEAR(near_projection->x, far_projection->x, 1e-4f);
    EXPECT_NEAR(near_projection->y, far_projection->y, 1e-4f);
    EXPECT_NEAR(matrix_projection->x, near_projection->x, 1e-3f);
    EXPECT_NEAR(matrix_projection->y, near_projection->y, 1e-3f);
}

TEST(ViewportTest, OrthographicUnprojectMatchesProjectedWorldPoint) {
    Viewport viewport(128, 128);
    viewport.camera.R = lfs::rendering::makeVisualizerLookAtRotation(
        glm::vec3(1.0f, 0.5f, 2.0f),
        glm::vec3(1.0f, 0.5f, -3.0f));
    viewport.camera.t = glm::vec3(1.0f, 0.5f, 2.0f);
    constexpr float ortho_scale = 75.0f;
    const glm::vec3 world_point(1.5f, 0.8f, -4.0f);

    const auto projected = lfs::rendering::projectWorldPoint(
        viewport.camera.R,
        viewport.camera.t,
        viewport.windowSize,
        world_point,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
        true,
        ortho_scale);
    ASSERT_TRUE(projected.has_value());

    const glm::vec3 view = glm::transpose(viewport.camera.R) * (world_point - viewport.camera.t);
    const glm::vec3 unprojected = viewport.unprojectPixel(
        projected->x,
        projected->y,
        -view.z,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
        true,
        ortho_scale);

    ASSERT_TRUE(Viewport::isValidWorldPosition(unprojected));
    EXPECT_NEAR(unprojected.x, world_point.x, 1e-4f);
    EXPECT_NEAR(unprojected.y, world_point.y, 1e-4f);
    EXPECT_NEAR(unprojected.z, world_point.z, 1e-4f);
}

// Fails if an orthographic eye inside the scene is left in place: the rasterizer culls every splat behind it.
TEST(ViewportTest, OrthographicEyeSetbackPutsEveryTransformedBoundsCornerInFront) {
    lfs::rendering::FrameView view;
    view.orthographic = true;
    view.translation = glm::vec3(0.0f, 0.5f, 0.0f);
    const glm::vec3 target(1.0f, 0.0f, 1.0f);
    view.rotation = lfs::rendering::makeVisualizerLookAtRotation(view.translation, target);
    const glm::vec3 forward = lfs::rendering::dataCameraToWorldFromVisualizerRotation(view.rotation)[2];
    ASSERT_NEAR(glm::dot(forward, glm::normalize(target - view.translation)), 1.0f, 1e-5f);

    const glm::vec3 local_min(-4.0f, -1.0f, -4.0f);
    const glm::vec3 local_max(4.0f, 2.0f, 4.0f);
    glm::mat4 shifted(1.0f);
    shifted[3] = glm::vec4(-6.0f, 0.0f, -6.0f, 1.0f);
    const std::vector<glm::mat4> transforms{glm::mat4(1.0f), shifted};
    const float setback = lfs::rendering::orthographicEyeSetback(view, local_min, local_max, &transforms);
    ASSERT_GT(setback, 0.0f);

    const glm::vec3 eye = view.translation - forward * setback;
    for (const auto& transform : transforms) {
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 local{(corner & 1) ? local_max.x : local_min.x,
                                  (corner & 2) ? local_max.y : local_min.y,
                                  (corner & 4) ? local_max.z : local_min.z};
            const glm::vec3 world = glm::vec3(transform * glm::vec4(local, 1.0f));
            EXPECT_GE(glm::dot(world - eye, forward), lfs::rendering::DEFAULT_NEAR_PLANE) << "corner=" << corner;
        }
    }

    view.translation = eye - forward;
    EXPECT_EQ(lfs::rendering::orthographicEyeSetback(view, local_min, local_max, &transforms), 0.0f);
}

TEST(ViewportTest, OrthographicUnprojectRejectsInvalidScale) {
    Viewport viewport(128, 128);

    const glm::vec3 invalid = viewport.unprojectPixel(
        64.0f,
        64.0f,
        10.0f,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM,
        true,
        0.0f);

    EXPECT_FALSE(Viewport::isValidWorldPosition(invalid));
}

namespace {
    constexpr float kDroneDt = 1.0f / 60.0f;

    void expectOrthonormal(const glm::mat3& R) {
        for (int i = 0; i < 3; ++i) {
            EXPECT_NEAR(glm::length(R[i]), 1.0f, 1e-5f);
            for (int j = i + 1; j < 3; ++j) {
                EXPECT_NEAR(glm::dot(R[i], R[j]), 0.0f, 1e-5f);
            }
        }
    }
} // namespace

TEST(ViewportTest, DroneBrakesToRestFromForwardFlight) {
    Viewport viewport(100, 100);
    viewport.camera.enterDrone();

    for (int i = 0; i < 60; ++i)
        viewport.camera.advanceDrone(kDroneDt, true, false, false, false, false, false);
    EXPECT_TRUE(viewport.camera.hasDroneMotion());

    int settle_steps = 0;
    while (viewport.camera.hasDroneMotion() && settle_steps < 300) {
        viewport.camera.advanceDrone(kDroneDt, false, false, false, false, false, false);
        ++settle_steps;
    }
    EXPECT_FALSE(viewport.camera.hasDroneMotion());

    const glm::vec3 t_at_rest = viewport.camera.t;
    const glm::mat3 R_at_rest = viewport.camera.R;
    viewport.camera.advanceDrone(kDroneDt, false, false, false, false, false, false);
    EXPECT_EQ(viewport.camera.t, t_at_rest);
    EXPECT_EQ(viewport.camera.R, R_at_rest);
}

TEST(ViewportTest, DroneHorizontalFlightIgnoresGimbalPitch) {
    Viewport viewport(100, 100);
    viewport.camera.t = glm::vec3(0.0f, 10.0f, 0.0f);
    viewport.camera.R = lfs::rendering::makeVisualizerLookAtRotation(
        viewport.camera.t, viewport.camera.t + glm::normalize(glm::vec3(0.0f, -1.0f, -1.0f)));
    viewport.camera.enterDrone();

    for (int i = 0; i < 120; ++i) {
        viewport.camera.advanceDrone(kDroneDt, true, false, false, false, false, false);
        EXPECT_NEAR(viewport.camera.t.y, 10.0f, 1e-4f);
    }
    EXPECT_LT(viewport.camera.t.z, -0.5f);
}

TEST(ViewportTest, DroneClimbIsPureVertical) {
    Viewport viewport(100, 100);
    viewport.camera.enterDrone();
    const glm::vec3 t0 = viewport.camera.t;

    for (int i = 0; i < 120; ++i)
        viewport.camera.advanceDrone(kDroneDt, false, false, false, false, true, false);

    EXPECT_NEAR(viewport.camera.t.x, t0.x, 1e-4f);
    EXPECT_NEAR(viewport.camera.t.z, t0.z, 1e-4f);
    EXPECT_GT(viewport.camera.t.y, t0.y + 0.5f);
}

TEST(ViewportTest, DroneNoRollAfterEnterExit) {
    Viewport viewport(100, 100);
    viewport.camera.enterDrone();
    viewport.camera.initScreenPos(glm::vec2(0.0f));
    viewport.camera.droneLook(glm::vec2(150.0f, -80.0f));

    bool saw_bank = false;
    for (int i = 0; i < 90; ++i) {
        viewport.camera.advanceDrone(kDroneDt, true, false, false, true, false, false);
        saw_bank = saw_bank || std::abs(viewport.camera.R[0].y) > 0.01f;
    }
    EXPECT_TRUE(saw_bank);

    viewport.camera.finishDrone();
    EXPECT_FALSE(viewport.camera.hasDroneMotion());
    EXPECT_NEAR(viewport.camera.R[0].y, 0.0f, 1e-5f);
    expectOrthonormal(viewport.camera.R);
}

TEST(ViewportTest, DroneResyncsAfterExternalRotation) {
    Viewport viewport(100, 100);
    viewport.camera.enterDrone();
    for (int i = 0; i < 60; ++i)
        viewport.camera.advanceDrone(kDroneDt, true, false, false, false, false, false);

    viewport.camera.setAxisAlignedView(0, false);
    EXPECT_FALSE(viewport.camera.hasDroneMotion());

    const glm::vec3 t_after_view = viewport.camera.t;
    viewport.camera.advanceDrone(kDroneDt, false, false, false, false, false, false);

    EXPECT_EQ(viewport.camera.t, t_after_view);
    const glm::vec3 forward = lfs::rendering::cameraForward(viewport.camera.R);
    EXPECT_NEAR(forward.x, -1.0f, 1e-4f);
    EXPECT_NEAR(forward.y, 0.0f, 1e-4f);
    EXPECT_NEAR(forward.z, 0.0f, 1e-4f);
    expectOrthonormal(viewport.camera.R);
    for (int col = 0; col < 3; ++col)
        for (int row = 0; row < 3; ++row)
            EXPECT_TRUE(std::isfinite(viewport.camera.R[col][row]));
}

TEST(ViewportTest, DroneBanksIntoYawTurnWhileFlyingForward) {
    Viewport viewport(100, 100);
    viewport.camera.enterDrone();
    for (int i = 0; i < 90; ++i)
        viewport.camera.advanceDrone(kDroneDt, true, false, false, false, false, false);

    viewport.camera.initScreenPos(glm::vec2(0.0f));
    viewport.camera.droneLook(glm::vec2(-400.0f, 0.0f));

    float max_left_bank = 0.0f;
    for (int i = 0; i < 30; ++i) {
        viewport.camera.advanceDrone(kDroneDt, true, false, false, false, false, false);
        max_left_bank = std::max(max_left_bank, viewport.camera.R[0].y);
    }
    EXPECT_GT(max_left_bank, 0.05f);
}

TEST(ViewportTest, RepeatedZoomOutStaysBoundedAndCanZoomBackIn) {
    for (const float speed : {11.0f, 100.0f}) {
        Viewport viewport(200, 200);
        auto& camera = viewport.camera;
        camera.setZoomSpeed(speed);
        const glm::vec3 pivot = camera.pivot;
        for (int i = 0; i < 900; ++i)
            camera.zoom(-1.0f);

        const float distance = glm::distance(camera.t, camera.pivot);
        ASSERT_TRUE(std::isfinite(distance));
        EXPECT_LE(distance, lfs::rendering::DEFAULT_FAR_PLANE * 1.000001f);
        EXPECT_GT(distance, 1000.0f);
        EXPECT_EQ(camera.pivot, pivot);
        const glm::vec3 stopped = camera.t;
        camera.zoom(-1.0f);
        EXPECT_EQ(camera.t, stopped);
        camera.zoom(1.0f);
        EXPECT_LT(glm::distance(camera.t, camera.pivot), distance);
        camera.resetToHome();
        EXPECT_EQ(camera.t, camera.home_t);
        EXPECT_EQ(camera.pivot, camera.home_pivot);
    }
}

TEST(ViewportTest, LargeZoomOutDeltaStaysBounded) {
    Viewport viewport(200, 200);
    viewport.camera.setZoomSpeed(100.0f);
    viewport.camera.zoom(-std::numeric_limits<float>::max());
    const float distance = glm::distance(viewport.camera.t, viewport.camera.pivot);
    ASSERT_TRUE(std::isfinite(distance));
    EXPECT_LE(distance, lfs::rendering::DEFAULT_FAR_PLANE * 1.000001f);
}

TEST(ViewportTest, ZoomOutBeyondLimitDoesNotJumpAnExistingCamera) {
    Viewport viewport(200, 200);
    viewport.camera.setZoomSpeed(11.0f);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 2.0f * lfs::rendering::DEFAULT_FAR_PLANE);
    viewport.camera.pivot = glm::vec3(0.0f);
    viewport.camera.R = glm::mat3(1.0f);
    const glm::vec3 original = viewport.camera.t;
    viewport.camera.zoom(-1.0f);
    EXPECT_EQ(viewport.camera.t, original);
    viewport.camera.zoom(1.0f);
    EXPECT_FLOAT_EQ(viewport.camera.t.z, original.z * 0.89f);
}

TEST(ViewportTest, OrdinaryZoomMatchesPreviousMovementIncludingPivotCarry) {
    // Reference the previous algorithm to guard normal scroll, off-axis pivots,
    // close-range pivot pushing, and FPV/drone translation in both directions.
    for (const bool carry_pivot : {false, true}) {
        for (const float speed : {1.0f, 11.0f, 100.0f}) {
            for (const float delta : {-2.0f, -0.25f, 0.0f, 0.25f, 1.0f, 2.0f}) {
                for (const glm::vec3 pivot : {glm::vec3(0.0f), glm::vec3(1.0f, 2.0f, 0.0f)}) {
                    Viewport viewport(200, 200);
                    auto& camera = viewport.camera;
                    camera.setZoomSpeed(speed);
                    camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
                    camera.pivot = pivot;
                    camera.R = glm::mat3(1.0f);
                    glm::vec3 expected_t = camera.t;
                    glm::vec3 expected_pivot = pivot;
                    const glm::vec3 forward = lfs::rendering::cameraForward(camera.R);
                    const float fraction = delta * speed * 0.01f;
                    const glm::vec3 movement = fraction * glm::length(pivot - expected_t) * forward;
                    expected_t += movement;
                    if (carry_pivot)
                        expected_pivot += movement;
                    else if (delta > 0.0f && glm::dot(expected_pivot - expected_t, forward) < 0.1f)
                        expected_pivot = expected_t + forward * 0.1f;
                    camera.zoom(delta, carry_pivot);
                    EXPECT_EQ(camera.t, expected_t);
                    EXPECT_EQ(camera.pivot, expected_pivot);
                }
            }
        }
    }
}

TEST(ViewportTest, PointerPanUsesSurfaceOrPivotPlaneIndependentOfSceneRadius) {
    using lfs::rendering::DepthSample;
    for (int height : {200, 1080, 2160})
        for (float lens : {10.0f, 35.0f, 200.0f})
            for (float radius : {0.0f, 0.05f, 50000.0f})
                for (float depth : {0.1f, 5.0f, 5000.0f, lfs::rendering::DEFAULT_FAR_PLANE})
                    for (const auto sample : {DepthSample::makeHit(depth), DepthSample::background(),
                                              DepthSample::pendingSample(), DepthSample::unavailable()}) {
                        Viewport view(2 * height, height);
                        auto& c = view.camera;
                        c.R = glm::mat3(1);
                        c.t = glm::vec3(0);
                        c.pivot = {1, 0, sample.hit() ? -0.5f : -depth};
                        const auto pivot = c.pivot;
                        c.setSceneExtent(radius);
                        c.setPanProjection(height, lens);
                        c.startPan({100, 80}, 0, sample);
                        c.panDrag({120, 50}, 0.01f);
                        const auto p = lfs::rendering::projectWorldPoint(
                            c.R, c.t, view.windowSize, {0, 0, -depth}, lens);
                        ASSERT_TRUE(p);
                        EXPECT_NEAR(p->x - height, 12.0f, 1e-3f);
                        EXPECT_NEAR(p->y - height * 0.5f, -18.0f, 1e-3f);
                        EXPECT_LT(glm::length(c.pivot - c.t - pivot), 1e-4f);
                    }
}

TEST(ViewportTest, ZoomTowardPointKeepsPerspectiveAnchorPinnedUnderCursor) {
    Viewport viewport(1280, 720);
    viewport.camera.t = glm::vec3(3.0f, 2.0f, 6.0f);
    viewport.camera.pivot = glm::vec3(0.0f, 0.5f, 0.0f);
    viewport.camera.R = lfs::rendering::makeVisualizerLookAtRotation(
        viewport.camera.t, viewport.camera.pivot);
    viewport.camera.setZoomSpeed(15.0f);

    const float focal_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
    const glm::vec3 anchor(1.75f, 1.35f, -0.6f);
    const auto before = lfs::rendering::projectWorldPoint(
        viewport.camera.R, viewport.camera.t, viewport.windowSize, anchor, focal_mm);
    ASSERT_TRUE(before.has_value());

    for (const float delta : {1.0f, 1.0f, -0.5f, 2.0f, -1.5f}) {
        const float dist_before = glm::distance(viewport.camera.t, anchor);
        viewport.camera.zoomTowardPoint(delta, anchor, false);
        const float dist_after = glm::distance(viewport.camera.t, anchor);
        if (delta > 0.0f)
            EXPECT_LT(dist_after, dist_before);
        else
            EXPECT_GT(dist_after, dist_before);
        const auto after = lfs::rendering::projectWorldPoint(
            viewport.camera.R, viewport.camera.t, viewport.windowSize, anchor, focal_mm);
        ASSERT_TRUE(after.has_value());
        EXPECT_NEAR(after->x, before->x, 1e-4f);
        EXPECT_NEAR(after->y, before->y, 1e-4f);
    }
}

TEST(ViewportTest, ZoomOrthographicTowardPointKeepsAnchorPinnedUnderCursor) {
    Viewport viewport(1280, 720);
    viewport.camera.t = glm::vec3(2.0f, 1.5f, 5.0f);
    viewport.camera.pivot = glm::vec3(0.0f, 0.0f, 0.0f);
    viewport.camera.R = lfs::rendering::makeVisualizerLookAtRotation(
        viewport.camera.t, viewport.camera.pivot);
    viewport.camera.setZoomSpeed(11.0f);

    float ortho_scale = 80.0f;
    const glm::vec3 anchor(1.25f, -0.8f, -1.5f);
    const auto before = lfs::rendering::projectWorldPoint(
        viewport.camera.R, viewport.camera.t, viewport.windowSize, anchor,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM, true, ortho_scale);
    ASSERT_TRUE(before.has_value());

    for (const float delta : {1.0f, 2.0f, -1.0f, -1.5f}) {
        ortho_scale = viewport.camera.zoomOrthographicTowardPoint(delta, ortho_scale, anchor);
        const auto after = lfs::rendering::projectWorldPoint(
            viewport.camera.R, viewport.camera.t, viewport.windowSize, anchor,
            lfs::rendering::DEFAULT_FOCAL_LENGTH_MM, true, ortho_scale);
        ASSERT_TRUE(after.has_value());
        EXPECT_NEAR(after->x, before->x, 1e-4f);
        EXPECT_NEAR(after->y, before->y, 1e-4f);
    }
}

TEST(ViewportTest, ZoomTowardPointPivotPlaneFallbackAndClamps) {
    Viewport viewport(800, 600);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.pivot = glm::vec3(0.0f, 0.0f, 0.0f);
    viewport.camera.R = glm::mat3(1.0f);
    viewport.camera.setZoomSpeed(11.0f);

    // Pivot-plane intersection for off-center pixel (200, 150) at depth = pivotViewDepth() = 5.0
    const float pivot_depth = viewport.camera.pivotViewDepth();
    ASSERT_NEAR(pivot_depth, 5.0f, 1e-5f);
    const glm::vec3 plane_anchor = viewport.unprojectPixel(200.0f, 150.0f, pivot_depth);
    ASSERT_TRUE(Viewport::isValidWorldPosition(plane_anchor));
    EXPECT_NEAR(plane_anchor.z, 0.0f, 1e-4f);

    const auto before = lfs::rendering::projectWorldPoint(
        viewport.camera.R, viewport.camera.t, viewport.windowSize, plane_anchor,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);
    ASSERT_TRUE(before.has_value());
    viewport.camera.zoomTowardPoint(1.0f, plane_anchor, false);
    const auto after = lfs::rendering::projectWorldPoint(
        viewport.camera.R, viewport.camera.t, viewport.windowSize, plane_anchor,
        lfs::rendering::DEFAULT_FOCAL_LENGTH_MM);
    ASSERT_TRUE(after.has_value());
    EXPECT_NEAR(after->x, before->x, 1e-4f);
    EXPECT_NEAR(after->y, before->y, 1e-4f);

    // Repeated zoom-in never crosses past the anchor (clamped at kMinDistance = 0.1f)
    for (int i = 0; i < 200; ++i)
        viewport.camera.zoomTowardPoint(1.0f, plane_anchor, false);
    EXPECT_GE(glm::distance(viewport.camera.t, plane_anchor), 0.1f - 1e-4f);
    EXPECT_GT(glm::dot(plane_anchor - viewport.camera.t, lfs::rendering::cameraForward(viewport.camera.R)), 0.0f);

    // Far-plane clamp on extreme zoom-out clamps projected camera-space depth to DEFAULT_FAR_PLANE.
    viewport.camera.setZoomSpeed(100.0f);
    viewport.camera.zoomTowardPoint(-std::numeric_limits<float>::max(), plane_anchor, false);
    const float depth = glm::dot(plane_anchor - viewport.camera.t, lfs::rendering::cameraForward(viewport.camera.R));
    ASSERT_TRUE(std::isfinite(depth));
    EXPECT_NEAR(depth, lfs::rendering::DEFAULT_FAR_PLANE, lfs::rendering::DEFAULT_FAR_PLANE * 1e-4f);
}

TEST(ViewportTest, ZoomTowardPointClampsOffAxisNearDepthAndActiveFarPlane) {
    Viewport viewport(800, 600);
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 5.0f);
    viewport.camera.pivot = glm::vec3(0.0f, 0.0f, 0.0f);
    viewport.camera.R = glm::mat3(1.0f); // forward = (0, 0, -1)
    viewport.camera.setZoomSpeed(25.0f);

    // Anchor at 45 deg off-axis: radial distance = sqrt(2) * depth.
    const glm::vec3 off_axis_anchor(5.0f, 0.0f, 0.0f);
    constexpr float kNear = 0.2f;
    constexpr float kFar = 40.0f;
    for (int i = 0; i < 300; ++i)
        viewport.camera.zoomTowardPoint(1.0f, off_axis_anchor, false, kNear, kFar);

    const glm::vec3 forward = lfs::rendering::cameraForward(viewport.camera.R);
    const float remaining_depth = glm::dot(off_axis_anchor - viewport.camera.t, forward);
    EXPECT_GT(remaining_depth, kNear);

    // Extreme zoom-out clamps strictly on projected camera-space depth against the active
    // far plane (40.0f), NOT radial distance (at 45 deg off-axis, radial dist ~= sqrt(2) * depth).
    viewport.camera.zoomTowardPoint(-1e6f, off_axis_anchor, false, kNear, kFar);
    const float outward_depth = glm::dot(off_axis_anchor - viewport.camera.t, forward);
    const float outward_dist = glm::distance(viewport.camera.t, off_axis_anchor);
    EXPECT_NEAR(outward_depth, kFar, 1e-2f);
    EXPECT_GT(outward_dist, kFar * 1.1f);

    // Valid short far plane (e.g. far=0.5f, near=0.1f) must be respected without a +1.0f floor.
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 0.3f);
    viewport.camera.pivot = glm::vec3(0.0f, 0.0f, 0.0f);
    const glm::vec3 close_anchor(0.0f, 0.0f, 0.0f);
    viewport.camera.zoomTowardPoint(-1e6f, close_anchor, false, 0.1f, 0.5f);
    const float short_far_depth = glm::dot(close_anchor - viewport.camera.t, forward);
    EXPECT_LE(short_far_depth, 0.5f + 1e-4f);
    EXPECT_NEAR(short_far_depth, 0.5f, 1e-3f);

    // Tight valid near/far pair (0.1 / 0.102) must NEVER raise the outward limit to 0.105.
    viewport.camera.t = glm::vec3(0.0f, 0.0f, 0.1015f);
    viewport.camera.pivot = glm::vec3(0.0f, 0.0f, 0.0f);
    viewport.camera.zoomTowardPoint(-1e6f, close_anchor, false, 0.1f, 0.102f);
    const float tight_out_depth = glm::dot(close_anchor - viewport.camera.t, forward);
    EXPECT_LE(tight_out_depth, 0.102f + 1e-5f);
    EXPECT_GE(tight_out_depth, 0.1015f - 1e-5f);

    viewport.camera.zoomTowardPoint(1e6f, close_anchor, false, 0.1f, 0.102f);
    const float tight_in_depth = glm::dot(close_anchor - viewport.camera.t, forward);
    EXPECT_GT(tight_in_depth, 0.1f);
    EXPECT_LE(tight_in_depth, 0.102f + 1e-5f);
}
