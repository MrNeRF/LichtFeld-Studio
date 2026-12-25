/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "depth_window_state.hpp"
#include "dirty_flags.hpp"
#include "internal/viewport.hpp"
#include "rendering_types.hpp"
#include "scene/scene_render_state.hpp"
#include <cassert>
#include <chrono>
#include <optional>
#include <rendering/frame_contract.hpp>
#include <rendering/rendering.hpp>
#include <vector>

namespace lfs::core {
    class Tensor;
    class SplatData;
} // namespace lfs::core

namespace lfs::vis {

    class SceneManager;

    struct CursorPreviewState {
        bool active = false;
        float x = 0, y = 0, radius = 0;
        bool add_mode = true;
        lfs::core::Tensor* selection_tensor = nullptr;
        lfs::core::Tensor* preview_selection = nullptr;
        bool saturation_mode = false;
        float saturation_amount = 0;
        std::optional<SplitViewPanelId> panel;
        int focused_gaussian_id = -1;
        SelectionPreviewMode selection_mode{};
        // A preview that does not re-render on pointer motion must not tint
        // splats, or the tint stays wherever the last unrelated frame put it.
        bool highlight_splats = true;
    };

    struct GizmoState {
        bool cropbox_active = false;
        glm::vec3 cropbox_min{0}, cropbox_max{0};
        glm::mat4 cropbox_transform{1};
        bool cropbox_affects_render = true;
        int cropbox_parent_node_index = -1;
        // The volume being previewed. NULL_NODE when the preview has no scene volume.
        core::NodeId cropbox_node_id = core::NULL_NODE;
        bool ellipsoid_active = false;
        glm::vec3 ellipsoid_radii{1};
        glm::mat4 ellipsoid_transform{1};
        bool ellipsoid_affects_render = true;
        int ellipsoid_parent_node_index = -1;
        core::NodeId ellipsoid_node_id = core::NULL_NODE;
        bool node_box_active = false;
        glm::mat4 node_box_transform{1};
        glm::mat4 node_box_falloff_transform{1};
        bool node_box_has_falloff = false;
        bool node_ellipsoid_active = false;
        glm::mat4 node_ellipsoid_transform{1};
        glm::mat4 node_ellipsoid_falloff_transform{1};
        bool node_ellipsoid_has_falloff = false;
        bool crop_polygon_active = false;
        std::vector<glm::vec2> crop_polygon_vertices{};
        float crop_polygon_half_depth = 1.0f;
        glm::mat4 crop_polygon_transform{1};
        bool crop_polygon_affects_render = true;
        int crop_polygon_parent_node_index = -1;
        core::NodeId crop_polygon_node_id = core::NULL_NODE;
        // Outline being drawn, in visualizer world space; the cursor point
        // lies on the drawing plane and trails the last placed vertex.
        std::vector<glm::vec3> crop_polygon_draft{};
        std::optional<glm::vec3> crop_polygon_draft_cursor{};
    };

    struct FrameViewPanel {
        SplitViewPanelId panel = SplitViewPanelId::Left;
        const Viewport* viewport = nullptr;
        glm::ivec2 render_size{0};
        glm::ivec2 viewport_offset{0};
        float start_position = 0.0f;
        float end_position = 1.0f;
        int grid_plane = 1;

        [[nodiscard]] bool valid() const {
            return viewport != nullptr && render_size.x > 0 && render_size.y > 0;
        }
    };

    struct FrameContext {
        const Viewport& viewport;
        const ViewportRegion* viewport_region = nullptr;
        bool render_lock_held = false;

        SceneManager* scene_manager = nullptr;
        const lfs::core::SplatData* model = nullptr;
        SceneRenderState scene_state;

        RenderSettings settings;
        glm::ivec2 render_size;
        glm::ivec2 viewport_pos;
        // On-screen viewport height the stored orthographic zoom refers to. The raster
        // target may be smaller or larger (render scale, upscaling, interactive resize,
        // memory pressure, HiDPI); makeFrameView rescales the zoom so the displayed world
        // extent, and with it gizmos and picking, does not change with the raster
        // resolution. Zero when the settings already hold the scale of the raster target
        // (previews and exports resolve it themselves).
        int ortho_reference_height = 0;
        std::optional<lfs::rendering::CameraIntrinsics> intrinsics_override = std::nullopt; // Off-axis camera, in pixels of render_size.
        glm::vec2 ortho_shear{0.0f};
        float ortho_focus_distance = 0.0f;
        DirtyMask frame_dirty = 0;
        bool training_active = false;
        bool depth_window_drag_preview = false;
        bool has_learned_skybox = false;
        bool deterministic_export = false;
        bool gaussian_selection_visible = true;
        // Surface tools must not unproject HiGS batch-approximate depth.
        bool exact_surface_picking = false;

        CursorPreviewState cursor_preview;
        GizmoState gizmo;
        int hovered_camera_id = -1;
        int current_camera_id = -1;
        int current_camera_view_index = -1;
        int hovered_gaussian_id = -1;
        std::vector<FrameViewPanel> view_panels;
        glm::vec2 scene_jitter_pixels{0.0f};

        // Orthographic pixels per world unit of a raster target of the given height.
        [[nodiscard]] float rasterOrthoScale(const Viewport& source, const int raster_height) const {
            return source.rasterOrthoScale(
                settings.ortho_scale, raster_height, static_cast<float>(ortho_reference_height));
        }

        [[nodiscard]] lfs::rendering::FrameView makeFrameView(const Viewport& source,
                                                              const glm::ivec2 size) const {
            assert(!intrinsics_override || size == render_size);
            // The screen window of the depth filter ignores temporal jitter, not the lens.
            std::optional<lfs::rendering::CameraIntrinsics> containment_intrinsics;
            if (!settings.orthographic) {
                const auto [fx, fy] =
                    lfs::rendering::computePixelFocalLengths(size, settings.focal_length_mm);
                containment_intrinsics = intrinsics_override.value_or(lfs::rendering::CameraIntrinsics{
                    .focal_x = fx,
                    .focal_y = fy,
                    .center_x = 0.5f * static_cast<float>(size.x),
                    .center_y = 0.5f * static_cast<float>(size.y),
                });
            }
            return {.rotation = source.getRotationMatrix(),
                    .translation = source.getTranslation(),
                    .size = size,
                    .focal_length_mm = settings.focal_length_mm,
                    .intrinsics_override = intrinsics_override,
                    .containment_intrinsics = containment_intrinsics,
                    .near_plane = lfs::rendering::defaultNearPlane(settings.orthographic),
                    .far_plane = lfs::rendering::effectiveFarPlane(settings.depth_clip_enabled,
                                                                   settings.depth_clip_far),
                    .orthographic = settings.orthographic,
                    .ortho_scale = rasterOrthoScale(source, size.y),
                    .ortho_shear = settings.orthographic && size == render_size ? ortho_shear : glm::vec2(0.0f),
                    .ortho_focus_distance = ortho_focus_distance,
                    .background_color = settings.background_color};
        }

        [[nodiscard]] lfs::rendering::FrameView makeFrameView() const {
            return makeFrameView(viewport, render_size);
        }

        [[nodiscard]] lfs::rendering::FrameView makeFrameView(const FrameViewPanel& panel) const {
            return makeFrameView(*panel.viewport, panel.render_size);
        }

        [[nodiscard]] lfs::rendering::ViewportData makeViewportData(const Viewport& source,
                                                                    const glm::ivec2 size) const {
            const auto frame_view = makeFrameView(source, size);
            return {.rotation = frame_view.rotation,
                    .translation = frame_view.translation,
                    .size = frame_view.size,
                    .focal_length_mm = frame_view.focal_length_mm,
                    .orthographic = frame_view.orthographic,
                    .ortho_scale = frame_view.ortho_scale,
                    .near_plane = frame_view.near_plane,
                    .far_plane = frame_view.far_plane};
        }

        [[nodiscard]] lfs::rendering::ViewportData makeViewportData() const {
            return makeViewportData(viewport, render_size);
        }

        [[nodiscard]] lfs::rendering::ViewportData makeViewportData(const FrameViewPanel& panel) const {
            return makeViewportData(*panel.viewport, panel.render_size);
        }
    };

    struct CachedRenderPanelMetadata {
        std::shared_ptr<lfs::core::Tensor> depth;
        float start_position = 0.0f;
        float end_position = 1.0f;
        lfs::rendering::ArtifactPixelGeometry pixel_geometry;
        float near_plane = lfs::rendering::DEFAULT_NEAR_PLANE;
        float far_plane = lfs::rendering::DEFAULT_FAR_PLANE;
        bool orthographic = false;
        bool depth_is_ndc = false;
        bool exact_depth = false;

        [[nodiscard]] bool valid() const {
            return end_position > start_position;
        }
    };

    struct CachedRenderMetadata {
        std::optional<lfs::rendering::ViewerBackend> viewer_backend;
        std::array<CachedRenderPanelMetadata, 2> depth_panels{};
        size_t depth_panel_count = 0;
        bool valid = false;
        bool depth_is_ndc = false;
        float near_plane = lfs::rendering::DEFAULT_NEAR_PLANE;
        float far_plane = lfs::rendering::DEFAULT_FAR_PLANE;
        bool orthographic = false;

        [[nodiscard]] const std::shared_ptr<lfs::core::Tensor>& primaryDepth() const {
            return depth_panels[0].depth;
        }
    };

    [[nodiscard]] inline CachedRenderMetadata makeCachedRenderMetadata(const lfs::rendering::FrameMetadata& result) {
        CachedRenderMetadata metadata{
            .viewer_backend = result.viewer_backend,
            .depth_panel_count = result.depth_panel_count,
            .valid = result.valid,
            .depth_is_ndc = result.depth_is_ndc,
            .near_plane = result.near_plane,
            .far_plane = result.far_plane,
            .orthographic = result.orthographic,
        };
        for (size_t i = 0; i < result.depth_panel_count && i < metadata.depth_panels.size(); ++i) {
            metadata.depth_panels[i] = {
                .depth = result.depth_panels[i].depth,
                .start_position = result.depth_panels[i].start_position,
                .end_position = result.depth_panels[i].end_position,
                .pixel_geometry = result.depth_panels[i].pixel_geometry,
                .near_plane = result.depth_panels[i].near_plane,
                .far_plane = result.depth_panels[i].far_plane,
                .orthographic = result.depth_panels[i].orthographic,
                .depth_is_ndc = result.depth_panels[i].depth_is_ndc,
                .exact_depth = result.depth_panels[i].exact_depth,
            };
        }
        return metadata;
    }

    struct FrameResources {
        bool splats_presented = false;
        bool split_view_executed = false;
        bool splat_pre_rendered = false;
        std::optional<GTComparisonContext> gt_context;

        int hovered_gaussian_id = -1;
        SplitViewInfo split_info;

        DirtyMask additional_dirty = 0;
        std::optional<std::chrono::steady_clock::time_point> pivot_animation_end;
    };

    inline void applyGTComparisonRenderCamera(
        lfs::rendering::FrameView& frame_view,
        bool& equirectangular,
        const GTRenderCamera& render_camera) {
        frame_view.rotation = render_camera.rotation;
        frame_view.translation = render_camera.translation;
        frame_view.intrinsics_override = render_camera.intrinsics;
        // The GT camera is unjittered by construction (temporal is ineligible for GT split), and
        // this replaces the draw override wholesale — so the containment value must be replaced
        // in the same operation or it keeps the pre-GT interactive camera. For an equirectangular
        // GT camera render_camera.intrinsics is empty by construction
        // (split_view_service.cpp:78-103), which correctly clears BOTH fields: equirect ignores
        // cx/cy, and the host does not write overlay slot 12 for an equirect request.
        frame_view.containment_intrinsics = render_camera.intrinsics;
        frame_view.orthographic = false;
        frame_view.ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
        equirectangular = render_camera.equirectangular;
    }

    inline void applyGTComparisonRenderCamera(
        lfs::rendering::FrameView& frame_view,
        bool& equirectangular,
        const std::optional<GTComparisonContext>& gt_context) {
        if (!gt_context || !gt_context->render_camera.has_value()) {
            return;
        }
        applyGTComparisonRenderCamera(frame_view, equirectangular, *gt_context->render_camera);
    }

} // namespace lfs::vis
