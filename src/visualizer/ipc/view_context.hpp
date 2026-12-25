/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "internal/viewport.hpp"
#include "visualizer/rendering/rendering_manager.hpp"

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace lfs::core {
    class Tensor;
}

namespace lfs::vis {

    struct ViewInfo {
        std::array<float, 9> rotation;
        std::array<float, 3> translation;
        std::array<float, 3> pivot;
        int width;
        int height;
        float fov;
        bool orthographic = false;
        float ortho_scale = 100.0f;
    };

    inline ViewInfo makeViewInfo(const Viewport& viewport, const ViewSettings& settings, const glm::ivec2 size) {
        ViewInfo info{};
        const auto& camera = viewport.camera;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
                info.rotation[row * 3 + col] = camera.R[col][row];
        info.translation = {camera.t.x, camera.t.y, camera.t.z};
        info.pivot = {camera.pivot.x, camera.pivot.y, camera.pivot.z};
        info.width = size.x;
        info.height = size.y;
        info.fov = lfs::rendering::focalLengthToVFov(settings.focal_length_mm);
        info.orthographic = settings.orthographic;
        info.ortho_scale = settings.ortho_scale;
        return info;
    }

    struct SetViewParams {
        std::array<float, 3> eye;
        std::array<float, 3> target;
        std::array<float, 3> up;
    };

    using SetViewCallback = std::function<void(const SetViewParams&)>;
    using SetFovCallback = std::function<void(float)>;
    using SetOrthoScaleCallback = std::function<void(std::optional<float>)>;

    struct ViewportRender {
        std::shared_ptr<lfs::core::Tensor> image;
        std::shared_ptr<lfs::core::Tensor> screen_positions;
    };

    using GetViewCallback = std::function<std::optional<ViewInfo>()>;
    using GetViewportRenderCallback = std::function<std::optional<ViewportRender>()>;
    using CaptureViewportRenderCallback = std::function<std::optional<ViewportRender>()>;

    LFS_VIS_API void set_view_callback(GetViewCallback callback);
    LFS_VIS_API void set_viewport_render_callback(GetViewportRenderCallback callback);
    LFS_VIS_API void set_capture_viewport_render_callback(CaptureViewportRenderCallback callback);
    [[nodiscard]] LFS_VIS_API std::optional<ViewInfo> get_current_view_info();
    [[nodiscard]] LFS_VIS_API std::optional<ViewportRender> get_viewport_render();
    [[nodiscard]] LFS_VIS_API std::optional<ViewportRender> capture_viewport_render();

    LFS_VIS_API void set_set_view_callback(SetViewCallback callback);
    LFS_VIS_API void set_set_fov_callback(SetFovCallback callback);
    LFS_VIS_API void set_set_ortho_scale_callback(SetOrthoScaleCallback callback);
    LFS_VIS_API void apply_set_view(const SetViewParams& params);
    LFS_VIS_API void apply_set_fov(float fov_degrees);
    LFS_VIS_API void apply_set_ortho_scale(std::optional<float> scale);

    struct RenderSettingsProxy {
        static constexpr char ISOLATION_PROPERTY[] = "isolate_selected_gaussians";

        [[nodiscard]] static constexpr bool isViewportOnly(std::string_view property) {
            return property == ISOLATION_PROPERTY;
        }

        float focal_length_mm = 35.0f;
        bool haze_enabled = false;
        int haze_mode = 0;
        float haze_strength = 100.0f;
        float haze_visibility = 20.0f;
        float haze_start = 0.0f;
        float haze_variation = 30.0f;
        float haze_scale = 100.0f;
        float haze_turbulence = 45.0f;
        float haze_direction = 0.0f;
        float haze_speed = 0.0f;
        std::array<float, 3> haze_color{default_haze_color.r, default_haze_color.g, default_haze_color.b};
        bool chromatic_aberration_enabled = false;
        float chromatic_shift = default_chromatic_shift;
        float chromatic_edge_bias = default_chromatic_edge_bias;
        bool chromatic_reverse = false;
        bool depth_of_field = false;
        float focus_distance = 5.0f;
        float aperture_fstop = 4.0f;
        float lens_scene_units_per_meter = 1.0f;
        bool show_focus_point = true;
        float scaling_modifier = 1.0f;
        bool antialiasing = false;
        bool mip_filter = false;
        int sh_degree = 3;
        float render_scale = 1.0f;
        std::string scene_upscaler = "native";
        std::string scene_upscaler_preset = "native";
        float scene_upscaler_scale = 1.0f;
        int camera_metrics_mode = 0;
        bool show_crop_box = false;
        bool use_crop_box = false;
        bool show_ellipsoid = false;
        bool use_ellipsoid = false;
        bool selection_outline = false;
        float selection_outline_opacity = 1.0f;
        float selection_outline_width = 2.0f;
        float selection_outline_threshold = 0.5f;
        bool selection_outline_holes = true;
        std::array<float, 3> selection_outline_color{0.0f, 0.604f, 0.733f};
        bool isolate_selected_gaussians = false; // Viewport preview only.
        bool desaturate_unselected = false;
        bool desaturate_cropping = false;
        bool crop_filter_for_selection = false;
        std::array<float, 3> background_color{0.0f, 0.0f, 0.0f};
        // Display color: tone IDs match none, linear, filmic, hejl, aces, aces2,
        // neutral.
        float color_exposure = 1.0f;
        int color_tonemapping = 0;
        int splat_render_profile = 0; // 0: Studio, 1: standard portal
        int environment_mode = 0;
        std::string environment_map_path{
            std::string(kDefaultEnvironmentMapPath)};
        float environment_exposure = 0.0f;
        float environment_rotation_degrees = 0.0f;
        bool show_coord_axes = false;
        float axes_size = 2.0f;
        std::array<bool, 3> axes_visibility = {true, true, true};
        bool show_grid = true;
        int grid_plane = 1;
        float grid_opacity = 0.5f;
        float collision_preview_opacity = 0.4f;
        bool point_cloud_mode = false;
        float voxel_size = 0.01f;
        bool show_rings = false;
        float ring_width = 0.01f;
        bool show_center_markers = false;
        bool show_camera_frustums = false;
        float camera_frustum_scale = 0.25f;
        bool hide_disabled_camera_frustums = false;
        std::array<float, 3> train_camera_color{1.0f, 1.0f, 1.0f};
        std::array<float, 3> eval_camera_color{1.0f, 0.0f, 0.0f};
        bool show_pivot = false;
        int split_view_mode = 0;
        int gt_comparison_mode = 0;
        bool gt_comparison_actual_size = false;
        float split_position = 0.5f;
        size_t split_view_offset = 0;
        int raster_backend = 2;
        int transparency_mode = 0;
        int stochastic_max_frames = lfs::rendering::DEFAULT_STOCHASTIC_REFINEMENT_FRAMES;
        bool gut = false;
        bool equirectangular = false;
        bool orthographic = false;
        float ortho_scale = 100.0f;
        bool depth_view = false;
        bool normal_view = false;
        float depth_view_min = lfs::rendering::DEFAULT_DEPTH_VIEW_MIN;
        float depth_view_max = lfs::rendering::DEFAULT_DEPTH_VIEW_MAX;
        int depth_visualization_mode = 0;
        std::array<float, 3> selection_color_preview{0.0f, 0.871f, 0.298f};
        std::array<float, 3> selection_color_center_marker{0.0f, 0.604f, 0.733f};
        bool depth_clip_enabled = false;
        float depth_clip_far = 100.0f;

        bool apply_appearance_correction = false;
        int ppisp_mode = 1;
        PPISPOverrides ppisp;

        bool mesh_wireframe = false;
        std::array<float, 3> mesh_wireframe_color{0.2f, 0.2f, 0.2f};
        float mesh_wireframe_width = 1.0f;
        std::array<float, 3> mesh_light_dir{0.3f, 1.0f, 0.5f};
        float mesh_light_intensity = 0.7f;
        float mesh_ambient = 0.4f;
        bool mesh_backface_culling = true;
        bool mesh_shadow_enabled = false;
        int mesh_shadow_resolution = 2048;

        bool depth_filter_enabled = false;
        // Same defaults as RenderSettings: this exact box means that no depth range was ever set.
        std::array<float, 3> depth_filter_min{-50.0f, -10000.0f, 0.0f};
        std::array<float, 3> depth_filter_max{50.0f, 10000.0f, 100.0f};
        std::array<float, 4> depth_filter_rotation{1.0f, 0.0f, 0.0f, 0.0f};
        std::array<float, 3> depth_filter_translation{0.0f, 0.0f, 0.0f};
        float depth_filter_scale_x = 0.35f;
        float depth_filter_scale_y = 0.35f;
        float depth_filter_offset_x = 0.0f;
        float depth_filter_offset_y = 0.0f;
        int depth_filter_viz_mode = 1;

        bool lod_enabled = false;
        bool lod_auto_enable_rad = false;
        bool lod_debug_colors = false;
        float lod_max_splats = static_cast<float>(DEFAULT_LOD_MAX_SPLATS);
        float lod_page_pool_splats = static_cast<float>(DEFAULT_LOD_PAGE_POOL_SPLATS);
        float lod_pool_vram_fraction = DEFAULT_LOD_POOL_VRAM_FRACTION;
        float lod_fade_frames = static_cast<float>(DEFAULT_LOD_FADE_FRAMES);
        float lod_render_scale = DEFAULT_LOD_RENDER_SCALE;
        float lod_behind_camera_penalty = DEFAULT_LOD_BEHIND_CAMERA_FOVEATION;
        float lod_cone_foveation = DEFAULT_LOD_CONE_FOVEATION;
        float lod_cone_inner_degrees = DEFAULT_LOD_CONE_INNER_DEGREES;
        float lod_cone_outer_degrees = DEFAULT_LOD_CONE_OUTER_DEGREES;
    };

    struct RenderSettingsUpdateIntent {
        bool scene_upscaler_explicit = false;
        bool scene_upscaler_preset_explicit = false;
    };

    struct RenderSettingsTarget {
        ViewId view = kNoView;
        std::uint64_t screen_epoch = 0;
    };
    using CaptureRenderSettingsTargetCallback = std::function<std::optional<RenderSettingsTarget>()>;
    using GetViewRenderSettingsCallback = std::function<std::optional<RenderSettingsProxy>(RenderSettingsTarget)>;
    using SetViewRenderSettingsCallback = std::function<std::optional<RenderSettingsProxy>(
        RenderSettingsTarget, const RenderSettingsProxy&, RenderSettingsUpdateIntent)>;
    LFS_VIS_API void set_view_render_settings_callbacks(CaptureRenderSettingsTargetCallback capture,
                                                        GetViewRenderSettingsCallback get,
                                                        SetViewRenderSettingsCallback set);
    [[nodiscard]] LFS_VIS_API std::optional<RenderSettingsTarget> capture_render_settings_target();
    [[nodiscard]] LFS_VIS_API std::optional<RenderSettingsProxy> get_render_settings_for_view(RenderSettingsTarget target);
    [[nodiscard]] LFS_VIS_API std::optional<RenderSettingsProxy> update_render_settings_for_view(
        RenderSettingsTarget target, const RenderSettingsProxy& settings, RenderSettingsUpdateIntent intent = {});

    using GetRenderSettingsCallback = std::function<std::optional<RenderSettingsProxy>()>;
    using SetRenderSettingsCallback =
        std::function<void(const RenderSettingsProxy&, RenderSettingsUpdateIntent)>;

    LFS_VIS_API void set_render_settings_callbacks(GetRenderSettingsCallback get_cb, SetRenderSettingsCallback set_cb);
    [[nodiscard]] LFS_VIS_API std::optional<RenderSettingsProxy> get_render_settings();
    LFS_VIS_API void update_render_settings(
        const RenderSettingsProxy& settings,
        RenderSettingsUpdateIntent intent = {});

} // namespace lfs::vis
