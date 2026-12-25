/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "ipc/view_context.hpp"
#include "rendering/rendering_types.hpp"

namespace lfs::vis {

    namespace detail {
        inline std::array<float, 3> to_array(const glm::vec3& v) { return {v.x, v.y, v.z}; }
        inline glm::vec3 to_vec3(const std::array<float, 3>& a) { return {a[0], a[1], a[2]}; }
        inline std::array<float, 4> to_array(const glm::quat& q) { return {q.w, q.x, q.y, q.z}; }
        inline glm::quat to_quat(const std::array<float, 4>& a) { return {a[0], a[1], a[2], a[3]}; }
    } // namespace detail

    inline RenderSettingsProxy to_proxy(const RenderSettings& s) {
        RenderSettingsProxy p;
        p.focal_length_mm = s.focal_length_mm;
        p.haze_enabled = s.haze_enabled;
        p.haze_mode = s.haze_mode;
        p.haze_strength = s.haze_strength;
        p.haze_visibility = s.haze_visibility;
        p.haze_start = s.haze_start;
        p.haze_variation = s.haze_variation;
        p.haze_scale = s.haze_scale;
        p.haze_turbulence = s.haze_turbulence;
        p.haze_direction = s.haze_direction;
        p.haze_speed = s.haze_speed;
        p.haze_color = detail::to_array(s.haze_color);
        p.chromatic_aberration_enabled = s.chromatic_aberration_enabled;
        p.chromatic_shift = s.chromatic_shift;
        p.chromatic_edge_bias = s.chromatic_edge_bias;
        p.chromatic_reverse = s.chromatic_reverse;
        p.depth_of_field = s.depth_of_field;
        p.focus_distance = s.focus_distance;
        p.aperture_fstop = s.aperture_fstop;
        p.lens_scene_units_per_meter = s.lens_scene_units_per_meter;
        p.show_focus_point = s.show_focus_point;
        p.scaling_modifier = s.scaling_modifier;
        p.antialiasing = s.antialiasing;
        p.mip_filter = s.mip_filter;
        p.sh_degree = s.sh_degree;
        p.render_scale = s.render_scale;
        p.scene_upscaler = s.scene_upscaler;
        p.scene_upscaler_preset = s.scene_upscaler_preset;
        p.scene_upscaler_scale = s.scene_upscaler_scale;
        p.camera_metrics_mode = static_cast<int>(s.camera_metrics_mode);
        p.show_crop_box = s.show_crop_box;
        p.use_crop_box = s.use_crop_box;
        p.show_ellipsoid = s.show_ellipsoid;
        p.use_ellipsoid = s.use_ellipsoid;
        p.selection_outline = s.selection_outline;
        p.selection_outline_opacity = s.selection_outline_opacity;
        p.selection_outline_width = s.selection_outline_width;
        p.selection_outline_threshold = s.selection_outline_threshold;
        p.selection_outline_holes = s.selection_outline_holes;
        p.selection_outline_color = detail::to_array(s.selection_outline_color);
        p.isolate_selected_gaussians = s.isolate_selected_gaussians;
        p.desaturate_unselected = s.desaturate_unselected;
        p.desaturate_cropping = s.desaturate_cropping;
        p.crop_filter_for_selection = s.crop_filter_for_selection;
        p.apply_appearance_correction = s.apply_appearance_correction;
        p.ppisp_mode = static_cast<int>(s.ppisp_mode);
        p.ppisp = s.ppisp_overrides;
        p.background_color = detail::to_array(s.background_color);
        p.color_exposure = s.color_exposure;
        p.color_tonemapping = s.color_tonemapping;
        p.splat_render_profile = s.splat_render_profile;
        p.environment_mode = static_cast<int>(s.environment_mode);
        p.environment_map_path = s.environment_map_path;
        p.environment_exposure = s.environment_exposure;
        p.environment_rotation_degrees = s.environment_rotation_degrees;
        p.show_coord_axes = s.show_coord_axes;
        p.axes_size = s.axes_size;
        p.axes_visibility = s.axes_visibility;
        p.show_grid = s.show_grid;
        p.grid_plane = s.grid_plane;
        p.grid_opacity = s.grid_opacity;
        p.collision_preview_opacity = s.collision_preview_opacity;
        p.point_cloud_mode = s.point_cloud_mode;
        p.voxel_size = s.voxel_size;
        p.show_rings = s.show_rings;
        p.ring_width = s.ring_width;
        p.show_center_markers = s.show_center_markers;
        p.show_camera_frustums = s.show_camera_frustums;
        p.camera_frustum_scale = s.camera_frustum_scale;
        p.hide_disabled_camera_frustums = s.hide_disabled_camera_frustums;
        p.train_camera_color = detail::to_array(s.train_camera_color);
        p.eval_camera_color = detail::to_array(s.eval_camera_color);
        p.show_pivot = s.show_pivot;
        p.split_view_mode = static_cast<int>(s.split_view_mode);
        p.gt_comparison_mode = static_cast<int>(s.gt_comparison_mode);
        p.gt_comparison_actual_size = s.gt_comparison_actual_size;
        p.split_position = s.split_position;
        p.split_view_offset = s.split_view_offset;
        p.raster_backend = static_cast<int>(s.raster_backend);
        p.transparency_mode = static_cast<int>(s.transparency_mode);
        p.stochastic_max_frames = s.stochastic_max_frames;
        p.gut = lfs::rendering::isGutBackend(s.raster_backend);
        p.equirectangular = s.equirectangular;
        p.orthographic = s.orthographic;
        p.ortho_scale = s.ortho_scale;
        p.depth_view = s.depth_view;
        p.normal_view = s.normal_view;
        p.depth_view_min = s.depth_view_min;
        p.depth_view_max = s.depth_view_max;
        p.depth_visualization_mode = static_cast<int>(s.depth_visualization_mode);
        p.selection_color_preview = detail::to_array(s.selection_color_preview);
        p.selection_color_center_marker = detail::to_array(s.selection_color_center_marker);
        p.depth_clip_enabled = s.depth_clip_enabled;
        p.depth_clip_far = s.depth_clip_far;
        p.mesh_wireframe = s.mesh_wireframe;
        p.mesh_wireframe_color = detail::to_array(s.mesh_wireframe_color);
        p.mesh_wireframe_width = s.mesh_wireframe_width;
        p.mesh_light_dir = detail::to_array(s.mesh_light_dir);
        p.mesh_light_intensity = s.mesh_light_intensity;
        p.mesh_ambient = s.mesh_ambient;
        p.mesh_backface_culling = s.mesh_backface_culling;
        p.mesh_shadow_enabled = s.mesh_shadow_enabled;
        p.mesh_shadow_resolution = s.mesh_shadow_resolution;
        p.depth_filter_enabled = s.depth_filter_enabled;
        p.depth_filter_min = detail::to_array(s.depth_filter_min);
        p.depth_filter_max = detail::to_array(s.depth_filter_max);
        p.depth_filter_rotation = detail::to_array(s.depth_filter_transform.getRotation());
        p.depth_filter_translation = detail::to_array(s.depth_filter_transform.getTranslation());
        p.depth_filter_scale_x = s.depth_filter_scale_x;
        p.depth_filter_scale_y = s.depth_filter_scale_y;
        p.depth_filter_offset_x = s.depth_filter_offset_x;
        p.depth_filter_offset_y = s.depth_filter_offset_y;
        p.depth_filter_viz_mode = s.depth_filter_viz_mode;
        p.lod_enabled = s.lod_enabled;
        p.lod_auto_enable_rad = s.lod_auto_enable_rad;
        p.lod_debug_colors = s.lod_debug_colors;
        p.lod_max_splats = static_cast<float>(s.lod_max_splats);
        p.lod_page_pool_splats = static_cast<float>(s.lod_page_pool_splats);
        p.lod_pool_vram_fraction = s.lod_pool_vram_fraction;
        p.lod_fade_frames = static_cast<float>(s.lod_fade_frames);
        p.lod_render_scale = s.lod_render_scale;
        p.lod_behind_camera_penalty = s.lod_behind_camera_penalty;
        p.lod_cone_foveation = s.lod_cone_foveation;
        p.lod_cone_inner_degrees = s.lod_cone_inner_degrees;
        p.lod_cone_outer_degrees = s.lod_cone_outer_degrees;
        return p;
    }

    inline void apply_proxy(RenderSettings& s, const RenderSettingsProxy& p) {
        s.focal_length_mm = p.focal_length_mm;
        s.haze_enabled = p.haze_enabled;
        s.haze_mode = p.haze_mode;
        s.haze_strength = p.haze_strength;
        s.haze_visibility = p.haze_visibility;
        s.haze_start = p.haze_start;
        s.haze_variation = p.haze_variation;
        s.haze_scale = p.haze_scale;
        s.haze_turbulence = p.haze_turbulence;
        s.haze_direction = p.haze_direction;
        s.haze_speed = p.haze_speed;
        s.haze_color = detail::to_vec3(p.haze_color);
        s.chromatic_aberration_enabled = p.chromatic_aberration_enabled;
        s.chromatic_shift = p.chromatic_shift;
        s.chromatic_edge_bias = p.chromatic_edge_bias;
        s.chromatic_reverse = p.chromatic_reverse;
        s.depth_of_field = p.depth_of_field;
        s.focus_distance = p.focus_distance;
        s.aperture_fstop = p.aperture_fstop;
        s.lens_scene_units_per_meter = p.lens_scene_units_per_meter;
        s.show_focus_point = p.show_focus_point;
        s.scaling_modifier = p.scaling_modifier;
        s.antialiasing = p.antialiasing;
        s.mip_filter = p.mip_filter;
        s.sh_degree = p.sh_degree;
        s.render_scale = p.render_scale;
        s.scene_upscaler = p.scene_upscaler;
        s.scene_upscaler_preset = p.scene_upscaler_preset;
        s.scene_upscaler_scale = p.scene_upscaler_scale;
        s.camera_metrics_mode = static_cast<RenderSettings::CameraMetricsMode>(p.camera_metrics_mode);
        s.show_crop_box = p.show_crop_box;
        s.use_crop_box = p.use_crop_box;
        s.show_ellipsoid = p.show_ellipsoid;
        s.use_ellipsoid = p.use_ellipsoid;
        s.selection_outline = p.selection_outline;
        s.selection_outline_opacity = p.selection_outline_opacity;
        s.selection_outline_width = p.selection_outline_width;
        s.selection_outline_threshold = p.selection_outline_threshold;
        s.selection_outline_holes = p.selection_outline_holes;
        s.selection_outline_color = detail::to_vec3(p.selection_outline_color);
        s.isolate_selected_gaussians = p.isolate_selected_gaussians;
        s.desaturate_unselected = p.desaturate_unselected;
        s.desaturate_cropping = p.desaturate_cropping;
        s.crop_filter_for_selection = p.crop_filter_for_selection;
        s.apply_appearance_correction = p.apply_appearance_correction;
        s.ppisp_mode = static_cast<RenderSettings::PPISPMode>(p.ppisp_mode);
        s.ppisp_overrides = p.ppisp;
        s.background_color = detail::to_vec3(p.background_color);
        s.color_exposure = p.color_exposure;
        s.color_tonemapping = p.color_tonemapping;
        s.splat_render_profile = p.splat_render_profile;
        s.environment_mode = static_cast<EnvironmentBackgroundMode>(p.environment_mode);
        s.environment_map_path = p.environment_map_path;
        s.environment_exposure = p.environment_exposure;
        s.environment_rotation_degrees = p.environment_rotation_degrees;
        s.show_coord_axes = p.show_coord_axes;
        s.axes_size = p.axes_size;
        s.axes_visibility = p.axes_visibility;
        s.show_grid = p.show_grid;
        s.grid_plane = p.grid_plane;
        s.grid_opacity = p.grid_opacity;
        s.collision_preview_opacity = p.collision_preview_opacity;
        s.point_cloud_mode = p.point_cloud_mode;
        s.voxel_size = p.voxel_size;
        s.show_rings = p.show_rings;
        s.ring_width = p.ring_width;
        s.show_center_markers = p.show_center_markers;
        s.show_camera_frustums = p.show_camera_frustums;
        s.camera_frustum_scale = p.camera_frustum_scale;
        s.hide_disabled_camera_frustums = p.hide_disabled_camera_frustums;
        s.train_camera_color = detail::to_vec3(p.train_camera_color);
        s.eval_camera_color = detail::to_vec3(p.eval_camera_color);
        s.show_pivot = p.show_pivot;
        s.split_view_mode = static_cast<SplitViewMode>(p.split_view_mode);
        s.gt_comparison_mode = static_cast<GTComparisonMode>(p.gt_comparison_mode);
        s.gt_comparison_actual_size = p.gt_comparison_actual_size;
        sanitizeGTComparisonSettings(s);
        s.split_position = p.split_position;
        s.split_view_offset = p.split_view_offset;
        const auto previous_backend = s.raster_backend;
        s.transparency_mode = static_cast<lfs::rendering::GaussianTransparencyMode>(
            std::clamp(p.transparency_mode, 0, 2));
        s.stochastic_max_frames = std::clamp(p.stochastic_max_frames, 1, 1024);
        const bool previous_gut = s.gut;
        const auto requested_backend = static_cast<lfs::rendering::GaussianRasterBackend>(p.raster_backend);
        const bool gut_toggle_only = requested_backend == previous_backend && p.gut != previous_gut;
        s.raster_backend = gut_toggle_only
                               ? lfs::rendering::viewerRasterBackendForGutMode(p.gut)
                               : lfs::rendering::normalizeViewerRasterBackend(requested_backend, p.gut);
        s.gut = lfs::rendering::isGutBackend(s.raster_backend);
        s.equirectangular = p.equirectangular;
        s.orthographic = p.orthographic;
        s.ortho_scale = p.ortho_scale;
        s.depth_view = p.depth_view;
        s.normal_view = p.normal_view;
        s.depth_view_min = p.depth_view_min;
        s.depth_view_max = p.depth_view_max;
        s.depth_visualization_mode =
            static_cast<lfs::rendering::DepthVisualizationMode>(p.depth_visualization_mode);
        sanitizeDepthViewSettings(s);
        s.selection_color_preview = detail::to_vec3(p.selection_color_preview);
        s.selection_color_center_marker = detail::to_vec3(p.selection_color_center_marker);
        s.depth_clip_enabled = p.depth_clip_enabled;
        s.depth_clip_far = p.depth_clip_far;
        s.mesh_wireframe = p.mesh_wireframe;
        s.mesh_wireframe_color = detail::to_vec3(p.mesh_wireframe_color);
        s.mesh_wireframe_width = p.mesh_wireframe_width;
        s.mesh_light_dir = detail::to_vec3(p.mesh_light_dir);
        s.mesh_light_intensity = p.mesh_light_intensity;
        s.mesh_ambient = p.mesh_ambient;
        s.mesh_backface_culling = p.mesh_backface_culling;
        s.mesh_shadow_enabled = p.mesh_shadow_enabled;
        s.mesh_shadow_resolution = p.mesh_shadow_resolution;
        s.depth_filter_enabled = p.depth_filter_enabled;
        s.depth_filter_min = detail::to_vec3(p.depth_filter_min);
        s.depth_filter_max = detail::to_vec3(p.depth_filter_max);
        s.depth_filter_transform =
            lfs::geometry::EuclideanTransform(detail::to_quat(p.depth_filter_rotation),
                                              detail::to_vec3(p.depth_filter_translation));
        s.depth_filter_scale_x = p.depth_filter_scale_x;
        s.depth_filter_scale_y = p.depth_filter_scale_y;
        s.depth_filter_offset_x = p.depth_filter_offset_x;
        s.depth_filter_offset_y = p.depth_filter_offset_y;
        s.depth_filter_viz_mode = p.depth_filter_viz_mode;
        s.lod_enabled = p.lod_enabled;
        s.lod_auto_enable_rad = p.lod_auto_enable_rad;
        s.lod_debug_colors = p.lod_debug_colors;
        s.lod_max_splats = static_cast<size_t>(p.lod_max_splats);
        s.lod_page_pool_splats = static_cast<size_t>(p.lod_page_pool_splats);
        s.lod_pool_vram_fraction = std::clamp(p.lod_pool_vram_fraction, 0.05f, 0.9f);
        s.lod_fade_frames = std::clamp(static_cast<int>(p.lod_fade_frames), 0, 240);
        s.lod_render_scale = p.lod_render_scale;
        s.lod_behind_camera_penalty = p.lod_behind_camera_penalty;
        s.lod_cone_foveation = p.lod_cone_foveation;
        s.lod_cone_inner_degrees = p.lod_cone_inner_degrees;
        s.lod_cone_outer_degrees = p.lod_cone_outer_degrees;
    }

} // namespace lfs::vis
