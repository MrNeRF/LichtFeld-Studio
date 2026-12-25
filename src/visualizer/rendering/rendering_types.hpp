/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_metrics.hpp"
#include "geometry/euclidean_transform.hpp"
#include "rendering/camera_optics.hpp"
#include "rendering/frame_contract.hpp"
#include "rendering/rasterizer/vulkan/src/gt_loss_heatmap.h"
#include "rendering/render_constants.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::vis {

    inline constexpr std::size_t DEFAULT_LOD_MAX_SPLATS = 2'500'000;
    inline constexpr float DEFAULT_LOD_PIXEL_SCALE_LIMIT = 0.0001f;
    inline constexpr float DEFAULT_LOD_RENDER_SCALE = 1.0f;
    inline constexpr float DEFAULT_LOD_BEHIND_CAMERA_FOVEATION = 0.2f;
    inline constexpr float DEFAULT_LOD_CONE_FOVEATION = 0.4f;
    inline constexpr float DEFAULT_LOD_CONE_INNER_DEGREES = 90.0f;
    inline constexpr float DEFAULT_LOD_CONE_OUTER_DEGREES = 120.0f;
    inline constexpr float DEFAULT_LOD_OUTSIDE_VIEW_FOVEATION = 0.05f;
    inline constexpr float DEFAULT_LOD_PREFETCH_PIXEL_SCALE_RATIO = 0.65f;
    inline constexpr std::size_t DEFAULT_LOD_PAGE_POOL_SPLATS = 0; // 0 = auto (derived from lod_max_splats)
    inline constexpr float DEFAULT_LOD_POOL_VRAM_FRACTION = 0.15f; // out-of-core page pool share of free VRAM
    inline constexpr int DEFAULT_LOD_FADE_FRAMES = 12;             // fade-in of newly streamed pages (0 = off)

    // The selection depth filter keeps a depth range inside a screen window. Its bounds are in
    // a frame that looks down -Z like a camera: Z runs from -far to -near, X and Y carry this extent.
    inline constexpr float kDepthFilterUnboundedExtent = 1.0e9f;
    inline constexpr float kDefaultDepthFilterFar = 6.0f;
    // Smallest depth range and largest distance the filter accepts.
    inline constexpr float kDepthFilterMinRange = 0.01f;
    inline constexpr float kDepthFilterMaxDistance = 1000.0f;

    struct DepthFilterRange {
        float depth_near = 0.0f;
        float depth_far = kDefaultDepthFilterFar;
    };

    // Optional per-panel node visibility and visualizer-world transform overrides
    // applied during ray picking so split/comparison panels only pick geometry
    // drawn in that panel at its effective transform.
    struct RayPickScope {
        bool restrict_nodes = false;
        std::vector<int32_t> allowed_nodes;
        std::vector<std::pair<int32_t, glm::mat4>> transform_overrides{};

        [[nodiscard]] static RayPickScope onlyNode(const int32_t node_id) {
            return RayPickScope{.restrict_nodes = true, .allowed_nodes = {node_id}};
        }

        [[nodiscard]] bool allows(const int32_t node_id) const {
            if (!restrict_nodes) {
                return true;
            }
            return std::find(allowed_nodes.begin(), allowed_nodes.end(), node_id) != allowed_nodes.end();
        }

        [[nodiscard]] glm::mat4 applyTransformOverride(const int32_t node_id,
                                                       const glm::mat4& local_to_world) const {
            glm::mat4 effective = local_to_world;
            for (const auto& [override_id, delta] : transform_overrides) {
                if (override_id == node_id) {
                    effective = delta * effective;
                }
            }
            return effective;
        }
    };

    // Valid depth range closest to the requested one. Perspective depth starts at the eye.
    // An orthographic view also shows what lies behind the camera position, so there
    // (signed_near) the near distance may be negative.
    [[nodiscard]] inline DepthFilterRange clampDepthFilterRange(const float depth_near, const float depth_far,
                                                                const bool signed_near) {
        const float near_floor = signed_near ? -kDepthFilterMaxDistance : 0.0f;
        DepthFilterRange range;
        range.depth_near = std::clamp(std::isfinite(depth_near) ? depth_near : 0.0f,
                                      near_floor, kDepthFilterMaxDistance - kDepthFilterMinRange);
        range.depth_far = std::clamp(std::isfinite(depth_far) ? depth_far : kDefaultDepthFilterFar,
                                     range.depth_near + kDepthFilterMinRange, kDepthFilterMaxDistance);
        return range;
    }

    // Invertible signed zoom step for depth-filter bounds (including zero and negative
    // orthographic depths). Stepping by `scale` then `1 / scale` returns to the exact start.
    [[nodiscard]] inline float stepSignedDepth(const float depth, const float scale) {
        if (!std::isfinite(depth) || !std::isfinite(scale) || scale <= 0.0f) {
            return depth;
        }
        constexpr double kZeroTransitionScale = 0.1;
        const double u = std::asinh(static_cast<double>(depth) / kZeroTransitionScale) +
                         std::log(static_cast<double>(scale));
        return static_cast<float>(kZeroTransitionScale * std::sinh(u));
    }

    // Sane initial Far distance for a fresh depth filter given a camera/scene focus distance.
    // Places the far plane just behind the subject (~1.25x focus distance), rounded to two
    // clean significant digits within [0.05, kDepthFilterMaxDistance].
    [[nodiscard]] inline float defaultDepthFilterFar(const float focus_distance) {
        if (!std::isfinite(focus_distance) || focus_distance <= 1.0e-4f) {
            return kDefaultDepthFilterFar;
        }
        const float raw = std::clamp(focus_distance * 1.25f, 0.05f, kDepthFilterMaxDistance);
        const double exponent = std::floor(std::log10(static_cast<double>(raw)));
        const double step = std::pow(10.0, exponent - 1.0);
        const float rounded = static_cast<float>(std::round(static_cast<double>(raw) / step) * step);
        return std::clamp(rounded, 0.05f, kDepthFilterMaxDistance);
    }

    enum class SplitViewMode {
        Disabled,
        NodeComparison,
        GTComparison,
        // Two cameras in one view. Only Align Models enters it; it is never saved.
        IndependentDual
    };

    enum class GTComparisonMode {
        RGB = 0,
        Normal = 1,
        Depth = 2,
        Loss = 3,
    };

    [[nodiscard]] inline bool gtComparisonUsesRGBReference(
        const GTComparisonMode mode) noexcept {
        return mode == GTComparisonMode::RGB ||
               mode == GTComparisonMode::Loss;
    }

    [[nodiscard]] inline bool gtComparisonShowsLoss(
        const GTComparisonMode mode) noexcept {
        return mode == GTComparisonMode::Loss;
    }

    [[nodiscard]] inline glm::vec3 gtLossHeatmapColor(
        const glm::vec3& ground_truth,
        const glm::vec3& rendered) noexcept {
        const glm::vec3 difference =
            glm::abs(ground_truth - rendered);
        const float mean_absolute_error =
            (difference.r + difference.g + difference.b) /
            3.0f;
        const float intensity =
            std::isfinite(mean_absolute_error)
                ? std::clamp(
                      1.0f - std::exp(
                                 -8.0f *
                                 std::max(
                                     mean_absolute_error,
                                     0.0f)),
                      0.0f, 1.0f)
                : 1.0f;

        constexpr glm::vec3 black{0.0f, 0.0f, 0.0f};
        constexpr glm::vec3 purple{0.22f, 0.02f, 0.47f};
        constexpr glm::vec3 red{0.72f, 0.12f, 0.29f};
        constexpr glm::vec3 yellow{0.99f, 0.65f, 0.04f};
        constexpr glm::vec3 white{1.0f, 1.0f, 0.75f};
        if (intensity < 0.25f) {
            return glm::mix(black, purple, intensity * 4.0f);
        }
        if (intensity < 0.5f) {
            return glm::mix(
                purple, red,
                (intensity - 0.25f) * 4.0f);
        }
        if (intensity < 0.75f) {
            return glm::mix(
                red, yellow,
                (intensity - 0.5f) * 4.0f);
        }
        return glm::mix(
            yellow, white,
            (intensity - 0.75f) * 4.0f);
    }

    enum class SplitViewPanelId : uint8_t {
        Left = 0,
        Right = 1
    };

    enum class EnvironmentBackgroundMode {
        SolidColor = 0,
        Equirectangular = 1,
        Skysphere = 2,
    };

    inline constexpr std::string_view kDefaultEnvironmentMapPath =
        "environments/kloofendal_48d_partly_cloudy_puresky_1k.hdr";

    [[nodiscard]] inline bool splitViewEnabled(const SplitViewMode mode) {
        return mode != SplitViewMode::Disabled;
    }

    [[nodiscard]] inline bool splitViewUsesComparisonPanels(const SplitViewMode mode) {
        return mode == SplitViewMode::NodeComparison || mode == SplitViewMode::GTComparison;
    }

    [[nodiscard]] inline bool splitViewUsesNodeComparison(const SplitViewMode mode) {
        return mode == SplitViewMode::NodeComparison;
    }

    // Ordered pair of comparable node indices for a node-comparison offset.
    // The sequence walks unique unordered pairs (0,1), (0,2), ..., (n-2,n-1).
    [[nodiscard]] inline std::optional<std::pair<size_t, size_t>>
    nodeComparisonPairForOffset(const size_t node_count, const size_t offset) {
        if (node_count < 2) {
            return std::nullopt;
        }

        size_t remaining = offset % ((node_count * (node_count - 1)) / 2);
        for (size_t left = 0; left + 1 < node_count; ++left) {
            const size_t row_count = node_count - left - 1;
            if (remaining < row_count) {
                return std::pair<size_t, size_t>{left, left + 1 + remaining};
            }
            remaining -= row_count;
        }

        return std::nullopt;
    }

    // Select a validation pair containing the provisional node without changing
    // the stored comparison offset. Keep the displayed left model when possible.
    [[nodiscard]] inline size_t nodeComparisonImportOffset(size_t count, size_t offset, size_t provisional) {
        const auto displayed = nodeComparisonPairForOffset(count, offset);
        if (!displayed || provisional >= count || displayed->first == provisional || displayed->second == provisional)
            return offset;
        const size_t left = std::min(displayed->first, provisional);
        const size_t right = std::max(displayed->first, provisional);
        return left * (2 * count - left - 1) / 2 + right - left - 1;
    }

    [[nodiscard]] inline bool splitViewUsesIndependentPanels(const SplitViewMode mode) {
        return mode == SplitViewMode::IndependentDual;
    }

    [[nodiscard]] inline bool splitViewUsesGTComparison(const SplitViewMode mode) {
        return mode == SplitViewMode::GTComparison;
    }

    [[nodiscard]] inline float effectiveSceneRenderScale(
        const float base_scale,
        const float upscaler_scale,
        const bool reconstruction_enabled) {
        const float base = std::isfinite(base_scale) ? std::clamp(base_scale, 0.25f, 1.0f) : 1.0f;
        if (!reconstruction_enabled)
            return base;
        const float reconstruction = std::isfinite(upscaler_scale)
                                         ? std::clamp(upscaler_scale, 0.25f, 1.0f)
                                         : 1.0f;
        return std::clamp(base * reconstruction, 0.25f, 1.0f);
    }

    struct SplitViewPanelLayout {
        SplitViewPanelId panel = SplitViewPanelId::Left;
        int x = 0;
        int width = 0;
        float start_position = 0.0f;
        float end_position = 1.0f;
    };

    [[nodiscard]] inline size_t splitViewPanelIndex(const SplitViewPanelId panel) {
        return panel == SplitViewPanelId::Right ? 1u : 0u;
    }

    [[nodiscard]] inline int splitViewDividerPixel(const int total_width, const float split_position) {
        if (total_width <= 1) {
            return std::max(total_width, 0);
        }

        return std::clamp(
            static_cast<int>(std::lround(static_cast<float>(total_width) * split_position)),
            1,
            total_width - 1);
    }

    [[nodiscard]] inline std::array<SplitViewPanelLayout, 2> makeSplitViewPanelLayouts(
        const int total_width,
        const float split_position) {
        const int divider_x = splitViewDividerPixel(total_width, split_position);
        return {{
            {.panel = SplitViewPanelId::Left,
             .x = 0,
             .width = divider_x,
             .start_position = 0.0f,
             .end_position = split_position},
            {.panel = SplitViewPanelId::Right,
             .x = divider_x,
             .width = std::max(total_width - divider_x, 0),
             .start_position = split_position,
             .end_position = 1.0f},
        }};
    }

    struct NodeComparisonPanelLayout {
        SplitViewPanelLayout panel;
        // Maps full-viewport UVs into the panel render target. The render target
        // includes a margin around the cached splitter position.
        glm::vec2 texcoord_scale{1.0f, 1.0f};
        glm::vec2 texcoord_offset{0.0f, 0.0f};
    };

    inline constexpr float NODE_COMPARISON_SPLITTER_MARGIN_FRACTION = 0.125f;

    [[nodiscard]] inline std::array<NodeComparisonPanelLayout, 2>
    makeNodeComparisonPanelLayouts(const int total_width, const float split_position) {
        const int divider_x = splitViewDividerPixel(total_width, split_position);
        const int margin = std::clamp(
            static_cast<int>(std::lround(static_cast<float>(std::max(total_width, 0)) *
                                         NODE_COMPARISON_SPLITTER_MARGIN_FRACTION)),
            0,
            std::max(total_width, 0));
        const int left_render_width = std::min(total_width, divider_x + margin);
        const int right_render_x = std::max(0, divider_x - margin);
        const int right_render_width = std::max(total_width - right_render_x, 0);
        const auto normalized = [total_width](const int x) {
            return total_width > 0 ? static_cast<float>(x) / static_cast<float>(total_width) : 0.0f;
        };
        const auto scale = [total_width](const int width) {
            return width > 0 ? static_cast<float>(total_width) / static_cast<float>(width) : 1.0f;
        };
        return {{
            {.panel = {.panel = SplitViewPanelId::Left,
                       .x = 0,
                       .width = std::max(left_render_width, 0),
                       .start_position = 0.0f,
                       .end_position = normalized(left_render_width)},
             .texcoord_scale = {scale(left_render_width), 1.0f},
             .texcoord_offset = {0.0f, 0.0f}},
            {.panel = {.panel = SplitViewPanelId::Right,
                       .x = right_render_x,
                       .width = right_render_width,
                       .start_position = normalized(right_render_x),
                       .end_position = 1.0f},
             .texcoord_scale = {scale(right_render_width), 1.0f},
             .texcoord_offset = {-normalized(right_render_x) * scale(right_render_width), 0.0f}},
        }};
    }

    [[nodiscard]] inline bool nodeComparisonSplitterWithinMargin(
        const int total_width, const float cached_split_position, const float current_split_position) {
        if (total_width <= 0) {
            return false;
        }
        const int margin = static_cast<int>(std::lround(
            static_cast<float>(total_width) * NODE_COMPARISON_SPLITTER_MARGIN_FRACTION));
        return std::abs(static_cast<float>(splitViewDividerPixel(total_width, cached_split_position) -
                                           splitViewDividerPixel(total_width, current_split_position))) <= margin;
    }

    // Normalized texture coordinates address pixel centers at (pixel + 0.5) / extent.
    // Using extent - 1 here stretches clipped comparison panels by a different amount
    // whenever their cached widths change, so a divider refresh appears to reframe them.
    [[nodiscard]] inline float splitViewPixelCenterUv(
        const int pixel, const int rect_origin, const int rect_extent) {
        return (static_cast<float>(pixel - rect_origin) + 0.5f) /
               static_cast<float>(std::max(rect_extent, 1));
    }

    enum class SelectionPreviewMode {
        Centers,
        Rectangle,
        Polygon,
        Lasso,
        Rings,
        Box,
        Sphere,
        Color
    };

    using PPISPOverrides = lfs::training::PPISPViewportOverrides;

    inline constexpr float default_chromatic_shift = 0.05f;
    inline constexpr float max_chromatic_shift = 0.8f;
    inline constexpr float default_chromatic_edge_bias = 75.0f;
    inline constexpr glm::vec3 default_haze_color{0.78f, 0.80f, 0.82f};

    constexpr bool hasCameraAtmosphere(const auto& settings) {
        return settings.haze_enabled && settings.haze_strength > 0.0f;
    }

    constexpr bool cameraEffectsNeedDepth(const auto& settings) {
        return settings.depth_of_field || hasCameraAtmosphere(settings);
    }

    constexpr bool hasChromaticAberration(const auto& settings) {
        return settings.chromatic_aberration_enabled && settings.chromatic_shift > 0.0f;
    }

    // Settings that belong to one 3D view: lens, projection, overlays, display
    // mode, comparison mode and selection depth filter. Every 3D view owns one.
    struct ViewSettings {
        float focal_length_mm = lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
        bool equirectangular = false;
        bool orthographic = false;
        float ortho_scale = 100.0f; // Pixels per world unit (larger = more zoomed in)

        // Camera effects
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
        // Wind displacement in units of atmosphere range, including a paused view.
        double haze_offset_x = 0.0;
        double haze_offset_z = 0.0;
        glm::vec3 haze_color = default_haze_color;
        bool chromatic_aberration_enabled = false;
        float chromatic_shift = default_chromatic_shift;
        float chromatic_edge_bias = default_chromatic_edge_bias;
        bool chromatic_reverse = false;
        bool depth_of_field = false;
        float focus_distance = 5.0f;
        float aperture_fstop = 4.0f;
        float lens_scene_units_per_meter = 1.0f;
        bool focus_point_locked = false;
        bool show_focus_point = true;
        glm::vec3 focus_point{0.0f};

        [[nodiscard]] float focusDistanceForView(const glm::mat4& view) const {
            if (focus_point_locked) {
                const float depth = -(view * glm::vec4(focus_point, 1.0f)).z;
                if (std::isfinite(depth) && (orthographic || depth > 0.0f))
                    return depth;
            }
            return focus_distance;
        }
        [[nodiscard]] float depthOfFieldPupilRadius() const { // Scene units, 0 = off.
            return depth_of_field
                       ? lfs::vis::depthOfFieldPupilRadius(focal_length_mm, aperture_fstop, lens_scene_units_per_meter)
                       : 0.0f;
        }
        [[nodiscard]] float depthOfFieldOrthoSlope(const float vertical_world_extent) const {
            return depth_of_field
                       ? lfs::vis::depthOfFieldOrthoSlope(aperture_fstop, lens_scene_units_per_meter, vertical_world_extent)
                       : 0.0f;
        }

        // Coordinate axes
        bool show_coord_axes = false;
        float axes_size = 2.0f;
        std::array<bool, 3> axes_visibility = {true, true, true};

        // Grid
        bool show_grid = true;
        int grid_plane = 1;
        float grid_opacity = 0.5f;
        float collision_preview_opacity = 0.4f;

        // Point cloud
        bool point_cloud_mode = false;
        float voxel_size = 0.01f;

        // Ring mode (only active in splat mode)
        bool show_rings = false;
        float ring_width = 0.01f;
        bool show_center_markers = false;

        // Camera frustums
        bool show_camera_frustums = false; // Master toggle for camera frustum rendering
        float camera_frustum_scale = 0.25f;
        bool hide_disabled_camera_frustums = false;

        // Pivot point visualization
        bool show_pivot = false;

        // Comparison inside this view
        SplitViewMode split_view_mode = SplitViewMode::Disabled;
        GTComparisonMode gt_comparison_mode = GTComparisonMode::RGB;
        bool gt_comparison_actual_size = false;
        float split_position = 0.5f;
        size_t split_view_offset = 0;
        std::optional<int32_t> split_view_left_node_id;
        std::optional<int32_t> split_view_right_node_id;

        bool depth_view = false;
        bool normal_view = false;
        bool render_mode_controls_open = false;
        float depth_view_min = lfs::rendering::DEFAULT_DEPTH_VIEW_MIN;
        float depth_view_max = lfs::rendering::DEFAULT_DEPTH_VIEW_MAX;
        lfs::rendering::DepthVisualizationMode depth_visualization_mode =
            lfs::rendering::DepthVisualizationMode::Palette;

        // Depth filter (Selection tool only - separate from crop box)
        bool depth_filter_enabled = false;
        glm::vec3 depth_filter_min = glm::vec3(-50.0f, -10000.0f, 0.0f);
        glm::vec3 depth_filter_max = glm::vec3(50.0f, 10000.0f, 100.0f);
        lfs::geometry::EuclideanTransform depth_filter_transform;
        float depth_filter_scale_x = 0.35f;
        float depth_filter_scale_y = 0.35f;
        float depth_filter_offset_x = 0.0f;
        float depth_filter_offset_y = 0.0f;
        int depth_filter_viz_mode = 1;
        // Leaves out the wind displacement: it moves every frame and only the composition
        // reads it, so it must not count as a change that renders the scene again.
        [[nodiscard]] bool operator==(const ViewSettings& other) const {
            return focal_length_mm == other.focal_length_mm &&
                   equirectangular == other.equirectangular &&
                   orthographic == other.orthographic &&
                   ortho_scale == other.ortho_scale &&
                   haze_enabled == other.haze_enabled &&
                   haze_mode == other.haze_mode &&
                   haze_strength == other.haze_strength &&
                   haze_visibility == other.haze_visibility &&
                   haze_start == other.haze_start &&
                   haze_variation == other.haze_variation &&
                   haze_scale == other.haze_scale &&
                   haze_turbulence == other.haze_turbulence &&
                   haze_direction == other.haze_direction &&
                   haze_speed == other.haze_speed &&
                   haze_color == other.haze_color &&
                   chromatic_aberration_enabled == other.chromatic_aberration_enabled &&
                   chromatic_shift == other.chromatic_shift &&
                   chromatic_edge_bias == other.chromatic_edge_bias &&
                   chromatic_reverse == other.chromatic_reverse &&
                   depth_of_field == other.depth_of_field &&
                   focus_distance == other.focus_distance &&
                   aperture_fstop == other.aperture_fstop &&
                   lens_scene_units_per_meter == other.lens_scene_units_per_meter &&
                   focus_point_locked == other.focus_point_locked &&
                   show_focus_point == other.show_focus_point &&
                   focus_point == other.focus_point &&
                   show_coord_axes == other.show_coord_axes &&
                   axes_size == other.axes_size &&
                   axes_visibility == other.axes_visibility &&
                   show_grid == other.show_grid &&
                   grid_plane == other.grid_plane &&
                   grid_opacity == other.grid_opacity &&
                   collision_preview_opacity == other.collision_preview_opacity &&
                   point_cloud_mode == other.point_cloud_mode &&
                   voxel_size == other.voxel_size &&
                   show_rings == other.show_rings &&
                   ring_width == other.ring_width &&
                   show_center_markers == other.show_center_markers &&
                   show_camera_frustums == other.show_camera_frustums &&
                   camera_frustum_scale == other.camera_frustum_scale &&
                   hide_disabled_camera_frustums == other.hide_disabled_camera_frustums &&
                   show_pivot == other.show_pivot &&
                   split_view_mode == other.split_view_mode &&
                   gt_comparison_mode == other.gt_comparison_mode &&
                   gt_comparison_actual_size == other.gt_comparison_actual_size &&
                   split_position == other.split_position &&
                   split_view_offset == other.split_view_offset &&
                   split_view_left_node_id == other.split_view_left_node_id &&
                   split_view_right_node_id == other.split_view_right_node_id &&
                   depth_view == other.depth_view &&
                   normal_view == other.normal_view &&
                   render_mode_controls_open == other.render_mode_controls_open &&
                   depth_view_min == other.depth_view_min &&
                   depth_view_max == other.depth_view_max &&
                   depth_visualization_mode == other.depth_visualization_mode &&
                   depth_filter_enabled == other.depth_filter_enabled &&
                   depth_filter_min == other.depth_filter_min &&
                   depth_filter_max == other.depth_filter_max &&
                   depth_filter_transform.toMat4() == other.depth_filter_transform.toMat4() &&
                   depth_filter_scale_x == other.depth_filter_scale_x &&
                   depth_filter_scale_y == other.depth_filter_scale_y &&
                   depth_filter_offset_x == other.depth_filter_offset_x &&
                   depth_filter_offset_y == other.depth_filter_offset_y &&
                   depth_filter_viz_mode == other.depth_filter_viz_mode;
        }
    };

    // Settings shared by every view of the scene.
    struct SceneRenderSettings {
        enum class CameraMetricsMode {
            Off = 0,
            PSNR = 1,
            PSNRSSIM = 2,
        };

        // Core rendering settings
        float scaling_modifier = 1.0f;
        bool antialiasing = false;
        bool mip_filter = false;
        int sh_degree = 3;
        float render_scale = 1.0f; // Viewer resolution scale (0.25-1.0), does not affect training
        std::string scene_upscaler = "native";
        std::string scene_upscaler_preset = "native";
        float scene_upscaler_scale = 1.0f;
        CameraMetricsMode camera_metrics_mode = CameraMetricsMode::Off;

        // Crop box (data stored in scene graph CropBoxData, these are UI toggles only)
        bool show_crop_box = false;
        bool use_crop_box = false;
        // Ellipsoid (data stored in scene graph EllipsoidData, these are UI toggles only)
        bool show_ellipsoid = false;
        bool use_ellipsoid = false;
        bool selection_outline = false;
        float selection_outline_opacity = 1.0f;
        float selection_outline_width = 2.0f;
        float selection_outline_threshold = 0.5f;
        bool selection_outline_holes = true;
        glm::vec3 selection_outline_color{0.0f, 0.604f, 0.733f};
        bool isolate_selected_gaussians = false; // Viewport preview only.
        bool desaturate_unselected = false;      // Desaturate unselected PLYs when one is selected
        bool desaturate_cropping = false;        // Desaturate outside crop box/ellipsoid instead of hiding
        bool crop_filter_for_selection = false;  // Use crop box/ellipsoid as selection filter

        // Appearance correction (PPISP)
        bool apply_appearance_correction = false;
        enum class PPISPMode { MANUAL = 0,
                               AUTO = 1 };
        PPISPMode ppisp_mode = PPISPMode::AUTO;
        PPISPOverrides ppisp_overrides;

        // Display color: tone IDs match none, linear, filmic, hejl, aces, aces2, neutral.
        float color_exposure = 1.0f;
        int color_tonemapping = 0;
        int splat_render_profile = 0; // 0: Studio, 1: standard portal
        lfs::rendering::GaussianTransparencyMode transparency_mode =
            lfs::rendering::GaussianTransparencyMode::AlphaBlend;
        int stochastic_max_frames = lfs::rendering::DEFAULT_STOCHASTIC_REFINEMENT_FRAMES;

        // Background
        glm::vec3 background_color = glm::vec3(0.0f, 0.0f, 0.0f);
        EnvironmentBackgroundMode environment_mode = EnvironmentBackgroundMode::SolidColor;
        std::string environment_map_path = std::string(kDefaultEnvironmentMapPath);
        float environment_exposure = 0.0f;
        float environment_rotation_degrees = 0.0f;

        glm::vec3 train_camera_color = glm::vec3(1.0f, 1.0f, 1.0f);
        glm::vec3 eval_camera_color = glm::vec3(1.0f, 0.0f, 0.0f);

        lfs::rendering::GaussianRasterBackend raster_backend = lfs::rendering::GaussianRasterBackend::ThreeDgs;
        bool gut = false;

        // Selection colors (RGB: preview=0,222,76 center=0,154,187); committed splats use their group color
        glm::vec3 selection_color_preview{0.0f, 0.871f, 0.298f};
        glm::vec3 selection_color_center_marker{0.0f, 0.604f, 0.733f};

        // Depth clipping
        bool depth_clip_enabled = false;
        float depth_clip_far = 100.0f;

        bool mesh_wireframe = false;
        glm::vec3 mesh_wireframe_color{0.2f};
        float mesh_wireframe_width = 1.0f;
        glm::vec3 mesh_light_dir{0.3f, 1.0f, 0.5f};
        float mesh_light_intensity = 0.7f;
        float mesh_ambient = 0.4f;
        bool mesh_backface_culling = true;
        bool mesh_shadow_enabled = false;
        int mesh_shadow_resolution = 2048;

        // ---- LOD (Spark-style) ----
        bool lod_enabled = false;                       // Master toggle
        bool lod_auto_enable_rad = false;               // Keep LOD off by default, even for .rad
        size_t lod_max_splats = DEFAULT_LOD_MAX_SPLATS; // Spark desktop default
        float lod_render_scale = DEFAULT_LOD_RENDER_SCALE;
        float lod_behind_camera_penalty = DEFAULT_LOD_BEHIND_CAMERA_FOVEATION;
        float lod_cone_foveation = DEFAULT_LOD_CONE_FOVEATION;
        float lod_cone_inner_degrees = DEFAULT_LOD_CONE_INNER_DEGREES;
        float lod_cone_outer_degrees = DEFAULT_LOD_CONE_OUTER_DEGREES;
        size_t lod_page_pool_splats = DEFAULT_LOD_PAGE_POOL_SPLATS;    // VRAM page-pool budget for RAD streaming (0 = auto)
        float lod_pool_vram_fraction = DEFAULT_LOD_POOL_VRAM_FRACTION; // out-of-core pool share of free VRAM
        int lod_fade_frames = DEFAULT_LOD_FADE_FRAMES;                 // newly streamed pages fade in over N frames
        [[nodiscard]] bool operator==(const SceneRenderSettings&) const = default;

        bool lod_debug_colors = false; // Per-level color tinting
    };

    // What one render of one view uses: the scene's settings combined with
    // that view's. Only this composed type carries both halves.
    struct RenderSettings : SceneRenderSettings, ViewSettings {
        RenderSettings() = default;
        RenderSettings(const SceneRenderSettings& scene, const ViewSettings& view)
            : SceneRenderSettings(scene),
              ViewSettings(view) {}

        [[nodiscard]] SceneRenderSettings& scene() { return *this; }
        [[nodiscard]] const SceneRenderSettings& scene() const { return *this; }
        [[nodiscard]] ViewSettings& view() { return *this; }
        [[nodiscard]] const ViewSettings& view() const { return *this; }
    };

    inline void sanitizeDepthViewSettings(ViewSettings& settings) {
        constexpr float kMinGap = 1.0e-4f;

        if (!std::isfinite(settings.depth_view_min)) {
            settings.depth_view_min = lfs::rendering::DEFAULT_DEPTH_VIEW_MIN;
        }
        if (!std::isfinite(settings.depth_view_max)) {
            settings.depth_view_max = lfs::rendering::DEFAULT_DEPTH_VIEW_MAX;
        }
        const float min_floor =
            settings.orthographic ? -lfs::rendering::MAX_DEPTH_VIEW_DISTANCE : 0.0f;
        settings.depth_view_min = std::clamp(
            settings.depth_view_min,
            min_floor,
            lfs::rendering::MAX_DEPTH_VIEW_DISTANCE - kMinGap);
        settings.depth_view_max = std::clamp(
            settings.depth_view_max,
            settings.depth_view_min + kMinGap,
            lfs::rendering::MAX_DEPTH_VIEW_DISTANCE);

        switch (settings.depth_visualization_mode) {
        case lfs::rendering::DepthVisualizationMode::Palette:
        case lfs::rendering::DepthVisualizationMode::Grayscale:
            break;
        default:
            settings.depth_visualization_mode = lfs::rendering::DepthVisualizationMode::Palette;
            break;
        }
    }

    [[nodiscard]] inline bool gtComparisonActualSizeEligible(const ViewSettings& settings) {
        return settings.gt_comparison_mode == GTComparisonMode::RGB &&
               !settings.orthographic && !settings.equirectangular;
    }

    inline void sanitizeGTComparisonSettings(ViewSettings& settings) {
        switch (settings.gt_comparison_mode) {
        case GTComparisonMode::RGB:
        case GTComparisonMode::Normal:
        case GTComparisonMode::Depth:
        case GTComparisonMode::Loss:
            break;
        default:
            settings.gt_comparison_mode = GTComparisonMode::RGB;
            break;
        }
        if (!gtComparisonActualSizeEligible(settings)) {
            settings.gt_comparison_actual_size = false;
        }
    }

    inline void enforceProjectionBackend(RenderSettings& settings) {
        if (settings.equirectangular) {
            settings.raster_backend = lfs::rendering::GaussianRasterBackend::ThreeDgut;
            settings.gut = true;
            return;
        }
        settings.gut = lfs::rendering::isGutBackend(settings.raster_backend);
    }

    enum class ViewportDisplayMode {
        RGB,
        Depth,
        Normal,
    };

    // Keep the legacy stored flags, resolving conflicting values in one place.
    [[nodiscard]] inline ViewportDisplayMode viewportDisplayMode(const RenderSettings& settings) {
        if (settings.depth_view)
            return ViewportDisplayMode::Depth;
        return settings.normal_view ? ViewportDisplayMode::Normal : ViewportDisplayMode::RGB;
    }

    [[nodiscard]] inline bool normalViewEnabled(const RenderSettings& settings) {
        return viewportDisplayMode(settings) == ViewportDisplayMode::Normal &&
               !splitViewUsesGTComparison(settings.split_view_mode);
    }

    [[nodiscard]] inline bool environmentBackgroundEnabled(
        const RenderSettings& settings,
        const bool has_learned_skybox = false) {
        if (settings.environment_mode == EnvironmentBackgroundMode::Equirectangular) {
            return !settings.environment_map_path.empty();
        }
        if (settings.environment_mode == EnvironmentBackgroundMode::Skysphere) {
            return has_learned_skybox;
        }
        return false;
    }

    [[nodiscard]] inline bool environmentBackgroundUsesTransparentViewerCompositing(
        const RenderSettings& settings,
        const bool has_learned_skybox = false) {
        return environmentBackgroundEnabled(settings, has_learned_skybox) && !normalViewEnabled(settings) &&
               !splitViewUsesGTComparison(settings.split_view_mode);
    }

    struct SplitViewInfo {
        bool enabled = false;
        std::string mode_label;
        std::string detail_label;
        std::string left_name;
        std::string right_name;

        [[nodiscard]] friend bool operator==(const SplitViewInfo&, const SplitViewInfo&) = default;
    };

    struct ViewportRegion {
        float x, y, width, height;
    };

    struct GTRenderCamera {
        glm::mat3 rotation{1.0f};
        glm::vec3 translation{0.0f};
        std::optional<lfs::rendering::CameraIntrinsics> intrinsics;
        bool equirectangular = false;
    };

    struct GTComparisonContext {
        uint64_t gt_image_handle = 0;
        int camera_id = -1;
        glm::ivec2 dimensions{0, 0};
        glm::ivec2 gpu_aligned_dims{0, 0};
        glm::vec2 render_texcoord_scale{1.0f, 1.0f};
        glm::vec2 gt_texcoord_scale{1.0f, 1.0f};
        lfs::rendering::TextureOrigin gt_texture_origin =
            lfs::rendering::TextureOrigin::BottomLeft;
        glm::mat4 scene_transform{1.0f};
        std::optional<GTRenderCamera> render_camera;

        [[nodiscard]] bool valid() const { return gt_image_handle != 0 && dimensions.x > 0 && dimensions.y > 0; }
    };

} // namespace lfs::vis
