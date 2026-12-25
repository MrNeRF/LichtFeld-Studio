/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "lfs/training/ops/geometry_types.hpp"
#include "lfs/training/ops/types.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>

namespace lfs::core {
    class Camera;
}

namespace lfs::gpu_ops {

    struct LidarConfig {
        float radius_scale = 1.05f;
        float min_radius = 0.018f, max_radius = 0.25f;
        float min_depth = 0.3f, max_depth = 60.f;
        float min_view_cos = 0.22f;
        int max_splat_px = 14;
        float min_planarity = 0.65f, full_planarity = 0.85f;
        float retroreflector_threshold = 0.98f;
        float zero_intensity_planarity_guard = 0.75f;
        bool native_lens_domain = false;
        bool compact_voxel_hash = true;
    };

    // The render a map covers: `tile` at (tile_x, tile_y) of `full`. full 0 x 0 is the tile alone.
    struct LidarTile {
        HW tile;
        int tile_x = 0, tile_y = 0;
        HW full;
    };

    // What enforce_shell last found for each splat. Bool [N], except zone_flags, UInt8 [N]: bits 0-1 the zone,
    // bits 2-7 the step scale. The caller permutes them together with the splats.
    struct LidarSplatMasks {
        Tensor core, raw_support, solid_band, bridge_candidate;
        Tensor flat_class, planar_surfel, zone_b_supported;
        Tensor zone_flags;
    };

    struct LidarInfo {
        size_t points = 0;
        size_t fine_surfels = 0, coarse_surfels = 0, bridge_surfels = 0;
        size_t visual_points = 0;
        size_t hash_overflow = 0;
        float fine_voxel_size = 0.f, coarse_voxel_size = 0.f;
        float median_depth_floor = 0.f;
        bool oriented_normals = false;
        bool support_shell = false;
        bool solid_field = false;
    };

    // Packed joint moments whose rows a hard change of the splat resets. bits 0: not bound.
    struct LidarMoments {
        Tensor packed, bounds;
        int bits = 0;
    };

    struct LidarShell {
        bool allow_distant_sky = false;
        bool project_surface = true;
        bool floater_only = false;
        float max_flatness = 0.f;
        std::array<float, 3> up{};
        LidarMoments means, scaling, rotation, opacity;
    };

    struct LidarSweep {
        int max_views = 240;
        int max_dim = 384;
        int min_violations = 3;
        float logit_penalty = 16.f;
        std::array<float, 3> up{0.f, -1.f, 0.f};
        bool virtual_raised = false;
        bool carve_opaque = true;
        float max_logit = 10.f;
    };

    struct LidarSolidLabels {
        Out foreground;    // UInt8 [H, W]: 255 solid, 254 enclosed hole, 0 sky shows through
        Out backward_mask; // UInt8 [H, W]: 0 only on open sky
        Out behind_porous; // UInt8 [H, W]
        Out solid_depth;   // Float32 [H, W]
    };

    struct LidarSkyPhoto {
        In photo;            // CHW, Float32 or UInt8
        In sky_coefficients; // Float32 [K, 3]
        int sky_degree = 0;
        In exposure;    // optional Float32 [1], in stops
        In mask;        // optional
        In lidar_depth; // Float32 [H, W]
    };

    struct LidarNoReturnParams {
        bool apply_ignore_masks = false;
        int resize_factor = 1;
        int max_width = 3840;
        bool invert_masks = false;
        float mask_threshold = 0.5f;
        int max_views = 48;
        int max_dim = 480;
        const std::array<float, 3>* up = nullptr;
    };
    struct LidarNoReturn {
        float fraction = 1.f;
        float max_view_fraction = 1.f;
        size_t valid_pixels = 0;
        size_t views = 0;
    };

    struct LidarMonoDepth {
        float weight = 0.2f;
        float edge_threshold = 0.06f;
        int sky_erode = 2, mask_erode = 16;
        float min_depth = 0.3f, max_depth = 150.f;
        float far_taper = 35.f;
        float min_correlation = 0.85f;
        int min_inliers = 100;
    };
    struct LidarMonoNormal {
        float weight = 0.35f;
        float edge_threshold = 0.08f;
        int mask_erode = 16;
        float min_prior_norm = 0.5f;
        float min_alignment_cos = 0.5f;
    };

    // The surfels, voxel hashes and per-splat counters of one point cloud live in the backend state. Depth maps are
    // Float32 [H, W] in world units, 0 where the cloud does not cover the pixel. Functions that return bool write
    // nothing when they return false.
    struct LidarOps {
        State (*create)() = nullptr;

        // normals and reflectivity, Float32 [M] in [0, 1], are optional.
        bool (*initialize)(BackendState&, In points, In normals, In reflectivity, const LidarConfig&) = nullptr;
        LidarInfo (*info)(const BackendState&) = nullptr;
        LidarSplatMasks& (*splat_masks)(BackendState&) = nullptr;
        // A Float32 view into projection scratch, invalid when there is not enough. Valid until the next call that
        // projects.
        Tensor (*borrow_scratch)(BackendState&, size_t offset, const core::TensorShape&) = nullptr;

        size_t (*set_camera_corridor)(BackendState&, std::span<const std::shared_ptr<core::Camera>>,
                                      float safety_fraction, float max_radius, float min_lidar_distance,
                                      float dedup_spacing) = nullptr;
        size_t (*build_solid_field)(BackendState&, std::span<const std::shared_ptr<core::Camera>>,
                                    int max_views, int max_dim) = nullptr;
        size_t (*add_visual_support)(BackendState&, In points) = nullptr;

        // normal, Float32 [3, H, W] in camera space, and normal_confidence, Float32 [H, W], are optional.
        bool (*project)(BackendState&, const core::Camera&, const LidarTile&, Out depth, Tensor* normal,
                        Tensor* normal_confidence) = nullptr;
        // photo is an optional CHW image that verifies open sky.
        bool (*project_solid_labels)(BackendState&, const core::Camera&, const LidarTile&,
                                     std::array<float, 3> up, In photo, const LidarSolidLabels&) = nullptr;
        // project_solid_labels' solid_depth alone.
        bool (*project_solid_depth)(BackendState&, const core::Camera&, const LidarTile&, Out solid_depth) = nullptr;
        // UInt8 [H, W]: 255 foreground, 0 open sky.
        bool (*foreground_sky_mask)(BackendState&, const core::Camera&, const LidarTile&,
                                    std::array<float, 3> up, In photo, Out mask) = nullptr;

        // Removes, shrinks or moves splats that leave the measured surface and updates splat_masks. frozen and
        // deleted are optional. Returns the number of removed splats when count is set, which waits for the GPU.
        size_t (*enforce_shell)(BackendState&, Out means, Out raw_opacity, Out raw_scales, Out raw_rotations,
                                In frozen, In deleted, const LidarShell&, bool count) = nullptr;
        // Suppresses splats in space the LiDAR saw through. raw_scales and raw_rotations are optional together.
        size_t (*sweep_freespace)(BackendState&, std::span<const std::shared_ptr<core::Camera>>, In means,
                                  Out raw_opacity, In frozen, In deleted, Tensor* raw_scales,
                                  const Tensor* raw_rotations, const LidarSweep&) = nullptr;
        void (*reset_freespace)(BackendState&) = nullptr;

        // Finds measured points of things that moved: votes per view, then marks and drops them.
        void (*vote_transients)(BackendState&, const core::Camera&, const LidarTile&,
                                std::array<float, 3> up, const LidarSkyPhoto&) = nullptr;
        size_t (*finalize_transients)(BackendState&) = nullptr;
        void (*release_transients)(BackendState&) = nullptr;

        LidarNoReturn (*no_return_fraction)(BackendState&, std::span<const std::shared_ptr<core::Camera>>,
                                            const LidarNoReturnParams&) = nullptr;

        // From here on without state.
        // seal is UInt8 [H, W], seal_depth Float32 [H, W]: depth of a surface, -1 surface of unknown depth, -2 open
        // sky, 0 neither.
        void (*foreground_seal)(In solid_depth, In foreground, In backward_mask, Out seal, Out seal_depth) = nullptr;
        // Ignored pixels take no part in sky, seal or solid terms. The outputs are optional.
        void (*apply_ignore_mask)(In mask, bool segment_and_ignore, Tensor* backward_mask, Tensor* seal_depth,
                                  Tensor* solid_depth) = nullptr;
        // Adds gain * (1 - alpha) to the densification error on solid surfaces. valid and roi are optional.
        void (*solid_hole_error)(In alpha, In solid_depth, In foreground, In valid, In roi, Out error_map,
                                 float gain) = nullptr;

        // Monocular priors where the LiDAR sees nothing. weight is an optional Float32 [H, W].
        training::kernels::DepthAnchor (*fit_mono_depth)(In lidar_depth, In mono_depth, In weight,
                                                         const LidarMonoDepth&) = nullptr;
        void (*fuse_mono_depth)(In lidar_depth, In mono_depth, In weight, const training::kernels::DepthAnchor&,
                                Out depth, Out depth_weight, const LidarMonoDepth&) = nullptr;
        // Mean cosine and the number of pixels it was measured on.
        std::pair<float, int> (*mono_normal_alignment)(In lidar_normal, In mono_normal, In weight,
                                                       float min_prior_norm) = nullptr;
        void (*fuse_mono_normals)(In lidar_normal, In lidar_confidence, In mono_normal, In mono_depth, In weight,
                                  Out normal, Out normal_weight, const LidarMonoNormal&) = nullptr;
        // Marks pixels with monocular depth all around them as foreground in the UInt8 [H, W] backward mask.
        void (*refine_sky_mask)(In mono_depth, Out backward_mask, int erode) = nullptr;
    };

} // namespace lfs::gpu_ops
