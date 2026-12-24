/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "TileBatch.h"
#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <tuple>
#include <vector>

namespace gsplat_lfs {

    //=========================================================================
    // Spherical Harmonics
    //=========================================================================

    // Optimizer gradients the SH backward adds into, instead of writing a
    // canonical [N, K, 3] buffer for a separate accumulate pass.
    struct ShGradientTarget {
        float* sh0 = nullptr;   // [N, 1, 3]
        float* shN = nullptr;   // swizzled FP32 shN gradient, optional
        uint32_t shN_slots = 0; // float4 slots per primitive of shN
    };

    //=========================================================================
    // Tile Intersection
    //=========================================================================

    struct IntersectTileResult {
        int32_t* flatten_ids = nullptr; // [n_sort] primitive ids by (tile, depth, id)
        int64_t n_isects = 0;           // Exact count, including an over-budget count-only result
        int32_t n_sort = 0;             // Emitted pairs: n_isects, or 0 when over budget
    };

    // An over-budget result has n_isects > 0 and n_sort == 0: subdivide whole
    // tiles before rendering. No partial list may be accepted.
    // flatten_ids points into a thread-local grow-only cache.
    // Do NOT cudaFree it; release via release_intersect_thread_local_cache()
    // only at thread/training shutdown.
    IntersectTileResult intersect_tile(
        const float* means2d, // [N, 2]
        const int32_t* radii, // [N, 2]
        const float* depths,  // [N]
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* tiles_per_gauss_out, // [N]
        int32_t* tile_offsets_out,    // [tile_h * tile_w + 1]
        cudaStream_t stream = nullptr,
        TileRange tiles = {},
        const float* slabs = nullptr,
        size_t min_pair_budget = 0);

    struct IntersectCountState {
        uint32_t N = 0;
        uint32_t tile_size = 0;
        uint32_t tile_width = 0;
        uint32_t tile_height = 0;
        uint32_t n_tiles = 0;
        uint32_t n_blocks = 0;
        size_t budget = 0;
        size_t min_pair_budget = 0;
        TileRange tiles = {};
        const float* slabs = nullptr;
        bool single_tile = false;
    };

    // Pass 1 of intersect_tile: queues per-Gaussian tile counting, block-count scan,
    // and async D2H readback of (n_isects, n_vis) without synchronizing. Callers can
    // enqueue independent stream work (e.g. SH evaluation) before intersect_tile_finish_sort
    // so host count readback and Stage 1/2 launch latency are completely hidden.
    [[nodiscard]] IntersectCountState intersect_tile_count_async(
        const float* means2d,
        const int32_t* radii,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream = nullptr,
        TileRange tiles = {},
        const float* slabs = nullptr,
        size_t min_pair_budget = 0);

    // Stage 1 + Stage 2 of intersect_tile: waits on the count event from
    // intersect_tile_count_async and runs the 2-stage 32-bit stable radix sort.
    [[nodiscard]] IntersectTileResult intersect_tile_finish_sort(
        const IntersectCountState& state,
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const int32_t* tiles_per_gauss,
        int32_t* tile_offsets_out,
        cudaStream_t stream = nullptr);

    struct DeadSortScratchRegion {
        char* data = nullptr;
        size_t bytes = 0;
    };

    struct DeadSortScratch {
        std::array<DeadSortScratchRegion, 4> regions{};
        size_t count = 0;
        size_t total_bytes = 0;
    };

    // Returns committed TLS VMM sort buffers that do not overlap live_flatten_ids
    // and are dead between forward and backward on this thread.
    [[nodiscard]] DeadSortScratch gsplat_dead_sort_scratch(
        const int32_t* live_flatten_ids) noexcept;

    void expected_depth_fwd(
        const float* depth_accum,
        const float* alpha,
        float* expected_depth_out,
        uint32_t pixels,
        cudaStream_t stream = nullptr);

    struct IntersectScratchSnapshot {
        size_t cum_tiles_bytes = 0;
        size_t isect_ids_bytes = 0;
        size_t isect_values_bytes = 0;
        size_t sort_ids_bytes = 0;
        size_t sort_values_bytes = 0;
        size_t cub_workspace_bytes = 0;
        uint64_t growth_generation = 0;
    };

    [[nodiscard]] IntersectScratchSnapshot snapshot_intersect_scratch() noexcept;
    bool rollback_intersect_scratch(const IntersectScratchSnapshot& snapshot,
                                    cudaStream_t stream = nullptr);
    bool trim_intersect_scratch_to_pairs(size_t target_pairs,
                                         cudaStream_t stream = nullptr);
    void record_intersect_scratch_use(cudaStream_t stream) noexcept;

    bool release_intersect_thread_local_cache() noexcept;

    //=========================================================================
    // Projection - Unscented Transform for 3DGS
    //=========================================================================

    void projection_ut_3dgs_fused(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6/4] optional
        const float* tangential_coeffs, // [C, 2] optional
        const float* thin_prism_coeffs, // [C, 2] optional
        // outputs (pre-allocated)
        int32_t* radii,       // [C, N, 2]
        float* means2d,       // [C, N, 2]
        float* depths,        // [C, N]
        float* conics,        // [C, N, 3]
        float* compensations, // [C, N] optional
        float* dilations,     // [C, N] optional, mip filter
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Fused backward with SH evaluation
    //=========================================================================

    void rasterize_from_world_with_sh_bwd(
        // Gaussian parameters
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N]
        const float* sh0,       // [N, 1, 3]
        const float* shN,       // FP32 swizzle, or q16 codes when bounds are supplied
        uint32_t sh_degree,
        uint32_t sh_layout_degree,
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // dimensions
        uint32_t N,
        uint32_t C,
        uint32_t K,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        // settings
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // saved from forward
        const float* render_alphas,  // [C, H, W, 1]
        const int32_t* last_ids,     // [C, H, W]
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        uint32_t n_isects,
        const float* colors,        // [C, N, channels]
        const int32_t* radii,       // [C, N, 2]
        const float* means2d,       // [C, N, 2]
        const float* depths,        // [C, N]
        const float* compensations, // [C, N]
        const float* dilations,     // [C, N]
        // gradients of outputs
        const float* v_render_colors, // [C, H, W, channels]
        const float* v_render_alphas, // [C, H, W, 1]
        // gradient outputs (pre-allocated, accumulated)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_opacities,                   // [N]
        float* v_sh_coeffs,                   // [N, K, 3]; nullptr with sh_grads
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const float* edge_weight_map,         // [H, W] or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr,
        const std::vector<TileBatch>& batches = {}, int32_t* tiles_per_gauss = nullptr,
        const float* sh_value_bounds = nullptr,
        const ShGradientTarget& sh_grads = {},
        bool surface_depth = false,
        bool value_only_geometry_grad = false,
        const float* slabs = nullptr,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr);

} // namespace gsplat_lfs
