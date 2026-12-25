/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "Rasterization.h"
#include "TileBatch.h"
#include <array>
#include <cstdint>
#include <cuda_runtime.h>
#include <span>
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
    // flatten_ids points into the owner's grow-only workspace; it is valid until the
    // next intersection with that workspace. Do NOT cudaFree it.
    IntersectTileResult intersect_tile(
        Workspace& saved,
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
        Workspace& saved,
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
        Workspace& saved,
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

    // Committed sort buffers of the workspace that do not overlap live_flatten_ids
    // and are dead between its forward and backward pass.
    [[nodiscard]] DeadSortScratch gsplat_dead_sort_scratch(
        Workspace& saved, const int32_t* live_flatten_ids);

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

    [[nodiscard]] IntersectScratchSnapshot snapshot_intersect_scratch(Workspace& saved);
    bool rollback_intersect_scratch(Workspace& saved,
                                    const IntersectScratchSnapshot& snapshot,
                                    cudaStream_t stream = nullptr);
    bool trim_intersect_scratch_to_pairs(Workspace& saved,
                                         size_t target_pairs,
                                         cudaStream_t stream = nullptr);
    void record_intersect_scratch_use(Workspace& saved, cudaStream_t stream) noexcept;

    //=========================================================================
    // Projection - Unscented Transform for 3DGS
    //=========================================================================

    void projection_ut_3dgs_fused(
        Workspace& saved,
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

    struct ShBackwardArgs {
        RasterView view;       // as rendered, with means2d and radii of the projection
        RasterGradients grads; // v_colors is allocated internally
        int render_mode = 0;
        float scaling_modifier = 1.0f; // only 1 is supported

        // SH coefficients behind view.colors, and where their gradients go
        const float* sh0 = nullptr; // [N, 1, 3]
        const float* shN = nullptr; // FP32 swizzle, or q16 codes when sh_value_bounds is set
        const float* sh_value_bounds = nullptr;
        uint32_t sh_degree = 0;
        uint32_t sh_layout_degree = 0;
        uint32_t K = 1;
        float* v_sh_coeffs = nullptr; // [N, K, 3]; nullptr with sh_grads
        ShGradientTarget sh_grads;

        // A batched forward pass keeps no intersection list; it is rebuilt batch by batch from these.
        std::span<const TileBatch> batches;
        int32_t* tiles_per_gauss = nullptr;
        const float* depths = nullptr; // [C, N]
        const float* slabs = nullptr;
    };

    void rasterize_from_world_with_sh_bwd(Workspace& saved, const ShBackwardArgs& args, cudaStream_t stream = nullptr);

} // namespace gsplat_lfs
