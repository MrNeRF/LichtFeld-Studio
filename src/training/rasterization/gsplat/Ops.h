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

    void spherical_harmonics_swizzled_fwd(
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        const float* dirs,             // [..., 3] flattened
        const float* sh0,              // [N, 1, 3] / [N, 3]
        const float* sh_rest_swizzled, // FP32 swizzle, or q16 codes when bounds are supplied
        const bool* masks,             // [...] optional (can be nullptr)
        int64_t total_elements,        // total batch size
        float* colors,                 // [..., 3] output (pre-allocated)
        uint32_t color_stride = 3,
        cudaStream_t stream = nullptr,
        const float* sh_value_bounds = nullptr);

    // Optimizer gradients the SH backward adds into, instead of writing a
    // canonical [N, K, 3] buffer for a separate accumulate pass.
    struct ShGradientTarget {
        float* sh0 = nullptr;   // [N, 1, 3]
        float* shN = nullptr;   // swizzled FP32 shN gradient, optional
        uint32_t shN_slots = 0; // float4 slots per primitive of shN
    };

    void spherical_harmonics_swizzled_bwd(
        uint32_t K,
        uint32_t degrees_to_use,
        uint32_t layout_degree,
        const float* dirs,             // [..., 3]
        const float* sh0,              // [N, 1, 3] / [N, 3]
        const float* sh_rest_swizzled, // FP32 swizzle, or q16 codes when bounds are supplied
        const bool* masks,             // [...] optional
        const float* v_colors,         // [..., 3] gradient
        int64_t total_elements,
        bool compute_v_dirs,
        float* v_coeffs, // [..., K, 3] canonical output; unused with sh_grads
        float* v_dirs,   // [..., 3] optional output
        uint32_t color_stride = 3,
        cudaStream_t stream = nullptr,
        const float* sh_value_bounds = nullptr,
        const ShGradientTarget& sh_grads = {});

    //=========================================================================
    // Tile Intersection
    //=========================================================================

    struct IntersectTileResult {
        int32_t* tiles_per_gauss; // [C, N] - output buffer provided by caller
        int64_t* isect_ids;       // [n_sort] sorted keys (sentinel-padded)
        int32_t* flatten_ids;     // [n_sort] sorted ids (sentinel-padded)
        int64_t n_isects;         // Exact count, including an over-budget count-only result
        int32_t n_sort;           // Sorted key count (high-water capacity)
    };

    // An over-budget result has n_isects > 0 and n_sort == 0: subdivide whole
    // tiles before rendering. No partial list may be accepted.
    // isect_ids / flatten_ids point into a thread-local grow-only cache.
    // Do NOT cudaFree them; release via release_intersect_thread_local_cache()
    // only at thread/training shutdown.
    IntersectTileResult intersect_tile(
        const float* means2d,        // [C, N, 2]
        const int32_t* radii,        // [C, N, 2]
        const float* depths,         // [C, N]
        const int32_t* camera_ids,   // [nnz] optional (nullptr for dense)
        const int32_t* gaussian_ids, // [nnz] optional (nullptr for dense)
        uint32_t C,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sort,
        int32_t* tiles_per_gauss_out, // [C, N] pre-allocated output
        cudaStream_t stream = nullptr,
        int32_t* isect_offsets = nullptr, TileRange tiles = {}, const float* slabs = nullptr,
        bool exact_sort_capacity = false,
        size_t min_pair_budget = 0); // [C * tile_h * tile_w + 1]

    struct IntersectCountState {
        uint32_t C = 0;
        uint32_t N = 0;
        uint32_t nnz = 0;
        uint32_t n_elements = 0;
        uint32_t tile_size = 0;
        uint32_t tile_width = 0;
        uint32_t tile_height = 0;
        uint32_t n_tiles = 0;
        uint32_t tile_n_bits = 0;
        uint32_t cam_n_bits = 0;
        uint32_t n_blocks = 0;
        size_t budget = 0;
        size_t min_pair_budget = 0;
        TileRange tiles = {};
        const float* slabs = nullptr;
        bool packed = false;
        bool single_tile = false;
        bool empty = true;
    };

    // Pass 1 of intersect_tile: queues per-Gaussian tile counting, block-count scan,
    // and async D2H readback of (n_isects, n_vis) without synchronizing. Callers can
    // enqueue independent stream work (e.g. SH evaluation) before intersect_tile_finish_sort
    // so host count readback and Stage 1/2 launch latency are completely hidden.
    [[nodiscard]] IntersectCountState intersect_tile_count_async(
        const float* means2d,
        const int32_t* radii,
        const int32_t* camera_ids,
        const int32_t* gaussian_ids,
        uint32_t C,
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
    // Set materialize_64bit_keys=false when the caller only consumes tile_offsets
    // and flatten_ids (skips allocating/writing the legacy 64-bit isect_ids buffer).
    [[nodiscard]] IntersectTileResult intersect_tile_finish_sort(
        const IntersectCountState& state,
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        bool sort,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream = nullptr,
        int32_t* isect_offsets = nullptr,
        bool exact_sort_capacity = false,
        bool materialize_64bit_keys = true);

    // RAII thread-local guard that tells intersect_tile() calls within its scope
    // that the caller does not read result.isect_ids, avoiding 64-bit key allocation.
    class ScopedIntersectOmitPackedKeys {
    public:
        explicit ScopedIntersectOmitPackedKeys(bool omit = true) noexcept;
        ~ScopedIntersectOmitPackedKeys() noexcept;
        ScopedIntersectOmitPackedKeys(const ScopedIntersectOmitPackedKeys&) = delete;
        ScopedIntersectOmitPackedKeys& operator=(const ScopedIntersectOmitPackedKeys&) = delete;

    private:
        bool previous_ = false;
    };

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

    void intersect_offset(
        const int64_t* isect_ids, // [n_isects]
        int32_t n_isects,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* isect_offsets, // [C, tile_height, tile_width] output
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Quaternion to Rotation Matrix
    //=========================================================================

    void quats_to_rotmats(
        const float* quats, // [N, 4]
        int64_t N,
        float* rotmats, // [N, 3, 3] output
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Relocation (MCMC densification)
    //=========================================================================

    void relocation(
        float* opacities,    // [N] - modified in-place
        float* scales,       // [N, 3] - modified in-place
        const float* ratios, // [N]
        const float* binoms, // [n_max, n_max]
        int64_t N,
        int32_t n_max,
        float min_opacity,
        cudaStream_t stream = nullptr);

    void add_noise(
        float* raw_opacities, // [N] - modified in-place
        float* raw_scales,    // [N, 3] - modified in-place
        float* raw_quats,     // [N, 4] - modified in-place
        const float* noise,   // [N, 3]
        float* means,         // [N, 3] - modified in-place
        int64_t N,
        float current_lr,
        cudaStream_t stream = nullptr);

    //=========================================================================
    // View Direction Computation for SH
    //=========================================================================

    void compute_view_dirs(
        const float* means,    // [N, 3]
        const float* viewmats, // [C, 4, 4]
        uint32_t C,
        uint32_t N,
        float* dirs, // [C, N, 3] output
        cudaStream_t stream = nullptr);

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
    // Rasterization - Forward
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_fwd(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, channels]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, channels] (can be nullptr) - solid color
        const float* bg_images,   // [C, channels, H, W] (can be nullptr) - per-pixel background
        const bool* masks,        // [C, tile_height, tile_width] (can be nullptr)
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // outputs (pre-allocated)
        float* renders,    // [C, image_height, image_width, channels]
        float* alphas,     // [C, image_height, image_width, 1]
        int32_t* last_ids, // [C, image_height, image_width]
        cudaStream_t stream = nullptr, TileRange tiles = {}, bool surface_depth = false,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr);

    //=========================================================================
    // Rasterization - Backward
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_bwd(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, channels]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // forward outputs
        const float* render_alphas, // [C, image_height, image_width, 1]
        const int32_t* last_ids,    // [C, image_height, image_width]
        // gradients of outputs
        const float* v_render_colors, // [C, image_height, image_width, channels]
        const float* v_render_alphas, // [C, image_height, image_width, 1]
        // gradient outputs (pre-allocated, accumulated with atomics)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_colors,                      // [C, N, channels]
        float* v_opacities,                   // [C, N]
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const float* edge_weight_map,         // [H, W] or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr, TileRange tiles = {}, bool surface_depth = false,
        bool value_only_geometry_grad = false,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr);

    //=========================================================================
    // High-level API: Fully fused rasterization with SH evaluation
    //=========================================================================

    struct RasterizeWithSHResult {
        // Caller must pre-allocate these buffers:
        float* render_colors;     // [C, H, W, channels]
        float* render_alphas;     // [C, H, W, 1]
        int32_t* radii;           // [C, N, 2]
        float* means2d;           // [C, N, 2]
        float* depths;            // [C, N]
        float* colors;            // [C, N, channels]
        float* dirs;              // [C, N, 3] viewing directions for SH
        float* conics;            // [C, N, 3] covariance matrices
        int32_t* tiles_per_gauss; // [C, N]
        int32_t* tile_offsets;    // [C, tile_height, tile_width]
        int32_t* last_ids;        // [C, H, W]
        float* compensations;     // [C, N] optional (can be nullptr)
        float* dilations;         // [C, N] optional (can be nullptr)
        // Borrowed from TLS high-water isect cache — do NOT cudaFree.
        int64_t* isect_ids;   // [n_isects]
        int32_t* flatten_ids; // [n_sort]
        int64_t n_isects;
        int32_t n_sort = 0;
        // Active macro-bin size used for intersections and rasterization.
        uint32_t tile_size = 0;
        // Optional upper bound (> tile_size) allowing overflow auto-coarsening
        // (16 -> 32 -> 64) before falling back to batched TileRange subdivision.
        uint32_t max_auto_tile_size = 0;
        // When true, sort only the frame's exact intersection count rather than
        // sentinel-padding to the cache's high-water mark (used during probing).
        bool exact_sort_capacity = false;
        std::vector<TileBatch> batches; // Empty on the ordinary single-batch path
    };

    void rasterize_from_world_with_sh_fwd(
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
        uint32_t K, // number of SH coefficients
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        // settings
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode, // 0=RGB, 1=D, 2=ED, 3=RGB_D, 4=RGB_ED
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // outputs (result struct with pre-allocated buffers)
        RasterizeWithSHResult& result,
        cudaStream_t stream = nullptr,
        const float* sh_value_bounds = nullptr,
        bool surface_depth = false,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr);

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
        const float* dirs,          // [C, N, 3]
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
        bool exact_sort_capacity = false,
        // Global-shutter camera rays of launch_precompute_camera_rays_oct, or null to compute them
        const float2* camera_rays_oct = nullptr);

} // namespace gsplat_lfs
