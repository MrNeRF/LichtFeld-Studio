/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "kernels/depth_loss.hpp"
#include "kernels/depth_seed_init.hpp"

#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::tsdf_kernels {

    constexpr int kBlockSide = 8;
    constexpr int kBlockVoxels = kBlockSide * kBlockSide * kBlockSide; // 512

    // Open-addressed GPU hash entry mapping a packed signed 21-bit 3D block key to a block index.
    struct alignas(16) TsdfHashEntry {
        uint64_t key = 0;         // bit 63 = 1 for valid occupied key; bits [0..62] = packed (bx, by, bz)
        uint32_t block_index = 0; // index into TsdfBlock pool
        uint32_t state = 0;       // 0 = empty, 1 = inserting, 2 = occupied
    };
    static_assert(sizeof(TsdfHashEntry) == 16);

    // Compact 16-byte TSDF voxel accumulator (8 KiB per 8x8x8 block).
    struct alignas(16) TsdfVoxel {
        float sum_ws = 0.0f;  // sum(w_i * s_perp_i) in meters
        float sum_w = 0.0f;   // sum(w_i)
        float sum_ws2 = 0.0f; // sum(w_i * s_perp_i^2)
        uint32_t support = 0; // bits [0..30] = observation count, bit 31 = SfM-anchored flag
    };
    static_assert(sizeof(TsdfVoxel) == 16);

    struct TsdfBlock {
        TsdfVoxel voxel[kBlockVoxels];
    };
    static_assert(sizeof(TsdfBlock) == 8192);

    // Block coordinate record stored alongside each allocated TsdfBlock for direct extraction.
    struct alignas(16) TsdfBlockCoord {
        int32_t bx = 0;
        int32_t by = 0;
        int32_t bz = 0;
        uint32_t last_view_stamp = 0;
    };
    static_assert(sizeof(TsdfBlockCoord) == 16);

    struct TsdfGridDevice {
        TsdfHashEntry* table = nullptr;
        TsdfBlock* blocks = nullptr;
        TsdfBlockCoord* block_coords = nullptr;
        uint32_t* block_count = nullptr;
        uint32_t* overflow = nullptr;
        uint32_t table_mask = 0;     // table_capacity - 1 (power of two)
        uint32_t block_capacity = 0;
        float origin_x = 0.0f;
        float origin_y = 0.0f;
        float origin_z = 0.0f;
        float voxel_size = 0.05f;
        float inv_voxel_size = 20.0f;
        float trunc_dist = 0.12f;
        // Optional SfM scene hull clamp to prevent distant background/horizon allocations.
        bool has_hull = false;
        float hull_min_x = 0.0f, hull_max_x = 0.0f;
        float hull_min_y = 0.0f, hull_max_y = 0.0f;
        float hull_min_z = 0.0f, hull_max_z = 0.0f;
        float hull_cx = 0.0f, hull_cy = 0.0f, hull_cz = 0.0f;
        float hull_max_r2 = 0.0f;
    };

    constexpr uint64_t kEmptyFrontHit = 0xffffffffffffffffull;

    // Shared host/device symmetric photographic visibility predicate:
    // Requires >=3 Pass-1 photographic integration observations, >=3 disjoint Pass-3 validation
    // observations, and strictly more surface support observations than unobstructed free-space
    // observations (sign test with equal prior odds and symmetric error probability).
    __host__ __device__ inline bool tsdf_crossing_photo_valid(
        const uint32_t integration_views,
        const uint32_t support_views,
        const uint32_t free_views) {
        return integration_views >= 3u && support_views >= 3u && support_views > free_views;
    }

    // Scale-invariant fixed-point anchor accumulator (2^24 fixed-point scale over normalized s/v, w*v^2)
    // guarantees 100% associative/commutative bit-identical Pass-0 anchor stamping in any warp order.
    struct alignas(8) TsdfAnchorFixedVoxel {
        int64_t sum_ws_q = 0;
        uint64_t sum_w_q = 0;
        uint64_t sum_ws2_q = 0;
    };

    struct TsdfCrossing {
        uint64_t voxel_key = 0; // Canonical (vx, vy, vz, axis) ordering key
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float nx = 0.0f, ny = 0.0f, nz = 1.0f;
        float spacing = 0.05f;
        float sigma_perp = 0.02f;
        float tsdf_weight = 0.0f;
        uint32_t integration_views = 0; // Pure Pass-1 photographic observation count (excludes SfM anchor bit)
        uint32_t flags = 0;             // bit 0 = sfm_anchored
    };

    struct TsdfVisibility {
        float support_w = 0.0f;
        float rgb_r = 0.0f;
        float rgb_g = 0.0f;
        float rgb_b = 0.0f;
        float rgb_w = 0.0f;
        uint32_t support_views = 0;
        uint32_t free_views = 0;
        uint32_t sky_free_views = 0;
        uint32_t blocked_support_views = 0;
    };

    struct TsdfSurfelOut {
        float x = 0.0f, y = 0.0f, z = 0.0f;
        float nx = 0.0f, ny = 0.0f, nz = 1.0f;
        float r = 0.5f, g = 0.5f, b = 0.5f;
        float spacing = 0.05f;
        float sigma_perp = 0.02f;
        float weight = 0.0f;
        float tsdf_weight = 0.0f;
        float depth_conf = 1.0f;
        float normal_conf = 1.0f;
        uint32_t integration_views = 0;
        uint32_t support_views = 0;
        uint32_t free_views = 0;
        uint32_t sky_free_views = 0;
        uint32_t blocked_support_views = 0;
        uint32_t flags = 0; // bit 0 = sfm_anchored
    };

    struct TsdfExtractStats {
        uint32_t provisional_crossings = 0;
        uint32_t crossing_overflow = 0;
        uint32_t accepted_surfels = 0;
        uint32_t photo_validated_surfels = 0; // Independently validated by >=3 Pass-1 AND >=3 Pass-3 with S > F
        uint32_t rejected_freespace = 0;
        uint32_t rejected_unsupported = 0;
        uint32_t rejected_unintegrated = 0;
        uint32_t rejected_blocked = 0;
        uint32_t rejected_hull = 0;
    };

    // Single camera-space residual sample (unit camera ray, raw affine depth, front-visible SfM ray depth, stable point ID).
    struct TsdfDepthCalSample {
        float dx = 0.0f;
        float dy = 0.0f;
        float dz = 1.0f;
        float d_aff = 0.0f;
        float d_sfm = 0.0f;
        uint32_t point_id = 0;
    };

    // Deterministic, race-free front-visible SfM/seed residual sampler for smooth camera-space calibration.
    bool launch_tsdf_sample_sfm_residuals(
        const DepthSeedViewGpu& view,
        const float* d_sfm_positions, // [n_sfm, 3]
        const float* d_sfm_normals,   // [n_sfm, 3] (optional; oriented toward cameras)
        uint32_t n_sfm,
        uint32_t camera_uid,
        float mask_valid_threshold,
        float min_valid_depth,
        uint32_t* d_coarse_zbuf, // [512 * 512] uint32 scratch
        uint8_t* d_valid_flags,  // [n_sfm] uint8 scratch
        uint32_t* d_block_counts, // [ceil(n_sfm / 256)] uint32 scratch
        TsdfDepthCalSample* d_out_samples,
        uint32_t* d_out_count,
        uint32_t max_samples,
        cudaStream_t stream);

    // Initialize hash table entries to empty ({key=0, block_index=0xffffffff, state=0}) and zero blocks/counters.
    bool launch_tsdf_init_grid(
        const TsdfGridDevice& grid,
        uint32_t table_size,
        cudaStream_t stream);

    // Key-only discovery pass for VRAM-independent exact block counting and canonical tiling:
    // Populates `table`, `block_coords`, `block_count`, `overflow` without allocating 8 KiB TsdfBlocks!
    bool launch_tsdf_init_key_table(
        TsdfHashEntry* d_table,
        uint32_t table_size,
        uint32_t* d_block_count,
        uint32_t* d_overflow,
        cudaStream_t stream);

    bool launch_tsdf_discover_sfm_blocks(
        const TsdfGridDevice& grid,
        const float* d_positions,
        const float* d_normals,
        const float* d_planarity,
        uint32_t n_points,
        float min_planarity,
        cudaStream_t stream);

    bool launch_tsdf_discover_view_blocks(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        float mask_valid_threshold,
        float min_valid_depth,
        cudaStream_t stream);

    // Populate hash table from an exact host-sorted canonical block coordinate list (tile + 1-block halo)
    // and zero all tile blocks cleanly before Pass-0/Pass-1 integration.
    bool launch_tsdf_load_tile_blocks(
        const TsdfGridDevice& grid,
        uint32_t table_size,
        const TsdfBlockCoord* d_tile_coords,
        uint32_t tile_block_count,
        cudaStream_t stream);

    // Deterministic Pass-0 SfM/seed anchor stamping into pre-loaded tile blocks (scale-invariant int64 fixed-point).
    bool launch_tsdf_anchor_sfm_deterministic(
        const TsdfGridDevice& grid,
        uint32_t tile_block_count,
        const float* d_positions,
        const float* d_normals,
        const float* d_planarity,
        uint32_t n_points,
        float min_planarity,
        TsdfAnchorFixedVoxel* d_anchor_scratch, // [tile_block_count * 512]
        cudaStream_t stream);

    // Legacy single-tile Pass-0 anchor allocation + deterministic stamping wrapper (for unit tests).
    bool launch_tsdf_anchor_sfm(
        const TsdfGridDevice& grid,
        const float* d_positions,  // [N, 3]
        const float* d_normals,    // [N, 3] unit world normals oriented toward cameras
        const float* d_planarity,  // [N] in [0, 1]
        uint32_t n_points,
        float min_planarity,
        cudaStream_t stream);

    // Pass 1a: Allocate (or look up in pre-loaded tile) 8x8x8 blocks overlapping [P - mu*n, P + mu*n]
    // for all valid non-discontinuity pixels in `view`, recording unique active block IDs for this view.
    bool launch_tsdf_allocate_view(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        float mask_valid_threshold,
        float min_valid_depth,
        uint32_t view_stamp,
        uint32_t* d_active_blocks,
        uint32_t* d_active_count,
        uint32_t max_active_blocks,
        cudaStream_t stream,
        bool lookup_only = false);

    // Pass 1b: Block-centric gather integration (1 thread/voxel, zero atomics!).
    bool launch_tsdf_integrate_view(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        float mask_valid_threshold,
        float min_valid_depth,
        const uint32_t* d_active_blocks,
        uint32_t active_count,
        cudaStream_t stream);

    // Pass 2 (deterministic two-pass count + extract with zero hardcoded crossing cap!):
    // Only blocks in [0, owned_block_count) emit crossings; blocks in [owned_block_count, total) serve as halo.
    bool launch_tsdf_count_crossings(
        const TsdfGridDevice& grid,
        uint32_t owned_block_count,
        uint32_t* d_block_crossing_counts, // [owned_block_count]
        uint32_t* d_total_crossings,       // [1]
        cudaStream_t stream);

    bool launch_tsdf_extract_crossings_deterministic(
        const TsdfGridDevice& grid,
        uint32_t owned_block_count,
        const uint32_t* d_block_crossing_offsets, // [owned_block_count] exclusive prefix sum
        TsdfCrossing* d_crossings,
        uint32_t total_crossings,
        cudaStream_t stream);

    // Convenience single-call extraction wrapper (for unit tests).
    bool launch_tsdf_extract_crossings(
        const TsdfGridDevice& grid,
        uint32_t block_count,
        TsdfCrossing* d_crossings,
        uint32_t max_crossings,
        TsdfExtractStats* d_stats,
        cudaStream_t stream);

    // Render deterministic 64-bit atomicMin front-surface range buffer from oriented planar SfM samples.
    // Packed entry: ((uint64_t)__float_as_uint(range) << 32) | (uint64_t)source_id, or kEmptyFrontHit.
    bool launch_tsdf_render_front_surface(
        const DepthSeedViewGpu& view,
        const float* d_sfm_positions, // [n_sfm, 3]
        const float* d_sfm_normals,   // [n_sfm, 3]
        const float* d_sfm_spacing,   // [n_sfm] local sample spacing
        const float* d_sfm_planarity, // [n_sfm] optional
        uint32_t n_sfm,
        float min_planarity,
        float min_valid_depth,
        uint64_t* d_front_hits, // [view.width * view.height]
        cudaStream_t stream);

    struct TsdfRayStateCounts {
        uint64_t finite = 0;
        uint64_t infinity = 0;
        uint64_t excl_open_leak = 0;    // seal == -2.0f with finite DA3 depth
        uint64_t excl_gap_leak = 0;     // seal == -0.25f (bare-tree gap) with finite DA3 depth
        uint64_t excl_dome_leak = 0;    // seal == -0.05f (sky-dome match) with finite DA3 depth
        uint64_t excl_border_leak = 0;  // seal == 0.0f / other non-FG with finite DA3 depth
    };

    // Classify per-pixel RayState (Unknown / Finite / Infinity) using verified BackgroundSH
    // fg_bwd + seal_depth labels + trusted front-surface buffer + mask/aperture.
    // When `sky_path_active == false`, sky labels are ignored exactly (closed / disabled sky path).
    // When `sky_path_active == true`, requires BOTH `d_sky_fg_bwd` and `d_sky_seal_depth` (fails closed
    // to Unknown if missing), accepts Finite ONLY on confirmed foreground (seal == -1.0f || -1.25f)
    // with fg_bwd != 0, excludes all leaked finite sky measurements as Unknown, and emits Infinity
    // ONLY on verified open sky (seal == -2.0f && fg_bwd == 0) with finite zero-depth provenance
    // and zero front SfM hit.
    bool launch_tsdf_classify_ray_states(
        const DepthSeedViewGpu& view,
        const uint8_t* d_sky_fg_bwd,   // optional [H, W] uint8 (0 = verified open sky, != 0 = FG/HOLD)
        const uint64_t* d_front_hits,  // optional [H, W] uint64 front hits
        float mask_valid_threshold,
        float min_valid_depth,
        uint8_t* d_out_ray_state,      // [H, W] uint8 DepthSeedRayState
        cudaStream_t stream,
        const float* d_sky_seal_depth = nullptr, // optional [H, W] float32 BackgroundSH seal_depth
        bool sky_path_active = false,
        TsdfRayStateCounts* d_counts = nullptr);

    // Pass 3a: Independent conservative visibility validation + linear RGB fusion on provisional crossings.
    // Supports front-surface occlusion (d_front_hits != nullptr) and verified infinity rays (view.ray_state != nullptr).
    bool launch_tsdf_validate_view(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        float mask_valid_threshold,
        float min_valid_depth,
        const TsdfCrossing* d_crossings,
        uint32_t num_crossings,
        TsdfVisibility* d_vis,
        cudaStream_t stream,
        const uint64_t* d_front_hits = nullptr,
        const float* d_sfm_normals = nullptr,
        const float* d_sfm_spacing = nullptr,
        uint32_t n_sfm = 0u);

    // Pass 3c: Joint first-surface competing-surface visibility qualification over a disjoint validation view.
    // Renders the farthest independently supported candidate surfel B matching view's actual calibrated
    // measurement (deterministic 64-bit atomicMax), then increments `d_joint_extra_free[A]` for any front-facing
    // candidate A strictly in front of B by >2.5 combined measured sigma_perp (perpendicular & radial) where
    // view's rear observation is locally planar and view did not already count as support or free for A.
    bool launch_tsdf_joint_competing_visibility(
        const TsdfGridDevice& grid,
        const DepthSeedViewGpu& view,
        float mask_valid_threshold,
        float min_valid_depth,
        const TsdfSurfelOut* d_surfels,
        uint32_t num_surfels,
        uint64_t* d_obs_back_hits, // [view.width * view.height] uint64 scratch
        uint32_t* d_joint_extra_free, // [num_surfels] accumulated extra free votes
        cudaStream_t stream,
        const uint64_t* d_front_hits = nullptr,
        const float* d_sfm_normals = nullptr,
        const float* d_sfm_spacing = nullptr,
        uint32_t n_sfm = 0u);

    // Pass 3b: Deterministic compaction of accepted surfels into contiguous TsdfSurfelOut array.
    // Enforces tsdf_crossing_photo_valid uniformly on all synthesized crossings (S >= 3 && I >= 3 && S > F).
    bool launch_tsdf_finalize_surfels(
        const TsdfGridDevice& grid,
        const TsdfCrossing* d_crossings,
        const TsdfVisibility* d_vis,
        uint32_t num_crossings,
        TsdfSurfelOut* d_out_surfels,
        TsdfExtractStats* d_stats,
        cudaStream_t stream);

} // namespace lfs::training::tsdf_kernels
