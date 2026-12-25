/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "TileBatch.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    struct alignas(16) IntersectBlockCounts {
        int64_t isects;
        uint32_t vis;
        uint32_t pad;
    };
    static_assert(sizeof(IntersectBlockCounts) == 16);

    void launch_intersect_tile_count_blocks_kernel(
        const float* means2d,
        const int32_t* radii,
        uint32_t n_elements,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* tiles_per_gauss,
        IntersectBlockCounts* block_counts,
        cudaStream_t stream = nullptr,
        TileRange tiles = {},
        const float* slabs = nullptr);

    void scan_intersect_block_counts_gpu(
        Workspace& saved,
        IntersectBlockCounts* block_counts,
        uint32_t n_blocks,
        cudaStream_t stream = nullptr);

    void launch_collect_visible_depth_keys_kernel(
        const int32_t* tiles_per_gauss,
        const float* depths,
        const IntersectBlockCounts* scanned_block_counts,
        uint32_t n_elements,
        uint32_t* out_depth_keys,
        int32_t* out_prim_ids,
        cudaStream_t stream = nullptr);

    void compute_gathered_cumsum_gpu(
        Workspace& saved,
        const int32_t* tiles_per_gauss,
        const int32_t* sorted_vis_ids,
        int64_t* output,
        uint32_t n_vis,
        cudaStream_t stream = nullptr);

    void launch_intersect_tile_emit_u16_kernel(
        const float* means2d,
        const int32_t* radii,
        const int32_t* sorted_vis_ids,
        const int64_t* cum_tiles_sorted,
        uint32_t n_vis,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        uint16_t* tile_keys,
        int32_t* flatten_ids,
        int64_t max_isects,
        cudaStream_t stream = nullptr,
        TileRange tiles = {},
        const float* slabs = nullptr);

    void launch_intersect_tile_emit_u32_kernel(
        const float* means2d,
        const int32_t* radii,
        const int32_t* sorted_vis_ids,
        const int64_t* cum_tiles_sorted,
        uint32_t n_vis,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        uint32_t* tile_keys,
        int32_t* flatten_ids,
        int64_t max_isects,
        cudaStream_t stream = nullptr,
        TileRange tiles = {},
        const float* slabs = nullptr);

    void radix_sort_pairs_u32_double_buffer(
        Workspace& saved,
        int64_t n_items,
        uint32_t end_bit,
        uint32_t* keys_in,
        int32_t* vals_in,
        uint32_t* keys_alt,
        int32_t* vals_alt,
        uint32_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream = nullptr);

    void radix_sort_pairs_u16_double_buffer(
        Workspace& saved,
        int64_t n_items,
        uint32_t end_bit,
        uint16_t* keys_in,
        int32_t* vals_in,
        uint16_t* keys_alt,
        int32_t* vals_alt,
        uint16_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream = nullptr);

    // Tile starts of n_keys >= 1 sorted tile keys: offsets[0 .. n_tiles].
    template <typename KeyT>
    void launch_intersect_offset_kernel(
        const KeyT* tile_keys,
        uint32_t n_keys,
        uint32_t n_tiles,
        int32_t* offsets,
        cudaStream_t stream = nullptr);

} // namespace gsplat_lfs
