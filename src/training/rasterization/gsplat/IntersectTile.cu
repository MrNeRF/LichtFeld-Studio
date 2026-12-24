/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cmath>
#include <cooperative_groups.h>
#include <cstdio>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/transform_iterator.h>

#include "Common.h"
#include "Intersect.h"
#include "Utils.cuh"
#include "core/cuda/radix_sort.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    namespace {
        constexpr uint32_t kIntersectThreads = 256u;

        struct IntersectBlockCountsAdd {
            __host__ __device__ __forceinline__ IntersectBlockCounts operator()(
                const IntersectBlockCounts& a, const IntersectBlockCounts& b) const {
                return IntersectBlockCounts{a.isects + b.isects, a.vis + b.vis, 0u};
            }
        };

        struct CastInt32ToInt64Op {
            __host__ __device__ __forceinline__ int64_t operator()(const int32_t x) const {
                return static_cast<int64_t>(x);
            }
        };

        struct GatherTilesPerGaussOp {
            const int32_t* tiles_per_gauss;
            __host__ __device__ __forceinline__ int64_t operator()(const int32_t id) const {
                return static_cast<int64_t>(tiles_per_gauss[id]);
            }
        };

        inline __device__ void slab_row_x_range(
            const vec3& slab,
            const uint32_t row,
            const uint32_t tile_size,
            uint32_t& x_begin,
            uint32_t& x_end) {
            if (x_begin >= x_end)
                return;
            const float ts = static_cast<float>(tile_size);
            const float h = 0.5f * static_cast<float>(tile_size - 1);
            const float margin = 1.0001f + fabsf(slab.x) * h + fabsf(slab.y) * h;
            const float cy = (static_cast<float>(row) + 0.5f) * ts;
            const float base = slab.y * cy - slab.z;
            const float ax = slab.x * ts;
            if (!isfinite(margin) || !isfinite(base) || !isfinite(ax))
                return;
            if (fabsf(ax) > 1e-12f) {
                const float a = (-margin - base) / ax - 0.5f;
                const float b = (margin - base) / ax - 0.5f;
                if (isnan(a) || isnan(b))
                    return;
                const float j_lo = fminf(a, b);
                const float j_hi = fmaxf(a, b);
                const float xb_f = static_cast<float>(x_begin);
                const float xe_m1_f = static_cast<float>(x_end - 1u);
                if (!(j_hi >= xb_f) || !(j_lo <= xe_m1_f)) {
                    x_begin = x_end;
                    return;
                }
                const float lo_c = ceilf(fminf(fmaxf(j_lo, xb_f), xe_m1_f));
                const float hi_c = floorf(fminf(fmaxf(j_hi, xb_f), xe_m1_f));
                if (!(lo_c <= hi_c)) {
                    x_begin = x_end;
                    return;
                }
                x_begin = static_cast<uint32_t>(lo_c);
                x_end = static_cast<uint32_t>(hi_c) + 1u;
            } else if (fabsf(base) > margin) {
                x_begin = x_end;
            }
        }

        // Shared tile-bounds + slab eligibility helper so Pass 1 count and Pass 2 emit
        // produce identical tile intervals for every Gaussian.
        template <bool kBatched>
        inline __device__ bool compute_gauss_tile_box(
            const uint32_t idx,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
            const float* __restrict__ slabs,
            const uint32_t tile_size,
            const uint32_t tile_width,
            const uint32_t tile_height,
            const TileRange tiles,
            uint2& tile_min,
            uint2& tile_max,
            vec3& slab,
            bool& use_slab) {
            const float radius_x = static_cast<float>(radii[idx * 2u]);
            const float radius_y = static_cast<float>(radii[idx * 2u + 1u]);
            if (radius_x <= 0.0f || radius_y <= 0.0f) {
                return false;
            }

            const vec2 mean2d = glm::make_vec2(means2d + 2u * idx);
            if (!isfinite(mean2d.x) || !isfinite(mean2d.y)) {
                return false;
            }

            const float inv_tile_size = 1.0f / static_cast<float>(tile_size);
            const float tile_radius_x = radius_x * inv_tile_size;
            const float tile_radius_y = radius_y * inv_tile_size;
            const float tile_x = mean2d.x * inv_tile_size;
            const float tile_y = mean2d.y * inv_tile_size;

            const float tw_f = static_cast<float>(tile_width);
            const float th_f = static_cast<float>(tile_height);
            tile_min.x = static_cast<uint32_t>(fminf(fmaxf(floorf(tile_x - tile_radius_x), 0.0f), tw_f));
            tile_min.y = static_cast<uint32_t>(fminf(fmaxf(floorf(tile_y - tile_radius_y), 0.0f), th_f));
            tile_max.x = static_cast<uint32_t>(fminf(fmaxf(ceilf(tile_x + tile_radius_x), 0.0f), tw_f));
            tile_max.y = static_cast<uint32_t>(fminf(fmaxf(ceilf(tile_y + tile_radius_y), 0.0f), th_f));

            // Decide slab eligibility from the full-frame rectangle before batch Y-clipping so
            // batched and unbatched intersections emit identical candidate lists per tile.
            const bool multi_tile_box = (tile_max.y > tile_min.y + 1u && tile_max.x > tile_min.x + 1u);

            if constexpr (kBatched) {
                tile_min.y = max(tile_min.y, tiles.begin / tile_width);
                tile_max.y = min(tile_max.y, (tiles.end - 1u) / tile_width + 1u);
            }

            slab = vec3(0.0f);
            use_slab = false;
            if (slabs != nullptr && multi_tile_box) {
                slab = vec3(slabs[idx * 3u], slabs[idx * 3u + 1u], slabs[idx * 3u + 2u]);
                use_slab = isfinite(slab.x) && isfinite(slab.y) && isfinite(slab.z) &&
                           (slab.x != 0.0f || slab.y != 0.0f);
            }
            return true;
        }

        template <bool kBatched>
        __global__ __launch_bounds__(kIntersectThreads, 4) void intersect_tile_count_blocks_kernel(
            const uint32_t n_elements,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
            const float* __restrict__ slabs,
            const uint32_t tile_size,
            const uint32_t tile_width,
            const uint32_t tile_height,
            int32_t* __restrict__ tiles_per_gauss,
            IntersectBlockCounts* __restrict__ block_counts,
            const TileRange tiles) {
            const uint32_t idx = blockIdx.x * kIntersectThreads + threadIdx.x;
            int32_t count = 0;

            if (idx < n_elements) {
                uint2 tile_min, tile_max;
                vec3 slab;
                bool use_slab = false;
                if (compute_gauss_tile_box<kBatched>(
                        idx, means2d, radii, slabs, tile_size, tile_width, tile_height,
                        tiles, tile_min, tile_max, slab, use_slab)) {
                    if (!use_slab) {
                        if constexpr (!kBatched) {
                            count = static_cast<int32_t>(
                                (tile_max.y - tile_min.y) * (tile_max.x - tile_min.x));
                        } else if (tile_max.y > tile_min.y && tile_max.x > tile_min.x) {
                            int64_t c = static_cast<int64_t>(tile_max.y - tile_min.y) *
                                        static_cast<int64_t>(tile_max.x - tile_min.x);
                            if (tile_min.y == tiles.begin / tile_width) {
                                c -= min(tile_max.x - tile_min.x,
                                         max(tiles.begin % tile_width, tile_min.x) - tile_min.x);
                            }
                            if (tile_max.y == (tiles.end - 1u) / tile_width + 1u) {
                                c -= tile_max.x -
                                     min(tile_max.x,
                                         max((tiles.end - 1u) % tile_width + 1u, tile_min.x));
                            }
                            count = static_cast<int32_t>(c);
                        }
                    } else {
                        int64_t c = 0;
                        for (uint32_t i = tile_min.y; i < tile_max.y; ++i) {
                            uint32_t x_begin = tile_min.x;
                            uint32_t x_end = tile_max.x;
                            if constexpr (kBatched) {
                                if (i == tiles.begin / tile_width)
                                    x_begin = max(x_begin, tiles.begin % tile_width);
                                if (i == (tiles.end - 1u) / tile_width)
                                    x_end = min(x_end, (tiles.end - 1u) % tile_width + 1u);
                            }
                            slab_row_x_range(slab, i, tile_size, x_begin, x_end);
                            if (x_end > x_begin)
                                c += static_cast<int64_t>(x_end - x_begin);
                        }
                        count = static_cast<int32_t>(c);
                    }
                }
                tiles_per_gauss[idx] = count;
            }

            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp_id = threadIdx.x >> 5u;
            int64_t w_isects = static_cast<int64_t>(count);
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                w_isects += __shfl_down_sync(0xFFFFFFFFu, w_isects, offset);
            }
            const uint32_t w_vis = __popc(__ballot_sync(0xFFFFFFFFu, count > 0));

            __shared__ int64_t s_isects[kIntersectThreads / 32u];
            __shared__ uint32_t s_vis[kIntersectThreads / 32u];
            if (lane == 0u) {
                s_isects[warp_id] = w_isects;
                s_vis[warp_id] = w_vis;
            }
            __syncthreads();

            if (threadIdx.x == 0u) {
                int64_t total_isects = 0;
                uint32_t total_vis = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < kIntersectThreads / 32u; ++w) {
                    total_isects += s_isects[w];
                    total_vis += s_vis[w];
                }
                block_counts[blockIdx.x] = IntersectBlockCounts{total_isects, total_vis, 0u};
            }
        }

        __global__ __launch_bounds__(kIntersectThreads, 4) void collect_visible_depth_keys_kernel(
            const int32_t* __restrict__ tiles_per_gauss,
            const float* __restrict__ depths,
            const IntersectBlockCounts* __restrict__ scanned_block_counts,
            const uint32_t n_elements,
            uint32_t* __restrict__ out_depth_keys,
            int32_t* __restrict__ out_prim_ids) {
            const uint32_t block_end = scanned_block_counts[blockIdx.x].vis;
            const uint32_t block_begin =
                (blockIdx.x == 0u) ? 0u : scanned_block_counts[blockIdx.x - 1u].vis;
            if (block_end == block_begin) {
                return;
            }

            const uint32_t idx = blockIdx.x * kIntersectThreads + threadIdx.x;
            const bool vis = (idx < n_elements) && (tiles_per_gauss[idx] > 0);
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp_id = threadIdx.x >> 5u;

            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, vis);
            const uint32_t lane_off = __popc(mask & ((1u << lane) - 1u));

            __shared__ uint32_t s_warp_off[kIntersectThreads / 32u];
            if (lane == 0u) {
                s_warp_off[warp_id] = __popc(mask);
            }
            __syncthreads();

            if (threadIdx.x == 0u) {
                uint32_t acc = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < kIntersectThreads / 32u; ++w) {
                    const uint32_t c = s_warp_off[w];
                    s_warp_off[w] = acc;
                    acc += c;
                }
            }
            __syncthreads();

            if (vis) {
                const uint32_t dst = block_begin + s_warp_off[warp_id] + lane_off;
                out_depth_keys[dst] = __float_as_uint(depths[idx]);
                out_prim_ids[dst] = static_cast<int32_t>(idx);
            }
        }

        template <typename KeyT, bool kBatched, bool kSingleCam>
        __global__ __launch_bounds__(kIntersectThreads, 4) void intersect_tile_emit_kernel(
            const bool packed,
            const uint32_t N,
            const uint32_t n_vis,
            const int64_t* __restrict__ camera_ids,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
            const float* __restrict__ slabs,
            const int32_t* __restrict__ sorted_vis_ids,
            const int64_t* __restrict__ cum_tiles_sorted,
            const uint32_t tile_size,
            const uint32_t tile_width,
            const uint32_t tile_height,
            const uint32_t tile_n_bits,
            KeyT* __restrict__ tile_keys,
            int32_t* __restrict__ flatten_ids,
            const int64_t max_isects,
            const TileRange tiles) {
            const uint32_t k = blockIdx.x * kIntersectThreads + threadIdx.x;
            if (k >= n_vis) {
                return;
            }
            const uint32_t idx = static_cast<uint32_t>(sorted_vis_ids[k]);
            uint2 tile_min, tile_max;
            vec3 slab;
            bool use_slab = false;
            if (!compute_gauss_tile_box<kBatched>(
                    idx, means2d, radii, slabs, tile_size, tile_width, tile_height,
                    tiles, tile_min, tile_max, slab, use_slab)) {
                return;
            }

            uint32_t cid_enc = 0u;
            if constexpr (!kSingleCam) {
                const uint32_t cid = packed ? static_cast<uint32_t>(camera_ids[idx]) : (idx / N);
                cid_enc = cid << tile_n_bits;
            }

            int64_t cur_idx = (k == 0u) ? 0 : cum_tiles_sorted[k - 1u];
            for (uint32_t i = tile_min.y; i < tile_max.y; ++i) {
                uint32_t x_begin = tile_min.x;
                uint32_t x_end = tile_max.x;
                if constexpr (kBatched) {
                    if (i == tiles.begin / tile_width)
                        x_begin = max(x_begin, tiles.begin % tile_width);
                    if (i == (tiles.end - 1u) / tile_width)
                        x_end = min(x_end, (tiles.end - 1u) % tile_width + 1u);
                }
                if (use_slab) {
                    slab_row_x_range(slab, i, tile_size, x_begin, x_end);
                }
                const uint32_t row_base = cid_enc | (i * tile_width);
                for (uint32_t j = x_begin; j < x_end; ++j) {
                    if (max_isects >= 0 && cur_idx >= max_isects) {
                        return;
                    }
                    tile_keys[cur_idx] = static_cast<KeyT>(row_base + j);
                    flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                    ++cur_idx;
                }
            }
        }

        template <bool kBatched>
        __global__ __launch_bounds__(kIntersectThreads, 4) void intersect_tile_emit_unsorted_u32_kernel(
            const bool packed,
            const uint32_t C,
            const uint32_t N,
            const uint32_t n_elements,
            const int64_t* __restrict__ camera_ids,
            const float* __restrict__ means2d,
            const int32_t* __restrict__ radii,
            const float* __restrict__ slabs,
            const int64_t* __restrict__ cum_tiles_per_gauss,
            const uint32_t tile_size,
            const uint32_t tile_width,
            const uint32_t tile_height,
            const uint32_t tile_n_bits,
            uint32_t* __restrict__ tile_keys,
            int32_t* __restrict__ flatten_ids,
            const int64_t max_isects,
            const TileRange tiles) {
            const uint32_t idx = blockIdx.x * kIntersectThreads + threadIdx.x;
            if (idx >= n_elements) {
                return;
            }
            uint2 tile_min, tile_max;
            vec3 slab;
            bool use_slab = false;
            if (!compute_gauss_tile_box<kBatched>(
                    idx, means2d, radii, slabs, tile_size, tile_width, tile_height,
                    tiles, tile_min, tile_max, slab, use_slab)) {
                return;
            }

            const uint32_t cid =
                (C == 1u) ? 0u : (packed ? static_cast<uint32_t>(camera_ids[idx]) : (idx / N));
            const uint32_t cid_enc = cid << tile_n_bits;

            int64_t cur_idx = (idx == 0u) ? 0 : cum_tiles_per_gauss[idx - 1u];
            for (uint32_t i = tile_min.y; i < tile_max.y; ++i) {
                uint32_t x_begin = tile_min.x;
                uint32_t x_end = tile_max.x;
                if constexpr (kBatched) {
                    if (i == tiles.begin / tile_width)
                        x_begin = max(x_begin, tiles.begin % tile_width);
                    if (i == (tiles.end - 1u) / tile_width)
                        x_end = min(x_end, (tiles.end - 1u) % tile_width + 1u);
                }
                if (use_slab) {
                    slab_row_x_range(slab, i, tile_size, x_begin, x_end);
                }
                const uint32_t row_base = cid_enc | (i * tile_width);
                for (uint32_t j = x_begin; j < x_end; ++j) {
                    if (max_isects >= 0 && cur_idx >= max_isects) {
                        return;
                    }
                    tile_keys[cur_idx] = row_base + j;
                    flatten_ids[cur_idx] = static_cast<int32_t>(idx);
                    ++cur_idx;
                }
            }
        }

        template <typename KeyT, bool kSingleCam>
        __global__ __launch_bounds__(kIntersectThreads, 4) void intersect_offset_small_kernel(
            const uint32_t n_keys,
            const KeyT* __restrict__ tile_keys,
            const uint32_t C,
            const uint32_t n_tiles,
            const uint32_t tile_n_bits,
            int32_t* __restrict__ offsets) {
            const uint32_t idx = blockIdx.x * kIntersectThreads + threadIdx.x;
            if (idx >= n_keys) {
                return;
            }

            const int64_t n_slots = static_cast<int64_t>(C) * static_cast<int64_t>(n_tiles);
            const uint32_t key_curr = static_cast<uint32_t>(tile_keys[idx]);
            auto decode_slot = [&](const uint32_t key) -> int64_t {
                if constexpr (kSingleCam) {
                    return min(static_cast<int64_t>(key), n_slots);
                } else {
                    const uint32_t tile_mask = (tile_n_bits >= 32u) ? 0xFFFFFFFFu : ((1u << tile_n_bits) - 1u);
                    const uint32_t cid = key >> tile_n_bits;
                    const uint32_t tid = key & tile_mask;
                    if (cid >= C || tid >= n_tiles) {
                        return n_slots;
                    }
                    return static_cast<int64_t>(cid) * static_cast<int64_t>(n_tiles) +
                           static_cast<int64_t>(tid);
                }
            };

            auto fill_range = [&](int64_t begin, int64_t end, const int32_t value) {
                if (begin < 0)
                    begin = 0;
                if (end > n_slots)
                    end = n_slots;
                for (int64_t i = begin; i <= end; ++i) {
                    offsets[i] = value;
                }
            };

            if (idx > 0u) {
                const uint32_t key_prev = static_cast<uint32_t>(tile_keys[idx - 1u]);
                if (key_prev == key_curr && idx != n_keys - 1u) {
                    return;
                }
                const int64_t id_curr = decode_slot(key_curr);
                if (key_prev != key_curr) {
                    const int64_t id_prev = decode_slot(key_prev);
                    fill_range(id_prev + 1, id_curr, static_cast<int32_t>(idx));
                }
                if (idx == n_keys - 1u) {
                    fill_range(id_curr + 1, n_slots, static_cast<int32_t>(n_keys));
                }
                return;
            }

            // idx == 0
            const int64_t id_curr = decode_slot(key_curr);
            fill_range(0, id_curr, 0);
            if (n_keys == 1u) {
                fill_range(id_curr + 1, n_slots, 1);
            }
        }

        template <typename KeyT>
        __global__ __launch_bounds__(kIntersectThreads, 4) void pack_isect_ids64_kernel(
            const KeyT* __restrict__ tile_keys,
            const int32_t* __restrict__ flatten_ids,
            const float* __restrict__ depths,
            const uint32_t n_keys,
            int64_t* __restrict__ isect_ids64) {
            const uint32_t idx = blockIdx.x * kIntersectThreads + threadIdx.x;
            if (idx >= n_keys) {
                return;
            }
            const int32_t gid = flatten_ids[idx];
            const uint32_t depth_bits = __float_as_uint(depths[gid]);
            isect_ids64[idx] = (static_cast<int64_t>(static_cast<uint32_t>(tile_keys[idx])) << 32) |
                               static_cast<int64_t>(depth_bits);
        }

        template <typename KeyT>
        void radix_sort_pairs_typed_double_buffer(
            const int64_t n_items,
            const uint32_t end_bit,
            KeyT* keys_in,
            int32_t* vals_in,
            KeyT* keys_alt,
            int32_t* vals_alt,
            KeyT** keys_out,
            int32_t** vals_out,
            size_t& cub_ws_bytes,
            int64_t& cub_n,
            uint32_t& cub_end_bit,
            cudaStream_t stream) {
            if (n_items <= 0) {
                if (keys_out)
                    *keys_out = keys_in;
                if (vals_out)
                    *vals_out = vals_in;
                return;
            }

            const uint32_t clamped_end_bit =
                end_bit == 0u ? 1u : (end_bit > static_cast<uint32_t>(sizeof(KeyT) * 8u) ? static_cast<uint32_t>(sizeof(KeyT) * 8u) : end_bit);
            if (n_items != cub_n || clamped_end_bit != cub_end_bit || cub_ws_bytes == 0) {
                cub::DoubleBuffer<KeyT> query_keys(keys_in, keys_alt);
                cub::DoubleBuffer<int32_t> query_vals(vals_in, vals_alt);
                size_t ws = 0;
                LFS_CUDA_CHECK_MSG(
                    lfs::core::cuda::DeviceRadixSort::SortPairs(
                        nullptr, ws, query_keys, query_vals, n_items,
                        0, static_cast<int>(clamped_end_bit), stream),
                    "cub::DeviceRadixSort::SortPairs workspace query");
                LFS_ASSERT_MSG(ws > 0,
                               "gsplat CUB radix sort returned an empty workspace");
                cub_ws_bytes = ws;
                cub_n = n_items;
                cub_end_bit = clamped_end_bit;
            }

            cub::DoubleBuffer<KeyT> d_keys(keys_in, keys_alt);
            cub::DoubleBuffer<int32_t> d_values(vals_in, vals_alt);
            void* const workspace = ensure_gsplat_cub_workspace(cub_ws_bytes, stream);
            size_t storage_bytes = cub_ws_bytes;
            LFS_CUDA_CHECK_MSG(
                lfs::core::cuda::DeviceRadixSort::SortPairs(
                    workspace, storage_bytes, d_keys, d_values, n_items,
                    0, static_cast<int>(clamped_end_bit), stream),
                "cub::DeviceRadixSort::SortPairs");
            if (keys_out)
                *keys_out = d_keys.Current();
            if (vals_out)
                *vals_out = d_values.Current();
        }
    } // namespace

    void launch_intersect_tile_count_blocks_kernel(
        const float* means2d,
        const int32_t* radii,
        const uint32_t C,
        const uint32_t N,
        const uint32_t nnz,
        const bool packed,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        int32_t* tiles_per_gauss,
        IntersectBlockCounts* block_counts,
        cudaStream_t stream,
        const TileRange tiles,
        const float* slabs) {
        const uint32_t n_elements = packed ? nnz : (C * N);
        if (n_elements == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_elements + kIntersectThreads - 1u) / kIntersectThreads);
        auto launch = [&]<bool kBatched>() {
            intersect_tile_count_blocks_kernel<kBatched><<<grid, threads, 0, stream>>>(
                n_elements, means2d, radii, slabs, tile_size, tile_width, tile_height,
                tiles_per_gauss, block_counts, tiles);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_tile_count_blocks");
        };
        if (tiles.end == UINT32_MAX)
            launch.template operator()<false>();
        else
            launch.template operator()<true>();
    }

    void scan_intersect_block_counts_gpu(
        IntersectBlockCounts* block_counts,
        const uint32_t n_blocks,
        cudaStream_t stream) {
        if (n_blocks <= 1u) {
            return;
        }
        run_cub_operation(
            "cub::DeviceScan::InclusiveScan(block_counts)", stream,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceScan::InclusiveScan(
                    workspace, workspace_bytes, block_counts, block_counts,
                    IntersectBlockCountsAdd{}, n_blocks, stream);
            });
    }

    void launch_collect_visible_depth_keys_kernel(
        const int32_t* tiles_per_gauss,
        const float* depths,
        const IntersectBlockCounts* scanned_block_counts,
        const uint32_t n_elements,
        uint32_t* out_depth_keys,
        int32_t* out_prim_ids,
        cudaStream_t stream) {
        if (n_elements == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_elements + kIntersectThreads - 1u) / kIntersectThreads);
        collect_visible_depth_keys_kernel<<<grid, threads, 0, stream>>>(
            tiles_per_gauss, depths, scanned_block_counts, n_elements,
            out_depth_keys, out_prim_ids);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.collect_visible_depth_keys");
    }

    void compute_gathered_cumsum_gpu(
        const int32_t* tiles_per_gauss,
        const int32_t* sorted_vis_ids,
        int64_t* output,
        const uint32_t n_vis,
        cudaStream_t stream) {
        if (n_vis == 0u) {
            return;
        }
        auto gather_iter =
            thrust::make_transform_iterator(sorted_vis_ids, GatherTilesPerGaussOp{tiles_per_gauss});
        run_cub_operation(
            "cub::DeviceScan::InclusiveSum(gathered_tiles)", stream,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceScan::InclusiveSum(
                    workspace, workspace_bytes, gather_iter, output, n_vis, stream);
            });
    }

    void launch_intersect_tile_emit_u16_kernel(
        const float* means2d,
        const int32_t* radii,
        const int32_t* sorted_vis_ids,
        const int64_t* cum_tiles_sorted,
        const uint32_t n_vis,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        uint16_t* tile_keys,
        int32_t* flatten_ids,
        const int64_t max_isects,
        cudaStream_t stream,
        const TileRange tiles,
        const float* slabs) {
        if (n_vis == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_vis + kIntersectThreads - 1u) / kIntersectThreads);
        auto launch = [&]<bool kBatched>() {
            intersect_tile_emit_kernel<uint16_t, kBatched, true><<<grid, threads, 0, stream>>>(
                false, 0u, n_vis, nullptr, means2d, radii, slabs,
                sorted_vis_ids, cum_tiles_sorted,
                tile_size, tile_width, tile_height, 0u,
                tile_keys, flatten_ids, max_isects, tiles);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_tile_emit_u16");
        };
        if (tiles.end == UINT32_MAX)
            launch.template operator()<false>();
        else
            launch.template operator()<true>();
    }

    void launch_intersect_tile_emit_u32_kernel(
        const float* means2d,
        const int32_t* radii,
        const int64_t* camera_ids,
        const int32_t* sorted_vis_ids,
        const int64_t* cum_tiles_sorted,
        const uint32_t C,
        const uint32_t N,
        const uint32_t n_vis,
        const bool packed,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const uint32_t tile_n_bits,
        uint32_t* tile_keys,
        int32_t* flatten_ids,
        const int64_t max_isects,
        cudaStream_t stream,
        const TileRange tiles,
        const float* slabs) {
        if (n_vis == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_vis + kIntersectThreads - 1u) / kIntersectThreads);
        auto launch = [&]<bool kBatched, bool kSingleCam>() {
            intersect_tile_emit_kernel<uint32_t, kBatched, kSingleCam><<<grid, threads, 0, stream>>>(
                packed, N, n_vis, camera_ids, means2d, radii, slabs,
                sorted_vis_ids, cum_tiles_sorted,
                tile_size, tile_width, tile_height, tile_n_bits,
                tile_keys, flatten_ids, max_isects, tiles);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_tile_emit_u32");
        };
        if (tiles.end == UINT32_MAX) {
            if (C == 1u)
                launch.template operator()<false, true>();
            else
                launch.template operator()<false, false>();
        } else {
            if (C == 1u)
                launch.template operator()<true, true>();
            else
                launch.template operator()<true, false>();
        }
    }

    void launch_intersect_tile_emit_unsorted_u32_kernel(
        const float* means2d,
        const int32_t* radii,
        const int64_t* camera_ids,
        const int64_t* cum_tiles_per_gauss,
        const uint32_t C,
        const uint32_t N,
        const uint32_t nnz,
        const bool packed,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const uint32_t tile_n_bits,
        uint32_t* tile_keys,
        int32_t* flatten_ids,
        const int64_t max_isects,
        cudaStream_t stream,
        const TileRange tiles,
        const float* slabs) {
        const uint32_t n_elements = packed ? nnz : (C * N);
        if (n_elements == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_elements + kIntersectThreads - 1u) / kIntersectThreads);
        auto launch = [&]<bool kBatched>() {
            intersect_tile_emit_unsorted_u32_kernel<kBatched><<<grid, threads, 0, stream>>>(
                packed, C, N, n_elements, camera_ids, means2d, radii, slabs,
                cum_tiles_per_gauss, tile_size, tile_width, tile_height, tile_n_bits,
                tile_keys, flatten_ids, max_isects, tiles);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_tile_emit_unsorted_u32");
        };
        if (tiles.end == UINT32_MAX)
            launch.template operator()<false>();
        else
            launch.template operator()<true>();
    }

    void radix_sort_pairs_u32_double_buffer(
        const int64_t n_items,
        const uint32_t end_bit,
        uint32_t* keys_in,
        int32_t* vals_in,
        uint32_t* keys_alt,
        int32_t* vals_alt,
        uint32_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream) {
        radix_sort_pairs_typed_double_buffer<uint32_t>(
            n_items, end_bit, keys_in, vals_in, keys_alt, vals_alt,
            keys_out, vals_out, cub_ws_bytes, cub_n, cub_end_bit, stream);
    }

    void radix_sort_pairs_u16_double_buffer(
        const int64_t n_items,
        const uint32_t end_bit,
        uint16_t* keys_in,
        int32_t* vals_in,
        uint16_t* keys_alt,
        int32_t* vals_alt,
        uint16_t** keys_out,
        int32_t** vals_out,
        size_t& cub_ws_bytes,
        int64_t& cub_n,
        uint32_t& cub_end_bit,
        cudaStream_t stream) {
        radix_sort_pairs_typed_double_buffer<uint16_t>(
            n_items, end_bit, keys_in, vals_in, keys_alt, vals_alt,
            keys_out, vals_out, cub_ws_bytes, cub_n, cub_end_bit, stream);
    }

    void launch_intersect_offset_u16_kernel(
        const uint16_t* tile_keys,
        const uint32_t n_keys,
        const uint32_t tile_width,
        const uint32_t tile_height,
        int32_t* offsets,
        cudaStream_t stream) {
        const uint32_t n_tiles = tile_width * tile_height;
        const size_t offset_count = static_cast<size_t>(n_tiles) + 1u;
        if (n_keys == 0u) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(offsets, 0, offset_count * sizeof(int32_t), stream),
                "gsplat empty intersection-offset kernel output");
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_keys + kIntersectThreads - 1u) / kIntersectThreads);
        intersect_offset_small_kernel<uint16_t, true><<<grid, threads, 0, stream>>>(
            n_keys, tile_keys, 1u, n_tiles, 0u, offsets);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_offset_u16");
    }

    void launch_intersect_offset_u32_kernel(
        const uint32_t* tile_keys,
        const uint32_t n_keys,
        const uint32_t C,
        const uint32_t tile_width,
        const uint32_t tile_height,
        int32_t* offsets,
        cudaStream_t stream) {
        const uint32_t n_tiles = tile_width * tile_height;
        const size_t offset_count =
            static_cast<size_t>(C) * static_cast<size_t>(n_tiles) + 1u;
        if (n_keys == 0u) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(offsets, 0, offset_count * sizeof(int32_t), stream),
                "gsplat empty intersection-offset kernel output");
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_keys + kIntersectThreads - 1u) / kIntersectThreads);
        const uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1u;
        if (C == 1u) {
            intersect_offset_small_kernel<uint32_t, true><<<grid, threads, 0, stream>>>(
                n_keys, tile_keys, 1u, n_tiles, tile_n_bits, offsets);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_offset_u32");
        } else {
            intersect_offset_small_kernel<uint32_t, false><<<grid, threads, 0, stream>>>(
                n_keys, tile_keys, C, n_tiles, tile_n_bits, offsets);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_offset_u32");
        }
    }

    void launch_pack_isect_ids64_u16_kernel(
        const uint16_t* tile_keys,
        const int32_t* flatten_ids,
        const float* depths,
        const uint32_t n_keys,
        int64_t* isect_ids64,
        cudaStream_t stream) {
        if (n_keys == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_keys + kIntersectThreads - 1u) / kIntersectThreads);
        pack_isect_ids64_kernel<uint16_t><<<grid, threads, 0, stream>>>(
            tile_keys, flatten_ids, depths, n_keys, isect_ids64);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pack_isect_ids64_u16");
    }

    void launch_pack_isect_ids64_u32_kernel(
        const uint32_t* tile_keys,
        const int32_t* flatten_ids,
        const float* depths,
        const uint32_t n_keys,
        int64_t* isect_ids64,
        cudaStream_t stream) {
        if (n_keys == 0u) {
            return;
        }
        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_keys + kIntersectThreads - 1u) / kIntersectThreads);
        pack_isect_ids64_kernel<uint32_t><<<grid, threads, 0, stream>>>(
            tile_keys, flatten_ids, depths, n_keys, isect_ids64);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pack_isect_ids64_u32");
    }

    __global__ __launch_bounds__(kIntersectThreads, 4) void intersect_offset_kernel(
        const uint32_t n_keys,
        const int64_t* __restrict__ isect_ids,
        const uint32_t C,
        const uint32_t n_tiles,
        const uint32_t tile_n_bits,
        int32_t* __restrict__ offsets) {
        const uint32_t idx = blockIdx.x * kIntersectThreads + threadIdx.x;
        if (idx >= n_keys)
            return;

        const int64_t tile_mask = (1LL << tile_n_bits) - 1;
        const int64_t isect_id_curr = isect_ids[idx] >> 32;
        const int64_t cid_curr = isect_id_curr >> tile_n_bits;
        const int64_t tid_curr = isect_id_curr & tile_mask;
        const bool sentinel =
            tid_curr >= static_cast<int64_t>(n_tiles) ||
            cid_curr >= static_cast<int64_t>(C);
        const int64_t n_slots = static_cast<int64_t>(C) * static_cast<int64_t>(n_tiles);
        const int64_t id_curr = sentinel ? n_slots
                                         : cid_curr * static_cast<int64_t>(n_tiles) + tid_curr;

        auto fill_range = [&](int64_t begin, int64_t end, int32_t value) {
            if (begin < 0) {
                begin = 0;
            }
            if (end > n_slots) {
                end = n_slots;
            }
            for (int64_t i = begin; i <= end; ++i) {
                offsets[i] = value;
            }
        };

        if (idx == 0) {
            fill_range(0, id_curr, 0);
        }
        if (idx == n_keys - 1 && !sentinel) {
            fill_range(id_curr + 1, n_slots, static_cast<int32_t>(n_keys));
        }

        if (idx > 0) {
            const int64_t isect_id_prev = isect_ids[idx - 1] >> 32;
            if (isect_id_prev == isect_id_curr)
                return;

            const int64_t cid_prev = isect_id_prev >> tile_n_bits;
            const int64_t tid_prev = isect_id_prev & tile_mask;
            const bool prev_sentinel =
                tid_prev >= static_cast<int64_t>(n_tiles) ||
                cid_prev >= static_cast<int64_t>(C);
            const int64_t id_prev = prev_sentinel
                                        ? n_slots
                                        : cid_prev * static_cast<int64_t>(n_tiles) + tid_prev;
            fill_range(id_prev + 1, id_curr, static_cast<int32_t>(idx));
        }
    }

    void launch_intersect_offset_kernel(
        const int64_t* isect_ids,
        const uint32_t n_keys,
        const uint32_t C,
        const uint32_t tile_width,
        const uint32_t tile_height,
        int32_t* offsets,
        cudaStream_t stream) {
        const uint32_t n_tiles = tile_width * tile_height;
        const size_t offset_count =
            static_cast<size_t>(C) * static_cast<size_t>(n_tiles) + 1u;
        if (n_keys == 0) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(offsets, 0, offset_count * sizeof(int32_t), stream),
                "gsplat empty intersection-offset kernel output");
            return;
        }

        const dim3 threads(kIntersectThreads);
        const dim3 grid((n_keys + kIntersectThreads - 1u) / kIntersectThreads);
        const uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1u;

        intersect_offset_kernel<<<grid, threads, 0, stream>>>(
            n_keys, isect_ids, C, n_tiles, tile_n_bits, offsets);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.intersect_offset");
    }

    void compute_cumsum_gpu(
        const int32_t* input,
        int64_t* output,
        const uint32_t n_elements,
        cudaStream_t stream) {
        if (n_elements == 0) {
            return;
        }

        auto cast_iter = thrust::make_transform_iterator(input, CastInt32ToInt64Op{});

        run_cub_operation(
            "cub::DeviceScan::InclusiveSum", stream,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceScan::InclusiveSum(
                    workspace, workspace_bytes, cast_iter, output, n_elements, stream);
            });
    }

} // namespace gsplat_lfs
