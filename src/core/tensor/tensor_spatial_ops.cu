/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "core/tensor_spatial_ops_cuda.hpp"
#include "internal/cub_workspace.hpp"
#include "internal/memory_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>
#include <thrust/iterator/counting_iterator.h>

namespace lfs::core::tensor_ops {

    namespace {

        constexpr uint64_t kEmptyVoxelKey = ~0ULL;
        constexpr float kVoxelCoordLimit = 1000000.0f;

        __device__ __forceinline__ uint64_t pack_voxel_key(int64_t ix, int64_t iy, int64_t iz) {
            constexpr int64_t kBias = 1LL << 20;
            constexpr uint64_t kMask = (1ULL << 21) - 1ULL;
            const uint64_t ux = static_cast<uint64_t>(ix + kBias) & kMask;
            const uint64_t uy = static_cast<uint64_t>(iy + kBias) & kMask;
            const uint64_t uz = static_cast<uint64_t>(iz + kBias) & kMask;
            return (ux << 42) | (uy << 21) | uz;
        }

        __device__ __forceinline__ uint64_t hash_voxel_key(uint64_t key) {
            key ^= key >> 33;
            key *= 0xff51afd7ed558ccdULL;
            key ^= key >> 33;
            key *= 0xc4ceb9fe1a85ec53ULL;
            key ^= key >> 33;
            return key;
        }

        // ---- Sampled XYZ Bounds ----

        struct SampledBoundsSummaryDevice {
            float min_xyz[3];
            float max_xyz[3];
            float q_low_xyz[3];
            float q_high_xyz[3];
            uint32_t valid_count;
        };

        __global__ void extract_strided_xyz_kernel(
            const float* __restrict__ xyz,
            const size_t n,
            const size_t step,
            const size_t sample_count,
            float* __restrict__ out_x,
            float* __restrict__ out_y,
            float* __restrict__ out_z,
            uint8_t* __restrict__ out_valid) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 s < sample_count; s += stride) {
                const size_t idx = s * step;
                if (idx >= n) {
                    out_valid[s] = 0;
                    continue;
                }
                const float x = xyz[idx * 3 + 0];
                const float y = xyz[idx * 3 + 1];
                const float z = xyz[idx * 3 + 2];
                const bool ok = isfinite(x) && isfinite(y) && isfinite(z);
                out_x[s] = x;
                out_y[s] = y;
                out_z[s] = z;
                out_valid[s] = ok ? uint8_t{1} : uint8_t{0};
            }
        }

        __global__ void summarize_sorted_xyz_kernel(
            const float* __restrict__ sx,
            const float* __restrict__ sy,
            const float* __restrict__ sz,
            const int32_t* __restrict__ d_valid_count,
            const float low_q,
            const float high_q,
            SampledBoundsSummaryDevice* __restrict__ out) {
            if (threadIdx.x != 0 || blockIdx.x != 0) {
                return;
            }
            const int32_t count = *d_valid_count;
            out->valid_count = count > 0 ? static_cast<uint32_t>(count) : 0u;
            if (count <= 0) {
                for (int c = 0; c < 3; ++c) {
                    out->min_xyz[c] = 0.0f;
                    out->max_xyz[c] = 0.0f;
                    out->q_low_xyz[c] = 0.0f;
                    out->q_high_xyz[c] = 0.0f;
                }
                return;
            }
            const int32_t last = count - 1;
            const double lo_clamped =
                (isnan(low_q) || low_q < 0.0f) ? 0.0 : (low_q > 1.0f ? 1.0 : static_cast<double>(low_q));
            const double hi_clamped =
                (isnan(high_q) || high_q < 0.0f) ? 0.0 : (high_q > 1.0f ? 1.0 : static_cast<double>(high_q));
            const int32_t lo_idx = min(last, max(0, static_cast<int32_t>(lo_clamped * static_cast<double>(last))));
            const int32_t hi_idx = min(last, max(0, static_cast<int32_t>(hi_clamped * static_cast<double>(last))));

            out->min_xyz[0] = sx[0];
            out->min_xyz[1] = sy[0];
            out->min_xyz[2] = sz[0];
            out->max_xyz[0] = sx[last];
            out->max_xyz[1] = sy[last];
            out->max_xyz[2] = sz[last];
            out->q_low_xyz[0] = sx[lo_idx];
            out->q_low_xyz[1] = sy[lo_idx];
            out->q_low_xyz[2] = sz[lo_idx];
            out->q_high_xyz[0] = sx[hi_idx];
            out->q_high_xyz[1] = sy[hi_idx];
            out->q_high_xyz[2] = sz[hi_idx];
        }

        // ---- Exact Finite XYZ Min/Max ----

        struct FiniteMinMaxDevice {
            float min_xyz[3];
            float max_xyz[3];
            uint32_t valid_count;
        };

        __device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
            int* addr_as_int = reinterpret_cast<int*>(addr);
            int old = atomicAdd(addr_as_int, 0);
            int assumed;
            do {
                assumed = old;
                const float old_f = __int_as_float(assumed);
                if (old_f <= val) {
                    return;
                }
                old = atomicCAS(addr_as_int, assumed, __float_as_int(val));
            } while (assumed != old);
        }

        __device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
            int* addr_as_int = reinterpret_cast<int*>(addr);
            int old = atomicAdd(addr_as_int, 0);
            int assumed;
            do {
                assumed = old;
                const float old_f = __int_as_float(assumed);
                if (old_f >= val) {
                    return;
                }
                old = atomicCAS(addr_as_int, assumed, __float_as_int(val));
            } while (assumed != old);
        }

        __global__ void init_finite_minmax_kernel(FiniteMinMaxDevice* out) {
            if (threadIdx.x == 0 && blockIdx.x == 0) {
                for (int c = 0; c < 3; ++c) {
                    out->min_xyz[c] = CUDART_INF_F;
                    out->max_xyz[c] = -CUDART_INF_F;
                }
                out->valid_count = 0;
            }
        }

        __global__ void reduce_finite_minmax_kernel(
            const float* __restrict__ xyz,
            const size_t n,
            FiniteMinMaxDevice* __restrict__ out) {
            float lo0 = CUDART_INF_F, lo1 = CUDART_INF_F, lo2 = CUDART_INF_F;
            float hi0 = -CUDART_INF_F, hi1 = -CUDART_INF_F, hi2 = -CUDART_INF_F;
            uint32_t count = 0;

            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n; i += stride) {
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (isfinite(x) && isfinite(y) && isfinite(z)) {
                    lo0 = fminf(lo0, x);
                    lo1 = fminf(lo1, y);
                    lo2 = fminf(lo2, z);
                    hi0 = fmaxf(hi0, x);
                    hi1 = fmaxf(hi1, y);
                    hi2 = fmaxf(hi2, z);
                    ++count;
                }
            }

            // Warp reduction
            for (int offset = 16; offset > 0; offset >>= 1) {
                lo0 = fminf(lo0, __shfl_down_sync(0xffffffffu, lo0, offset));
                lo1 = fminf(lo1, __shfl_down_sync(0xffffffffu, lo1, offset));
                lo2 = fminf(lo2, __shfl_down_sync(0xffffffffu, lo2, offset));
                hi0 = fmaxf(hi0, __shfl_down_sync(0xffffffffu, hi0, offset));
                hi1 = fmaxf(hi1, __shfl_down_sync(0xffffffffu, hi1, offset));
                hi2 = fmaxf(hi2, __shfl_down_sync(0xffffffffu, hi2, offset));
                count += __shfl_down_sync(0xffffffffu, count, offset);
            }

            __shared__ float s_lo[3][32];
            __shared__ float s_hi[3][32];
            __shared__ uint32_t s_cnt[32];

            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int num_warps = blockDim.x >> 5;
            if (lane == 0) {
                s_lo[0][warp] = lo0;
                s_lo[1][warp] = lo1;
                s_lo[2][warp] = lo2;
                s_hi[0][warp] = hi0;
                s_hi[1][warp] = hi1;
                s_hi[2][warp] = hi2;
                s_cnt[warp] = count;
            }
            __syncthreads();

            if (warp == 0) {
                lo0 = (lane < num_warps) ? s_lo[0][lane] : CUDART_INF_F;
                lo1 = (lane < num_warps) ? s_lo[1][lane] : CUDART_INF_F;
                lo2 = (lane < num_warps) ? s_lo[2][lane] : CUDART_INF_F;
                hi0 = (lane < num_warps) ? s_hi[0][lane] : -CUDART_INF_F;
                hi1 = (lane < num_warps) ? s_hi[1][lane] : -CUDART_INF_F;
                hi2 = (lane < num_warps) ? s_hi[2][lane] : -CUDART_INF_F;
                count = (lane < num_warps) ? s_cnt[lane] : 0u;
                for (int offset = 16; offset > 0; offset >>= 1) {
                    lo0 = fminf(lo0, __shfl_down_sync(0xffffffffu, lo0, offset));
                    lo1 = fminf(lo1, __shfl_down_sync(0xffffffffu, lo1, offset));
                    lo2 = fminf(lo2, __shfl_down_sync(0xffffffffu, lo2, offset));
                    hi0 = fmaxf(hi0, __shfl_down_sync(0xffffffffu, hi0, offset));
                    hi1 = fmaxf(hi1, __shfl_down_sync(0xffffffffu, hi1, offset));
                    hi2 = fmaxf(hi2, __shfl_down_sync(0xffffffffu, hi2, offset));
                    count += __shfl_down_sync(0xffffffffu, count, offset);
                }
                if (lane == 0 && count > 0) {
                    atomicMinFloat(&out->min_xyz[0], lo0);
                    atomicMinFloat(&out->min_xyz[1], lo1);
                    atomicMinFloat(&out->min_xyz[2], lo2);
                    atomicMaxFloat(&out->max_xyz[0], hi0);
                    atomicMaxFloat(&out->max_xyz[1], hi1);
                    atomicMaxFloat(&out->max_xyz[2], hi2);
                    atomicAdd(&out->valid_count, count);
                }
            }
        }

        // ---- Voxel Occupancy Hash Table ----

        __device__ __forceinline__ bool voxel_table_insert_key(
            unsigned long long* __restrict__ table,
            const size_t capacity_mask,
            const unsigned long long key) {
            const size_t capacity = capacity_mask + 1;
            size_t slot = static_cast<size_t>(hash_voxel_key(key)) & capacity_mask;
            for (size_t probe = 0; probe < capacity; ++probe) {
                const unsigned long long prev = atomicCAS(&table[slot], kEmptyVoxelKey, key);
                if (prev == kEmptyVoxelKey || prev == key) {
                    return true;
                }
                slot = (slot + 1) & capacity_mask;
            }
            return false;
        }

        __global__ void voxel_occupancy_insert_kernel(
            unsigned long long* __restrict__ table,
            const size_t capacity_mask,
            const float* __restrict__ xyz,
            const size_t n,
            const float cell_inv,
            int32_t* __restrict__ out_overflow) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n; i += stride) {
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                    continue;
                }
                const float sx = x * cell_inv;
                const float sy = y * cell_inv;
                const float sz = z * cell_inv;
                if (fabsf(sx) > kVoxelCoordLimit || fabsf(sy) > kVoxelCoordLimit || fabsf(sz) > kVoxelCoordLimit) {
                    continue;
                }
                const unsigned long long key = static_cast<unsigned long long>(pack_voxel_key(
                    static_cast<int64_t>(floorf(sx)),
                    static_cast<int64_t>(floorf(sy)),
                    static_cast<int64_t>(floorf(sz))));
                if (!voxel_table_insert_key(table, capacity_mask, key) && out_overflow) {
                    atomicAdd(out_overflow, 1);
                }
            }
        }

        __global__ void voxel_occupancy_rehash_kernel(
            const unsigned long long* __restrict__ old_table,
            const size_t old_capacity,
            unsigned long long* __restrict__ new_table,
            const size_t new_capacity_mask,
            int32_t* __restrict__ out_overflow) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < old_capacity; i += stride) {
                const unsigned long long key = old_table[i];
                if (key == kEmptyVoxelKey) {
                    continue;
                }
                if (!voxel_table_insert_key(new_table, new_capacity_mask, key) && out_overflow) {
                    atomicAdd(out_overflow, 1);
                }
            }
        }

        __device__ __forceinline__ bool voxel_table_contains(
            const unsigned long long* __restrict__ table,
            const size_t capacity_mask,
            const unsigned long long key) {
            const size_t capacity = capacity_mask + 1;
            size_t slot = static_cast<size_t>(hash_voxel_key(key)) & capacity_mask;
            for (size_t probe = 0; probe < capacity; ++probe) {
                const unsigned long long cur = table[slot];
                if (cur == key) {
                    return true;
                }
                if (cur == kEmptyVoxelKey) {
                    return false;
                }
                slot = (slot + 1) & capacity_mask;
            }
            return false;
        }

        __global__ void voxel_occupancy_query_kernel(
            const unsigned long long* __restrict__ table,
            const size_t capacity_mask,
            const float* __restrict__ xyz,
            const size_t n,
            const float cell_inv,
            const int neighbor_radius,
            uint8_t* __restrict__ out_occupied) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n; i += stride) {
                const float x = xyz[i * 3 + 0];
                const float y = xyz[i * 3 + 1];
                const float z = xyz[i * 3 + 2];
                if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                    out_occupied[i] = 0;
                    continue;
                }
                const float sx = x * cell_inv;
                const float sy = y * cell_inv;
                const float sz = z * cell_inv;
                if (fabsf(sx) > kVoxelCoordLimit || fabsf(sy) > kVoxelCoordLimit || fabsf(sz) > kVoxelCoordLimit) {
                    out_occupied[i] = 0;
                    continue;
                }
                const int64_t ix = static_cast<int64_t>(floorf(sx));
                const int64_t iy = static_cast<int64_t>(floorf(sy));
                const int64_t iz = static_cast<int64_t>(floorf(sz));
                bool found = false;
                if (neighbor_radius <= 0) {
                    found = voxel_table_contains(table, capacity_mask, pack_voxel_key(ix, iy, iz));
                } else {
                    for (int dz = -neighbor_radius; dz <= neighbor_radius && !found; ++dz) {
                        for (int dy = -neighbor_radius; dy <= neighbor_radius && !found; ++dy) {
                            for (int dx = -neighbor_radius; dx <= neighbor_radius; ++dx) {
                                if (voxel_table_contains(
                                        table, capacity_mask,
                                        pack_voxel_key(ix + dx, iy + dy, iz + dz))) {
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                out_occupied[i] = found ? uint8_t{1} : uint8_t{0};
            }
        }

        // ---- Row Gather by Bytes ----

        __global__ void gather_rows_u32_kernel(
            const uint32_t* __restrict__ src,
            const int32_t* __restrict__ indices,
            uint32_t* __restrict__ dst,
            const size_t out_rows,
            const size_t words_per_row) {
            const size_t total = out_rows * words_per_row;
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < total; idx += stride) {
                const size_t out_row = idx / words_per_row;
                const size_t col = idx % words_per_row;
                const size_t src_row = static_cast<size_t>(indices[out_row]);
                dst[idx] = src[src_row * words_per_row + col];
            }
        }

        __global__ void gather_rows_u8_kernel(
            const uint8_t* __restrict__ src,
            const int32_t* __restrict__ indices,
            uint8_t* __restrict__ dst,
            const size_t out_rows,
            const size_t bytes_per_row) {
            const size_t total = out_rows * bytes_per_row;
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < total; idx += stride) {
                const size_t out_row = idx / bytes_per_row;
                const size_t col = idx % bytes_per_row;
                const size_t src_row = static_cast<size_t>(indices[out_row]);
                dst[idx] = src[src_row * bytes_per_row + col];
            }
        }

        // ---- Separable Binary Mask Erosion ----

        __global__ void erode_horizontal_u8_kernel(
            const uint8_t* __restrict__ src,
            uint8_t* __restrict__ dst,
            const int width,
            const int height,
            const int radius) {
            const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
            if (x >= width || y >= height) {
                return;
            }
            const int x0 = max(0, x - radius);
            const int x1 = min(width - 1, x + radius);
            const uint8_t* row = src + static_cast<size_t>(y) * static_cast<size_t>(width);
            uint8_t keep = 255;
            for (int k = x0; k <= x1; ++k) {
                if (row[k] == 0) {
                    keep = 0;
                    break;
                }
            }
            dst[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] = keep;
        }

        __global__ void erode_vertical_u8_kernel(
            const uint8_t* __restrict__ src,
            uint8_t* __restrict__ dst,
            const int width,
            const int height,
            const int radius) {
            const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
            if (x >= width || y >= height) {
                return;
            }
            const int y0 = max(0, y - radius);
            const int y1 = min(height - 1, y + radius);
            uint8_t keep = 255;
            for (int k = y0; k <= y1; ++k) {
                if (src[static_cast<size_t>(k) * static_cast<size_t>(width) + static_cast<size_t>(x)] == 0) {
                    keep = 0;
                    break;
                }
            }
            dst[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] = keep;
        }

        // ---- Packed Bitmask Footprint Application ----

        __device__ __forceinline__ bool bit_is_set(const uint8_t* __restrict__ bits, const size_t idx) {
            return (bits[idx >> 3] & (uint8_t{1} << (idx & 7u))) != 0;
        }

        __global__ void apply_packed_bitmask_footprint_u8_kernel(
            uint8_t* __restrict__ dst,
            const int width,
            const int height,
            const uint8_t* __restrict__ bits_a,
            const uint8_t* __restrict__ bits_b,
            const int side) {
            const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
            if (x >= width || y >= height) {
                return;
            }
            const size_t dst_idx = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            if (dst[dst_idx] == 0) {
                return;
            }
            const int sy0 = static_cast<int>(static_cast<int64_t>(y) * side / height);
            const int sy1 = min(side, max(sy0 + 1, static_cast<int>((static_cast<int64_t>(y + 1) * side + height - 1) / height)));
            const int sx0 = static_cast<int>(static_cast<int64_t>(x) * side / width);
            const int sx1 = min(side, max(sx0 + 1, static_cast<int>((static_cast<int64_t>(x + 1) * side + width - 1) / width)));
            const size_t side_u = static_cast<size_t>(side);
            for (int sy = sy0; sy < sy1; ++sy) {
                const size_t row_base = static_cast<size_t>(sy) * side_u;
                for (int sx = sx0; sx < sx1; ++sx) {
                    const size_t bit_idx = row_base + static_cast<size_t>(sx);
                    const bool masked = (bits_a && bit_is_set(bits_a, bit_idx)) ||
                                        (bits_b && bit_is_set(bits_b, bit_idx));
                    if (masked) {
                        dst[dst_idx] = 0;
                        return;
                    }
                }
            }
        }

    } // namespace

    void launch_sampled_xyz_bounds_cuda(
        const float* xyz,
        const size_t n,
        const size_t step,
        const float low_quantile,
        const float high_quantile,
        SampledXyzBounds* out_host,
        const cudaStream_t stream) {
        *out_host = SampledXyzBounds{};
        if (!xyz || n == 0 || step == 0) {
            return;
        }
        const size_t sample_count = (n + step - 1) / step;
        if (sample_count == 0) {
            return;
        }

        // Allocate all scratch from CudaMemoryPool via ScopedDeviceBuffer.
        auto alloc_buf = [&](size_t bytes, const char* label) {
            return ScopedDeviceBuffer(bytes, stream, label);
        };

        auto raw_x = alloc_buf(sample_count * sizeof(float), "tensor.spatial.raw_x");
        auto raw_y = alloc_buf(sample_count * sizeof(float), "tensor.spatial.raw_y");
        auto raw_z = alloc_buf(sample_count * sizeof(float), "tensor.spatial.raw_z");
        auto valid_flags = alloc_buf(sample_count * sizeof(uint8_t), "tensor.spatial.valid");
        auto filt_x = alloc_buf(sample_count * sizeof(float), "tensor.spatial.filt_x");
        auto filt_y = alloc_buf(sample_count * sizeof(float), "tensor.spatial.filt_y");
        auto filt_z = alloc_buf(sample_count * sizeof(float), "tensor.spatial.filt_z");
        auto sort_x = alloc_buf(sample_count * sizeof(float), "tensor.spatial.sort_x");
        auto sort_y = alloc_buf(sample_count * sizeof(float), "tensor.spatial.sort_y");
        auto sort_z = alloc_buf(sample_count * sizeof(float), "tensor.spatial.sort_z");
        auto d_valid_count = alloc_buf(sizeof(int32_t), "tensor.spatial.valid_count");
        auto d_summary = alloc_buf(sizeof(SampledBoundsSummaryDevice), "tensor.spatial.summary");

        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((sample_count + kBlock - 1) / kBlock, size_t{65535}));
        extract_strided_xyz_kernel<<<grid, kBlock, 0, stream>>>(
            xyz, n, step, sample_count,
            static_cast<float*>(raw_x.get()),
            static_cast<float*>(raw_y.get()),
            static_cast<float*>(raw_z.get()),
            static_cast<uint8_t*>(valid_flags.get()));
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.extract_strided_xyz");

        // Compact finite coordinates on GPU via CUB DeviceSelect::Flagged.
        auto select_axis = [&](const float* in_ptr, float* out_ptr) {
            run_cub_operation("tensor.spatial.select_finite", stream,
                              [&](void* temp, size_t& temp_bytes) {
                                  return cub::DeviceSelect::Flagged(
                                      temp, temp_bytes,
                                      in_ptr,
                                      static_cast<const uint8_t*>(valid_flags.get()),
                                      out_ptr,
                                      static_cast<int32_t*>(d_valid_count.get()),
                                      static_cast<int>(sample_count),
                                      stream);
                              });
        };
        select_axis(static_cast<const float*>(raw_x.get()), static_cast<float*>(filt_x.get()));
        select_axis(static_cast<const float*>(raw_y.get()), static_cast<float*>(filt_y.get()));
        select_axis(static_cast<const float*>(raw_z.get()), static_cast<float*>(filt_z.get()));

        // Read back the 4-byte valid count so radix sort only sorts valid entries.
        int32_t h_valid_count = 0;
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            &h_valid_count, d_valid_count.get(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (h_valid_count <= 0) {
            return;
        }

        auto sort_axis = [&](const float* in_ptr, float* out_ptr) {
            run_cub_operation("tensor.spatial.sort_axis", stream,
                              [&](void* temp, size_t& temp_bytes) {
                                  return cub::DeviceRadixSort::SortKeys(
                                      temp, temp_bytes,
                                      in_ptr, out_ptr,
                                      h_valid_count,
                                      0, static_cast<int>(sizeof(float) * 8),
                                      stream);
                              });
        };
        sort_axis(static_cast<const float*>(filt_x.get()), static_cast<float*>(sort_x.get()));
        sort_axis(static_cast<const float*>(filt_y.get()), static_cast<float*>(sort_y.get()));
        sort_axis(static_cast<const float*>(filt_z.get()), static_cast<float*>(sort_z.get()));

        summarize_sorted_xyz_kernel<<<1, 1, 0, stream>>>(
            static_cast<const float*>(sort_x.get()),
            static_cast<const float*>(sort_y.get()),
            static_cast<const float*>(sort_z.get()),
            static_cast<const int32_t*>(d_valid_count.get()),
            low_quantile,
            high_quantile,
            static_cast<SampledBoundsSummaryDevice*>(d_summary.get()));
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.summarize_sorted_xyz");

        SampledBoundsSummaryDevice h_summary{};
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            &h_summary, d_summary.get(), sizeof(SampledBoundsSummaryDevice),
            cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        out_host->valid_count = h_summary.valid_count;
        out_host->valid = h_summary.valid_count > 0;
        for (int c = 0; c < 3; ++c) {
            out_host->min[c] = h_summary.min_xyz[c];
            out_host->max[c] = h_summary.max_xyz[c];
            out_host->q_low[c] = h_summary.q_low_xyz[c];
            out_host->q_high[c] = h_summary.q_high_xyz[c];
        }
    }

    void launch_finite_xyz_minmax_cuda(
        const float* xyz,
        const size_t n,
        FiniteXyzMinMax* out_host,
        const cudaStream_t stream) {
        *out_host = FiniteXyzMinMax{};
        if (!xyz || n == 0) {
            return;
        }
        ScopedDeviceBuffer d_out(sizeof(FiniteMinMaxDevice), stream, "tensor.spatial.minmax");

        init_finite_minmax_kernel<<<1, 1, 0, stream>>>(
            static_cast<FiniteMinMaxDevice*>(d_out.get()));
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.init_minmax");

        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((n + kBlock - 1) / kBlock, size_t{2048}));
        reduce_finite_minmax_kernel<<<grid, kBlock, 0, stream>>>(
            xyz, n, static_cast<FiniteMinMaxDevice*>(d_out.get()));
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.reduce_minmax");

        FiniteMinMaxDevice h_out{};
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            &h_out, d_out.get(), sizeof(FiniteMinMaxDevice),
            cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaStreamSynchronize(stream));

        out_host->valid_count = h_out.valid_count;
        out_host->valid = h_out.valid_count > 0;
        if (out_host->valid) {
            for (int c = 0; c < 3; ++c) {
                out_host->min[c] = h_out.min_xyz[c];
                out_host->max[c] = h_out.max_xyz[c];
            }
        }
    }

    void launch_voxel_occupancy_insert_cuda(
        uint64_t* table,
        const size_t capacity_mask,
        const float* xyz,
        const size_t n,
        const float cell_inv,
        int32_t* out_overflow,
        const cudaStream_t stream) {
        if (!table || !xyz || n == 0 || !(cell_inv > 0.0f)) {
            return;
        }
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((n + kBlock - 1) / kBlock, size_t{65535}));
        voxel_occupancy_insert_kernel<<<grid, kBlock, 0, stream>>>(
            reinterpret_cast<unsigned long long*>(table), capacity_mask, xyz, n, cell_inv, out_overflow);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.voxel_insert");
    }

    void launch_voxel_occupancy_rehash_cuda(
        const uint64_t* old_table,
        const size_t old_capacity,
        uint64_t* new_table,
        const size_t new_capacity_mask,
        int32_t* out_overflow,
        const cudaStream_t stream) {
        if (!old_table || !new_table || old_capacity == 0) {
            return;
        }
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((old_capacity + kBlock - 1) / kBlock, size_t{65535}));
        voxel_occupancy_rehash_kernel<<<grid, kBlock, 0, stream>>>(
            reinterpret_cast<const unsigned long long*>(old_table),
            old_capacity,
            reinterpret_cast<unsigned long long*>(new_table),
            new_capacity_mask,
            out_overflow);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.voxel_rehash");
    }

    void launch_voxel_occupancy_query_cuda(
        const uint64_t* table,
        const size_t capacity_mask,
        const float* xyz,
        const size_t n,
        const float cell_inv,
        const int neighbor_radius,
        uint8_t* out_occupied,
        const cudaStream_t stream) {
        if (!table || !xyz || !out_occupied || n == 0 || !(cell_inv > 0.0f)) {
            return;
        }
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((n + kBlock - 1) / kBlock, size_t{65535}));
        voxel_occupancy_query_kernel<<<grid, kBlock, 0, stream>>>(
            reinterpret_cast<const unsigned long long*>(table),
            capacity_mask, xyz, n, cell_inv, neighbor_radius, out_occupied);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.voxel_query");
    }

    void launch_flagged_indices_cuda(
        const uint8_t* mask,
        const size_t n,
        int32_t* out_indices,
        int32_t* out_count,
        const cudaStream_t stream) {
        if (n == 0) {
            if (out_count) {
                LFS_CUDA_CHECK(cudaMemsetAsync(out_count, 0, sizeof(int32_t), stream));
            }
            return;
        }
        thrust::counting_iterator<int32_t> counting(0);
        run_cub_operation("tensor.spatial.flagged_indices", stream,
                          [&](void* temp, size_t& temp_bytes) {
                              return cub::DeviceSelect::Flagged(
                                  temp, temp_bytes,
                                  counting, mask, out_indices, out_count,
                                  static_cast<int>(n), stream);
                          });
    }

    void launch_gather_rows_bytes_cuda(
        const void* src,
        const int32_t* indices,
        void* dst,
        const size_t out_rows,
        const size_t row_bytes,
        const cudaStream_t stream) {
        if (!src || !indices || !dst || out_rows == 0 || row_bytes == 0) {
            return;
        }
        constexpr int kBlock = 256;
        const bool aligned4 = (row_bytes % 4 == 0) &&
                              (reinterpret_cast<uintptr_t>(src) % 4 == 0) &&
                              (reinterpret_cast<uintptr_t>(dst) % 4 == 0);
        if (aligned4) {
            const size_t words_per_row = row_bytes / 4;
            const size_t total = out_rows * words_per_row;
            const unsigned int grid = static_cast<unsigned int>(
                std::min<size_t>((total + kBlock - 1) / kBlock, size_t{65535}));
            gather_rows_u32_kernel<<<grid, kBlock, 0, stream>>>(
                static_cast<const uint32_t*>(src), indices, static_cast<uint32_t*>(dst),
                out_rows, words_per_row);
            LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.gather_rows_u32");
        } else {
            const size_t total = out_rows * row_bytes;
            const unsigned int grid = static_cast<unsigned int>(
                std::min<size_t>((total + kBlock - 1) / kBlock, size_t{65535}));
            gather_rows_u8_kernel<<<grid, kBlock, 0, stream>>>(
                static_cast<const uint8_t*>(src), indices, static_cast<uint8_t*>(dst),
                out_rows, row_bytes);
            LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.gather_rows_u8");
        }
    }

    void launch_erode_binary_mask_u8_cuda(
        const uint8_t* src,
        uint8_t* tmp,
        uint8_t* dst,
        const int width,
        const int height,
        const int radius,
        const cudaStream_t stream) {
        if (!src || !tmp || !dst || width <= 0 || height <= 0) {
            return;
        }
        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
        erode_horizontal_u8_kernel<<<grid, block, 0, stream>>>(src, tmp, width, height, radius);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.erode_h");
        erode_vertical_u8_kernel<<<grid, block, 0, stream>>>(tmp, dst, width, height, radius);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.erode_v");
    }

    void launch_apply_packed_bitmask_footprint_u8_cuda(
        uint8_t* dst,
        const int width,
        const int height,
        const uint8_t* bits_a,
        const uint8_t* bits_b,
        const int side,
        const cudaStream_t stream) {
        if (!dst || width <= 0 || height <= 0 || side <= 0 || (!bits_a && !bits_b)) {
            return;
        }
        dim3 block(16, 16);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
        apply_packed_bitmask_footprint_u8_kernel<<<grid, block, 0, stream>>>(
            dst, width, height, bits_a, bits_b, side);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.apply_packed_bitmask");
    }

    namespace {

        // ---- Indexed Extrema (exact first-NaN and first-index tie semantics) ----

        __device__ __forceinline__ bool f32_is_nan(float v) {
            const uint32_t bits = __float_as_uint(v);
            return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
        }

        struct ValIdx {
            float val;
            int64_t idx;
        };

        template <bool FindMax>
        __device__ __forceinline__ ValIdx combine_val_idx(ValIdx a, ValIdx b) {
            if (a.idx < 0)
                return b;
            if (b.idx < 0)
                return a;
            const bool a_nan = f32_is_nan(a.val);
            const bool b_nan = f32_is_nan(b.val);
            if (a_nan != b_nan)
                return a_nan ? a : b;
            if (a_nan)
                return a.idx <= b.idx ? a : b;
            if (a.val == b.val)
                return a.idx <= b.idx ? a : b;
            const bool take_a = FindMax ? (a.val > b.val) : (a.val < b.val);
            return take_a ? a : b;
        }

        template <bool FindMax>
        __device__ __forceinline__ ValIdx warp_reduce_val_idx(ValIdx v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                ValIdx other;
                other.val = __shfl_down_sync(0xffffffffu, v.val, offset);
                const unsigned int lo = __shfl_down_sync(0xffffffffu, static_cast<unsigned int>(v.idx & 0xffffffffull), offset);
                const unsigned int hi = __shfl_down_sync(0xffffffffu, static_cast<unsigned int>(static_cast<uint64_t>(v.idx) >> 32), offset);
                other.idx = static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo));
                v = combine_val_idx<FindMax>(v, other);
            }
            return v;
        }

        template <bool FindMax>
        __device__ __forceinline__ ValIdx block_reduce_val_idx(ValIdx v) {
            __shared__ float s_val[32];
            __shared__ int64_t s_idx[32];
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            const int num_warps = (blockDim.x + 31) >> 5;

            v = warp_reduce_val_idx<FindMax>(v);
            if (lane == 0) {
                s_val[warp] = v.val;
                s_idx[warp] = v.idx;
            }
            __syncthreads();
            if (warp == 0) {
                ValIdx w = (lane < num_warps) ? ValIdx{s_val[lane], s_idx[lane]} : ValIdx{0.0f, -1};
                w = warp_reduce_val_idx<FindMax>(w);
                return w;
            }
            return ValIdx{0.0f, -1};
        }

        template <bool FindMax>
        __global__ void indexed_extreme_per_thread_kernel(
            const float* __restrict__ input,
            float* __restrict__ out_values,
            int64_t* __restrict__ out_indices,
            const size_t total_outputs,
            const size_t dim_size,
            const size_t inner_size) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t out_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 out_idx < total_outputs; out_idx += stride) {
                const size_t outer = out_idx / inner_size;
                const size_t inner = out_idx % inner_size;
                const size_t base = outer * dim_size * inner_size + inner;
                float selected = input[base];
                int64_t selected_idx = 0;
                if (!f32_is_nan(selected)) {
                    for (size_t i = 1; i < dim_size; ++i) {
                        const float cand = input[base + i * inner_size];
                        if (f32_is_nan(cand)) {
                            selected = cand;
                            selected_idx = static_cast<int64_t>(i);
                            break;
                        }
                        if (FindMax ? (cand > selected) : (cand < selected)) {
                            selected = cand;
                            selected_idx = static_cast<int64_t>(i);
                        }
                    }
                }
                out_values[out_idx] = selected;
                out_indices[out_idx] = selected_idx;
            }
        }

        template <bool FindMax>
        __global__ void indexed_extreme_per_block_kernel(
            const float* __restrict__ input,
            float* __restrict__ out_values,
            int64_t* __restrict__ out_indices,
            const size_t total_outputs,
            const size_t dim_size,
            const size_t inner_size) {
            const size_t out_idx = static_cast<size_t>(blockIdx.x);
            if (out_idx >= total_outputs) {
                return;
            }
            const size_t outer = out_idx / inner_size;
            const size_t inner = out_idx % inner_size;
            const size_t base = outer * dim_size * inner_size + inner;

            ValIdx best{0.0f, -1};
            for (size_t i = threadIdx.x; i < dim_size; i += blockDim.x) {
                ValIdx cand{input[base + i * inner_size], static_cast<int64_t>(i)};
                best = combine_val_idx<FindMax>(best, cand);
            }
            best = block_reduce_val_idx<FindMax>(best);
            if (threadIdx.x == 0) {
                out_values[out_idx] = best.val;
                out_indices[out_idx] = best.idx;
            }
        }

        template <bool FindMax>
        __global__ void indexed_extreme_1d_stage1_kernel(
            const float* __restrict__ input,
            float* __restrict__ partial_vals,
            int64_t* __restrict__ partial_idxs,
            const size_t n) {
            ValIdx best{0.0f, -1};
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n; i += stride) {
                best = combine_val_idx<FindMax>(best, ValIdx{input[i], static_cast<int64_t>(i)});
            }
            best = block_reduce_val_idx<FindMax>(best);
            if (threadIdx.x == 0) {
                partial_vals[blockIdx.x] = best.val;
                partial_idxs[blockIdx.x] = best.idx;
            }
        }

        template <bool FindMax>
        __global__ void indexed_extreme_1d_stage2_kernel(
            const float* __restrict__ partial_vals,
            const int64_t* __restrict__ partial_idxs,
            const size_t num_partials,
            float* __restrict__ out_val,
            int64_t* __restrict__ out_idx) {
            ValIdx best{0.0f, -1};
            for (size_t i = threadIdx.x; i < num_partials; i += blockDim.x) {
                best = combine_val_idx<FindMax>(best, ValIdx{partial_vals[i], partial_idxs[i]});
            }
            best = block_reduce_val_idx<FindMax>(best);
            if (threadIdx.x == 0) {
                *out_val = best.val;
                *out_idx = best.idx;
            }
        }

        // ---- 1D & Projected Quantiles ----

        __global__ void extract_strided_1d_kernel(
            const float* __restrict__ values,
            const size_t n,
            const size_t step,
            const size_t sample_count,
            float* __restrict__ out_val,
            uint8_t* __restrict__ out_valid) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 s < sample_count; s += stride) {
                const size_t idx = s * step;
                if (idx >= n) {
                    out_valid[s] = 0;
                    continue;
                }
                const float v = values[idx];
                out_val[s] = v;
                out_valid[s] = isfinite(v) ? uint8_t{1} : uint8_t{0};
            }
        }

        __global__ void extract_strided_projected_kernel(
            const float* __restrict__ xyz,
            const size_t n,
            const size_t step,
            const size_t sample_count,
            const float ax,
            const float ay,
            const float az,
            float* __restrict__ out_val,
            uint8_t* __restrict__ out_valid) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 s < sample_count; s += stride) {
                const size_t idx = s * step;
                if (idx >= n) {
                    out_valid[s] = 0;
                    continue;
                }
                const float x = xyz[idx * 3 + 0];
                const float y = xyz[idx * 3 + 1];
                const float z = xyz[idx * 3 + 2];
                const bool xyz_ok = isfinite(x) && isfinite(y) && isfinite(z);
                const float proj = x * ax + y * ay + z * az;
                const bool ok = xyz_ok && isfinite(proj);
                out_val[s] = proj;
                out_valid[s] = ok ? uint8_t{1} : uint8_t{0};
            }
        }

        __global__ void gather_quantiles_from_sorted_kernel(
            const float* __restrict__ sorted,
            const int32_t valid_count,
            const float* __restrict__ quantiles,
            const size_t num_quantiles,
            float* __restrict__ out_values) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_quantiles || valid_count <= 0) {
                return;
            }
            const int32_t last = valid_count - 1;
            const float q_raw = quantiles[i];
            const double q = (isnan(q_raw) || q_raw < 0.0f) ? 0.0 : (q_raw > 1.0f ? 1.0 : static_cast<double>(q_raw));
            const int32_t rank = min(last, max(0, static_cast<int32_t>(q * static_cast<double>(last))));
            out_values[i] = sorted[rank];
        }

        void finish_sorted_1d_quantiles_cuda(
            const float* d_raw,
            const uint8_t* d_valid,
            const size_t sample_count,
            const float* host_quantiles,
            const size_t num_quantiles,
            float* host_out_values,
            size_t* host_valid_count,
            const cudaStream_t stream) {
            auto alloc_buf = [&](size_t bytes, const char* label) {
                return ScopedDeviceBuffer(bytes, stream, label);
            };
            auto d_filt = alloc_buf(sample_count * sizeof(float), "tensor.spatial.q_filt");
            auto d_sorted = alloc_buf(sample_count * sizeof(float), "tensor.spatial.q_sorted");
            auto d_count = alloc_buf(sizeof(int32_t), "tensor.spatial.q_count");

            run_cub_operation("tensor.spatial.q_select", stream,
                              [&](void* temp, size_t& temp_bytes) {
                                  return cub::DeviceSelect::Flagged(
                                      temp, temp_bytes,
                                      d_raw, d_valid,
                                      static_cast<float*>(d_filt.get()),
                                      static_cast<int32_t*>(d_count.get()),
                                      static_cast<int>(sample_count), stream);
                              });

            int32_t h_count = 0;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                &h_count, d_count.get(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            *host_valid_count = h_count > 0 ? static_cast<size_t>(h_count) : 0;
            if (h_count <= 0) {
                return;
            }

            run_cub_operation("tensor.spatial.q_sort", stream,
                              [&](void* temp, size_t& temp_bytes) {
                                  return cub::DeviceRadixSort::SortKeys(
                                      temp, temp_bytes,
                                      static_cast<const float*>(d_filt.get()),
                                      static_cast<float*>(d_sorted.get()),
                                      h_count, 0, static_cast<int>(sizeof(float) * 8), stream);
                              });

            auto d_q = alloc_buf(num_quantiles * sizeof(float), "tensor.spatial.q_req");
            auto d_out = alloc_buf(num_quantiles * sizeof(float), "tensor.spatial.q_out");
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                d_q.get(), host_quantiles, num_quantiles * sizeof(float),
                cudaMemcpyHostToDevice, stream));
            const unsigned int q_blocks = static_cast<unsigned int>((num_quantiles + 63) / 64);
            gather_quantiles_from_sorted_kernel<<<q_blocks, 64, 0, stream>>>(
                static_cast<const float*>(d_sorted.get()),
                h_count,
                static_cast<const float*>(d_q.get()),
                num_quantiles,
                static_cast<float*>(d_out.get()));
            LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.gather_quantiles");

            LFS_CUDA_CHECK(cudaMemcpyAsync(
                host_out_values, d_out.get(), num_quantiles * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

    } // namespace

    void launch_indexed_extreme_cuda(
        const float* input,
        float* out_values,
        int64_t* out_indices,
        const size_t outer_size,
        const size_t dim_size,
        const size_t inner_size,
        const bool find_maximum,
        const cudaStream_t stream) {
        const size_t total_outputs = outer_size * inner_size;
        if (!input || !out_values || !out_indices || total_outputs == 0 || dim_size == 0) {
            return;
        }
        constexpr int kBlock = 256;
        auto dispatch = [&](auto find_max_tag) {
            constexpr bool kMax = decltype(find_max_tag)::value;
            if (total_outputs == 1 && dim_size >= 4096) {
                const size_t blocks = std::min<size_t>((dim_size + kBlock - 1) / kBlock, size_t{512});
                ScopedDeviceBuffer p_vals(blocks * sizeof(float), stream, "tensor.extreme.pvals");
                ScopedDeviceBuffer p_idxs(blocks * sizeof(int64_t), stream, "tensor.extreme.pidxs");
                indexed_extreme_1d_stage1_kernel<kMax><<<static_cast<unsigned int>(blocks), kBlock, 0, stream>>>(
                    input,
                    static_cast<float*>(p_vals.get()),
                    static_cast<int64_t*>(p_idxs.get()),
                    dim_size);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.indexed_extreme_1d_s1");
                indexed_extreme_1d_stage2_kernel<kMax><<<1, kBlock, 0, stream>>>(
                    static_cast<const float*>(p_vals.get()),
                    static_cast<const int64_t*>(p_idxs.get()),
                    blocks, out_values, out_indices);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.indexed_extreme_1d_s2");
                return;
            }
            if (dim_size >= 128 && total_outputs <= 65535) {
                indexed_extreme_per_block_kernel<kMax><<<static_cast<unsigned int>(total_outputs), kBlock, 0, stream>>>(
                    input, out_values, out_indices, total_outputs, dim_size, inner_size);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.indexed_extreme_block");
                return;
            }
            const unsigned int grid = static_cast<unsigned int>(
                std::min<size_t>((total_outputs + kBlock - 1) / kBlock, size_t{65535}));
            indexed_extreme_per_thread_kernel<kMax><<<grid, kBlock, 0, stream>>>(
                input, out_values, out_indices, total_outputs, dim_size, inner_size);
            LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.indexed_extreme_thread");
        };
        if (find_maximum) {
            dispatch(std::true_type{});
        } else {
            dispatch(std::false_type{});
        }
    }

    void launch_1d_quantiles_cuda(
        const float* values,
        const size_t n,
        const size_t step,
        const float* host_quantiles,
        const size_t num_quantiles,
        float* host_out_values,
        size_t* host_valid_count,
        const cudaStream_t stream) {
        *host_valid_count = 0;
        if (!values || n == 0 || step == 0 || !host_quantiles || num_quantiles == 0 || !host_out_values) {
            return;
        }
        const size_t sample_count = (n + step - 1) / step;
        ScopedDeviceBuffer d_raw(sample_count * sizeof(float), stream, "tensor.spatial.q1d_raw");
        ScopedDeviceBuffer d_valid(sample_count * sizeof(uint8_t), stream, "tensor.spatial.q1d_valid");
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((sample_count + kBlock - 1) / kBlock, size_t{65535}));
        extract_strided_1d_kernel<<<grid, kBlock, 0, stream>>>(
            values, n, step, sample_count,
            static_cast<float*>(d_raw.get()),
            static_cast<uint8_t*>(d_valid.get()));
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.extract_strided_1d");
        finish_sorted_1d_quantiles_cuda(
            static_cast<const float*>(d_raw.get()),
            static_cast<const uint8_t*>(d_valid.get()),
            sample_count, host_quantiles, num_quantiles, host_out_values, host_valid_count, stream);
    }

    void launch_projected_quantiles_cuda(
        const float* xyz,
        const size_t n,
        const size_t step,
        const float ax,
        const float ay,
        const float az,
        const float* host_quantiles,
        const size_t num_quantiles,
        float* host_out_values,
        size_t* host_valid_count,
        const cudaStream_t stream) {
        *host_valid_count = 0;
        if (!xyz || n == 0 || step == 0 || !host_quantiles || num_quantiles == 0 || !host_out_values) {
            return;
        }
        const size_t sample_count = (n + step - 1) / step;
        ScopedDeviceBuffer d_raw(sample_count * sizeof(float), stream, "tensor.spatial.qproj_raw");
        ScopedDeviceBuffer d_valid(sample_count * sizeof(uint8_t), stream, "tensor.spatial.qproj_valid");
        constexpr int kBlock = 256;
        const unsigned int grid = static_cast<unsigned int>(
            std::min<size_t>((sample_count + kBlock - 1) / kBlock, size_t{65535}));
        extract_strided_projected_kernel<<<grid, kBlock, 0, stream>>>(
            xyz, n, step, sample_count, ax, ay, az,
            static_cast<float*>(d_raw.get()),
            static_cast<uint8_t*>(d_valid.get()));
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.spatial.extract_strided_projected");
        finish_sorted_1d_quantiles_cuda(
            static_cast<const float*>(d_raw.get()),
            static_cast<const uint8_t*>(d_valid.get()),
            sample_count, host_quantiles, num_quantiles, host_out_values, host_valid_count, stream);
    }

} // namespace lfs::core::tensor_ops
