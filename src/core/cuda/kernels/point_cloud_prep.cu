/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda/point_cloud_prep.hpp"
#include "core/cuda/radix_sort.cuh"
#include "core/cuda_allocation.hpp"
#include "core/cuda_error.hpp"
#include "core/gpu_backend_fwd.hpp"
#include "core/tensor_cuda_interop.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>

namespace lfs::core::cuda {

    namespace {

        constexpr int kThreads = 256;
        constexpr std::size_t kStreamChunkRows = 1u << 22; // 4M rows (~12-16 MiB staging)

        using CubWorkspace = CudaCubWorkspace<UniqueCudaAllocation<StreamOrderedCudaAllocator>>;

        unsigned blocks_for(const std::size_t count) {
            return static_cast<unsigned>((count + kThreads - 1) / kThreads);
        }

        __device__ __forceinline__ std::uint32_t pack_rgba8_u8(
            const std::uint8_t r, const std::uint8_t g, const std::uint8_t b) {
            return static_cast<std::uint32_t>(r) |
                   (static_cast<std::uint32_t>(g) << 8) |
                   (static_cast<std::uint32_t>(b) << 16) |
                   0xFF000000u;
        }

        __device__ __forceinline__ std::uint32_t pack_rgba8_f32(
            const float r, const float g, const float b) {
            const float rc = isfinite(r) ? fminf(fmaxf(r, 0.0f), 1.0f) : 0.0f;
            const float gc = isfinite(g) ? fminf(fmaxf(g, 0.0f), 1.0f) : 0.0f;
            const float bc = isfinite(b) ? fminf(fmaxf(b, 0.0f), 1.0f) : 0.0f;
            const auto r8 = static_cast<std::uint32_t>(rc * 255.0f + 0.5f);
            const auto g8 = static_cast<std::uint32_t>(gc * 255.0f + 0.5f);
            const auto b8 = static_cast<std::uint32_t>(bc * 255.0f + 0.5f);
            return r8 | (g8 << 8) | (b8 << 16) | 0xFF000000u;
        }

        __global__ void pack_u8_to_rgba8_kernel(
            const std::uint8_t* __restrict__ src,
            std::uint32_t* __restrict__ dst,
            const std::size_t count) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const std::uint8_t* p = src + i * 3;
            dst[i] = pack_rgba8_u8(p[0], p[1], p[2]);
        }

        __global__ void pack_f32_to_rgba8_kernel(
            const float* __restrict__ src,
            std::uint32_t* __restrict__ dst,
            const std::size_t count) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float* p = src + i * 3;
            dst[i] = pack_rgba8_f32(p[0], p[1], p[2]);
        }

        // Expand 10-bit integer [0, 1023] into 30-bit Morton lane (bits 0,3,6,...,27).
        __device__ __forceinline__ std::uint32_t split_by_3_10bit(std::uint32_t x) {
            x &= 0x3FFu;
            x = (x | (x << 16)) & 0x030000FFu;
            x = (x | (x << 8)) & 0x0300F00Fu;
            x = (x | (x << 4)) & 0x030C30C3u;
            x = (x | (x << 2)) & 0x09249249u;
            return x;
        }

        __device__ __forceinline__ std::uint32_t quantize_nbits(
            const float v, const float lo, const float inv_extent, const float scale) {
            if (!isfinite(v))
                return 0u;
            const float t = fminf(fmaxf((v - lo) * inv_extent, 0.0f), 1.0f);
            return static_cast<std::uint32_t>(t * scale + 0.5f);
        }

        __global__ void morton_keys_kernel(
            const float* __restrict__ positions,
            const std::int32_t* __restrict__ transform_indices,
            std::uint32_t* __restrict__ keys,
            std::uint32_t* __restrict__ indices,
            const std::uint32_t n,
            const float3 lo,
            const float3 inv_extent) {
            const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float* p = positions + static_cast<std::size_t>(i) * 3;
            // Use full 30-bit Morton (10 bits/axis = 1024^3) for single-cloud scenes,
            // and 21-bit Morton (7 bits/axis) + 10-bit node_id for multi-cloud scenes.
            const float q_scale = transform_indices ? 127.0f : 1023.0f;
            const std::uint32_t mx = split_by_3_10bit(quantize_nbits(p[0], lo.x, inv_extent.x, q_scale));
            const std::uint32_t my = split_by_3_10bit(quantize_nbits(p[1], lo.y, inv_extent.y, q_scale));
            const std::uint32_t mz = split_by_3_10bit(quantize_nbits(p[2], lo.z, inv_extent.z, q_scale));
            std::uint32_t key = mx | (my << 1) | (mz << 2);
            if (transform_indices) {
                const std::int32_t node = transform_indices[i];
                const std::uint32_t clamped_node = node > 0 ? static_cast<std::uint32_t>(min(node, 1023)) : 0u;
                key |= (clamped_node << 21);
            }
            keys[i] = key;
            indices[i] = i;
        }

        // Maps output slot `out_idx` to sorted rank within its 4096-point chunk using
        // 12-bit bit-reversal so any prefix [0, draw_count) of a chunk covers the chunk
        // uniformly along the Morton Z-curve without holes or corner bias.
        __device__ __forceinline__ std::uint32_t progressive_rank(
            const std::uint32_t out_idx, const std::uint32_t n) {
            const std::uint32_t chunk_base = out_idx & ~(kPointCloudChunkSize - 1u);
            const std::uint32_t chunk_len = min(kPointCloudChunkSize, n - chunk_base);
            const std::uint32_t local = out_idx - chunk_base;
            if (chunk_len == kPointCloudChunkSize) {
                const std::uint32_t reversed = __brev(local) >> 20;
                return chunk_base + reversed;
            }
            return out_idx;
        }

        __global__ void gather_positions_and_meta_kernel(
            const float* __restrict__ src_positions,
            const std::int32_t* __restrict__ src_transform_indices,
            const std::uint32_t* __restrict__ sorted_indices,
            float* __restrict__ dst_positions,
            std::int32_t* __restrict__ dst_transform_indices,
            std::uint32_t* __restrict__ dst_point_order,
            const std::uint32_t n) {
            const std::uint32_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (out_idx >= n)
                return;
            const std::uint32_t rank = progressive_rank(out_idx, n);
            const std::uint32_t src_idx = sorted_indices[rank];
            const float* sp = src_positions + static_cast<std::size_t>(src_idx) * 3;
            float* dp = dst_positions + static_cast<std::size_t>(out_idx) * 3;
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
            if (dst_transform_indices && src_transform_indices) {
                dst_transform_indices[out_idx] = src_transform_indices[src_idx];
            }
            if (dst_point_order) {
                dst_point_order[out_idx] = src_idx;
            }
        }

        __global__ void gather_colors_rgba8_kernel(
            const std::uint32_t* __restrict__ src_colors,
            const std::uint32_t* __restrict__ sorted_indices,
            std::uint32_t* __restrict__ dst_colors,
            const std::uint32_t n) {
            const std::uint32_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (out_idx >= n)
                return;
            const std::uint32_t rank = progressive_rank(out_idx, n);
            const std::uint32_t src_idx = sorted_indices[rank];
            dst_colors[out_idx] = src_colors[src_idx];
        }

        // One 256-thread block per 4096-point chunk reduces chunk AABB and node homogeneity.
        __global__ void compute_chunk_bounds_kernel(
            const float* __restrict__ positions,
            const std::int32_t* __restrict__ transform_indices,
            PointCloudChunkMeta* __restrict__ chunks,
            const std::uint32_t n) {
            const std::uint32_t chunk_idx = blockIdx.x;
            const std::uint32_t base = chunk_idx * kPointCloudChunkSize;
            if (base >= n)
                return;
            const std::uint32_t count = min(kPointCloudChunkSize, n - base);

            float lo_x = INFINITY, lo_y = INFINITY, lo_z = INFINITY;
            float hi_x = -INFINITY, hi_y = -INFINITY, hi_z = -INFINITY;
            std::int32_t first_node = transform_indices ? transform_indices[base] : 0;
            int mixed_node = 0;

            for (std::uint32_t local = threadIdx.x; local < count; local += blockDim.x) {
                const std::uint32_t idx = base + local;
                const float* p = positions + static_cast<std::size_t>(idx) * 3;
                const float x = p[0], y = p[1], z = p[2];
                if (isfinite(x) && isfinite(y) && isfinite(z)) {
                    lo_x = fminf(lo_x, x);
                    lo_y = fminf(lo_y, y);
                    lo_z = fminf(lo_z, z);
                    hi_x = fmaxf(hi_x, x);
                    hi_y = fmaxf(hi_y, y);
                    hi_z = fmaxf(hi_z, z);
                }
                if (transform_indices && transform_indices[idx] != first_node) {
                    mixed_node = 1;
                }
            }

            __shared__ float s_lo[3][kThreads];
            __shared__ float s_hi[3][kThreads];
            __shared__ int s_mixed[kThreads];
            const unsigned tid = threadIdx.x;
            s_lo[0][tid] = lo_x;
            s_lo[1][tid] = lo_y;
            s_lo[2][tid] = lo_z;
            s_hi[0][tid] = hi_x;
            s_hi[1][tid] = hi_y;
            s_hi[2][tid] = hi_z;
            s_mixed[tid] = mixed_node;
            __syncthreads();

            for (unsigned stride = kThreads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    for (int a = 0; a < 3; ++a) {
                        s_lo[a][tid] = fminf(s_lo[a][tid], s_lo[a][tid + stride]);
                        s_hi[a][tid] = fmaxf(s_hi[a][tid], s_hi[a][tid + stride]);
                    }
                    s_mixed[tid] |= s_mixed[tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                PointCloudChunkMeta meta{};
                if (s_lo[0][0] <= s_hi[0][0]) {
                    meta.min_x = s_lo[0][0];
                    meta.min_y = s_lo[1][0];
                    meta.min_z = s_lo[2][0];
                    meta.max_x = s_hi[0][0];
                    meta.max_y = s_hi[1][0];
                    meta.max_z = s_hi[2][0];
                    meta.count = count;
                    meta.node_id = s_mixed[0] ? -1 : (first_node >= 0 ? first_node : 0);
                } else {
                    meta.count = 0;
                    meta.node_id = -1;
                }
                chunks[chunk_idx] = meta;
            }
        }

        // Orders float bits as unsigned so atomicMin/atomicMax reduce floats.
        __device__ unsigned order_key(const float value) {
            const unsigned bits = __float_as_uint(value);
            return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
        }

        float key_value(const unsigned key) {
            const unsigned bits = (key & 0x80000000u) ? key & 0x7fffffffu : ~key;
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }

        __global__ void position_bounds(const float* means, const unsigned char* deleted,
                                        std::size_t count, unsigned* keys) {
            unsigned lo[3] = {~0u, ~0u, ~0u};
            unsigned hi[3] = {0u, 0u, 0u};
            for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                 i += std::size_t(gridDim.x) * blockDim.x) {
                const float* p = means + 3 * i;
                if ((deleted && deleted[i]) || !isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]))
                    continue;
                for (int axis = 0; axis < 3; ++axis) {
                    const unsigned key = order_key(p[axis]);
                    lo[axis] = min(lo[axis], key);
                    hi[axis] = max(hi[axis], key);
                }
            }
            for (int axis = 0; axis < 3; ++axis) {
                for (int offset = 16; offset > 0; offset >>= 1) {
                    lo[axis] = min(lo[axis], __shfl_xor_sync(0xffffffffu, lo[axis], offset));
                    hi[axis] = max(hi[axis], __shfl_xor_sync(0xffffffffu, hi[axis], offset));
                }
            }
            if ((threadIdx.x & 31) == 0) {
                for (int axis = 0; axis < 3; ++axis) {
                    atomicMin(keys + axis, lo[axis]);
                    atomicMax(keys + 3 + axis, hi[axis]);
                }
            }
        }

        // Per-axis min/max over finite rows that `deleted` (nullable) keeps, reduced
        // into six device words of `scratch`. False when no row qualifies.
        bool splat_position_bounds(const float* means, const unsigned char* deleted, std::size_t count,
                                   unsigned* scratch, float out_min[3], float out_max[3], cudaStream_t stream) {
            if (!count)
                return false;
            LFS_CUDA_CHECK(cudaMemsetAsync(scratch, 0xff, 3 * sizeof(unsigned), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(scratch + 3, 0, 3 * sizeof(unsigned), stream));
            const auto blocks = static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 1024));
            position_bounds<<<blocks, 256, 0, stream>>>(means, deleted, count, scratch);
            LFS_CUDA_CHECK(cudaGetLastError());
            unsigned keys[6];
            LFS_CUDA_CHECK(cudaMemcpyAsync(keys, scratch, sizeof(keys), cudaMemcpyDeviceToHost, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (keys[0] > keys[3])
                return false;
            for (int axis = 0; axis < 3; ++axis) {
                out_min[axis] = key_value(keys[axis]);
                out_max[axis] = key_value(keys[3 + axis]);
            }
            return true;
        }

    } // namespace

    void pack_point_cloud_colors_rgba8_host(
        const Tensor& src,
        std::uint32_t* const dst_rgba8,
        const std::size_t row_begin,
        const std::size_t row_count) {
        if (row_count == 0)
            return;
        LFS_ASSERT(src.device() == Device::CPU && src.ndim() == 2 && src.size(1) == 3);
        const Tensor contiguous = src.is_contiguous() ? src : src.contiguous();
        if (contiguous.dtype() == DataType::UInt8) {
            const std::uint8_t* const base = contiguous.ptr<std::uint8_t>() + row_begin * 3;
#pragma omp parallel for schedule(static) if (row_count >= 65536)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(row_count); ++i) {
                const std::uint8_t* p = base + static_cast<std::size_t>(i) * 3;
                dst_rgba8[i] = static_cast<std::uint32_t>(p[0]) |
                               (static_cast<std::uint32_t>(p[1]) << 8) |
                               (static_cast<std::uint32_t>(p[2]) << 16) |
                               0xFF000000u;
            }
        } else {
            const Tensor f32 = contiguous.dtype() == DataType::Float32
                                   ? contiguous
                                   : contiguous.to(DataType::Float32);
            const float* const base = f32.ptr<float>() + row_begin * 3;
#pragma omp parallel for schedule(static) if (row_count >= 65536)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(row_count); ++i) {
                const float* p = base + static_cast<std::size_t>(i) * 3;
                const float r = std::isfinite(p[0]) ? std::clamp(p[0], 0.0f, 1.0f) : 0.0f;
                const float g = std::isfinite(p[1]) ? std::clamp(p[1], 0.0f, 1.0f) : 0.0f;
                const float b = std::isfinite(p[2]) ? std::clamp(p[2], 0.0f, 1.0f) : 0.0f;
                const auto r8 = static_cast<std::uint32_t>(r * 255.0f + 0.5f);
                const auto g8 = static_cast<std::uint32_t>(g * 255.0f + 0.5f);
                const auto b8 = static_cast<std::uint32_t>(b * 255.0f + 0.5f);
                dst_rgba8[i] = r8 | (g8 << 8) | (b8 << 16) | 0xFF000000u;
            }
        }
    }

    void pack_point_cloud_colors_rgba8_cuda(
        const Tensor& src,
        std::uint32_t* const dst_rgba8,
        const std::size_t row_begin,
        const std::size_t row_count,
        const cudaStream_t stream) {
        if (row_count == 0)
            return;
        LFS_ASSERT(src.ndim() == 2 && src.size(1) == 3);
        const GpuBackendScope backend_scope(GpuBackend::CUDA);
        const CUDAStreamGuard stream_guard(stream);

        if (src.device() == Device::GPU) {
            const Tensor contiguous = src.is_contiguous() ? src : src.contiguous();
            contiguous.sync_to_stream(stream);
            if (contiguous.dtype() == DataType::UInt8) {
                const std::uint8_t* const base = contiguous.ptr<std::uint8_t>() + row_begin * 3;
                pack_u8_to_rgba8_kernel<<<blocks_for(row_count), kThreads, 0, stream>>>(
                    base, dst_rgba8, row_count);
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "pack_u8_to_rgba8_kernel");
            } else {
                const Tensor f32 = contiguous.dtype() == DataType::Float32
                                       ? contiguous
                                       : contiguous.to(DataType::Float32);
                const float* const base = f32.ptr<float>() + row_begin * 3;
                pack_f32_to_rgba8_kernel<<<blocks_for(row_count), kThreads, 0, stream>>>(
                    base, dst_rgba8, row_count);
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "pack_f32_to_rgba8_kernel");
            }
            return;
        }

        // CPU source: stream in bounded chunks to avoid large transient RAM/VRAM allocations.
        const Tensor contiguous = src.is_contiguous() ? src : src.contiguous();
        if (contiguous.dtype() == DataType::UInt8) {
            const std::size_t chunk_cap = std::min(row_count, kStreamChunkRows);
            auto stage_gpu = Tensor::empty({chunk_cap * 3}, Device::GPU, DataType::UInt8);
            const std::uint8_t* const host_base = contiguous.ptr<std::uint8_t>() + row_begin * 3;
            for (std::size_t off = 0; off < row_count; off += chunk_cap) {
                const std::size_t n = std::min(chunk_cap, row_count - off);
                LFS_CUDA_CHECK_MSG(
                    cudaMemcpyAsync(stage_gpu.ptr<std::uint8_t>(), host_base + off * 3, n * 3,
                                    cudaMemcpyHostToDevice, stream),
                    "pack_colors_rgba8_cuda H2D u8 chunk");
                pack_u8_to_rgba8_kernel<<<blocks_for(n), kThreads, 0, stream>>>(
                    stage_gpu.ptr<std::uint8_t>(), dst_rgba8 + off, n);
                LFS_CUDA_CHECK_MSG(cudaGetLastError(), "pack_u8_to_rgba8_kernel chunk");
            }
            // Wait before stage_gpu destructor if host_base is pageable memory.
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "pack_colors_rgba8_cuda u8 sync");
            return;
        }

        // CPU Float32 (or other): pack to compact RGBA8 on CPU per chunk (3x less PCIe).
        const std::size_t chunk_cap = std::min(row_count, kStreamChunkRows);
        auto stage_cpu = Tensor::empty({chunk_cap}, Device::CPU, DataType::Int32);
        auto* const stage_ptr = reinterpret_cast<std::uint32_t*>(stage_cpu.ptr<std::int32_t>());
        for (std::size_t off = 0; off < row_count; off += chunk_cap) {
            const std::size_t n = std::min(chunk_cap, row_count - off);
            pack_point_cloud_colors_rgba8_host(contiguous, stage_ptr, row_begin + off, n);
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(dst_rgba8 + off, stage_ptr, n * sizeof(std::uint32_t),
                                cudaMemcpyHostToDevice, stream),
                "pack_colors_rgba8_cuda H2D packed chunk");
            // Ensure stage_cpu is safe to overwrite on the next chunk iteration.
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "pack_colors_rgba8_cuda f32 chunk sync");
        }
    }

    bool build_spatial_point_chunks(
        const Tensor& positions,
        const Tensor& colors,
        const Tensor* const transform_indices,
        float* const dst_positions,
        std::uint32_t* const dst_colors_rgba8,
        std::int32_t* const dst_transform_indices,
        std::uint32_t* const dst_point_order,
        PointCloudChunkMeta* const dst_chunks,
        const std::size_t n_points,
        const cudaStream_t stream) {
        if (n_points == 0 || n_points > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
            return false;

        const bool has_indices = transform_indices != nullptr && transform_indices->is_valid() &&
                                 transform_indices->numel() == n_points;
        const std::size_t pos_temp_bytes = positions.device() == Device::GPU ? 0 : n_points * 12;
        const std::size_t idx_temp_bytes =
            (has_indices && transform_indices->device() != Device::GPU) ? n_points * 4 : 0;
        // Peak transient memory during sort: pos_src + idx_src + keys(in+out) + vals(in+out) + CUB headroom.
        const std::size_t required_vram = pos_temp_bytes + idx_temp_bytes + n_points * 18 + (128ull << 20);
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess)
            return false;
        if (free_vram < required_vram) {
            Tensor::trim_memory_pool();
            if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess || free_vram < required_vram)
                return false;
        }

        const GpuBackendScope backend_scope(GpuBackend::CUDA);
        const CUDAStreamGuard stream_guard(stream);
        const auto n32 = static_cast<std::uint32_t>(n_points);

        // 1. Obtain contiguous CUDA positions.
        Tensor pos_gpu;
        Tensor pos_src_keep;
        const float* pos_src = nullptr;
        if (positions.device() == Device::GPU && positions.is_contiguous() &&
            positions.dtype() == DataType::Float32) {
            positions.sync_to_stream(stream);
            pos_src = positions.ptr<float>();
        } else {
            const Tensor pos_f32 =
                positions.dtype() == DataType::Float32 ? positions : positions.to(DataType::Float32);
            pos_src_keep = pos_f32.is_contiguous() ? pos_f32 : pos_f32.contiguous();
            pos_gpu = Tensor::empty({n_points, std::size_t{3}}, Device::GPU, DataType::Float32);
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(pos_gpu.ptr<float>(), pos_src_keep.ptr<float>(), n_points * sizeof(float) * 3,
                                pos_src_keep.device() == Device::GPU ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                                stream),
                "build_spatial_point_chunks positions upload");
            pos_src = pos_gpu.ptr<float>();
        }

        // 2. Obtain contiguous CUDA transform_indices if provided.
        Tensor idx_gpu;
        Tensor idx_src_keep;
        const std::int32_t* idx_src = nullptr;
        if (has_indices) {
            if (transform_indices->device() == Device::GPU && transform_indices->is_contiguous() &&
                transform_indices->dtype() == DataType::Int32) {
                transform_indices->sync_to_stream(stream);
                idx_src = transform_indices->ptr<std::int32_t>();
            } else {
                const Tensor idx_i32 = transform_indices->dtype() == DataType::Int32
                                           ? *transform_indices
                                           : transform_indices->to(DataType::Int32);
                idx_src_keep = idx_i32.is_contiguous() ? idx_i32 : idx_i32.contiguous();
                idx_gpu = Tensor::empty({n_points}, Device::GPU, DataType::Int32);
                LFS_CUDA_CHECK_MSG(
                    cudaMemcpyAsync(idx_gpu.ptr<std::int32_t>(), idx_src_keep.ptr<std::int32_t>(),
                                    n_points * sizeof(std::int32_t),
                                    idx_src_keep.device() == Device::GPU ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
                                    stream),
                    "build_spatial_point_chunks indices upload");
                idx_src = idx_gpu.ptr<std::int32_t>();
            }
        }

        // 3. Single-pass GPU AABB for Morton normalization.
        auto scratch = Tensor::empty({std::size_t{6}}, Device::GPU, DataType::Int32);
        float bmin[3] = {0.0f, 0.0f, 0.0f};
        float bmax[3] = {1.0f, 1.0f, 1.0f};
        const bool have_bounds = splat_position_bounds(
            pos_src, nullptr, n_points, reinterpret_cast<unsigned*>(scratch.ptr<std::int32_t>()),
            bmin, bmax, stream);
        scratch = {};
        if (!have_bounds)
            return false;

        const float3 lo = make_float3(bmin[0], bmin[1], bmin[2]);
        const float3 inv_extent = make_float3(
            (bmax[0] > bmin[0] + 1e-6f) ? 1.0f / (bmax[0] - bmin[0]) : 0.0f,
            (bmax[1] > bmin[1] + 1e-6f) ? 1.0f / (bmax[1] - bmin[1]) : 0.0f,
            (bmax[2] > bmin[2] + 1e-6f) ? 1.0f / (bmax[2] - bmin[2]) : 0.0f);

        // 4. 21-bit Morton (+ 10-bit node_id) radix sort.
        Tensor sorted_indices = Tensor::empty({n_points}, Device::GPU, DataType::Int32);
        {
            auto keys_in = Tensor::empty({n_points}, Device::GPU, DataType::Int32);
            auto keys_out = Tensor::empty({n_points}, Device::GPU, DataType::Int32);
            auto vals_in = Tensor::empty({n_points}, Device::GPU, DataType::Int32);
            auto* k_in = reinterpret_cast<std::uint32_t*>(keys_in.ptr<std::int32_t>());
            auto* k_out = reinterpret_cast<std::uint32_t*>(keys_out.ptr<std::int32_t>());
            auto* v_in = reinterpret_cast<std::uint32_t*>(vals_in.ptr<std::int32_t>());
            auto* v_out = reinterpret_cast<std::uint32_t*>(sorted_indices.ptr<std::int32_t>());

            morton_keys_kernel<<<blocks_for(n_points), kThreads, 0, stream>>>(
                pos_src, idx_src, k_in, v_in, n32, lo, inv_extent);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "morton_keys_kernel");

            const int end_bit = has_indices ? 31 : 30;
            run_cub_operation<CubWorkspace>("cub::DeviceRadixSort::SortPairs(point_cloud)", stream,
                                            [&](void* workspace, std::size_t& bytes) {
                                                return lfs::core::cuda::DeviceRadixSort::SortPairs(
                                                    workspace, bytes, k_in, k_out, v_in, v_out,
                                                    static_cast<int>(n32), 0, end_bit, stream);
                                            });
        } // Free keys_in, keys_out, vals_in before color pack.

        const auto* const order_ptr =
            reinterpret_cast<const std::uint32_t*>(sorted_indices.ptr<std::int32_t>());

        // 5. Gather positions (+ transform_indices + optional point_order) in progressive chunk order.
        gather_positions_and_meta_kernel<<<blocks_for(n_points), kThreads, 0, stream>>>(
            pos_src, idx_src, order_ptr, dst_positions,
            has_indices ? dst_transform_indices : nullptr,
            dst_point_order, n32);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "gather_positions_and_meta_kernel");

        // Free transient position/index copies before allocating compact color source.
        pos_gpu = {};
        idx_gpu = {};
        pos_src_keep = {};
        idx_src_keep = {};

        // 6. Compute tight per-chunk AABBs and node homogeneity.
        const auto num_chunks = static_cast<unsigned>(
            (n_points + kPointCloudChunkSize - 1) / kPointCloudChunkSize);
        compute_chunk_bounds_kernel<<<num_chunks, kThreads, 0, stream>>>(
            dst_positions, has_indices ? dst_transform_indices : nullptr, dst_chunks, n32);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "compute_chunk_bounds_kernel");

        // 7. Pack colors into transient RGBA8 [N] and gather in matching progressive chunk order.
        auto col_src_gpu = Tensor::empty({n_points}, Device::GPU, DataType::Int32);
        auto* const col_src_ptr = reinterpret_cast<std::uint32_t*>(col_src_gpu.ptr<std::int32_t>());
        pack_point_cloud_colors_rgba8_cuda(colors, col_src_ptr, 0, n_points, stream);
        gather_colors_rgba8_kernel<<<blocks_for(n_points), kThreads, 0, stream>>>(
            col_src_ptr, order_ptr, dst_colors_rgba8, n32);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "gather_colors_rgba8_kernel");
        // Keep temporary CUDA pool tensors alive until the gather completes on `stream`.
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "build_spatial_point_chunks sync");

        return true;
    }

} // namespace lfs::core::cuda
