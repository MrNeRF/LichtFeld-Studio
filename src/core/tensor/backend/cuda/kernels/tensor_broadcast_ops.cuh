/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/tensor/internal/private_access.hpp"

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor_fwd.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <type_traits>

namespace lfs::core::tensor_ops {

    // ============================================================================
    // BROADCAST PATTERN DETECTION (tiny-cuda-nn style optimization)
    // ============================================================================

    enum class BroadcastPattern {
        Scalar,           // One operand is scalar (size 1)
        Row,              // e.g., (M×N) op (1×N) - broadcast along rows
        Column,           // e.g., (M×N) op (M×1) - broadcast along columns
        Channel3D,        // e.g., (H×W×C) op (1×1×C) - channel-wise broadcast (neural rendering)
        BatchBroadcast3D, // e.g., (B×H×W) op (1×H×W) - batch broadcast (neural networks)
        Generic           // Complex pattern - use generic kernel
    };

    // Detect broadcast pattern for binary operations
    inline BroadcastPattern detect_broadcast_pattern(
        const size_t* a_shape, const size_t* b_shape,
        size_t a_rank, size_t b_rank, size_t c_rank) {

        // Scalar pattern: One operand has size 1
        size_t a_size = 1, b_size = 1;
        for (size_t i = 0; i < a_rank; ++i)
            a_size *= a_shape[i];
        for (size_t i = 0; i < b_rank; ++i)
            b_size *= b_shape[i];

        if (a_size == 1 || b_size == 1) {
            return BroadcastPattern::Scalar;
        }

        // 3D channel-wise pattern: (H×W×C) op (1×1×C)
        if (c_rank == 3 && a_rank == 3 && b_rank == 3) {
            // Check if one operand is (H×W×C) and the other is (1×1×C)
            if (a_shape[0] > 1 && a_shape[1] > 1 &&
                b_shape[0] == 1 && b_shape[1] == 1 &&
                a_shape[2] == b_shape[2]) {
                return BroadcastPattern::Channel3D;
            }
            if (b_shape[0] > 1 && b_shape[1] > 1 &&
                a_shape[0] == 1 && a_shape[1] == 1 &&
                a_shape[2] == b_shape[2]) {
                return BroadcastPattern::Channel3D;
            }
        }

        // 3D batch broadcast pattern: (B×H×W) op (1×H×W)
        // Common in neural networks: batch norm, instance norm, etc.
        if (c_rank == 3 && a_rank == 3 && b_rank == 3) {
            // Check if one operand is (B×H×W) and the other is (1×H×W)
            if (a_shape[0] > 1 && a_shape[1] > 1 && a_shape[2] > 1 &&
                b_shape[0] == 1 && a_shape[1] == b_shape[1] && a_shape[2] == b_shape[2]) {
                return BroadcastPattern::BatchBroadcast3D;
            }
            if (b_shape[0] > 1 && b_shape[1] > 1 && b_shape[2] > 1 &&
                a_shape[0] == 1 && a_shape[1] == b_shape[1] && a_shape[2] == b_shape[2]) {
                return BroadcastPattern::BatchBroadcast3D;
            }
        }

        // 2D patterns only
        if (c_rank != 2)
            return BroadcastPattern::Generic;

        // Row broadcast: (M×N) op (1×N)
        if (a_rank == 2 && b_rank == 2) {
            if (a_shape[0] > 1 && b_shape[0] == 1 && a_shape[1] == b_shape[1]) {
                return BroadcastPattern::Row;
            }
            if (b_shape[0] > 1 && a_shape[0] == 1 && a_shape[1] == b_shape[1]) {
                return BroadcastPattern::Row;
            }
        }

        // Column broadcast: (M×N) op (M×1)
        if (a_rank == 2 && b_rank == 2) {
            if (a_shape[1] > 1 && b_shape[1] == 1 && a_shape[0] == b_shape[0]) {
                return BroadcastPattern::Column;
            }
            if (b_shape[1] > 1 && a_shape[1] == 1 && a_shape[0] == b_shape[0]) {
                return BroadcastPattern::Column;
            }
        }

        return BroadcastPattern::Generic;
    }

    // ============================================================================
    // SPECIALIZED BROADCAST KERNELS (tiny-cuda-nn style vectorized)
    // ============================================================================

#ifdef __CUDACC__ // Only compile CUDA kernels with nvcc

    // Rows narrower than a vector block leave almost every thread of a block-per-row launch idle,
    // so such shapes run one thread per element. Operand kinds: 0 full [M,N], 1 row [1,N],
    // 2 column [M,1].
    inline constexpr size_t kFlatBroadcastWidth = 256;

    template <typename T, typename OutputT, typename BinaryOp>
    __global__ void broadcast_2d_flat_kernel(const T* __restrict__ a, const T* __restrict__ b,
                                             OutputT* __restrict__ c, const size_t M, const size_t N,
                                             const int a_kind, const int b_kind, BinaryOp op) {
        const size_t total = M * N;
        for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
             i += static_cast<size_t>(gridDim.x) * blockDim.x) {
            const size_t row = i / N;
            const size_t col = i - row * N;
            const T av = a[a_kind == 0 ? i : (a_kind == 1 ? col : row)];
            const T bv = b[b_kind == 0 ? i : (b_kind == 1 ? col : row)];
            c[i] = op(av, bv);
        }
    }

    template <typename T, typename OutputT, typename BinaryOp>
    void launch_broadcast_2d_flat(const T* a, const T* b, OutputT* c, const size_t M, const size_t N,
                                  const int a_kind, const int b_kind, BinaryOp op, cudaStream_t stream) {
        constexpr int block_size = 256;
        const size_t blocks = (M * N + block_size - 1) / block_size;
        const auto grid = static_cast<unsigned>(std::min<size_t>(blocks, size_t{1} << 20));
        broadcast_2d_flat_kernel<<<grid, block_size, 0, stream>>>(a, b, c, M, N, a_kind, b_kind, op);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.flat_2d");
    }

    // Scalar broadcast: (M×N) op scalar, vectorized with float4
    template <typename BinaryOp>
    __global__ void broadcast_scalar_kernel_float(
        const float* a, const float* b, float* c,
        size_t a_size, size_t b_size, size_t c_elements,
        BinaryOp op) {
        // 64-bit: blockIdx.x * blockDim.x in 32 bits wraps at 2^32 threads.
        const size_t idx_vec = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t idx = idx_vec * 4;

        if (idx >= c_elements)
            return;

        const float scalar_val = (a_size == 1) ? a[0] : b[0];
        const float* array = (a_size == 1) ? b : a;
        const bool a_is_scalar = (a_size == 1);

        bool array_aligned = (reinterpret_cast<uintptr_t>(&array[idx]) % 16) == 0;
        bool out_aligned = (reinterpret_cast<uintptr_t>(&c[idx]) % 16) == 0;

        if (array_aligned && out_aligned && idx + 3 < c_elements) {
            float4 array_vals = *reinterpret_cast<const float4*>(&array[idx]);

            float4 result;
            if (a_is_scalar) {
                result.x = op(scalar_val, array_vals.x);
                result.y = op(scalar_val, array_vals.y);
                result.z = op(scalar_val, array_vals.z);
                result.w = op(scalar_val, array_vals.w);
            } else {
                result.x = op(array_vals.x, scalar_val);
                result.y = op(array_vals.y, scalar_val);
                result.z = op(array_vals.z, scalar_val);
                result.w = op(array_vals.w, scalar_val);
            }

            *reinterpret_cast<float4*>(&c[idx]) = result;
        } else if (idx < c_elements) {
            for (size_t i = idx; i < c_elements && i < idx + 4; ++i) {
                c[i] = a_is_scalar ? op(scalar_val, array[i]) : op(array[i], scalar_val);
            }
        }
    }

    // Row broadcast: (M×N) op (1×N), vectorized with float4
    template <typename BinaryOp>
    __global__ void broadcast_row_kernel_float(
        const float* a, const float* b, float* c,
        size_t M, size_t N, bool a_is_row,
        BinaryOp op) {
        const size_t row = blockIdx.z * gridDim.y + blockIdx.y;
        if (row >= M)
            return;

        const size_t col_vec = blockIdx.x * blockDim.x + threadIdx.x;
        const size_t col = col_vec * 4;

        const float* row_data = a_is_row ? b : a;
        const float* broadcast_row = a_is_row ? a : b;
        const size_t row_offset = row * N;

        bool rows_aligned = (reinterpret_cast<uintptr_t>(&broadcast_row[0]) % 16) == 0;
        bool data_aligned = (reinterpret_cast<uintptr_t>(&row_data[row_offset]) % 16) == 0;
        bool out_aligned = (reinterpret_cast<uintptr_t>(&c[row_offset]) % 16) == 0;

        if (rows_aligned && data_aligned && out_aligned && col + 3 < N) {
            float4 broadcast_vals = reinterpret_cast<const float4*>(broadcast_row)[col_vec];
            float4 data_vals = reinterpret_cast<const float4*>(&row_data[row_offset])[col_vec];

            float4 result;
            if (a_is_row) {
                result.x = op(broadcast_vals.x, data_vals.x);
                result.y = op(broadcast_vals.y, data_vals.y);
                result.z = op(broadcast_vals.z, data_vals.z);
                result.w = op(broadcast_vals.w, data_vals.w);
            } else {
                result.x = op(data_vals.x, broadcast_vals.x);
                result.y = op(data_vals.y, broadcast_vals.y);
                result.z = op(data_vals.z, broadcast_vals.z);
                result.w = op(data_vals.w, broadcast_vals.w);
            }

            reinterpret_cast<float4*>(&c[row_offset])[col_vec] = result;
        } else if (col < N) {
            for (size_t i = col; i < N && i < col + 4; ++i) {
                const size_t idx = row_offset + i;
                c[idx] = a_is_row ? op(broadcast_row[i], row_data[idx]) : op(row_data[idx], broadcast_row[i]);
            }
        }
    }

    // Row broadcast comparison: (M×N) op (1×N) -> bool, vectorized
    template <typename BinaryOp>
    __global__ void broadcast_row_comparison_kernel(
        const float* a, const float* b, unsigned char* c,
        size_t M, size_t N, bool a_is_row,
        BinaryOp op) {
        const size_t row = blockIdx.z * gridDim.y + blockIdx.y;
        if (row >= M)
            return;

        const size_t col_vec = blockIdx.x * blockDim.x + threadIdx.x;
        const size_t col = col_vec * 4;

        const float* row_data = a_is_row ? b : a;
        const float* broadcast_row = a_is_row ? a : b;
        const size_t row_offset = row * N;

        bool rows_aligned = (reinterpret_cast<uintptr_t>(&broadcast_row[0]) % 16) == 0;
        bool data_aligned = (reinterpret_cast<uintptr_t>(&row_data[row_offset]) % 16) == 0;
        bool out_aligned = (reinterpret_cast<uintptr_t>(&c[row_offset]) % 4) == 0;

        if (rows_aligned && data_aligned && out_aligned && col + 3 < N) {
            float4 broadcast_vals = reinterpret_cast<const float4*>(broadcast_row)[col_vec];
            float4 data_vals = reinterpret_cast<const float4*>(&row_data[row_offset])[col_vec];

            uchar4 result;
            if (a_is_row) {
                result.x = op(broadcast_vals.x, data_vals.x);
                result.y = op(broadcast_vals.y, data_vals.y);
                result.z = op(broadcast_vals.z, data_vals.z);
                result.w = op(broadcast_vals.w, data_vals.w);
            } else {
                result.x = op(data_vals.x, broadcast_vals.x);
                result.y = op(data_vals.y, broadcast_vals.y);
                result.z = op(data_vals.z, broadcast_vals.z);
                result.w = op(data_vals.w, broadcast_vals.w);
            }

            reinterpret_cast<uchar4*>(&c[row_offset])[col_vec] = result;
        } else if (col < N) {
            for (size_t i = col; i < N && i < col + 4; ++i) {
                const size_t idx = row_offset + i;
                c[idx] = a_is_row ? op(broadcast_row[i], row_data[idx]) : op(row_data[idx], broadcast_row[i]);
            }
        }
    }

    // Column broadcast: (M×N) op (M×1), vectorized with float4
    template <typename BinaryOp>
    __global__ void broadcast_column_kernel_float(
        const float* a, const float* b, float* c,
        size_t M, size_t N, bool a_is_col,
        BinaryOp op) {
        const size_t row = blockIdx.z * gridDim.y + blockIdx.y;
        if (row >= M)
            return;

        const size_t col_vec = blockIdx.x * blockDim.x + threadIdx.x;
        const size_t col = col_vec * 4;

        const float* row_data = a_is_col ? b : a;
        const float* col_data = a_is_col ? a : b;
        const float col_val = col_data[row];
        const size_t row_offset = row * N;

        bool data_aligned = (reinterpret_cast<uintptr_t>(&row_data[row_offset]) % 16) == 0;
        bool out_aligned = (reinterpret_cast<uintptr_t>(&c[row_offset]) % 16) == 0;

        if (data_aligned && out_aligned && col + 3 < N) {
            float4 data_vals = reinterpret_cast<const float4*>(&row_data[row_offset])[col_vec];

            float4 result;
            if (a_is_col) {
                result.x = op(col_val, data_vals.x);
                result.y = op(col_val, data_vals.y);
                result.z = op(col_val, data_vals.z);
                result.w = op(col_val, data_vals.w);
            } else {
                result.x = op(data_vals.x, col_val);
                result.y = op(data_vals.y, col_val);
                result.z = op(data_vals.z, col_val);
                result.w = op(data_vals.w, col_val);
            }

            reinterpret_cast<float4*>(&c[row_offset])[col_vec] = result;
        } else if (col < N) {
            for (size_t i = col; i < N && i < col + 4; ++i) {
                const size_t idx = row_offset + i;
                c[idx] = a_is_col ? op(col_val, row_data[idx]) : op(row_data[idx], col_val);
            }
        }
    }

    // Channel3D broadcast: (H×W×C) op (1×1×C), vectorized
    template <typename BinaryOp>
    __global__ void broadcast_channel3d_kernel_float(
        const float* a, const float* b, float* c,
        size_t H, size_t W, size_t C, bool a_is_broadcast,
        BinaryOp op) {
        // 2D grid: process pixels in parallel
        const size_t pixel_idx = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total_pixels = H * W;

        if (pixel_idx >= total_pixels)
            return;

        const size_t pixel_offset = pixel_idx * C;
        const float* pixel_data = a_is_broadcast ? b + pixel_offset : a + pixel_offset;
        const float* channel_vals = a_is_broadcast ? a : b;

        // FAST PATH: RGBA with float4 vectorization (most efficient!)
        if (C == 4) {
            // Check if pointers are 16-byte aligned for float4
            bool pixel_aligned = (reinterpret_cast<uintptr_t>(pixel_data) % 16) == 0;
            bool chan_aligned = (reinterpret_cast<uintptr_t>(channel_vals) % 16) == 0;
            bool out_aligned = (reinterpret_cast<uintptr_t>(&c[pixel_offset]) % 16) == 0;

            if (pixel_aligned && chan_aligned && out_aligned) {
                // Vectorized load: 4 floats in one transaction!
                float4 pixel_vals = *reinterpret_cast<const float4*>(pixel_data);
                float4 chan_vals = *reinterpret_cast<const float4*>(channel_vals);

                float4 result;
                if (a_is_broadcast) {
                    result.x = op(chan_vals.x, pixel_vals.x);
                    result.y = op(chan_vals.y, pixel_vals.y);
                    result.z = op(chan_vals.z, pixel_vals.z);
                    result.w = op(chan_vals.w, pixel_vals.w);
                } else {
                    result.x = op(pixel_vals.x, chan_vals.x);
                    result.y = op(pixel_vals.y, chan_vals.y);
                    result.z = op(pixel_vals.z, chan_vals.z);
                    result.w = op(pixel_vals.w, chan_vals.w);
                }

                *reinterpret_cast<float4*>(&c[pixel_offset]) = result;
                return;
            }
            // Fallback to scalar for unaligned RGBA
        }

        // FAST PATH: RGB (most common case) - fully unrolled
        if (C == 3) {
            float r = pixel_data[0];
            float g = pixel_data[1];
            float b_val = pixel_data[2];

            if (a_is_broadcast) {
                r = op(channel_vals[0], r);
                g = op(channel_vals[1], g);
                b_val = op(channel_vals[2], b_val);
            } else {
                r = op(r, channel_vals[0]);
                g = op(g, channel_vals[1]);
                b_val = op(b_val, channel_vals[2]);
            }

            c[pixel_offset + 0] = r;
            c[pixel_offset + 1] = g;
            c[pixel_offset + 2] = b_val;
            return;
        }

        // FAST PATH: Power-of-2 channels (8, 16, 32, 64, ...) with vectorization
        // Use float4 for every 4 channels (reduces loads by 4×)
        if ((C % 4 == 0) && (C >= 8) && (C <= 128)) {
            // Check alignment for float4 vectorization
            bool pixel_aligned = (reinterpret_cast<uintptr_t>(pixel_data) % 16) == 0;
            bool chan_aligned = (reinterpret_cast<uintptr_t>(channel_vals) % 16) == 0;
            bool out_aligned = (reinterpret_cast<uintptr_t>(&c[pixel_offset]) % 16) == 0;

            if (pixel_aligned && chan_aligned && out_aligned) {
                const size_t num_vec = C / 4; // Number of float4 loads needed

                // Unroll loop for common sizes (C=8, 16, 32, 64)
                if (C <= 64) {
#pragma unroll
                    for (size_t v = 0; v < num_vec; ++v) {
                        float4 pixel_vals = reinterpret_cast<const float4*>(pixel_data)[v];
                        float4 chan_vals = reinterpret_cast<const float4*>(channel_vals)[v];

                        float4 result;
                        if (a_is_broadcast) {
                            result.x = op(chan_vals.x, pixel_vals.x);
                            result.y = op(chan_vals.y, pixel_vals.y);
                            result.z = op(chan_vals.z, pixel_vals.z);
                            result.w = op(chan_vals.w, pixel_vals.w);
                        } else {
                            result.x = op(pixel_vals.x, chan_vals.x);
                            result.y = op(pixel_vals.y, chan_vals.y);
                            result.z = op(pixel_vals.z, chan_vals.z);
                            result.w = op(pixel_vals.w, chan_vals.w);
                        }

                        reinterpret_cast<float4*>(&c[pixel_offset])[v] = result;
                    }
                } else {
                    // No unrolling for very large C (> 64)
                    for (size_t v = 0; v < num_vec; ++v) {
                        float4 pixel_vals = reinterpret_cast<const float4*>(pixel_data)[v];
                        float4 chan_vals = reinterpret_cast<const float4*>(channel_vals)[v];

                        float4 result;
                        if (a_is_broadcast) {
                            result.x = op(chan_vals.x, pixel_vals.x);
                            result.y = op(chan_vals.y, pixel_vals.y);
                            result.z = op(chan_vals.z, pixel_vals.z);
                            result.w = op(chan_vals.w, pixel_vals.w);
                        } else {
                            result.x = op(pixel_vals.x, chan_vals.x);
                            result.y = op(pixel_vals.y, chan_vals.y);
                            result.z = op(pixel_vals.z, chan_vals.z);
                            result.w = op(pixel_vals.w, chan_vals.w);
                        }

                        reinterpret_cast<float4*>(&c[pixel_offset])[v] = result;
                    }
                }
                return;
            }
            // Fall through to scalar path if unaligned
        }

        // GENERIC PATH: Any channel count (small C or unaligned)
        // Use loop unrolling for small C (< 16)
        if (C <= 16) {
#pragma unroll
            for (size_t ch = 0; ch < C; ++ch) {
                c[pixel_offset + ch] = a_is_broadcast ? op(channel_vals[ch], pixel_data[ch]) : op(pixel_data[ch], channel_vals[ch]);
            }
        } else {
            // No unrolling for large C without vectorization
            for (size_t ch = 0; ch < C; ++ch) {
                c[pixel_offset + ch] = a_is_broadcast ? op(channel_vals[ch], pixel_data[ch]) : op(pixel_data[ch], channel_vals[ch]);
            }
        }
    }

    // Channel3D broadcast kernel WITH COALESCED MEMORY ACCESS
    // Pattern: (H×W×C) op (1×1×C) - OPTIMIZED for memory coalescing
    // Each WARP processes one pixel, threads cooperatively handle channels
    // This achieves COALESCED access: threads in warp load CONSECUTIVE channels!
    template <typename BinaryOp>
    __global__ void broadcast_channel3d_coalesced_kernel_float(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ c,
        size_t H, size_t W, size_t C,
        bool a_is_broadcast,
        BinaryOp op) {
        // Shared memory for broadcast channels
        extern __shared__ float s_channels[];

        const float* channel_vals = a_is_broadcast ? a : b;
        const float* pixel_data = a_is_broadcast ? b : a;

        // Load channels into shared memory with vectorization
        for (size_t ch = threadIdx.x * 4; ch + 3 < C; ch += blockDim.x * 4) {
            float4 vals = reinterpret_cast<const float4*>(channel_vals)[ch / 4];
            reinterpret_cast<float4*>(s_channels)[ch / 4] = vals;
        }
        // Handle remainder
        for (size_t ch = (C / 4) * 4 + threadIdx.x; ch < C; ch += blockDim.x) {
            s_channels[ch] = channel_vals[ch];
        }
        __syncthreads();

        // Each warp processes different pixels
        const int warp_id = threadIdx.x / 32;
        const int lane_id = threadIdx.x % 32;
        const int num_warps = blockDim.x / 32;
        const size_t total_pixels = H * W;

        // Assign pixels to warps
        for (size_t pixel = blockIdx.x * num_warps + warp_id;
             pixel < total_pixels;
             pixel += gridDim.x * num_warps) {
            const size_t pixel_offset = pixel * C;

            // Process channels in groups of 32 (one per lane)
            for (size_t ch_base = 0; ch_base < C; ch_base += 32) {
                const size_t ch = ch_base + lane_id;

                if (ch < C) {
                    // COALESCED LOAD: All 32 threads load consecutive channels
                    const float pix_val = pixel_data[pixel_offset + ch];
                    const float chan_val = s_channels[ch];

                    // Compute result
                    const float result = a_is_broadcast ? op(chan_val, pix_val) : op(pix_val, chan_val);

                    // COALESCED STORE: All 32 threads write consecutive channels
                    c[pixel_offset + ch] = result;
                }
            }
        }
    }

    // Channel3D broadcast kernel WITH SHARED MEMORY - llm.c optimization pattern
    // Pattern: (H×W×C) op (1×1×C) where C is small (< 3K floats = 12KB)
    // Loads channel vector ONCE into shared memory, all threads reuse from fast local memory
    // Expected speedup: 2-3× vs global memory version for C <= 128
    template <typename BinaryOp>
    __global__ void broadcast_channel3d_smem_kernel_float(
        const float* a, const float* b, float* c,
        size_t H, size_t W, size_t C, bool a_is_broadcast,
        BinaryOp op) {
        // STEP 1: Allocate shared memory for channel vector
        extern __shared__ float s_channels[];

        const float* channel_vals_global = a_is_broadcast ? a : b;

        // STEP 2: Cooperatively load channel vector into shared memory with VECTORIZATION
        // Use float4 (128-bit) loads when possible for better bandwidth utilization
        const size_t num_vec4 = C / 4;

        // Vectorized loads for aligned portion (C must be multiple of 4)
        if (C % 4 == 0 && (reinterpret_cast<uintptr_t>(channel_vals_global) % 16) == 0) {
            // Load 4 floats per thread using float4
            for (size_t v = threadIdx.x; v < num_vec4; v += blockDim.x) {
                float4 vals = reinterpret_cast<const float4*>(channel_vals_global)[v];
                reinterpret_cast<float4*>(s_channels)[v] = vals;
            }
        } else {
            // Scalar loads for unaligned or non-multiple-of-4 cases
            for (size_t ch = threadIdx.x; ch < C; ch += blockDim.x) {
                s_channels[ch] = channel_vals_global[ch];
            }
        }
        __syncthreads(); // Ensure all threads see the loaded data

        // STEP 3: Process pixels (each thread processes one pixel)
        const size_t pixel_idx = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t total_pixels = H * W;

        if (pixel_idx >= total_pixels)
            return;

        const size_t pixel_offset = pixel_idx * C;
        const float* pixel_data = a_is_broadcast ? b + pixel_offset : a + pixel_offset;

        // STEP 4: Apply operation using FAST shared memory access!

        // FAST PATH: RGBA with float4 vectorization (most efficient!)
        if (C == 4) {
            // Check if pointers are 16-byte aligned for float4
            bool pixel_aligned = (reinterpret_cast<uintptr_t>(pixel_data) % 16) == 0;
            bool out_aligned = (reinterpret_cast<uintptr_t>(&c[pixel_offset]) % 16) == 0;
            // Shared memory is always aligned to 16 bytes

            if (pixel_aligned && out_aligned) {
                // Vectorized load: 4 floats in one transaction!
                float4 pixel_vals = *reinterpret_cast<const float4*>(pixel_data);
                float4 chan_vals = *reinterpret_cast<const float4*>(s_channels);

                float4 result;
                if (a_is_broadcast) {
                    result.x = op(chan_vals.x, pixel_vals.x);
                    result.y = op(chan_vals.y, pixel_vals.y);
                    result.z = op(chan_vals.z, pixel_vals.z);
                    result.w = op(chan_vals.w, pixel_vals.w);
                } else {
                    result.x = op(pixel_vals.x, chan_vals.x);
                    result.y = op(pixel_vals.y, chan_vals.y);
                    result.z = op(pixel_vals.z, chan_vals.z);
                    result.w = op(pixel_vals.w, chan_vals.w);
                }

                *reinterpret_cast<float4*>(&c[pixel_offset]) = result;
                return;
            }
            // Fallback to scalar for unaligned RGBA
        }

        // FAST PATH: RGB (most common case) - fully unrolled
        if (C == 3) {
            float r = pixel_data[0];
            float g = pixel_data[1];
            float b_val = pixel_data[2];

            // Read from SHARED MEMORY (100× faster than global!)
            if (a_is_broadcast) {
                r = op(s_channels[0], r);
                g = op(s_channels[1], g);
                b_val = op(s_channels[2], b_val);
            } else {
                r = op(r, s_channels[0]);
                g = op(g, s_channels[1]);
                b_val = op(b_val, s_channels[2]);
            }

            c[pixel_offset + 0] = r;
            c[pixel_offset + 1] = g;
            c[pixel_offset + 2] = b_val;
            return;
        }

        // FAST PATH: Power-of-2 channels (8, 16, 32, 64, ...) with vectorization
        // Use float4 for every 4 channels (reduces loads by 4×)
        if ((C % 4 == 0) && (C >= 8) && (C <= 128)) {
            // Check alignment for float4 vectorization
            bool pixel_aligned = (reinterpret_cast<uintptr_t>(pixel_data) % 16) == 0;
            bool out_aligned = (reinterpret_cast<uintptr_t>(&c[pixel_offset]) % 16) == 0;

            if (pixel_aligned && out_aligned) {
                const size_t num_vec = C / 4; // Number of float4 loads needed

                // Unroll loop for common sizes (C=8, 16, 32, 64)
                if (C <= 64) {
#pragma unroll
                    for (size_t v = 0; v < num_vec; ++v) {
                        float4 pixel_vals = reinterpret_cast<const float4*>(pixel_data)[v];
                        // SHARED MEMORY ACCESS (100× faster than global!)
                        float4 chan_vals = reinterpret_cast<const float4*>(s_channels)[v];

                        float4 result;
                        if (a_is_broadcast) {
                            result.x = op(chan_vals.x, pixel_vals.x);
                            result.y = op(chan_vals.y, pixel_vals.y);
                            result.z = op(chan_vals.z, pixel_vals.z);
                            result.w = op(chan_vals.w, pixel_vals.w);
                        } else {
                            result.x = op(pixel_vals.x, chan_vals.x);
                            result.y = op(pixel_vals.y, chan_vals.y);
                            result.z = op(pixel_vals.z, chan_vals.z);
                            result.w = op(pixel_vals.w, chan_vals.w);
                        }

                        reinterpret_cast<float4*>(&c[pixel_offset])[v] = result;
                    }
                } else {
                    // No unrolling for very large C (> 64)
                    for (size_t v = 0; v < num_vec; ++v) {
                        float4 pixel_vals = reinterpret_cast<const float4*>(pixel_data)[v];
                        // SHARED MEMORY ACCESS (100× faster than global!)
                        float4 chan_vals = reinterpret_cast<const float4*>(s_channels)[v];

                        float4 result;
                        if (a_is_broadcast) {
                            result.x = op(chan_vals.x, pixel_vals.x);
                            result.y = op(chan_vals.y, pixel_vals.y);
                            result.z = op(chan_vals.z, pixel_vals.z);
                            result.w = op(chan_vals.w, pixel_vals.w);
                        } else {
                            result.x = op(pixel_vals.x, chan_vals.x);
                            result.y = op(pixel_vals.y, chan_vals.y);
                            result.z = op(pixel_vals.z, chan_vals.z);
                            result.w = op(pixel_vals.w, chan_vals.w);
                        }

                        reinterpret_cast<float4*>(&c[pixel_offset])[v] = result;
                    }
                }
                return;
            }
            // Fall through to scalar path if unaligned
        }

        // GENERIC PATH: Any channel count (small C or unaligned)
        // Use loop unrolling for small C (< 16)
        if (C <= 16) {
#pragma unroll
            for (size_t ch = 0; ch < C; ++ch) {
                // SHARED MEMORY ACCESS (100× faster than global!)
                c[pixel_offset + ch] = a_is_broadcast ? op(s_channels[ch], pixel_data[ch]) : op(pixel_data[ch], s_channels[ch]);
            }
        } else {
            // No unrolling for large C without vectorization
            for (size_t ch = 0; ch < C; ++ch) {
                // SHARED MEMORY ACCESS (100× faster than global!)
                c[pixel_offset + ch] = a_is_broadcast ? op(s_channels[ch], pixel_data[ch]) : op(pixel_data[ch], s_channels[ch]);
            }
        }
    }

    // Batch Broadcast 3D kernel - VECTORIZED for neural network patterns
    // Pattern: (B×H×W) op (1×H×W) - broadcast H×W plane across B batches
    // Common in batch normalization, instance normalization
    template <typename BinaryOp>
    __global__ void broadcast_batch3d_kernel_float(
        const float* a, const float* b, float* c,
        size_t B, size_t H, size_t W, bool a_is_broadcast,
        BinaryOp op) {
        // CRITICAL FIX: Handle 3D grids for B > 65535
        const size_t batch = blockIdx.z * gridDim.y + blockIdx.y;
        const size_t elem_vec = blockIdx.x * blockDim.x + threadIdx.x;
        const size_t elem = elem_vec * 4; // Process 4 elements per thread

        const size_t plane_size = H * W;
        if (batch >= B || elem >= plane_size)
            return;

        const size_t batch_offset = batch * plane_size;
        const float* batch_data = a_is_broadcast ? b + batch_offset : a + batch_offset;
        const float* broadcast_plane = a_is_broadcast ? a : b;

        // Check alignment for float4 vectorization
        bool plane_aligned = (reinterpret_cast<uintptr_t>(broadcast_plane) % 16) == 0;
        bool data_aligned = (reinterpret_cast<uintptr_t>(batch_data) % 16) == 0;
        bool out_aligned = (reinterpret_cast<uintptr_t>(&c[batch_offset]) % 16) == 0;

        // Vectorized path: Load 4 floats in one transaction
        if (plane_aligned && data_aligned && out_aligned && elem + 3 < plane_size) {
            float4 broadcast_vals = reinterpret_cast<const float4*>(broadcast_plane)[elem_vec];
            float4 data_vals = reinterpret_cast<const float4*>(batch_data)[elem_vec];

            float4 result;
            if (a_is_broadcast) {
                result.x = op(broadcast_vals.x, data_vals.x);
                result.y = op(broadcast_vals.y, data_vals.y);
                result.z = op(broadcast_vals.z, data_vals.z);
                result.w = op(broadcast_vals.w, data_vals.w);
            } else {
                result.x = op(data_vals.x, broadcast_vals.x);
                result.y = op(data_vals.y, broadcast_vals.y);
                result.z = op(data_vals.z, broadcast_vals.z);
                result.w = op(data_vals.w, broadcast_vals.w);
            }

            reinterpret_cast<float4*>(&c[batch_offset])[elem_vec] = result;
        }
        // Scalar fallback for unaligned data or remainder
        else if (elem < plane_size) {
            for (size_t i = elem; i < plane_size && i < elem + 4; ++i) {
                const size_t idx = batch_offset + i;
                c[idx] = a_is_broadcast ? op(broadcast_plane[i], batch_data[i]) : op(batch_data[i], broadcast_plane[i]);
            }
        }
    }

    // ============================================================================
    // BINARY BROADCAST KERNEL (Generic fallback)
    // ============================================================================

    struct BroadcastBinaryParams {
        size_t a_shape[MAX_TENSOR_RANK];
        size_t b_shape[MAX_TENSOR_RANK];
        size_t c_shape[MAX_TENSOR_RANK];
        int a_rank;
        int b_rank;
        int c_rank;
        size_t c_elements;
    };

    // Same-shape early-out: no index math, optional float4 vectorization.
    template <typename T, typename OutputT, typename BinaryOp>
    __global__ void broadcast_binary_same_shape_kernel(
        const T* __restrict__ a, const T* __restrict__ b, OutputT* __restrict__ c,
        size_t n, BinaryOp op) {
        // 64-bit: blockIdx.x * blockDim.x in 32 bits wraps at 2^32 threads.
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n) {
            c[idx] = op(a[idx], b[idx]);
        }
    }

    template <typename BinaryOp>
    __global__ void broadcast_binary_same_shape_vec4_kernel_float(
        const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
        size_t n, BinaryOp op) {
        // 64-bit: blockIdx.x * blockDim.x in 32 bits wraps at 2^32 threads.
        const size_t vec_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t idx = vec_idx * 4;
        if (idx + 3 < n) {
            float4 av = reinterpret_cast<const float4*>(a)[vec_idx];
            float4 bv = reinterpret_cast<const float4*>(b)[vec_idx];
            float4 out;
            out.x = op(av.x, bv.x);
            out.y = op(av.y, bv.y);
            out.z = op(av.z, bv.z);
            out.w = op(av.w, bv.w);
            reinterpret_cast<float4*>(c)[vec_idx] = out;
        } else if (idx < n) {
            for (size_t i = idx; i < n; ++i) {
                c[i] = op(a[i], b[i]);
            }
        }
    }

    template <typename T, typename OutputT, typename BinaryOp>
    __global__ void broadcast_binary_kernel(
        const T* a, const T* b, OutputT* c, BroadcastBinaryParams params,
        BinaryOp op) {
        // 64-bit: blockIdx.x * blockDim.x in 32 bits wraps at 2^32 threads.
        const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= params.c_elements)
            return;

        // Compute strides inline
        size_t c_strides[MAX_TENSOR_RANK];
        size_t a_strides[MAX_TENSOR_RANK];
        size_t b_strides[MAX_TENSOR_RANK];

        c_strides[params.c_rank - 1] = 1;
        for (int i = params.c_rank - 2; i >= 0; --i) {
            c_strides[i] = c_strides[i + 1] * params.c_shape[i + 1];
        }

        if (params.a_rank > 0) {
            a_strides[params.a_rank - 1] = 1;
            for (int i = params.a_rank - 2; i >= 0; --i) {
                a_strides[i] = a_strides[i + 1] * params.a_shape[i + 1];
            }
        }

        if (params.b_rank > 0) {
            b_strides[params.b_rank - 1] = 1;
            for (int i = params.b_rank - 2; i >= 0; --i) {
                b_strides[i] = b_strides[i + 1] * params.b_shape[i + 1];
            }
        }

        // Broadcast indexing
        size_t a_idx = 0;
        size_t b_idx = 0;
        size_t remaining = idx;

        for (int i = 0; i < params.c_rank; ++i) {
            const size_t c_coord = remaining / c_strides[i];
            remaining %= c_strides[i];

            // Map to a's coordinate
            const int offset_a = params.c_rank - params.a_rank;
            if (i >= offset_a) {
                const int dim = i - offset_a;
                const size_t coord = (params.a_shape[dim] == 1) ? 0 : c_coord;
                a_idx += coord * a_strides[dim];
            }

            // Map to b's coordinate
            const int offset_b = params.c_rank - params.b_rank;
            if (i >= offset_b) {
                const int dim = i - offset_b;
                const size_t coord = (params.b_shape[dim] == 1) ? 0 : c_coord;
                b_idx += coord * b_strides[dim];
            }
        }

        c[idx] = op(a[a_idx], b[b_idx]);
    }

#endif // __CUDACC__

    // ============================================================================
    // BINARY BROADCAST HOST LAUNCHER TEMPLATE (INLINE FOR CORRECT INSTANTIATION)
    // ============================================================================

    template <typename T, typename OutputT, typename BinaryOp>
    void launch_broadcast_binary(const T* a, const T* b, OutputT* c,
                                 const size_t* a_shape, const size_t* b_shape, const size_t* c_shape,
                                 size_t a_rank, size_t b_rank, size_t c_rank,
                                 size_t c_elements, BinaryOp op, cudaStream_t stream) {
        LFS_ASSERT_MSG(a_rank <= MAX_TENSOR_RANK &&
                           b_rank <= MAX_TENSOR_RANK &&
                           c_rank <= MAX_TENSOR_RANK,
                       "Binary broadcast rank exceeds MAX_TENSOR_RANK");
        if (c_elements == 0)
            return;

        // Merge neighbouring dimensions that broadcast the same way, so [n,15,3] op [n,1,1] runs as
        // the column pattern [n,45] op [n,1], and [n,15,3] op [1,1,3] as the row pattern [n*15,3] op [1,3].
        size_t a_merged[MAX_TENSOR_RANK];
        size_t b_merged[MAX_TENSOR_RANK];
        size_t c_merged[MAX_TENSOR_RANK];
        size_t merged_rank = 0;
        int previous_kind = -1;
        for (size_t d = 0; d < c_rank; ++d) {
            const size_t a_dim = d + a_rank >= c_rank ? a_shape[d + a_rank - c_rank] : 1;
            const size_t b_dim = d + b_rank >= c_rank ? b_shape[d + b_rank - c_rank] : 1;
            if (c_shape[d] == 1)
                continue;
            const int kind = (a_dim == 1 ? 1 : 0) | (b_dim == 1 ? 2 : 0);
            if (kind == previous_kind) {
                a_merged[merged_rank - 1] *= a_dim;
                b_merged[merged_rank - 1] *= b_dim;
                c_merged[merged_rank - 1] *= c_shape[d];
            } else {
                a_merged[merged_rank] = a_dim;
                b_merged[merged_rank] = b_dim;
                c_merged[merged_rank] = c_shape[d];
                ++merged_rank;
                previous_kind = kind;
            }
        }
        if (merged_rank == 0) {
            a_merged[0] = b_merged[0] = c_merged[0] = 1;
            merged_rank = 1;
        }
        a_shape = a_merged;
        b_shape = b_merged;
        c_shape = c_merged;
        a_rank = b_rank = c_rank = merged_rank;

        // Use specialized kernels for float→float operations
        constexpr bool use_vectorized_float = std::is_same<T, float>::value && std::is_same<OutputT, float>::value;

        // Use specialized comparison kernels for float→unsigned char operations
        constexpr bool use_vectorized_comparison = std::is_same<T, float>::value && std::is_same<OutputT, unsigned char>::value;

        // FAST PATH: Comparison operations (float→unsigned char)
        if constexpr (use_vectorized_comparison) {
            // Detect broadcast pattern for optimization
            BroadcastPattern pattern = detect_broadcast_pattern(a_shape, b_shape, a_rank, b_rank, c_rank);
            const int block_size = 256;

            // Currently only Row pattern is optimized for comparisons
            // Other patterns fall through to generic kernel
            if (pattern == BroadcastPattern::Row) {
                const size_t M = c_shape[0];
                const size_t N = c_shape[1];
                const bool a_is_row = (a_shape[0] == 1);
#ifdef __CUDACC__
                if (N < kFlatBroadcastWidth) {
                    launch_broadcast_2d_flat(a, b, c, M, N, a_is_row ? 1 : 0, a_is_row ? 0 : 1, op, stream);
                    return;
                }
#endif

                // CRITICAL FIX: Handle M > 65535 by using 3D grid
                const int max_grid_dim = 65535; // CUDA Y/Z dimension limit

                // Each thread processes 4 elements
                const size_t num_vec = (N + 3) / 4;
                const int grid_x = (num_vec + block_size - 1) / block_size;

                dim3 grid;
                if (M <= max_grid_dim) {
                    grid = dim3(grid_x, M);
                } else {
                    // Split M across grid.y and grid.z
                    const int grid_y = max_grid_dim;
                    const int grid_z = (M + max_grid_dim - 1) / max_grid_dim;
                    grid = dim3(grid_x, grid_y, grid_z);
                }

#ifdef __CUDACC__
                broadcast_row_comparison_kernel<<<grid, block_size, 0, stream>>>(
                    a, b, c, M, N, a_is_row, op);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.row_comparison");
#else
                static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
                return;
            }
            // For other patterns, fall through to generic kernel
        }

        if constexpr (use_vectorized_float) {
            // Detect broadcast pattern for optimization
            BroadcastPattern pattern = detect_broadcast_pattern(a_shape, b_shape, a_rank, b_rank, c_rank);
            const int block_size = 256;

            // DEBUG: Disabled for production
            // const char* pattern_names[] = {"Scalar", "Row", "Column", "Channel3D", "Generic"};
            // printf("BROADCAST: Pattern=%s, c_elem=%zu, a_rank=%zu, b_rank=%zu, c_rank=%zu\n",
            //        pattern_names[static_cast<int>(pattern)], c_elements, a_rank, b_rank, c_rank);

            switch (pattern) {
            case BroadcastPattern::Scalar: {
                // Scalar broadcast: (M×N) op scalar - VECTORIZED (4 elements per thread)
                size_t a_size = 1, b_size = 1;
                for (size_t i = 0; i < a_rank; ++i)
                    a_size *= a_shape[i];
                for (size_t i = 0; i < b_rank; ++i)
                    b_size *= b_shape[i];

                // Each thread processes 4 elements, so divide by 4. The count is 64-bit: an int went negative
                // past 2^33 elements.
                const size_t num_vecs = (c_elements + 3) / 4;
                const int grid_size = static_cast<int>((num_vecs + block_size - 1) / block_size);

#ifdef __CUDACC__
                broadcast_scalar_kernel_float<<<grid_size, block_size, 0, stream>>>(
                    a, b, c, a_size, b_size, c_elements, op);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.scalar");
#else
                static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
                return;
            }

            case BroadcastPattern::Row: {
                // Row broadcast: (M×N) op (1×N) - VECTORIZED with float4!
                const size_t M = c_shape[0];
                const size_t N = c_shape[1];
                const bool a_is_row = (a_shape[0] == 1);
#ifdef __CUDACC__
                if (N < kFlatBroadcastWidth) {
                    launch_broadcast_2d_flat(a, b, c, M, N, a_is_row ? 1 : 0, a_is_row ? 0 : 1, op, stream);
                    return;
                }
#endif

                // CRITICAL FIX: Handle M > 65535 by using 3D grid
                const int max_grid_dim = 65535; // CUDA Y/Z dimension limit

                // Each thread processes 4 elements
                const size_t num_vec = (N + 3) / 4;
                const int grid_x = (num_vec + block_size - 1) / block_size;

                dim3 grid;
                if (M <= max_grid_dim) {
                    grid = dim3(grid_x, M);
                } else {
                    // Split M across grid.y and grid.z
                    const int grid_y = max_grid_dim;
                    const int grid_z = (M + max_grid_dim - 1) / max_grid_dim;
                    grid = dim3(grid_x, grid_y, grid_z);
                }

#ifdef __CUDACC__
                broadcast_row_kernel_float<<<grid, block_size, 0, stream>>>(
                    a, b, c, M, N, a_is_row, op);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.row");
#else
                static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
                return;
            }

            case BroadcastPattern::Column: {
                // Column broadcast: (M×N) op (M×1) - VECTORIZED (4 cols per thread)
                const size_t M = c_shape[0];
                const size_t N = c_shape[1];
                const bool a_is_col = (a_shape[1] == 1);
#ifdef __CUDACC__
                if (N < kFlatBroadcastWidth) {
                    launch_broadcast_2d_flat(a, b, c, M, N, a_is_col ? 2 : 0, a_is_col ? 0 : 2, op, stream);
                    return;
                }
#endif

                // CRITICAL FIX: Handle M > 65535 by using 3D grid
                // Each thread processes 4 columns, so divide by 4
                const int max_grid_dim = 65535; // CUDA Y/Z dimension limit
                const int num_col_vecs = (N + 3) / 4;
                const int grid_x = (num_col_vecs + block_size - 1) / block_size;

                dim3 grid;
                if (M <= max_grid_dim) {
                    grid = dim3(grid_x, M);
                } else {
                    // Split M across grid.y and grid.z
                    const int grid_y = max_grid_dim;
                    const int grid_z = (M + max_grid_dim - 1) / max_grid_dim;
                    grid = dim3(grid_x, grid_y, grid_z);
                }

#ifdef __CUDACC__
                broadcast_column_kernel_float<<<grid, block_size, 0, stream>>>(
                    a, b, c, M, N, a_is_col, op);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.column");
#else
                static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
                return;
            }

            case BroadcastPattern::Channel3D: {
                // Channel3D: (H×W×C) op (1×1×C). Heuristic by C:
                //   C <= 8  → per-pixel kernel (best for small C; float4/RGB specials)
                //   C <= 128 and smem fits → smem kernel (channels reused from shared)
                //   else    → coalesced warp kernel (large C, consecutive channels)
                const size_t H = c_shape[0];
                const size_t W = c_shape[1];
                const size_t C = c_shape[2];
                const bool a_is_broadcast = (a_shape[0] == 1 && a_shape[1] == 1);
                const size_t total_pixels = H * W;
                const int max_grid_dim = 65535;

#ifdef __CUDACC__
                constexpr size_t kSmemChannelCap = 3072; // ~12 KiB float smem
                if (C > 8 && C <= kSmemChannelCap) {
                    // Shared-memory kernel: one thread per pixel, channels in smem
                    const int grid_1d = static_cast<int>((total_pixels + block_size - 1) / block_size);
                    dim3 grid;
                    if (grid_1d <= max_grid_dim) {
                        grid = dim3(grid_1d, 1);
                    } else {
                        const int grid_x = (grid_1d + max_grid_dim - 1) / max_grid_dim;
                        const int grid_y = (grid_1d + grid_x - 1) / grid_x;
                        grid = dim3(grid_x, grid_y);
                    }
                    const size_t smem_bytes = C * sizeof(float);
                    broadcast_channel3d_smem_kernel_float<<<grid, block_size, smem_bytes, stream>>>(
                        a, b, c, H, W, C, a_is_broadcast, op);
                    LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.channel3d_smem");
                } else if (C > kSmemChannelCap) {
                    // Coalesced: warps cooperate on channels; pixels assigned to warps
                    const int warps_per_block = block_size / 32;
                    const int grid_1d = static_cast<int>(
                        (total_pixels + static_cast<size_t>(warps_per_block) - 1) /
                        static_cast<size_t>(warps_per_block));
                    const int grid_size = std::max(1, std::min(grid_1d, max_grid_dim));
                    const size_t smem_bytes = C * sizeof(float);
                    broadcast_channel3d_coalesced_kernel_float<<<grid_size, block_size,
                                                                 smem_bytes, stream>>>(
                        a, b, c, H, W, C, a_is_broadcast, op);
                    LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.channel3d_coalesced");
                } else {
                    // Small C (1,3,4,8): original per-pixel kernel with float4 specials
                    const int grid_1d = static_cast<int>((total_pixels + block_size - 1) / block_size);
                    dim3 grid;
                    if (grid_1d <= max_grid_dim) {
                        grid = dim3(grid_1d, 1);
                    } else {
                        const int grid_x = (grid_1d + max_grid_dim - 1) / max_grid_dim;
                        const int grid_y = (grid_1d + grid_x - 1) / grid_x;
                        grid = dim3(grid_x, grid_y);
                    }
                    broadcast_channel3d_kernel_float<<<grid, block_size, 0, stream>>>(
                        a, b, c, H, W, C, a_is_broadcast, op);
                    LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.channel3d");
                }
#else
                static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
                return;
            }

            case BroadcastPattern::BatchBroadcast3D: {
                // Batch broadcast: (B×H×W) op (1×H×W) - VECTORIZED with float4!
                // Common in batch normalization, instance normalization
                const size_t B = c_shape[0];
                const size_t H = c_shape[1];
                const size_t W = c_shape[2];
                const bool a_is_broadcast = (a_shape[0] == 1);

                // CRITICAL FIX: Handle B > 65535 by using 3D grid
                const int max_grid_dim = 65535; // CUDA Y/Z dimension limit

                const size_t plane_size = H * W;
                const size_t num_vec = (plane_size + 3) / 4; // Each thread processes 4 elements
                const int grid_x = (num_vec + block_size - 1) / block_size;

                dim3 grid;
                if (B <= max_grid_dim) {
                    grid = dim3(grid_x, B);
                } else {
                    // Split B across grid.y and grid.z
                    const int grid_y = max_grid_dim;
                    const int grid_z = (B + max_grid_dim - 1) / max_grid_dim;
                    grid = dim3(grid_x, grid_y, grid_z);
                }

#ifdef __CUDACC__
                broadcast_batch3d_kernel_float<<<grid, block_size, 0, stream>>>(
                    a, b, c, B, H, W, a_is_broadcast, op);
                LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.batch3d");
#else
                static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
                return;
            }

            case BroadcastPattern::Generic:
                // Fall through to generic kernel
                break;
            }
        }

        // Generic kernel for all types and complex patterns
        const int block_size = 256;

        // same-shape early-out (no broadcast index math; float4 when aligned)
        bool same_shape = (a_rank == c_rank && b_rank == c_rank);
        if (same_shape) {
            for (size_t i = 0; i < c_rank; ++i) {
                if (a_shape[i] != c_shape[i] || b_shape[i] != c_shape[i]) {
                    same_shape = false;
                    break;
                }
            }
        }
        if (same_shape) {
#ifdef __CUDACC__
            if constexpr (std::is_same_v<T, float> && std::is_same_v<OutputT, float>) {
                const bool a_al = (reinterpret_cast<uintptr_t>(a) % 16) == 0;
                const bool b_al = (reinterpret_cast<uintptr_t>(b) % 16) == 0;
                const bool c_al = (reinterpret_cast<uintptr_t>(c) % 16) == 0;
                if (a_al && b_al && c_al && c_elements >= 4) {
                    const size_t vec_n = (c_elements + 3) / 4;
                    const int grid = static_cast<int>((vec_n + block_size - 1) / block_size);
                    broadcast_binary_same_shape_vec4_kernel_float<<<grid, block_size, 0, stream>>>(
                        a, b, c, c_elements, op);
                    LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.binary_same_shape_vec4");
                    return;
                }
            }
            const int grid = static_cast<int>((c_elements + block_size - 1) / block_size);
            broadcast_binary_same_shape_kernel<<<grid, block_size, 0, stream>>>(
                a, b, c, c_elements, op);
            LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.binary_same_shape");
#else
            static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
            return;
        }

        LFS_ASSERT_MSG(c_rank > 0,
                       "Generic binary broadcast requires a non-scalar output");
        BroadcastBinaryParams params{};
        params.a_rank = static_cast<int>(a_rank);
        params.b_rank = static_cast<int>(b_rank);
        params.c_rank = static_cast<int>(c_rank);
        params.c_elements = c_elements;
        std::copy_n(a_shape, a_rank, params.a_shape);
        std::copy_n(b_shape, b_rank, params.b_shape);
        std::copy_n(c_shape, c_rank, params.c_shape);

        const int grid_size = (c_elements + block_size - 1) / block_size;

#ifdef __CUDACC__
        broadcast_binary_kernel<<<grid_size, block_size, 0, stream>>>(
            a, b, c, params, op);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.binary");
#else
        static_assert(sizeof(T) == 0, "CUDA compiler required for broadcast operations");
#endif
    }

} // namespace lfs::core::tensor_ops
