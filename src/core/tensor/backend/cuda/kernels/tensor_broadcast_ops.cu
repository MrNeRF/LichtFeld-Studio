/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define LFS_TENSOR_BROADCAST_OPS_INSTANTIATION_TU

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor/backend/cuda/kernels/tensor_ops.hpp"
#include "core/tensor/backend/cuda/runtime/memory_pool.hpp"
#include "core/tensor_fwd.hpp"
#include "internal/tensor_functors.hpp"
#include <cuda_runtime.h>

namespace lfs::core::tensor_ops {

    constexpr int BLOCK_SIZE = 256;

    namespace {
        struct ieee_broadcast_maximum_float_op {
            __host__ __device__ float operator()(const float lhs, const float rhs) const {
                return ops::maximum_op{}(lhs, rhs);
            }
        };

        struct ieee_broadcast_minimum_float_op {
            __host__ __device__ float operator()(const float lhs, const float rhs) const {
                return ops::minimum_op{}(lhs, rhs);
            }
        };
    } // namespace

    // Pad kernel params (passed by value, no device alloc)
    struct PadParams {
        size_t src_shape[MAX_TENSOR_RANK];
        size_t src_strides[MAX_TENSOR_RANK];
        size_t dst_strides[MAX_TENSOR_RANK];
        size_t pad_before[MAX_TENSOR_RANK];
        size_t contiguous_strides[MAX_TENSOR_RANK];
        int rank;
        size_t src_elements;
    };

    __global__ void pad_kernel(const float* __restrict__ src, float* __restrict__ dst,
                               const PadParams params) {
        const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= params.src_elements)
            return;

        size_t coords[MAX_TENSOR_RANK];
        size_t remaining = idx;

        for (int i = 0; i < params.rank; ++i) {
            coords[i] = remaining / params.contiguous_strides[i];
            remaining %= params.contiguous_strides[i];
        }

        size_t src_offset = 0;
        size_t dst_offset = 0;
        for (int i = 0; i < params.rank; ++i) {
            src_offset += coords[i] * params.src_strides[i];
            dst_offset += (coords[i] + params.pad_before[i]) * params.dst_strides[i];
        }
        dst[dst_offset] = src[src_offset];
    }

    void launch_pad(const float* src, float* dst,
                    const size_t* src_shape, const size_t* src_strides,
                    const size_t* dst_shape, const size_t* pad_before,
                    const size_t rank, const size_t src_elements, cudaStream_t stream) {
        if (src_elements == 0)
            return;
        LFS_ASSERT_MSG(rank <= MAX_TENSOR_RANK,
                       "Pad rank exceeds MAX_TENSOR_RANK");

        PadParams params{};
        params.rank = static_cast<int>(rank);
        params.src_elements = src_elements;

        for (size_t i = 0; i < rank; ++i) {
            params.src_shape[i] = src_shape[i];
            params.src_strides[i] = src_strides[i];
            params.pad_before[i] = pad_before[i];
        }

        if (rank > 0) {
            params.contiguous_strides[rank - 1] = 1;
            params.dst_strides[rank - 1] = 1;
            for (int i = static_cast<int>(rank) - 2; i >= 0; --i) {
                params.contiguous_strides[i] = params.contiguous_strides[i + 1] * src_shape[i + 1];
                params.dst_strides[i] = params.dst_strides[i + 1] * dst_shape[i + 1];
            }
        }

        const int num_blocks = (src_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;
        pad_kernel<<<num_blocks, BLOCK_SIZE, 0, stream>>>(src, dst, params);
        LFS_CUDA_LAUNCH_CHECK(stream, "tensor.broadcast.pad");
    }

    void launch_ieee_maximum_float_broadcast(
        const float* lhs, const float* rhs, float* output,
        const size_t* lhs_shape, const size_t* rhs_shape, const size_t* output_shape,
        const size_t lhs_rank, const size_t rhs_rank, const size_t output_rank,
        const size_t output_elements, const cudaStream_t stream) {
        launch_broadcast_binary(
            lhs, rhs, output, lhs_shape, rhs_shape, output_shape,
            lhs_rank, rhs_rank, output_rank, output_elements,
            ieee_broadcast_maximum_float_op{}, stream);
    }

    void launch_ieee_minimum_float_broadcast(
        const float* lhs, const float* rhs, float* output,
        const size_t* lhs_shape, const size_t* rhs_shape, const size_t* output_shape,
        const size_t lhs_rank, const size_t rhs_rank, const size_t output_rank,
        const size_t output_elements, const cudaStream_t stream) {
        launch_broadcast_binary(
            lhs, rhs, output, lhs_shape, rhs_shape, output_shape,
            lhs_rank, rhs_rank, output_rank, output_elements,
            ieee_broadcast_minimum_float_op{}, stream);
    }

    // ============================================================================
    // NOTE: launch_broadcast_binary implementation is now in tensor_broadcast_ops.cuh
    // All CUDA kernels and the host function template are defined inline in the header
    // for correct template instantiation with expression template functors.
    // ============================================================================

    // ============================================================================
    // EXPLICIT INSTANTIATIONS FOR C++ FILES
    // C++ files can't see tensor_broadcast_ops.cuh (which is #ifdef __CUDACC__),
    // and non-owner CUDA TUs declare these specializations extern template in
    // tensor_ops.hpp. Keep tensor_broadcast_ops.cu as the sole owner.
    // ============================================================================
#define LFS_TENSOR_BROADCAST_OP_DECL template LFS_CORE_API
#include "tensor_broadcast_op_instantiations.inl"
#undef LFS_TENSOR_BROADCAST_OP_DECL

} // namespace lfs::core::tensor_ops
