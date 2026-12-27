/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "tensor_functors.hpp"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>
#include <vector>

namespace lfs::core {
    // Forward declarations
    class Tensor;

    enum class Device : uint8_t;
    enum class DataType : uint8_t;
    enum class ReduceOp : uint8_t;
    enum class LoadOp : uint8_t;
} // namespace lfs::core

// ============= Generic CUDA Operations =============
// Include template implementation for inline instantiation
// Only include in CUDA compilation units - C++ files will link to .cu implementations
#ifdef __CUDACC__
#include "tensor_generic_ops.cuh"
#ifndef LFS_TENSOR_OPS_INSTANTIATION_TU
namespace lfs::core::tensor_ops {
#define LFS_TENSOR_GENERIC_OP_DECL extern template
#include "tensor_generic_op_instantiations.inl"
#undef LFS_TENSOR_GENERIC_OP_DECL
} // namespace lfs::core::tensor_ops
#endif
#include <cfloat>
#define CUDA_INFINITY FLT_MAX
#else
// Forward declaration for C++ files - implementation in tensor_ops.cu
namespace lfs::core::tensor_ops {
    template <typename InT, typename OutT, typename Op>
    LFS_CORE_API void launch_binary_op_generic(const InT* a, const InT* b, OutT* c, size_t n,
                                               Op op, cudaStream_t stream = nullptr);

    template <typename T, typename OutT, typename Op>
    LFS_CORE_API void launch_unary_op_generic(const T* input, OutT* output, size_t n,
                                              Op op, cudaStream_t stream = nullptr);

    template <typename T, typename OutputT, typename Op>
    LFS_CORE_API void launch_scalar_op_generic(const T* data, T scalar, OutputT* result, size_t n,
                                               Op op, cudaStream_t stream = nullptr);
} // namespace lfs::core::tensor_ops
#define CUDA_INFINITY INFINITY
#endif

// ============= CPU Helpers (Generic, Header-Only) =============
namespace lfs::core {
    // CPU helper for unary operations
    template <typename T, typename OutT, typename Op>
    void apply_unary_cpu(const T* input, OutT* output, size_t n, Op op) {
        for (size_t i = 0; i < n; ++i) {
            output[i] = op(input[i]);
        }
    }

    // CPU helper for binary operations
    template <typename T, typename OutputT, typename Op>
    void apply_binary_cpu(const T* a, const T* b, OutputT* c, size_t n, Op op) {
        for (size_t i = 0; i < n; ++i) {
            c[i] = op(a[i], b[i]);
        }
    }
} // namespace lfs::core

namespace lfs::core::tensor_ops {

    // ============= Clamp Scalar Operations =============
    LFS_CORE_API void launch_clamp_scalar(float* data, float min_val, float max_val, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_clamp_fused(const float* src, float* dst, float min_val, float max_val, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_clamp_scalar_int(int* data, int min_val, int max_val, size_t n, cudaStream_t stream);
    // Float16 clamp kernels exist, but host dispatch must reject them until its
    // dtype gate is wired.
    LFS_CORE_API void launch_clamp_scalar_half(__half* data, float min_val, float max_val, size_t n,
                                               cudaStream_t stream);
    LFS_CORE_API void launch_clamp_fused_half(const __half* src, __half* dst, float min_val, float max_val,
                                              size_t n, cudaStream_t stream);

    LFS_CORE_API void launch_reduce_op(const void* input, void* output,
                                       const size_t* shape, size_t rank,
                                       const int* axes, size_t num_axes,
                                       bool keepdim, ReduceOp op,
                                       DataType input_dtype, DataType output_dtype,
                                       cudaStream_t stream);

    // ============= WARP-LEVEL REDUCTIONS (OPTIMIZED) =============
    // Fast reductions using warp shuffle instructions (5-10x faster than CUB for small-medium tensors)
    LFS_CORE_API void launch_warp_reduce_full(const float* input, float* output, size_t n,
                                              ReduceOp op, cudaStream_t stream);

    LFS_CORE_API void launch_warp_segmented_reduce(const float* input, float* output,
                                                   size_t num_segments, size_t segment_size,
                                                   ReduceOp op, cudaStream_t stream);

    LFS_CORE_API void launch_warp_strided_reduce(const float* input, float* output,
                                                 size_t outer_size, size_t reduce_size, size_t inner_size,
                                                 ReduceOp op, cudaStream_t stream);

    LFS_CORE_API void launch_warp_multi_axis_reduce(const float* input, float* output,
                                                    size_t outer_size, size_t reduce_count,
                                                    size_t inner_size,
                                                    ReduceOp op, cudaStream_t stream);

    LFS_CORE_API bool should_use_warp_reduce(size_t n, size_t num_segments);

    // ============= Column Reduction (dim=0 for 2D matrices) =============
    // Faster than transpose+contiguous+reduce for column sums
    LFS_CORE_API void launch_column_reduce(const float* input, float* output,
                                           size_t M, size_t N, ReduceOp op, cudaStream_t stream);

    // ============= Fast general strided reduce (outer, reduce, inner) =============
    // Column-style 2D grid, SM-capped, vectorized where possible. Beats transpose+copy
    // for many large-inner shapes; host heuristic chooses path.
    LFS_CORE_API void launch_strided_reduce_fast(const float* input, float* output,
                                                 size_t outer_size, size_t reduce_size,
                                                 size_t inner_size, ReduceOp op,
                                                 cudaStream_t stream);

    // Host heuristic: true → prefer strided_fast over permute+contiguous.
    [[nodiscard]] LFS_CORE_API bool should_prefer_strided_over_transpose(
        size_t outer_size, size_t reduce_size, size_t inner_size) noexcept;

    // Test/debug hooks for path selection
    enum class ReducePathForTesting : int {
        None = 0,
        StridedFast,
        Transpose,
        Column,
        Default,
    };
    LFS_CORE_API void set_reduce_path_override_for_testing(ReducePathForTesting path) noexcept;
    [[nodiscard]] LFS_CORE_API ReducePathForTesting reduce_path_override_for_testing() noexcept;
    [[nodiscard]] LFS_CORE_API ReducePathForTesting reduce_last_path_for_testing() noexcept;
    LFS_CORE_API void set_reduce_last_path_for_testing(ReducePathForTesting path) noexcept;

    // ============= Direct Scalar Reductions (Fast Path) =============
    LFS_CORE_API float direct_sum_scalar(const float* data, size_t n, cudaStream_t stream);
    LFS_CORE_API float direct_mean_scalar(const float* data, size_t n, cudaStream_t stream);
    LFS_CORE_API float direct_max_scalar(const float* data, size_t n, cudaStream_t stream);
    LFS_CORE_API float direct_min_scalar(const float* data, size_t n, cudaStream_t stream);

    // ============= Load Operations =============
    LFS_CORE_API void launch_load_op(void* output, const size_t* shape, size_t rank,
                                     LoadOp op, const void* args,
                                     DataType dtype, cudaStream_t stream);

    // Unified Type Conversion Template
    template <typename SrcT, typename DstT>
    void launch_convert_type(const SrcT* src, DstT* dst, size_t n, cudaStream_t stream);

    // ============= Broadcasting =============
    LFS_CORE_API void launch_broadcast(const float* src, float* dst,
                                       const size_t* src_shape, const size_t* dst_shape,
                                       size_t src_rank, size_t dst_rank,
                                       size_t dst_elements, cudaStream_t stream);

    LFS_CORE_API void launch_broadcast_bool(const unsigned char* src, unsigned char* dst,
                                            const size_t* src_shape, const size_t* dst_shape,
                                            size_t src_rank, size_t dst_rank,
                                            size_t dst_elements, cudaStream_t stream);

    LFS_CORE_API void launch_broadcast_strided(const float* src, float* dst,
                                               const size_t* src_shape, const size_t* src_strides,
                                               const size_t* dst_shape,
                                               size_t src_rank, size_t dst_rank,
                                               size_t dst_elements, cudaStream_t stream);

    LFS_CORE_API void launch_broadcast_strided_bool(const unsigned char* src, unsigned char* dst,
                                                    const size_t* src_shape, const size_t* src_strides,
                                                    const size_t* dst_shape,
                                                    size_t src_rank, size_t dst_rank,
                                                    size_t dst_elements, cudaStream_t stream);

    LFS_CORE_API void launch_pad(const float* src, float* dst,
                                 const size_t* src_shape, const size_t* src_strides,
                                 const size_t* dst_shape, const size_t* pad_before,
                                 size_t rank, size_t src_elements, cudaStream_t stream);

    // ============= Broadcasting Binary Operations - UNIFIED INTERFACE =============

    // Forward declare operation functors
    template <typename T>
    struct add_op {
        __device__ T operator()(T a, T b) const { return a + b; }
    };
    template <typename T>
    struct sub_op {
        __device__ T operator()(T a, T b) const { return a - b; }
    };
    template <typename T>
    struct mul_op {
        __device__ T operator()(T a, T b) const { return a * b; }
    };
    template <typename T>
    struct div_op {
        __device__ T operator()(T a, T b) const { return a / b; }
    };
    template <typename T>
    struct pow_op {
        __device__ T operator()(T a, T b) const { return powf(a, b); }
    };
    template <typename T>
    struct eq_op {
        __device__ unsigned char operator()(T a, T b) const { return a == b ? 1 : 0; }
    };
    template <typename T>
    struct ne_op {
        __device__ unsigned char operator()(T a, T b) const { return a != b ? 1 : 0; }
    };
    template <typename T>
    struct lt_op {
        __device__ unsigned char operator()(T a, T b) const { return a < b ? 1 : 0; }
    };
    template <typename T>
    struct le_op {
        __device__ unsigned char operator()(T a, T b) const { return a <= b ? 1 : 0; }
    };
    template <typename T>
    struct gt_op {
        __device__ unsigned char operator()(T a, T b) const { return a > b ? 1 : 0; }
    };
    template <typename T>
    struct ge_op {
        __device__ unsigned char operator()(T a, T b) const { return a >= b ? 1 : 0; }
    };
    struct logical_and_op {
        __device__ unsigned char operator()(unsigned char a, unsigned char b) const { return (a && b) ? 1 : 0; }
    };
    struct logical_or_op {
        __device__ unsigned char operator()(unsigned char a, unsigned char b) const { return (a || b) ? 1 : 0; }
    };
    struct logical_xor_op {
        __device__ unsigned char operator()(unsigned char a, unsigned char b) const { return (a != b) ? 1 : 0; }
    };

} // namespace lfs::core::tensor_ops

// Include template implementation for inline instantiation
// Only include in CUDA compilation units - C++ files will link to .cu implementations
#ifdef __CUDACC__
#include "tensor_broadcast_ops.cuh"
#ifndef LFS_TENSOR_BROADCAST_OPS_INSTANTIATION_TU
namespace lfs::core::tensor_ops {
#define LFS_TENSOR_BROADCAST_OP_DECL extern template
#include "tensor_broadcast_op_instantiations.inl"
#undef LFS_TENSOR_BROADCAST_OP_DECL
} // namespace lfs::core::tensor_ops
#endif
#else
// Forward declaration for C++ files - implementation in tensor_broadcast_ops.cu
namespace lfs::core::tensor_ops {
    template <typename T, typename OutputT, typename BinaryOp>
    LFS_CORE_API void launch_broadcast_binary(const T* a, const T* b, OutputT* c,
                                              const size_t* a_shape, const size_t* b_shape, const size_t* c_shape,
                                              size_t a_rank, size_t b_rank, size_t c_rank,
                                              size_t c_elements, BinaryOp op, cudaStream_t stream);
}
#endif

namespace lfs::core::tensor_ops {

    LFS_CORE_API void launch_ieee_round_float(const float* input, float* output,
                                              size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_ieee_maximum_float(const float* lhs, const float* rhs,
                                                float* output, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_ieee_minimum_float(const float* lhs, const float* rhs,
                                                float* output, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_ieee_maximum_float_broadcast(
        const float* lhs, const float* rhs, float* output,
        const size_t* lhs_shape, const size_t* rhs_shape, const size_t* output_shape,
        size_t lhs_rank, size_t rhs_rank, size_t output_rank, size_t output_elements,
        cudaStream_t stream);
    LFS_CORE_API void launch_ieee_minimum_float_broadcast(
        const float* lhs, const float* rhs, float* output,
        const size_t* lhs_shape, const size_t* rhs_shape, const size_t* output_shape,
        size_t lhs_rank, size_t rhs_rank, size_t output_rank, size_t output_elements,
        cudaStream_t stream);

    template <typename UnaryOp>
    void launch_float_unary_with_numeric_policy(const float* input, float* output,
                                                size_t n, UnaryOp op, cudaStream_t stream) {
        if constexpr (std::is_same_v<UnaryOp, ops::round_op>) {
            launch_ieee_round_float(input, output, n, stream);
        } else {
            launch_unary_op_generic(input, output, n, op, stream);
        }
    }

    template <typename BinaryOp>
    void launch_float_binary_with_numeric_policy(const float* lhs, const float* rhs,
                                                 float* output, size_t n, BinaryOp op,
                                                 cudaStream_t stream) {
        if constexpr (std::is_same_v<BinaryOp, ops::maximum_op>) {
            launch_ieee_maximum_float(lhs, rhs, output, n, stream);
        } else if constexpr (std::is_same_v<BinaryOp, ops::minimum_op>) {
            launch_ieee_minimum_float(lhs, rhs, output, n, stream);
        } else {
            launch_binary_op_generic(lhs, rhs, output, n, op, stream);
        }
    }

    template <typename BinaryOp>
    void launch_float_broadcast_with_numeric_policy(
        const float* lhs, const float* rhs, float* output,
        const size_t* lhs_shape, const size_t* rhs_shape, const size_t* output_shape,
        size_t lhs_rank, size_t rhs_rank, size_t output_rank, size_t output_elements,
        BinaryOp op, cudaStream_t stream) {
        if constexpr (std::is_same_v<BinaryOp, ops::maximum_op>) {
            launch_ieee_maximum_float_broadcast(
                lhs, rhs, output, lhs_shape, rhs_shape, output_shape,
                lhs_rank, rhs_rank, output_rank, output_elements, stream);
        } else if constexpr (std::is_same_v<BinaryOp, ops::minimum_op>) {
            launch_ieee_minimum_float_broadcast(
                lhs, rhs, output, lhs_shape, rhs_shape, output_shape,
                lhs_rank, rhs_rank, output_rank, output_elements, stream);
        } else {
            launch_broadcast_binary(
                lhs, rhs, output, lhs_shape, rhs_shape, output_shape,
                lhs_rank, rhs_rank, output_rank, output_elements, op, stream);
        }
    }

    // ============= Matrix Operations =============
    LFS_CORE_API void launch_matmul(const float* a, const float* b, float* c,
                                    size_t m, size_t n, size_t k,
                                    cudaStream_t stream);

    LFS_CORE_API void launch_batch_matmul(const float* a, const float* b, float* c,
                                          size_t batch_size, size_t m, size_t n, size_t k,
                                          cudaStream_t stream);

    LFS_CORE_API void launch_transpose(const float* input, float* output,
                                       size_t rows, size_t cols,
                                       cudaStream_t stream);

    LFS_CORE_API void launch_dot_product(const float* a, const float* b, float* result,
                                         size_t n, cudaStream_t stream);

    // ============= Random Operations =============
    LFS_CORE_API void launch_uniform(float* data, size_t n, float low, float high,
                                     unsigned long long seed, cudaStream_t stream);

    LFS_CORE_API void launch_normal(float* data, size_t n, float mean, float std,
                                    unsigned long long seed, cudaStream_t stream);

    LFS_CORE_API void launch_bernoulli(float* data, size_t n, float p,
                                       unsigned long long seed, cudaStream_t stream);

    LFS_CORE_API void launch_randint(int* data, size_t n, int low, int high,
                                     unsigned long long seed, cudaStream_t stream);

    LFS_CORE_API void launch_multinomial(const float* weights, int64_t* samples,
                                         unsigned long n, unsigned long num_samples, bool replacement,
                                         unsigned long long seed, cudaStream_t stream);

    // ============= Matrix Creation Operations =============
    LFS_CORE_API void launch_eye(float* data, size_t m, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_diag(const float* diagonal, float* matrix, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_extract_diag(const float* matrix, float* diagonal, size_t n, cudaStream_t stream);

    LFS_CORE_API void launch_sgemm(const float* a, const float* b, float* c,
                                   size_t m, size_t n, size_t k, cudaStream_t stream);
    LFS_CORE_API void launch_sgemm_tn(const float* a, const float* b, float* c,
                                      size_t m, size_t n, size_t k, cudaStream_t stream);
    LFS_CORE_API void launch_sgemm_batched(const float* a, const float* b, float* c,
                                           size_t batch, size_t m, size_t n, size_t k,
                                           cudaStream_t stream);
    LFS_CORE_API void launch_sgemm_batched_strided(const float* a, const float* b, float* c,
                                                   size_t batch, size_t m, size_t n, size_t k,
                                                   long long stride_a, long long stride_b, long long stride_c,
                                                   cudaStream_t stream);
    LFS_CORE_API void launch_sgemm_bias_relu(const float* a, const float* b, const float* bias, float* c,
                                             size_t m, size_t n, size_t k, cudaStream_t stream);

    // ============= Masking Operations =============
    LFS_CORE_API void launch_masked_select(const float* input, const unsigned char* mask,
                                           float* output, size_t n, size_t output_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_select(const __half* input, const unsigned char* mask,
                                           __half* output, size_t n, size_t output_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_select(const int32_t* input, const unsigned char* mask,
                                           int32_t* output, size_t n, size_t output_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_select(const int64_t* input, const unsigned char* mask,
                                           int64_t* output, size_t n, size_t output_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_select(const uint8_t* input, const unsigned char* mask,
                                           uint8_t* output, size_t n, size_t output_size, cudaStream_t stream);

    LFS_CORE_API void launch_masked_fill(float* data, const unsigned char* mask,
                                         float value, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_masked_fill(int32_t* data, const unsigned char* mask,
                                         int32_t value, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_masked_fill(int64_t* data, const unsigned char* mask,
                                         int64_t value, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_masked_fill(uint8_t* data, const unsigned char* mask,
                                         uint8_t value, size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_masked_fill(__half* data, const unsigned char* mask,
                                         __half value, size_t n, cudaStream_t stream);

    // Clear entries in a group-valued mask where live_mask is zero. Unlike a
    // logical-and expression this preserves non-zero group ids and writes the
    // destination in place.
    LFS_CORE_API void launch_and_live(uint8_t* mask, const unsigned char* live_mask,
                                      size_t n, cudaStream_t stream);

    LFS_CORE_API void launch_masked_scatter(float* data, const unsigned char* mask,
                                            const float* src, size_t n, size_t src_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_scatter(__half* data, const unsigned char* mask,
                                            const __half* src, size_t n, size_t src_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_scatter(int32_t* data, const unsigned char* mask,
                                            const int32_t* src, size_t n, size_t src_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_scatter(int64_t* data, const unsigned char* mask,
                                            const int64_t* src, size_t n, size_t src_size, cudaStream_t stream);
    LFS_CORE_API void launch_masked_scatter(uint8_t* data, const unsigned char* mask,
                                            const uint8_t* src, size_t n, size_t src_size, cudaStream_t stream);

    LFS_CORE_API void launch_where(const unsigned char* condition,
                                   const float* x, const float* y, float* result,
                                   const size_t* cond_shape, const size_t* x_shape,
                                   const size_t* y_shape, const size_t* result_shape,
                                   size_t cond_rank, size_t x_rank, size_t y_rank, size_t result_rank,
                                   size_t result_elements, cudaStream_t stream);
    LFS_CORE_API void launch_where(const unsigned char* condition,
                                   const uint8_t* x, const uint8_t* y, uint8_t* result,
                                   const size_t* cond_shape, const size_t* x_shape,
                                   const size_t* y_shape, const size_t* result_shape,
                                   size_t cond_rank, size_t x_rank, size_t y_rank, size_t result_rank,
                                   size_t result_elements, cudaStream_t stream);
    LFS_CORE_API void launch_where(const unsigned char* condition,
                                   const int32_t* x, const int32_t* y, int32_t* result,
                                   const size_t* cond_shape, const size_t* x_shape,
                                   const size_t* y_shape, const size_t* result_shape,
                                   size_t cond_rank, size_t x_rank, size_t y_rank, size_t result_rank,
                                   size_t result_elements, cudaStream_t stream);
    LFS_CORE_API void launch_where(const unsigned char* condition,
                                   const uint32_t* x, const uint32_t* y, uint32_t* result,
                                   const size_t* cond_shape, const size_t* x_shape,
                                   const size_t* y_shape, const size_t* result_shape,
                                   size_t cond_rank, size_t x_rank, size_t y_rank, size_t result_rank,
                                   size_t result_elements, cudaStream_t stream);
    LFS_CORE_API void launch_where(const unsigned char* condition,
                                   const int64_t* x, const int64_t* y, int64_t* result,
                                   const size_t* cond_shape, const size_t* x_shape,
                                   const size_t* y_shape, const size_t* result_shape,
                                   size_t cond_rank, size_t x_rank, size_t y_rank, size_t result_rank,
                                   size_t result_elements, cudaStream_t stream);
    LFS_CORE_API void launch_where(const unsigned char* condition,
                                   const __half* x, const __half* y, __half* result,
                                   const size_t* cond_shape, const size_t* x_shape,
                                   const size_t* y_shape, const size_t* result_shape,
                                   size_t cond_rank, size_t x_rank, size_t y_rank, size_t result_rank,
                                   size_t result_elements, cudaStream_t stream);

    LFS_CORE_API void launch_count_nonzero_bool(const unsigned char* data, size_t* count,
                                                size_t n, cudaStream_t stream);

    LFS_CORE_API void launch_count_nonzero_float(const float* data, size_t* count,
                                                 size_t n, cudaStream_t stream);

    // Multi-block device-side count (no host round-trip). Used by Tensor::count_nonzero
    // and the masking wrappers above.
    LFS_CORE_API void launch_count_nonzero_scalar_float(const float* data, size_t* result,
                                                        size_t n, cudaStream_t stream);
    LFS_CORE_API void launch_count_nonzero_scalar_bool(const unsigned char* data, size_t* result,
                                                       size_t n, cudaStream_t stream);

    // ============= Indexing Operations =============
    LFS_CORE_API void launch_index_select(const float* input, const int* indices, float* output,
                                          const size_t* shape, size_t rank, int dim,
                                          size_t index_size, int boundary_mode, cudaStream_t stream);

    LFS_CORE_API void launch_index_select(const int64_t* input, const int* indices, int64_t* output,
                                          const size_t* shape, size_t rank, int dim,
                                          size_t index_size, int boundary_mode, cudaStream_t stream);

    LFS_CORE_API void launch_index_select(const int32_t* input, const int* indices, int32_t* output,
                                          const size_t* shape, size_t rank, int dim,
                                          size_t index_size, int boundary_mode, cudaStream_t stream);

    LFS_CORE_API void launch_index_select(const uint8_t* input, const int* indices, uint8_t* output,
                                          const size_t* shape, size_t rank, int dim,
                                          size_t index_size, int boundary_mode, cudaStream_t stream);

    LFS_CORE_API void launch_gather(const float* input, const int* indices, float* output,
                                    const size_t* input_shape, const size_t* index_shape,
                                    size_t rank, int dim, size_t total_elements,
                                    int boundary_mode, cudaStream_t stream);

    LFS_CORE_API void launch_gather(const int64_t* input, const int* indices, int64_t* output,
                                    const size_t* input_shape, const size_t* index_shape,
                                    size_t rank, int dim, size_t total_elements,
                                    int boundary_mode, cudaStream_t stream);

    LFS_CORE_API void launch_take(const float* input, const int* indices, float* output,
                                  size_t input_size, size_t index_size, cudaStream_t stream);

    // Fused gather + unary operation using thrust::permutation_iterator for zero-copy
    template <typename UnaryOp>
    void launch_gather_fused_unary(const float* input, const int* indices, float* output,
                                   size_t input_size, size_t index_size,
                                   UnaryOp op, cudaStream_t stream = nullptr);

    // Multi-tensor gather using zip_iterator - gather from multiple tensors with same indices
    // Perfect for: gather positions AND colors, or gather multiple Gaussian properties
    LFS_CORE_API void launch_zip_gather_2(const float* input1, const float* input2,
                                          const int* indices,
                                          float* output1, float* output2,
                                          size_t input_size, size_t index_size,
                                          size_t stride1, size_t stride2,
                                          cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_zip_gather_3(const float* input1, const float* input2, const float* input3,
                                          const int* indices,
                                          float* output1, float* output2, float* output3,
                                          size_t input_size, size_t index_size,
                                          size_t stride1, size_t stride2, size_t stride3,
                                          cudaStream_t stream = nullptr);

    // Template declarations for scatter operations
    template <typename T>
    void launch_scatter(T* output, const int* indices, const T* src,
                        const size_t* output_shape, const size_t* index_shape,
                        size_t rank, int dim, size_t total_elements,
                        int scatter_mode, cudaStream_t stream);

    template <typename T>
    void launch_index_fill(T* data, const int* indices, T value,
                           const size_t* shape, size_t rank, int dim,
                           size_t index_size, cudaStream_t stream);

    template <typename T>
    void launch_index_copy(T* data, const int* indices, const T* src,
                           const size_t* shape, size_t rank, int dim,
                           size_t index_size, cudaStream_t stream);

    template <typename T>
    void launch_index_add(T* data, const int* indices, const T* src,
                          const size_t* shape, size_t rank, int dim,
                          size_t index_size, cudaStream_t stream);

    // Explicit instantiation declarations
    extern template void launch_scatter<float>(float*, const int*, const float*, const size_t*, const size_t*, size_t, int, size_t, int, cudaStream_t);
    extern template void launch_scatter<int>(int*, const int*, const int*, const size_t*, const size_t*, size_t, int, size_t, int, cudaStream_t);
    extern template void launch_scatter<uint8_t>(uint8_t*, const int*, const uint8_t*, const size_t*, const size_t*, size_t, int, size_t, int, cudaStream_t);

    extern template void launch_index_add<float>(float*, const int*, const float*, const size_t*, size_t, int, size_t, cudaStream_t);
    extern template void launch_index_add<int>(int*, const int*, const int*, const size_t*, size_t, int, size_t, cudaStream_t);

    extern template void launch_index_copy<float>(float*, const int*, const float*, const size_t*, size_t, int, size_t, cudaStream_t);
    extern template void launch_index_copy<int>(int*, const int*, const int*, const size_t*, size_t, int, size_t, cudaStream_t);
    extern template void launch_index_copy<uint8_t>(uint8_t*, const int*, const uint8_t*, const size_t*, size_t, int, size_t, cudaStream_t);

    extern template void launch_index_fill<float>(float*, const int*, float, const size_t*, size_t, int, size_t, cudaStream_t);
    extern template void launch_index_fill<int>(int*, const int*, int, const size_t*, size_t, int, size_t, cudaStream_t);
    extern template void launch_index_fill<uint8_t>(uint8_t*, const int*, uint8_t, const size_t*, size_t, int, size_t, cudaStream_t);

    LFS_CORE_API void launch_index_put(float* data, const int* indices, const float* values,
                                       size_t data_size, size_t index_size, cudaStream_t stream);

    // index_put_ on device: writes value row k to row indices[k]; negative
    // indices count from the end, out-of-range ones are skipped.
    template <typename T, typename IndexT>
    void launch_index_put_rows(T* data, const IndexT* indices, const T* values,
                               size_t row_size, size_t num_rows, size_t index_size, cudaStream_t stream);

#define LFS_INDEX_PUT_ROWS(T, I) \
    extern template void launch_index_put_rows<T, I>(T*, const I*, const T*, size_t, size_t, size_t, cudaStream_t);
    LFS_INDEX_PUT_ROWS(float, int)
    LFS_INDEX_PUT_ROWS(float, int64_t)
    LFS_INDEX_PUT_ROWS(unsigned char, int)
    LFS_INDEX_PUT_ROWS(unsigned char, int64_t)
    LFS_INDEX_PUT_ROWS(int, int)
    LFS_INDEX_PUT_ROWS(int, int64_t)
    LFS_INDEX_PUT_ROWS(int64_t, int)
    LFS_INDEX_PUT_ROWS(int64_t, int64_t)
#undef LFS_INDEX_PUT_ROWS

    LFS_CORE_API size_t launch_nonzero(const float* data, int64_t* indices,
                                       size_t n, size_t output_size, cudaStream_t stream);

    LFS_CORE_API size_t launch_nonzero_bool(const unsigned char* data, int64_t* indices,
                                            size_t n, size_t output_size, cudaStream_t stream);

    // ============= Cumulative Sum Operation =============
    LFS_CORE_API void launch_cumsum(void* data, const size_t* shape, size_t rank,
                                    int dim, DataType dtype, cudaStream_t stream);

    // ============= Pairwise Distance Operations =============
    LFS_CORE_API void launch_cdist(const float* a, const float* b, float* out,
                                   size_t N, size_t M, size_t D, float p, cudaStream_t stream);

    // ============= Sorting Operations =============
    LFS_CORE_API void launch_sort_1d(float* values, int64_t* indices, size_t n,
                                     bool descending, cudaStream_t stream);

    LFS_CORE_API void launch_sort_2d(float* values, int64_t* indices,
                                     size_t outer_size, size_t dim_size, size_t inner_size,
                                     int dim, bool descending, cudaStream_t stream);

    // ============= Concatenation Operations =============
    LFS_CORE_API void launch_cat_last_dim(void* output, const std::vector<Tensor>& tensors, size_t num_rows,
                                          size_t row_size, size_t element_size, cudaStream_t stream);

    LFS_CORE_API void launch_cat_middle_dim(void* output, const std::vector<Tensor>& tensors, size_t outer_size, size_t inner_size,
                                            int resolved_dim, size_t element_size, cudaStream_t stream);

    LFS_CORE_API void launch_strided_copy(
        const void* input, void* output,
        const size_t* shape, const size_t* strides,
        size_t rank, size_t total_elements,
        DataType dtype, cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_strided_copy_immediate(
        const void* input, void* output,
        const std::vector<size_t>& shape, const std::vector<size_t>& strides,
        size_t total_elements, DataType dtype, cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_strided_upload(
        const void* host_input,
        void* gpu_output,
        const size_t* d_shape,
        const size_t* d_strides,
        size_t rank,
        size_t total_elements,
        DataType dtype,
        cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_strided_scatter(
        const void* input, void* output,
        const size_t* d_shape, const size_t* d_strides,
        size_t rank, size_t total_elements,
        DataType dtype, cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_strided_scatter_immediate(
        const void* input, void* output,
        const std::vector<size_t>& shape, const std::vector<size_t>& strides,
        size_t total_elements, DataType dtype, cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_strided_scatter_int32_to_float32(
        const void* input,
        void* output,
        const size_t* d_shape,
        const size_t* d_strides,
        size_t rank,
        size_t total_elements,
        cudaStream_t stream = nullptr);

    // ============= Strided Fill Operations =============
    // Fill non-contiguous tensors with a constant value (respects strides)
    template <typename T>
    void launch_fill_strided(
        T* data,
        T value,
        const std::vector<size_t>& shape,
        const std::vector<size_t>& strides,
        size_t storage_offset,
        size_t n,
        cudaStream_t stream = nullptr);

    LFS_CORE_API bool has_nan_gpu(const float* data, size_t n, cudaStream_t stream = nullptr);
    LFS_CORE_API bool has_inf_gpu(const float* data, size_t n, cudaStream_t stream = nullptr);
    LFS_CORE_API bool release_nan_check_thread_buffers() noexcept;
    LFS_CORE_API void set_nan_check_host_allocation_failure_for_testing(bool fail);

    // ============= Fused Affine Transform =============
    LFS_CORE_API void launch_fused_affine_transform(const float* input, float* output,
                                                    size_t n, float a, float b,
                                                    cudaStream_t stream = nullptr);

    // ============= Fused Pointwise Chain =============
    static constexpr int FUSED_POINTWISE_MAX_OPS = 16;

    struct FusedPointwiseOp {
        uint8_t kind = 0;
        float scalar = 0.0f;
        // Device pointer for tensor-binary stages (kinds 4-7). Null for scalar/unary.
        const float* rhs = nullptr;
    };

    struct FusedPointwiseOpChain {
        FusedPointwiseOp ops[FUSED_POINTWISE_MAX_OPS];
        int num_ops = 0;
    };

    // Optional test/diagnostic counter of tensor-lib kernel launches (fused + binary).
    LFS_CORE_API void reset_tensor_kernel_launch_count() noexcept;
    LFS_CORE_API uint64_t tensor_kernel_launch_count() noexcept;
    LFS_CORE_API void record_tensor_kernel_launch(uint64_t n = 1) noexcept;

    LFS_CORE_API void launch_fused_pointwise_chain(const float* input, float* output,
                                                   size_t n, const FusedPointwiseOpChain& chain,
                                                   cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_fused_transform_reduce(const float* input, float* output, size_t n,
                                                    const FusedPointwiseOpChain& chain,
                                                    ReduceOp reduce_op, cudaStream_t stream = nullptr);

    LFS_CORE_API void launch_fused_segmented_transform_reduce(
        const float* input, float* output,
        size_t num_segments, size_t segment_size,
        const FusedPointwiseOpChain& chain,
        ReduceOp reduce_op, cudaStream_t stream = nullptr);

} // namespace lfs::core::tensor_ops
