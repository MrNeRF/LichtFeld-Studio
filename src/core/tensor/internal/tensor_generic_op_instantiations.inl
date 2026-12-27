/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Canonical explicit instantiation list for launch_*_op_generic.
// Included inside namespace lfs::core::tensor_ops with LFS_TENSOR_GENERIC_OP_DECL
// defined to:
//   - `template LFS_CORE_API` in src/core/tensor/tensor_ops.cu (sole owner)
//   - `extern template` in src/core/tensor/internal/tensor_ops.hpp for all other
//     CUDA translation units so they link against core's exported symbols instead
//     of emitting duplicate definitions (MSVC LNK2005).

#ifndef LFS_TENSOR_GENERIC_OP_DECL
#error "LFS_TENSOR_GENERIC_OP_DECL must be defined before including tensor_generic_op_instantiations.inl"
#endif

#define LFS_INST_UNARY(InT, OutT, ...)                                               \
    LFS_TENSOR_GENERIC_OP_DECL void launch_unary_op_generic<InT, OutT, __VA_ARGS__>( \
        const InT*, OutT*, size_t, __VA_ARGS__, cudaStream_t);

#define LFS_INST_UNARY_SAME(...)              \
    LFS_INST_UNARY(float, float, __VA_ARGS__) \
    LFS_INST_UNARY(int, int, __VA_ARGS__)

#define LFS_INST_UNARY_BOOL(...)                      \
    LFS_INST_UNARY(float, unsigned char, __VA_ARGS__) \
    LFS_INST_UNARY(int, unsigned char, __VA_ARGS__)   \
    LFS_INST_UNARY(unsigned char, unsigned char, __VA_ARGS__)

#define LFS_INST_BINARY(InT, OutT, Op)                                       \
    LFS_TENSOR_GENERIC_OP_DECL void launch_binary_op_generic<InT, OutT, Op>( \
        const InT*, const InT*, OutT*, size_t, Op, cudaStream_t);

#define LFS_INST_BINARY_SAME(Op)          \
    LFS_INST_BINARY(float, float, Op)     \
    LFS_INST_BINARY(int, int, Op)         \
    LFS_INST_BINARY(__half, __half, Op)   \
    LFS_INST_BINARY(int64_t, int64_t, Op) \
    LFS_INST_BINARY(unsigned char, unsigned char, Op)

#define LFS_INST_BINARY_BOOL(Op)                      \
    LFS_INST_BINARY(float, unsigned char, Op)         \
    LFS_INST_BINARY(int, unsigned char, Op)           \
    LFS_INST_BINARY(unsigned char, unsigned char, Op) \
    LFS_INST_BINARY(int64_t, unsigned char, Op)       \
    LFS_INST_BINARY(uint32_t, unsigned char, Op)      \
    LFS_INST_BINARY(__half, unsigned char, Op)

#define LFS_INST_SCALAR_FLOAT(Op)                                               \
    LFS_TENSOR_GENERIC_OP_DECL void launch_scalar_op_generic<float, float, Op>( \
        const float*, float, float*, size_t, Op, cudaStream_t);

// ============= Direct Unary Operations =============
LFS_INST_UNARY_SAME(ops::log_op)
LFS_INST_UNARY_SAME(ops::exp_op)
LFS_INST_UNARY_SAME(ops::abs_op)
LFS_INST_UNARY_SAME(ops::sqrt_op)
LFS_INST_UNARY_SAME(ops::square_op)
LFS_INST_UNARY_SAME(ops::relu_op)
LFS_INST_UNARY_SAME(ops::sigmoid_op)
LFS_INST_UNARY_SAME(ops::neg_op)
LFS_INST_UNARY_SAME(ops::floor_op)
LFS_INST_UNARY_SAME(ops::ceil_op)
LFS_INST_UNARY_SAME(ops::round_op)
LFS_INST_UNARY_SAME(ops::sin_op)
LFS_INST_UNARY_SAME(ops::cos_op)
LFS_INST_UNARY_SAME(ops::tan_op)
LFS_INST_UNARY_SAME(ops::tanh_op)
LFS_INST_UNARY_SAME(ops::sign_op)
LFS_INST_UNARY_SAME(ops::reciprocal_op)
LFS_INST_UNARY_SAME(ops::log2_op)
LFS_INST_UNARY_SAME(ops::log10_op)
LFS_INST_UNARY_SAME(ops::log1p_op)
LFS_INST_UNARY_SAME(ops::exp2_op)
LFS_INST_UNARY_SAME(ops::rsqrt_op)
LFS_INST_UNARY_SAME(ops::asin_op)
LFS_INST_UNARY_SAME(ops::acos_op)
LFS_INST_UNARY_SAME(ops::atan_op)
LFS_INST_UNARY_SAME(ops::sinh_op)
LFS_INST_UNARY_SAME(ops::cosh_op)
LFS_INST_UNARY_SAME(ops::trunc_op)
LFS_INST_UNARY_SAME(ops::gelu_op)
LFS_INST_UNARY_SAME(ops::swish_op)

// Bool-returning direct unary operations
LFS_INST_UNARY_BOOL(ops::logical_not_op)
LFS_INST_UNARY_BOOL(ops::isnan_op)
LFS_INST_UNARY_BOOL(ops::isinf_op)
LFS_INST_UNARY_BOOL(ops::isfinite_op)

// ============= Scalar-Right Unary Operations (float scalar) =============
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::add_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::sub_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::mul_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::div_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::pow_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::mod_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::maximum_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::minimum_op, float>)

LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::equal_op, float>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::not_equal_op, float>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::less_op, float>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::less_equal_op, float>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::greater_op, float>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::greater_equal_op, float>)

// ============= Scalar-Right Unary Operations (int32_t scalar) =============
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::add_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::sub_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::mul_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::div_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::pow_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::mod_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::maximum_op, int32_t>)
LFS_INST_UNARY_SAME(ops::scalar_right_op<ops::minimum_op, int32_t>)

LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::equal_op, int32_t>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::not_equal_op, int32_t>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::less_op, int32_t>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::less_equal_op, int32_t>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::greater_op, int32_t>)
LFS_INST_UNARY_BOOL(ops::scalar_right_op<ops::greater_equal_op, int32_t>)

// ============= Scalar-Left Unary Operations (float scalar) =============
LFS_INST_UNARY_SAME(ops::scalar_left_op<ops::add_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_left_op<ops::sub_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_left_op<ops::mul_op, float>)
LFS_INST_UNARY_SAME(ops::scalar_left_op<ops::div_op, float>)

// ============= Composed Unary Operations =============
LFS_INST_UNARY_SAME(ops::composed_unary_op<ops::exp_op, ops::scalar_right_op<ops::mul_op, float>>)
LFS_INST_UNARY_SAME(ops::composed_unary_op<ops::scalar_right_op<ops::mul_op, float>, ops::abs_op>)
LFS_INST_UNARY_SAME(ops::composed_unary_op<ops::scalar_right_op<ops::mul_op, float>, ops::relu_op>)

// ============= Binary Operations =============
LFS_INST_BINARY_SAME(ops::add_op)
LFS_INST_BINARY_SAME(ops::sub_op)
LFS_INST_BINARY_SAME(ops::mul_op)
LFS_INST_BINARY_SAME(ops::div_op)
LFS_INST_BINARY_SAME(ops::pow_op)
LFS_INST_BINARY_SAME(ops::mod_op)
LFS_INST_BINARY_SAME(ops::maximum_op)
LFS_INST_BINARY_SAME(ops::minimum_op)

LFS_INST_BINARY_BOOL(ops::equal_op)
LFS_INST_BINARY_BOOL(ops::not_equal_op)
LFS_INST_BINARY_BOOL(ops::less_op)
LFS_INST_BINARY_BOOL(ops::less_equal_op)
LFS_INST_BINARY_BOOL(ops::greater_op)
LFS_INST_BINARY_BOOL(ops::greater_equal_op)
LFS_INST_BINARY_BOOL(ops::logical_and_op)
LFS_INST_BINARY_BOOL(ops::logical_or_op)
LFS_INST_BINARY_BOOL(ops::logical_xor_op)

// ============= Scalar Operations =============
LFS_INST_SCALAR_FLOAT(ops::add_op)
LFS_INST_SCALAR_FLOAT(ops::sub_op)
LFS_INST_SCALAR_FLOAT(ops::mul_op)
LFS_INST_SCALAR_FLOAT(ops::div_op)

#undef LFS_INST_UNARY
#undef LFS_INST_UNARY_SAME
#undef LFS_INST_UNARY_BOOL
#undef LFS_INST_BINARY
#undef LFS_INST_BINARY_SAME
#undef LFS_INST_BINARY_BOOL
#undef LFS_INST_SCALAR_FLOAT
