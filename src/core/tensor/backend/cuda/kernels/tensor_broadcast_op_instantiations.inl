/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

// Canonical explicit instantiation list for launch_broadcast_binary.
// Included inside namespace lfs::core::tensor_ops with
// LFS_TENSOR_BROADCAST_OP_DECL defined to:
//   - `template LFS_CORE_API` in tensor_broadcast_ops.cu (sole owner)
//   - `extern template` in tensor_ops.hpp for all other
//     CUDA translation units so they link against core's exported symbols instead
//     of emitting duplicate definitions (MSVC LNK2005).

#ifndef LFS_TENSOR_BROADCAST_OP_DECL
#error "LFS_TENSOR_BROADCAST_OP_DECL must be defined before including tensor_broadcast_op_instantiations.inl"
#endif

#define LFS_INST_BROADCAST(InT, OutT, Op)                                             \
    LFS_TENSOR_BROADCAST_OP_DECL void launch_broadcast_binary<InT, OutT, Op>(         \
        const InT*, const InT*, OutT*, const size_t*, const size_t*, const size_t*,   \
        size_t, size_t, size_t, size_t, Op, cudaStream_t);

#define LFS_INST_BROADCAST_SAME(Op)                  \
    LFS_INST_BROADCAST(float, float, Op)             \
    LFS_INST_BROADCAST(int, int, Op)                 \
    LFS_INST_BROADCAST(__half, __half, Op)           \
    LFS_INST_BROADCAST(int64_t, int64_t, Op)         \
    LFS_INST_BROADCAST(uint32_t, uint32_t, Op)       \
    LFS_INST_BROADCAST(unsigned char, unsigned char, Op)

#define LFS_INST_BROADCAST_BOOL(Op)                     \
    LFS_INST_BROADCAST(float, unsigned char, Op)        \
    LFS_INST_BROADCAST(int, unsigned char, Op)          \
    LFS_INST_BROADCAST(unsigned char, unsigned char, Op)\
    LFS_INST_BROADCAST(int64_t, unsigned char, Op)      \
    LFS_INST_BROADCAST(uint32_t, unsigned char, Op)     \
    LFS_INST_BROADCAST(__half, unsigned char, Op)

LFS_INST_BROADCAST_SAME(ops::add_op)
LFS_INST_BROADCAST_SAME(ops::sub_op)
LFS_INST_BROADCAST_SAME(ops::mul_op)
LFS_INST_BROADCAST_SAME(ops::div_op)
LFS_INST_BROADCAST_SAME(ops::pow_op)
LFS_INST_BROADCAST_SAME(ops::mod_op)
LFS_INST_BROADCAST_SAME(ops::maximum_op)
LFS_INST_BROADCAST_SAME(ops::minimum_op)

LFS_INST_BROADCAST_BOOL(ops::equal_op)
LFS_INST_BROADCAST_BOOL(ops::not_equal_op)
LFS_INST_BROADCAST_BOOL(ops::less_op)
LFS_INST_BROADCAST_BOOL(ops::less_equal_op)
LFS_INST_BROADCAST_BOOL(ops::greater_op)
LFS_INST_BROADCAST_BOOL(ops::greater_equal_op)
LFS_INST_BROADCAST_BOOL(ops::logical_and_op)
LFS_INST_BROADCAST_BOOL(ops::logical_or_op)
LFS_INST_BROADCAST_BOOL(ops::logical_xor_op)

#undef LFS_INST_BROADCAST
#undef LFS_INST_BROADCAST_SAME
#undef LFS_INST_BROADCAST_BOOL
