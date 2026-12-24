/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_api.h"
#include "fused_adam_types.h"
#include "kernel_utils.cuh"
#include "utils.h"

#include <stdexcept>

namespace fast_lfs::optimizer {

    namespace {

        constexpr float kShSparseMinU8 = 8.0f;
        constexpr float kShSparseMinS8 = 36.0f;
        constexpr float kShSparseMinVHalf = 0.25f;
        constexpr float kShQ8ZeroExactHiRatio = 127.0f / 128.0f;
        constexpr float kShQ8ZeroExactHiInvRatio = 128.0f / 127.0f;
        constexpr float kShQ16ZeroExactHiRatio = 32767.0f / 32768.0f;
        constexpr float kShQ16ZeroExactHiInvRatio = 32768.0f / 32767.0f;

        __host__ __device__ constexpr unsigned int active_slot_count(const int active_sh_bases) {
            return active_sh_bases > 9 ? 12u : active_sh_bases > 4 ? 6u
                                                                   : 3u;
        }

        // SH-rest gradient of one primitive, read from the swizzled fp32 buffer. ZERO_GRAD clears what it reads.
        template <int ACTIVE_SH_BASES, bool ZERO_GRAD, bool FROM_COLOR>
        struct ShNGradRow {
            static constexpr unsigned int kReorder = fast_lfs::rasterization::config::sh_reorder_size;
            float4* grad4;
            unsigned int slot0;
            unsigned int n_slots; // 0 outside the model

            __device__ __forceinline__ ShNGradRow(
                float* const shN_grad, const ShNColorGradSource&, const unsigned int primitive_idx,
                const bool in_range, const unsigned int sh_layout_slots)
                : grad4(reinterpret_cast<float4*>(shN_grad)),
                  slot0(in_range ? fast_lfs::rasterization::kernels::shAt(primitive_idx, 0u, sh_layout_slots) : 0u),
                  n_slots(in_range && shN_grad != nullptr ? sh_layout_slots : 0u) {}

            static __device__ __forceinline__ bool nonzero(const float4 g) {
                return (__float_as_uint(g.x) | __float_as_uint(g.y) |
                        __float_as_uint(g.z) | __float_as_uint(g.w)) != 0u;
            }

            __device__ __forceinline__ bool any() const {
#pragma unroll
                for (unsigned int k = 0; k < active_slot_count(ACTIVE_SH_BASES); ++k) {
                    if (k >= n_slots)
                        break;
                    if (nonzero(grad4[slot0 + k * kReorder]))
                        return true;
                }
                return false;
            }

            __device__ __forceinline__ void prepare() {}

            __device__ __forceinline__ float4 take(const unsigned int /*k*/, const unsigned int slot) const {
                const float4 g = grad4[slot];
                if constexpr (ZERO_GRAD) {
                    if (nonzero(g))
                        grad4[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                return g;
            }

            __device__ __forceinline__ void discard() const {
                if constexpr (ZERO_GRAD) {
#pragma unroll
                    for (unsigned int k = 0; k < active_slot_count(ACTIVE_SH_BASES); ++k) {
                        if (k >= n_slots)
                            break;
                        (void)take(k, slot0 + k * kReorder);
                    }
                }
            }

            __device__ __forceinline__ auto dense_source() const {
                return fast_lfs::rasterization::kernels::ShNGradFromSwizzle{grad4};
            }
        };

        // The same gradient rebuilt from dL/dcolor and the view direction, so no SH-rest buffer exists at all.
        // Colors are used as they are: 3DGUT's own SH backward has no negative-color gate.
        template <int ACTIVE_SH_BASES>
        struct ShNGradRow<ACTIVE_SH_BASES, false, true> {
            static constexpr int kRest = ACTIVE_SH_BASES - 1;
            const ShNColorGradSource& source;
            unsigned int primitive_idx;
            float3 color;
            // Kept as an array: the compiler otherwise holds every product of the slot loop in registers and spills.
            float basis[kRest];

            __device__ __forceinline__ ShNGradRow(
                float* const /*shN_grad*/, const ShNColorGradSource& src, const unsigned int primitive,
                const bool in_range, const unsigned int /*sh_layout_slots*/)
                : source(src),
                  primitive_idx(primitive),
                  color(make_float3(0.0f, 0.0f, 0.0f)) {
                if (in_range) {
                    const float* const c = src.color_grad + static_cast<size_t>(primitive) * src.color_stride;
                    color = make_float3(c[0], c[1], c[2]);
                }
            }

            __device__ __forceinline__ bool any() const {
                return !(color.x == 0.0f && color.y == 0.0f && color.z == 0.0f);
            }

            __device__ __forceinline__ float3 mean() const {
                const float* const m = source.means + static_cast<size_t>(primitive_idx) * 3u;
                return make_float3(m[0], m[1], m[2]);
            }

            // Camera center -R^T t of the row-major world-to-camera matrix.
            __device__ __forceinline__ float3 camera() const {
                const float* const vm = source.viewmat;
                return make_float3(-(vm[0] * vm[3] + vm[4] * vm[7] + vm[8] * vm[11]),
                                   -(vm[1] * vm[3] + vm[5] * vm[7] + vm[9] * vm[11]),
                                   -(vm[2] * vm[3] + vm[6] * vm[7] + vm[10] * vm[11]));
            }

            template <int I>
            __device__ __forceinline__ void fill_basis(const float3 d) {
                if constexpr (I < kRest) {
                    basis[I] = fast_lfs::rasterization::kernels::shN_coeff_color_grad<I>(
                                   d.x, d.y, d.z, d.x * d.x, d.y * d.y, d.z * d.z, d.x * d.y, d.x * d.z, d.y * d.z,
                                   make_float3(1.0f, 1.0f, 1.0f))
                                   .x;
                    fill_basis<I + 1>(d);
                }
            }

            __device__ __forceinline__ void prepare() {
                fill_basis<0>(fast_lfs::rasterization::kernels::safe_normalize(mean() - camera()));
            }

            // Coefficient i, channel c is cell i * 3 + c; slot k holds cells 4k .. 4k + 3.
            __device__ __forceinline__ float4 take(const unsigned int k, const unsigned int /*slot*/) const {
                const unsigned int coeff = (k * 4u) / 3u;
                const unsigned int channel = (k * 4u) % 3u;
                const float b0 = basis[coeff];
                const float b1 = coeff + 1u < static_cast<unsigned int>(kRest) ? basis[coeff + 1u] : 0.0f;
                if (channel == 0u)
                    return make_float4(b0 * color.x, b0 * color.y, b0 * color.z, b1 * color.x);
                if (channel == 1u)
                    return make_float4(b0 * color.y, b0 * color.z, b1 * color.x, b1 * color.y);
                return make_float4(b0 * color.z, b1 * color.x, b1 * color.y, b1 * color.z);
            }

            __device__ __forceinline__ void discard() const {}

            __device__ __forceinline__ auto dense_source() const {
                using fast_lfs::rasterization::kernels::ShNGradFromColor;
                const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
                return any() ? ShNGradFromColor<ACTIVE_SH_BASES>(mean(), camera(), color, true)
                             : ShNGradFromColor<ACTIVE_SH_BASES>(zero, zero, zero, false);
            }
        };

        template <int ACTIVE_SH_BASES, bool ZERO_GRAD, bool FROM_COLOR>
        __global__ void __launch_bounds__(256, 3) adam_step_shN_joint_from_grad_cu(
            fast_lfs::rasterization::FusedAdamSettings fused_adam,
            float* __restrict__ shN_grad,
            const unsigned int sh_layout_slots,
            const ShNColorGradSource color_source) {
            const unsigned int primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
            using fast_lfs::rasterization::kernels::apply_shN_grads_packed_joint;
            ShNGradRow<ACTIVE_SH_BASES, ZERO_GRAD, FROM_COLOR> grad(
                shN_grad, color_source, primitive_idx,
                primitive_idx < static_cast<unsigned int>(fused_adam.shN.n_primitives), sh_layout_slots);
            apply_shN_grads_packed_joint<ACTIVE_SH_BASES, false>(
                fused_adam, primitive_idx, sh_layout_slots, grad.dense_source());
            grad.discard();
        }

        // Single-pass sparse 8-bit joint shN Adam with exact closed-form lazy catch-up
        // and in-block cold rebound on overflow. Entire zero-grad 256-splat blocks exit
        // after scanning shN_grad; untouched rows in mixed blocks never touch moments/params.
        template <int ACTIVE_SH_BASES, bool VALUE_Q16, bool ZERO_GRAD, bool FROM_COLOR>
        __global__ void __launch_bounds__(256, 3) adam_step_shN_joint_from_grad_lazy_cu(
            const fast_lfs::rasterization::FusedAdamParam p,
            float* __restrict__ shN_grad,
            const unsigned int sh_layout_slots,
            uint16_t* __restrict__ lazy_last_step,
            const int lazy_last_step_n,
            const uint32_t current_step,
            const float beta1,
            const float beta2,
            const float eps,
            const ShNColorGradSource color_source) {
            using C8 = lfs::training::joint_adam::DeviceCodec<8>;
            using VC = lfs::core::sh_value::DeviceCodec16;
            using fast_lfs::rasterization::kernels::compute_lazy_adam_factors;
            using fast_lfs::rasterization::kernels::encode_lazy_step;
            using fast_lfs::rasterization::kernels::lazy_missed_steps;
            using fast_lfs::rasterization::kernels::LazyAdamFactors;
            using fast_lfs::rasterization::kernels::shAt;
            constexpr unsigned int kReorder = fast_lfs::rasterization::config::sh_reorder_size;
            constexpr unsigned int kActiveSlots = active_slot_count(ACTIVE_SH_BASES);
            constexpr unsigned int kActiveCells = static_cast<unsigned int>(ACTIVE_SH_BASES - 1) * 3u;

            const unsigned int bidx = blockIdx.x;
            const unsigned int primitive_idx = bidx * 256u + threadIdx.x;
            const bool in_range = primitive_idx < static_cast<unsigned int>(p.n_primitives);

            const unsigned int slot0 = in_range ? shAt(primitive_idx, 0u, sh_layout_slots) : 0u;
            ShNGradRow<ACTIVE_SH_BASES, ZERO_GRAD, FROM_COLOR> grad(
                shN_grad, color_source, primitive_idx, in_range, sh_layout_slots);
            const bool has_grad = grad.any();
            if (__syncthreads_or(has_grad) == 0)
                return;

            // Prepare joint moment bounds in-place when zero-initialized or degenerate.
            __shared__ float4 sm_mm;
            __shared__ int sm_need_pre_mm;
            __shared__ float2 sm_vmm;
            __shared__ int sm_need_pre_vmm;
            if (threadIdx.x == 0u) {
                const float4 old_mm = *reinterpret_cast<const float4*>(p.joint_bounds + 4u * bidx);
                if (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f) {
                    const float4 init_mm = make_float4(
                        -kShSparseMinU8, kShSparseMinU8 * kShQ8ZeroExactHiRatio, 0.0f, kShSparseMinS8);
                    *reinterpret_cast<float4*>(p.joint_bounds + 4u * bidx) = init_mm;
                    sm_mm = init_mm;
                    sm_need_pre_mm = 0;
                } else if (old_mm.x > 0.0f || old_mm.y < 0.0f || old_mm.z > 0.0f ||
                           old_mm.y <= old_mm.x + 1e-6f || old_mm.w <= old_mm.z + 1e-6f) {
                    const float cur_u = fmaxf(fabsf(old_mm.x), fabsf(old_mm.y) * kShQ8ZeroExactHiInvRatio);
                    const float new_u = fmaxf(cur_u, kShSparseMinU8);
                    const float new_s = fmaxf(old_mm.w, kShSparseMinS8);
                    sm_mm = make_float4(-new_u, new_u * kShQ8ZeroExactHiRatio, 0.0f, new_s);
                    sm_need_pre_mm = 1;
                } else {
                    sm_mm = old_mm;
                    sm_need_pre_mm = 0;
                }

                if constexpr (VALUE_Q16) {
                    const float2 old_vmm = *reinterpret_cast<const float2*>(p.sh_value_bounds + 2u * bidx);
                    if (old_vmm.y <= old_vmm.x + 1e-6f) {
                        const float cur_half =
                            fmaxf(fabsf(old_vmm.x), fabsf(old_vmm.y) * kShQ16ZeroExactHiInvRatio);
                        const float new_half = fmaxf(cur_half, kShSparseMinVHalf);
                        sm_vmm = make_float2(-new_half, new_half * kShQ16ZeroExactHiRatio);
                        sm_need_pre_vmm = 1;
                    } else {
                        sm_vmm = old_vmm;
                        sm_need_pre_vmm = 0;
                    }
                } else {
                    sm_vmm = make_float2(0.0f, 0.0f);
                    sm_need_pre_vmm = 0;
                }
            }
            __syncthreads();

            const float4 mm = sm_mm;
            if (sm_need_pre_mm != 0) {
                const float4 src_mm = *reinterpret_cast<const float4*>(p.joint_bounds + 4u * bidx);
                const float inv_u = 1.0f / fmaxf(mm.y - mm.x, lfs::training::joint_adam::kEpsDevice);
                const float inv_s = 1.0f / fmaxf(mm.w - mm.z, lfs::training::joint_adam::kEpsDevice);
                if (in_range) {
                    for (unsigned int k = 0; k < sh_layout_slots; ++k) {
                        const unsigned int slot = slot0 + k * kReorder;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int64_t cell = static_cast<int64_t>(slot) * 4 + c;
                            const float2 us = C8::decode_us(p.joint_packed, cell, src_mm);
                            C8::encode_us(p.joint_packed, cell, us.x, us.y, mm.x, mm.z, inv_u, inv_s);
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u) {
                    *reinterpret_cast<float4*>(p.joint_bounds + 4u * bidx) = mm;
                }
                __syncthreads();
            }

            const float2 vmm = sm_vmm;
            const unsigned int n_value_cells =
                VALUE_Q16 ? static_cast<unsigned int>(p.sh_value_n_cells) : 0u;
            if constexpr (VALUE_Q16) {
                if (sm_need_pre_vmm != 0) {
                    const float2 src_vmm = *reinterpret_cast<const float2*>(p.sh_value_bounds + 2u * bidx);
                    const float inv_range = 1.0f / fmaxf(vmm.y - vmm.x, lfs::core::sh_value::kEpsDevice);
                    uint16_t* const param_u16 = reinterpret_cast<uint16_t*>(p.param);
                    if (in_range) {
                        for (unsigned int c = 0; c < n_value_cells; ++c) {
                            const unsigned int idx =
                                lfs::core::sh_value::shAtU16(primitive_idx, c, n_value_cells);
                            const float v = VC::decode(param_u16[idx], src_vmm.x, src_vmm.y);
                            const float qf = fminf(
                                fmaxf(roundf(lfs::core::sh_value::kQMaxDevice * (v - vmm.x) * inv_range), 0.0f),
                                lfs::core::sh_value::kQMaxDevice);
                            param_u16[idx] = static_cast<uint16_t>(qf);
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) {
                        *reinterpret_cast<float2*>(p.sh_value_bounds + 2u * bidx) = vmm;
                    }
                    __syncthreads();
                }
            }

            __shared__ float s_sqrt_g2_lut[256];
            __shared__ uint32_t s_over_state[4]; // [0]=flags(bit0:joint,bit1:val), [1]=u, [2]=s, [3]=v
            {
                const float s_dec_lut = (mm.w - mm.z) * C8::kInvQMax;
                s_sqrt_g2_lut[threadIdx.x] =
                    C8::inverse_sqrt_g2(mm.z + static_cast<float>(threadIdx.x) * s_dec_lut);
                if (threadIdx.x < 4u)
                    s_over_state[threadIdx.x] = 0u;
            }
            __syncthreads();

            if (has_grad) {
                float row_step_size = p.step_size;
                bool apply_step = true;
                if (p.frozen_mask != nullptr &&
                    primitive_idx < static_cast<unsigned int>(p.frozen_mask_size) &&
                    p.frozen_mask[primitive_idx]) {
                    if (p.frozen_lr_scale == 0.0f)
                        apply_step = false;
                    else
                        row_step_size *= p.frozen_lr_scale;
                }
                if (apply_step && p.crop_damping_mask != nullptr &&
                    primitive_idx < static_cast<unsigned int>(p.crop_damping_mask_size) &&
                    p.crop_damping_mask[primitive_idx]) {
                    if (p.cropbox_lr_scale == 0.0f)
                        apply_step = false;
                    else
                        row_step_size *= p.cropbox_lr_scale;
                }

                if (!apply_step) {
                    grad.discard();
                } else {
                    grad.prepare();
                    const uint32_t missed =
                        lazy_missed_steps(lazy_last_step, lazy_last_step_n, primitive_idx, current_step);
                    const LazyAdamFactors lazy = compute_lazy_adam_factors(missed, beta1, beta2);
                    const float d2 = lazy.decay2_half * lazy.decay2_half;
                    const float u_span = mm.y - mm.x;
                    const float s_span = mm.w - mm.z;
                    const float u_dec = u_span * C8::kInvQMax;
                    const float u_enc = C8::kQMax / fmaxf(u_span, lfs::training::joint_adam::kEpsDevice);
                    const float s_enc = C8::kQMax / fmaxf(s_span, lfs::training::joint_adam::kEpsDevice);
                    const float bc2 = p.bias_correction2_sqrt_rcp;
                    const float beta1_comp = 1.0f - beta1;
                    const float beta2_comp = 1.0f - beta2;

                    const float v_span = vmm.y - vmm.x;
                    const float v_dec = v_span * (1.0f / 65535.0f);
                    const float v_enc = 65535.0f / fmaxf(v_span, lfs::core::sh_value::kEpsDevice);
                    const bool value_f16 = (!VALUE_Q16) && (p.sh_value_bits == 16);

                    uint2* packed_ptr = reinterpret_cast<uint2*>(p.joint_packed) + slot0;
                    uint16_t* u16_ptr =
                        VALUE_Q16 ? (reinterpret_cast<uint16_t*>(p.param) +
                                     lfs::core::sh_value::shAtU16(primitive_idx, 0u, n_value_cells))
                                  : nullptr;

#pragma unroll 1
                    for (unsigned int k = 0; k < kActiveSlots; ++k) {
                        if (k >= sh_layout_slots)
                            break;
                        const unsigned int slot = slot0 + k * kReorder;
                        const float4 gk = grad.take(k, slot);

                        uint2 m_words = *packed_ptr;
                        const uint2 m_words_orig = m_words;
                        uint32_t q_pack0 = 0u;
                        uint32_t q_pack1 = 0u;
                        float4 pc_nonq16 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if constexpr (VALUE_Q16) {
                            const unsigned int cell0 = k * 4u;
                            const uint32_t q0 =
                                (cell0 + 0u < kActiveCells && cell0 + 0u < n_value_cells) ? u16_ptr[0u] : 0u;
                            const uint32_t q1 =
                                (cell0 + 1u < kActiveCells && cell0 + 1u < n_value_cells) ? u16_ptr[32u] : 0u;
                            const uint32_t q2 =
                                (cell0 + 2u < kActiveCells && cell0 + 2u < n_value_cells) ? u16_ptr[64u] : 0u;
                            const uint32_t q3 =
                                (cell0 + 3u < kActiveCells && cell0 + 3u < n_value_cells) ? u16_ptr[96u] : 0u;
                            q_pack0 = q0 | (q1 << 16u);
                            q_pack1 = q2 | (q3 << 16u);
                        } else {
                            if (value_f16) {
                                const __half* const ph = reinterpret_cast<const __half*>(p.param) + slot * 4u;
                                pc_nonq16 = make_float4(__half2float(ph[0]), __half2float(ph[1]),
                                                        __half2float(ph[2]), __half2float(ph[3]));
                            } else {
                                pc_nonq16 = reinterpret_cast<const float4*>(p.param)[slot];
                            }
                        }

#pragma unroll
                        for (unsigned int c = 0; c < 4u; ++c) {
                            const unsigned int cell_lin = k * 4u + c;
                            if (cell_lin >= kActiveCells)
                                break;
                            const float gci = (c == 0u) ? gk.x : (c == 1u) ? gk.y
                                                             : (c == 2u)   ? gk.z
                                                                           : gk.w;
                            const uint32_t word = (c < 2u) ? m_words.x : m_words.y;
                            const uint32_t shift = (c & 1u) ? 16u : 0u;
                            const uint32_t pair = (word >> shift) & 0xffffu;
                            const float sqrt_g2 = s_sqrt_g2_lut[pair >> 8u];
                            float v_prev = sqrt_g2 * sqrt_g2;
                            if (v_prev == 0.0f && gci == 0.0f)
                                continue;

                            const float u_old = mm.x + static_cast<float>(pair & 0xffu) * u_dec;
                            float m_prev = (v_prev == 0.0f)
                                               ? 0.0f
                                               : u_old * (sqrt_g2 + lfs::training::joint_adam::kEpsDevice);

                            float pci;
                            if constexpr (VALUE_Q16) {
                                if (cell_lin < n_value_cells) {
                                    const uint32_t q_word = (c < 2u) ? q_pack0 : q_pack1;
                                    const uint32_t q_in = (q_word >> ((c & 1u) ? 16u : 0u)) & 0xffffu;
                                    pci = vmm.x + static_cast<float>(q_in) * v_dec;
                                } else {
                                    pci = 0.0f;
                                }
                            } else {
                                pci = (c == 0u) ? pc_nonq16.x : (c == 1u) ? pc_nonq16.y
                                                            : (c == 2u)   ? pc_nonq16.z
                                                                          : pc_nonq16.w;
                            }

                            if (lazy.decay1 < 1.0f && v_prev > 0.0f) {
                                const float denom_old = sqrt_g2 * bc2 + eps;
                                pci -= row_step_size * (m_prev / denom_old) * lazy.coast_sum;
                                m_prev *= lazy.decay1;
                                v_prev *= d2;
                            }

                            const float m_new = beta1 * m_prev + beta1_comp * gci;
                            const float v_new = beta2 * v_prev + beta2_comp * gci * gci;
                            const float sqrt_v_new = sqrtf(fmaxf(v_new, 0.0f));
                            if (m_new != 0.0f && row_step_size != 0.0f) {
                                const float denom = sqrt_v_new * bc2 + eps;
                                pci -= row_step_size * m_new / denom;
                            }

                            const float prim_x = m_new / (sqrt_v_new + lfs::training::joint_adam::kEpsDevice);
                            const float prim_y = C8::forward_sqrt_g2(sqrt_v_new);
                            const float u_norm = (prim_x - mm.x) * u_enc;
                            const float s_norm = (prim_y - mm.z) * s_enc;
                            if (u_norm < 0.0f || u_norm > C8::kQMax || s_norm < 0.0f || s_norm > C8::kQMax) {
                                atomicOr(&s_over_state[0], 1u);
                                const float ax = fabsf(prim_x);
                                if (isfinite(ax))
                                    atomicMax(&s_over_state[1], __float_as_uint(ax));
                                if (prim_y > 0.0f && isfinite(prim_y))
                                    atomicMax(&s_over_state[2], __float_as_uint(prim_y));
                            }

                            const uint32_t u_q = static_cast<uint32_t>(fminf(fmaxf(roundf(u_norm), 0.0f), C8::kQMax));
                            const uint32_t s_q = static_cast<uint32_t>(fminf(fmaxf(roundf(s_norm), 0.0f), C8::kQMax));
                            const uint32_t out_pair = u_q | (s_q << 8u);
                            if (c < 2u) {
                                m_words.x = (m_words.x & ~(0xffffu << shift)) | (out_pair << shift);
                            } else {
                                m_words.y = (m_words.y & ~(0xffffu << shift)) | (out_pair << shift);
                            }

                            if constexpr (VALUE_Q16) {
                                if (cell_lin < n_value_cells) {
                                    const float v_norm = (pci - vmm.x) * v_enc;
                                    if (v_norm < 0.0f || v_norm > lfs::core::sh_value::kQMaxDevice) {
                                        atomicOr(&s_over_state[0], 2u);
                                        const float av = fabsf(pci);
                                        if (isfinite(av))
                                            atomicMax(&s_over_state[3], __float_as_uint(av));
                                    }
                                    const float qf = fminf(fmaxf(roundf(v_norm), 0.0f), lfs::core::sh_value::kQMaxDevice);
                                    const uint32_t q_out = static_cast<uint32_t>(static_cast<uint16_t>(qf));
                                    const uint32_t q_old =
                                        (((c < 2u) ? q_pack0 : q_pack1) >> ((c & 1u) ? 16u : 0u)) & 0xffffu;
                                    if (q_out != q_old)
                                        u16_ptr[c * 32u] = static_cast<uint16_t>(q_out);
                                }
                            } else {
                                if (c == 0u)
                                    pc_nonq16.x = pci;
                                else if (c == 1u)
                                    pc_nonq16.y = pci;
                                else if (c == 2u)
                                    pc_nonq16.z = pci;
                                else
                                    pc_nonq16.w = pci;
                            }
                        }

                        if (m_words.x != m_words_orig.x || m_words.y != m_words_orig.y) {
                            *packed_ptr = m_words;
                        }
                        if constexpr (!VALUE_Q16) {
                            if (value_f16) {
                                __half* const ph = reinterpret_cast<__half*>(p.param) + slot * 4u;
                                ph[0] = __float2half(pc_nonq16.x);
                                ph[1] = __float2half(pc_nonq16.y);
                                ph[2] = __float2half(pc_nonq16.z);
                                ph[3] = __float2half(pc_nonq16.w);
                            } else {
                                reinterpret_cast<float4*>(p.param)[slot] = pc_nonq16;
                            }
                        }
                        packed_ptr += kReorder;
                        if constexpr (VALUE_Q16) {
                            u16_ptr += 128u;
                        }
                    }

                    if (lazy_last_step != nullptr && current_step > 0u &&
                        primitive_idx < static_cast<unsigned int>(lazy_last_step_n)) {
                        lazy_last_step[primitive_idx] = encode_lazy_step(current_step);
                    }
                }
            }

            __syncthreads();
            const uint32_t ov = s_over_state[0];
            if (ov == 0u)
                return;

            // Cold in-block rebound when any active thread overflowed joint or q16 value bounds.
            if ((ov & 1u) != 0u) {
                __shared__ float4 sm_new_mm;
                if (threadIdx.x == 0u) {
                    const float cur_u = fmaxf(fabsf(mm.x), fabsf(mm.y) * kShQ8ZeroExactHiInvRatio);
                    const float need_u = __uint_as_float(s_over_state[1]);
                    const float need_s = __uint_as_float(s_over_state[2]);
                    const float new_u =
                        fmaxf(cur_u, fmaxf(need_u * kShQ8ZeroExactHiInvRatio * 1.25f, kShSparseMinU8));
                    const float new_s = fmaxf(mm.w, fmaxf(need_s + 2.0f, kShSparseMinS8));
                    sm_new_mm = make_float4(-new_u, new_u * kShQ8ZeroExactHiRatio, 0.0f, new_s);
                }
                __syncthreads();
                const float4 new_mm = sm_new_mm;
                const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
                const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);
                if (in_range) {
                    for (unsigned int k = 0; k < sh_layout_slots; ++k) {
                        const unsigned int slot = slot0 + k * kReorder;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int64_t cell = static_cast<int64_t>(slot) * 4 + c;
                            const float2 us = C8::decode_us(p.joint_packed, cell, mm);
                            C8::encode_us(p.joint_packed, cell, us.x, us.y, new_mm.x, new_mm.z, inv_u, inv_s);
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u) {
                    *reinterpret_cast<float4*>(p.joint_bounds + 4u * bidx) = new_mm;
                }
            }

            if constexpr (VALUE_Q16) {
                if ((ov & 2u) != 0u) {
                    __shared__ float2 sm_new_vmm;
                    if (threadIdx.x == 0u) {
                        const float cur_half =
                            fmaxf(fabsf(vmm.x), fabsf(vmm.y) * kShQ16ZeroExactHiInvRatio);
                        const float need_v = __uint_as_float(s_over_state[3]);
                        const float new_half = fmaxf(
                            cur_half, fmaxf(need_v * kShQ16ZeroExactHiInvRatio * 1.25f, kShSparseMinVHalf));
                        sm_new_vmm = make_float2(-new_half, new_half * kShQ16ZeroExactHiRatio);
                    }
                    __syncthreads();
                    const float2 new_vmm = sm_new_vmm;
                    const float inv_range = 1.0f / fmaxf(new_vmm.y - new_vmm.x, lfs::core::sh_value::kEpsDevice);
                    uint16_t* const param_u16 = reinterpret_cast<uint16_t*>(p.param);
                    if (in_range) {
                        for (unsigned int c = 0; c < n_value_cells; ++c) {
                            const unsigned int idx =
                                lfs::core::sh_value::shAtU16(primitive_idx, c, n_value_cells);
                            const float v = VC::decode(param_u16[idx], vmm.x, vmm.y);
                            const float qf = fminf(
                                fmaxf(roundf(lfs::core::sh_value::kQMaxDevice * (v - new_vmm.x) * inv_range), 0.0f),
                                lfs::core::sh_value::kQMaxDevice);
                            param_u16[idx] = static_cast<uint16_t>(qf);
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) {
                        *reinterpret_cast<float2*>(p.sh_value_bounds + 2u * bidx) = new_vmm;
                    }
                }
            }
        }

        __global__ void tighten_shN_joint_bounds_standalone_cu(
            uint8_t* __restrict__ packed,
            float* __restrict__ bounds,
            const unsigned int n_prims,
            const unsigned int sh_layout_slots) {
            using C8 = lfs::training::joint_adam::DeviceCodec<8>;
            using fast_lfs::rasterization::kernels::shAt;
            constexpr unsigned int kReorder = fast_lfs::rasterization::config::sh_reorder_size;

            const unsigned int bidx = blockIdx.x;
            if (bidx * 256u >= n_prims || sh_layout_slots == 0u)
                return;
            const float4 old_mm = reinterpret_cast<const float4*>(bounds)[bidx];
            if (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f)
                return;

            const unsigned int prim = bidx * 256u + threadIdx.x;
            float local_max_u = 0.0f;
            float local_max_s = 0.0f;
            if (prim < n_prims) {
                const float u_span = old_mm.y - old_mm.x;
                const float s_span = old_mm.w - old_mm.z;
                const unsigned int slot0 = shAt(prim, 0u, sh_layout_slots);
                const uint2* const packed_base = reinterpret_cast<const uint2*>(packed) + slot0;
                for (unsigned int k = 0; k < sh_layout_slots; ++k) {
                    const uint2 words = packed_base[k * kReorder];
#pragma unroll
                    for (unsigned int c = 0; c < 4u; ++c) {
                        const uint32_t word = (c < 2u) ? words.x : words.y;
                        const uint32_t shift = (c & 1u) ? 16u : 0u;
                        const uint32_t pair = (word >> shift) & 0xffffu;
                        const uint32_t s_q = pair >> 8u;
                        if (s_q != 0u || old_mm.z > 0.0f) {
                            const float u_val = old_mm.x + u_span * (static_cast<float>(pair & 0xffu) * C8::kInvQMax);
                            const float s_val = old_mm.z + s_span * (static_cast<float>(s_q) * C8::kInvQMax);
                            local_max_u = fmaxf(local_max_u, fabsf(u_val));
                            local_max_s = fmaxf(local_max_s, s_val);
                        }
                    }
                }
            }

            const float2 red = lfs::core::warp_ops::block_reduce_min2(make_float2(-local_max_u, -local_max_s));
            __shared__ float4 sm_new_mm;
            __shared__ int sm_do_reencode;
            if (threadIdx.x == 0u) {
                const float max_u = -red.x;
                const float max_s = -red.y;
                const float target_u = fmaxf(max_u * kShQ8ZeroExactHiInvRatio * 1.2f, 0.25f);
                const float target_s = fmaxf(max_s + 2.0f, 16.0f);
                const float cur_u = fmaxf(fabsf(old_mm.x), fabsf(old_mm.y) * kShQ8ZeroExactHiInvRatio);
                const bool shrink = (cur_u > target_u * 1.35f) || (old_mm.w > target_s + 4.0f) || (old_mm.z > 0.0f);
                sm_do_reencode = shrink ? 1 : 0;
                sm_new_mm = make_float4(-target_u, target_u * kShQ8ZeroExactHiRatio, 0.0f, target_s);
            }
            __syncthreads();
            if (sm_do_reencode == 0)
                return;

            const float4 new_mm = sm_new_mm;
            const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
            const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);
            if (prim < n_prims) {
                for (unsigned int k = 0; k < sh_layout_slots; ++k) {
                    const unsigned int slot = shAt(prim, k, sh_layout_slots);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int64_t cell = static_cast<int64_t>(slot) * 4 + c;
                        const float2 us = C8::decode_us(packed, cell, old_mm);
                        C8::encode_us(packed, cell, us.x, us.y, new_mm.x, new_mm.z, inv_u, inv_s);
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0u)
                reinterpret_cast<float4*>(bounds)[bidx] = new_mm;
        }

        template <int ACTIVE_SH_BASES, bool VALUE_Q16>
        __global__ void __launch_bounds__(256, 3) flush_lazy_shN_standalone_cu(
            const fast_lfs::rasterization::FusedAdamParam p,
            const unsigned int n_prims,
            const unsigned int sh_layout_slots,
            uint16_t* __restrict__ lazy_last_step,
            const int lazy_last_step_n,
            const uint32_t current_step,
            const float beta1,
            const float beta2,
            const float eps) {
            using C8 = lfs::training::joint_adam::DeviceCodec<8>;
            using fast_lfs::rasterization::kernels::compute_lazy_adam_factors;
            using fast_lfs::rasterization::kernels::encode_lazy_step;
            using fast_lfs::rasterization::kernels::lazy_flush_steps;
            using fast_lfs::rasterization::kernels::LazyAdamFactors;
            using fast_lfs::rasterization::kernels::shN_flush_lazy_sparse;

            const unsigned int primitive_idx = blockIdx.x * blockDim.x + threadIdx.x;
            const bool in_range = primitive_idx < n_prims;
            const uint32_t dt =
                in_range ? lazy_flush_steps(lazy_last_step, lazy_last_step_n, primitive_idx, current_step) : 0u;
            if (__syncthreads_or(dt != 0u) == 0)
                return;

            __shared__ float s_sqrt_g2_lut[256];
            {
                float4* const bptr = reinterpret_cast<float4*>(p.joint_bounds) + blockIdx.x;
                float4 mm_lut = *bptr;
                if (mm_lut.x == 0.0f && mm_lut.y == 0.0f && mm_lut.z == 0.0f && mm_lut.w == 0.0f) {
                    mm_lut = make_float4(-kShSparseMinU8, kShSparseMinU8 * kShQ8ZeroExactHiRatio,
                                         0.0f, kShSparseMinS8);
                    if (threadIdx.x == 0u)
                        *bptr = mm_lut;
                }
                const float s_dec_lut = (mm_lut.w - mm_lut.z) * C8::kInvQMax;
                s_sqrt_g2_lut[threadIdx.x] =
                    C8::inverse_sqrt_g2(mm_lut.z + static_cast<float>(threadIdx.x) * s_dec_lut);
            }
            __syncthreads();

            if (dt == 0u)
                return;
            const LazyAdamFactors lazy = compute_lazy_adam_factors(dt, beta1, beta2);
            shN_flush_lazy_sparse<ACTIVE_SH_BASES, VALUE_Q16>(
                p, primitive_idx, blockIdx.x, sh_layout_slots,
                0.0f, false, eps, lazy, s_sqrt_g2_lut);
            if (lazy_last_step != nullptr && current_step > 0u &&
                primitive_idx < static_cast<unsigned int>(lazy_last_step_n)) {
                lazy_last_step[primitive_idx] = encode_lazy_step(current_step);
            }
        }

    } // namespace

    void adam_step_shN_joint_from_grad(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        float* sh_value_bounds,
        const float* shN_grad,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int sh_layout_slots,
        const int active_sh_bases,
        const int sh_value_bits,
        const int sh_value_n_cells,
        const float step_size,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction2_sqrt_rcp,
        cudaStream_t stream,
        const bool zero_grad,
        std::uint16_t* lazy_last_step,
        const int lazy_last_step_n,
        const std::uint32_t current_step,
        const ShNColorGradSource* const color_source) {
#ifndef NDEBUG
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param, "param");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "joint_packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "joint_bounds");
        if (color_source != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(color_source->color_grad, "color_grad");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(color_source->means, "means");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(color_source->viewmat, "viewmat");
        } else {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(shN_grad, "shN_grad");
        }
#endif
        if (n_prims <= 0 || sh_layout_slots <= 0) {
            return;
        }
        if (color_source != nullptr &&
            (color_source->color_grad == nullptr || color_source->means == nullptr ||
             color_source->viewmat == nullptr || color_source->color_stride < 3u)) {
            throw std::runtime_error("adam_step_shN_joint_from_grad: incomplete color gradient source");
        }
        if (active_sh_bases != 4 && active_sh_bases != 9 && active_sh_bases != 16) {
            throw std::runtime_error(
                "adam_step_shN_joint_from_grad: active_sh_bases must be 4, 9, or 16");
        }
        if (sh_value_bits != 0 && sh_value_bits != 16) {
            throw std::runtime_error(
                "adam_step_shN_joint_from_grad: sh_value_bits must be 0 or 16");
        }

        fast_lfs::rasterization::FusedAdamSettings fused{};
        fused.enabled = true;
        fused.beta1 = beta1;
        fused.beta2 = beta2;
        fused.eps = eps;
        fused.shN.param = param;
        fused.shN.joint_packed = packed;
        fused.shN.joint_bounds = bounds;
        fused.shN.joint_bits = 8;
        fused.shN.sh_value_bounds = sh_value_bounds;
        fused.shN.sh_value_bits = sh_value_bits;
        fused.shN.sh_value_n_cells = sh_value_n_cells;
        fused.shN.n_primitives = n_prims;
        fused.shN.frozen_mask = frozen_mask;
        fused.shN.frozen_mask_size = frozen_mask_size;
        fused.shN.frozen_lr_scale = frozen_lr_scale;
        fused.shN.crop_damping_mask = crop_damping_mask;
        fused.shN.crop_damping_mask_size = crop_damping_mask_size;
        fused.shN.cropbox_lr_scale = cropbox_lr_scale;
        fused.shN.step_size = step_size;
        fused.shN.bias_correction2_sqrt_rcp = bias_correction2_sqrt_rcp;
        fused.shN.enabled = true;

        constexpr int kBS = 256;
        const int n_blocks = (n_prims + kBS - 1) / kBS;
        const auto slots = static_cast<unsigned int>(sh_layout_slots);
        auto* const grad_mut = const_cast<float*>(shN_grad);
        const ShNColorGradSource color = color_source != nullptr ? *color_source : ShNColorGradSource{};

        if (lazy_last_step != nullptr && lazy_last_step_n >= n_prims && current_step > 0u) {
            const bool is_q16 = (sh_value_bits == 16 && sh_value_bounds != nullptr && sh_value_n_cells > 0);
            auto launch_lazy = [&]<int ACTIVE_SH_BASES, bool VALUE_Q16, bool ZERO_GRAD, bool FROM_COLOR>() {
                adam_step_shN_joint_from_grad_lazy_cu<ACTIVE_SH_BASES, VALUE_Q16, ZERO_GRAD, FROM_COLOR>
                    <<<n_blocks, kBS, 0, stream>>>(
                        fused.shN, grad_mut, slots,
                        lazy_last_step, lazy_last_step_n, current_step,
                        beta1, beta2, eps, color);
                LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_shN_joint_from_grad_lazy");
            };
            auto dispatch_q16 = [&]<int ACTIVE_SH_BASES>() {
                if (is_q16) {
                    if (color_source != nullptr)
                        launch_lazy.template operator()<ACTIVE_SH_BASES, true, false, true>();
                    else if (zero_grad)
                        launch_lazy.template operator()<ACTIVE_SH_BASES, true, true, false>();
                    else
                        launch_lazy.template operator()<ACTIVE_SH_BASES, true, false, false>();
                } else {
                    if (color_source != nullptr)
                        launch_lazy.template operator()<ACTIVE_SH_BASES, false, false, true>();
                    else if (zero_grad)
                        launch_lazy.template operator()<ACTIVE_SH_BASES, false, true, false>();
                    else
                        launch_lazy.template operator()<ACTIVE_SH_BASES, false, false, false>();
                }
            };
            if (active_sh_bases == 16)
                dispatch_q16.template operator()<16>();
            else if (active_sh_bases == 9)
                dispatch_q16.template operator()<9>();
            else
                dispatch_q16.template operator()<4>();
            return;
        }

        auto launch_dense = [&]<int ACTIVE_SH_BASES>() {
            if (color_source != nullptr) {
                adam_step_shN_joint_from_grad_cu<ACTIVE_SH_BASES, false, true><<<n_blocks, kBS, 0, stream>>>(
                    fused, nullptr, slots, color);
                LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_shN_joint_from_color");
            } else if (zero_grad) {
                adam_step_shN_joint_from_grad_cu<ACTIVE_SH_BASES, true, false><<<n_blocks, kBS, 0, stream>>>(
                    fused, grad_mut, slots, color);
                LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_shN_joint_from_grad");
            } else {
                adam_step_shN_joint_from_grad_cu<ACTIVE_SH_BASES, false, false><<<n_blocks, kBS, 0, stream>>>(
                    fused, grad_mut, slots, color);
                LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_shN_joint_from_grad");
            }
        };
        if (active_sh_bases == 16) {
            launch_dense.template operator()<16>();
        } else if (active_sh_bases == 9) {
            launch_dense.template operator()<9>();
        } else {
            launch_dense.template operator()<4>();
        }
    }

    void tighten_shN_joint_bounds_raw(
        std::uint8_t* packed,
        float* bounds,
        const int n_prims,
        const int sh_layout_slots,
        cudaStream_t stream) {
        if (!packed || !bounds || n_prims <= 0 || sh_layout_slots <= 0)
            return;
        constexpr int kBS = 256;
        const int n_blocks = (n_prims + kBS - 1) / kBS;
        tighten_shN_joint_bounds_standalone_cu<<<n_blocks, kBS, 0, stream>>>(
            packed, bounds, static_cast<unsigned int>(n_prims),
            static_cast<unsigned int>(sh_layout_slots));
        LFS_CUDA_LAUNCH_CHECK(stream, "tighten_shN_joint_bounds_raw");
    }

    void flush_lazy_shN_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        float* sh_value_bounds,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int sh_layout_slots,
        const int active_sh_bases,
        const int sh_value_bits,
        const int sh_value_n_cells,
        const float step_size,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction2_sqrt_rcp,
        std::uint16_t* lazy_last_step,
        const int lazy_last_step_n,
        const std::uint32_t current_step,
        cudaStream_t stream) {
        if (!param || !packed || !bounds || !lazy_last_step || lazy_last_step_n <= 0 ||
            current_step == 0u || n_prims <= 0 || sh_layout_slots <= 0) {
            return;
        }
        if (active_sh_bases != 4 && active_sh_bases != 9 && active_sh_bases != 16) {
            return;
        }
        fast_lfs::rasterization::FusedAdamParam p{};
        p.param = param;
        p.joint_packed = packed;
        p.joint_bounds = bounds;
        p.joint_bits = 8;
        p.sh_value_bounds = sh_value_bounds;
        p.sh_value_bits = sh_value_bits;
        p.sh_value_n_cells = sh_value_n_cells;
        p.n_primitives = n_prims;
        p.frozen_mask = frozen_mask;
        p.frozen_mask_size = frozen_mask_size;
        p.frozen_lr_scale = frozen_lr_scale;
        p.crop_damping_mask = crop_damping_mask;
        p.crop_damping_mask_size = crop_damping_mask_size;
        p.cropbox_lr_scale = cropbox_lr_scale;
        p.step_size = step_size;
        p.bias_correction2_sqrt_rcp = bias_correction2_sqrt_rcp;
        p.enabled = true;

        constexpr int kBS = 256;
        const int n_blocks = (n_prims + kBS - 1) / kBS;
        const bool is_q16 = (sh_value_bits == 16 && sh_value_bounds != nullptr && sh_value_n_cells > 0);
        auto launch = [&]<int ACTIVE_SH_BASES>() {
            if (is_q16) {
                flush_lazy_shN_standalone_cu<ACTIVE_SH_BASES, true><<<n_blocks, kBS, 0, stream>>>(
                    p, static_cast<unsigned int>(n_prims), static_cast<unsigned int>(sh_layout_slots),
                    lazy_last_step, lazy_last_step_n, current_step, beta1, beta2, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "flush_lazy_shN_raw");
            } else {
                flush_lazy_shN_standalone_cu<ACTIVE_SH_BASES, false><<<n_blocks, kBS, 0, stream>>>(
                    p, static_cast<unsigned int>(n_prims), static_cast<unsigned int>(sh_layout_slots),
                    lazy_last_step, lazy_last_step_n, current_step, beta1, beta2, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "flush_lazy_shN_raw");
            }
        };
        if (active_sh_bases == 16)
            launch.template operator()<16>();
        else if (active_sh_bases == 9)
            launch.template operator()<9>();
        else
            launch.template operator()<4>();
    }

} // namespace fast_lfs::optimizer
