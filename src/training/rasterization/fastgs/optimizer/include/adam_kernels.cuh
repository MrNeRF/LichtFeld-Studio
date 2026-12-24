/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "adam_api.h"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/training/joint_adam_codec.cuh"
#include "lfs/training/mean_step_scale.cuh"
#include "lfs/training/ray_depth_step.cuh"
#include "lfs/training/screen_share.cuh"

#include <cstdint>

namespace fast_lfs::optimizer::kernels::adam {

    inline constexpr int kMaxContiguousBatch = 6;

    struct JointContiguousBatch {
        JointContiguousBatchEntry entries[kMaxContiguousBatch];
    };

    struct JointZeroBatch {
        JointZeroBatchEntry entries[kMaxContiguousBatch];
    };

    inline constexpr float kSparseMinU16 = 8.0f;
    inline constexpr float kSparseMinS16 = 44.0f;
    inline constexpr float kQ16ZeroExactHiRatio = 32767.0f / 32768.0f;
    inline constexpr float kQ16ZeroExactHiInvRatio = 32768.0f / 32767.0f;

    struct LazyFactors16 {
        float decay1;
        float decay2_half;
        float coast_sum;
    };

    __device__ __forceinline__ uint16_t encode_lazy_step_opt(const uint32_t step) {
        if (step == 0u)
            return 0u;
        return static_cast<uint16_t>(1u + ((step - 1u) % 65535u));
    }

    __device__ __forceinline__ uint32_t lazy_missed_steps_opt(
        const uint16_t* __restrict__ last_step,
        const int last_step_n,
        const uint32_t prim,
        const uint32_t current_step) {
        if (last_step == nullptr || current_step == 0u ||
            prim >= static_cast<uint32_t>(last_step_n))
            return 0u;
        const uint32_t prev = static_cast<uint32_t>(last_step[prim]);
        if (prev == 0u)
            return 0u;
        const uint32_t cur = static_cast<uint32_t>(encode_lazy_step_opt(current_step));
        const uint32_t diff = (cur >= prev) ? (cur - prev) : (65535u - prev + cur);
        if (diff <= 1u)
            return 0u;
        const uint32_t missed = diff - 1u;
        return missed < 4096u ? missed : 4096u;
    }

    __device__ __forceinline__ uint32_t lazy_flush_steps_opt(
        const uint16_t* __restrict__ last_step,
        const int last_step_n,
        const uint32_t prim,
        const uint32_t current_step) {
        if (last_step == nullptr || current_step == 0u ||
            prim >= static_cast<uint32_t>(last_step_n))
            return 0u;
        const uint32_t prev = static_cast<uint32_t>(last_step[prim]);
        if (prev == 0u)
            return 0u;
        const uint32_t cur = static_cast<uint32_t>(encode_lazy_step_opt(current_step));
        const uint32_t diff = (cur >= prev) ? (cur - prev) : (65535u - prev + cur);
        return diff < 4096u ? diff : 4096u;
    }

    __device__ __forceinline__ LazyFactors16 compute_lazy_factors_opt(
        const uint32_t dt,
        const float beta1,
        const float beta2) {
        LazyFactors16 f{1.0f, 1.0f, 0.0f};
        if (dt == 0u)
            return f;
        const float sqrt_b2 = sqrtf(beta2);
        if (dt == 1u) {
            f.decay1 = beta1;
            f.decay2_half = sqrt_b2;
            f.coast_sum = beta1 / sqrt_b2;
            return f;
        }
        const float dtf = static_cast<float>(dt);
        const float d1 = __powf(beta1, dtf);
        const float d2_half = __powf(sqrt_b2, dtf);
        const float r = beta1 / sqrt_b2;
        const float r_dt = d1 / fmaxf(d2_half, 1e-30f);
        f.decay1 = d1;
        f.decay2_half = d2_half;
        f.coast_sum = r * (1.0f - r_dt) / fmaxf(1.0f - r, 1e-6f);
        return f;
    }

    __device__ __forceinline__ uint32_t sparse_sr_hash_opt(
        const uint32_t step_seed,
        const uint32_t primitive_idx,
        const uint32_t channel_tag) {
        uint32_t h = (step_seed * 0x9e3779b9u) ^ (primitive_idx * 0x85ebca6bu) ^ (channel_tag * 0xc2b2ae35u);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        h *= 0x846ca68bu;
        h ^= h >> 16u;
        return h;
    }

    // Core body for non-fused joint Adam step over contiguous [n_prims, n_attr] params.
    // FIXED_ATTR in {1, 3, 4} keeps us_u/us_s strictly in registers (0 local-memory spills).
    // FIXED_ATTR == 0 is the runtime-bounded generic fallback (up to 16 attrs).
    template <int BITS, int FIXED_ATTR, bool MEAN_STEP_ENABLED, bool ZERO_GRAD>
    __device__ __forceinline__ void adam_step_joint_contiguous_body(
        float* __restrict__ param,
        uint8_t* __restrict__ packed,
        float* __restrict__ bounds,
        float* __restrict__ param_grad,
        const bool* __restrict__ frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* __restrict__ crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr_runtime,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        const bool apply_mean_step,
        const float* __restrict__ mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* __restrict__ mean_step_far_mask,
        const int mean_step_far_mask_n,
        const bool apply_screen_share,
        const float* __restrict__ screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr float kInf = 1e30f;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        constexpr int kBuf = (FIXED_ATTR > 0) ? FIXED_ATTR : 16;

        const int n_attr = (FIXED_ATTR > 0) ? FIXED_ATTR : n_attr_runtime;
        const int prim = static_cast<int>(blockIdx.x) * kBS + static_cast<int>(threadIdx.x);
        const bool in_range = prim < n_prims && n_attr > 0;

        float row_lr = lr;
        bool apply_step = in_range;
        if (in_range && frozen_mask != nullptr && prim < frozen_mask_size && frozen_mask[prim]) {
            if (frozen_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= frozen_lr_scale;
        }
        if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
            crop_damping_mask[prim]) {
            if (cropbox_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= cropbox_lr_scale;
        }
        if constexpr (MEAN_STEP_ENABLED) {
            if (apply_step && apply_mean_step && mean_step_scale_raw != nullptr &&
                mean_step_far_mask != nullptr && prim < mean_step_far_mask_n &&
                mean_step_far_mask[prim]) {
                const int sb = prim * 3;
                if (sb + 2 < mean_step_scale_n) {
                    row_lr *= lfs::training::per_splat_mean_step_ratio(
                        mean_step_scale_raw[sb],
                        mean_step_scale_raw[sb + 1],
                        mean_step_scale_raw[sb + 2],
                        mean_step_median_extent);
                }
            }
        }

        const int bidx = static_cast<int>(blockIdx.x);
        const float4 old_mm = (bounds != nullptr)
                                  ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float old_u_span = old_mm.y - old_mm.x;
        const float old_s_span = old_mm.w - old_mm.z;
        const float old_u_dec = old_u_span * C::kInvQMax;
        const float old_s_dec = old_s_span * C::kInvQMax;

        float us_u[kBuf];
        float us_s[kBuf];
        uint32_t old_words[kBuf];
        float local_u_min = kInf, local_u_max = -kInf;
        float local_s_min = kInf, local_s_max = -kInf;
        const int row = in_range ? ((FIXED_ATTR > 0) ? FIXED_ATTR : (n_attr < 16 ? n_attr : 16)) : 0;
        const float step_size = row_lr * bias_correction1_rcp;
        const float beta1_comp = 1.0f - beta1;
        const float beta2_comp = 1.0f - beta2;

        float screen_share_val = 0.0f;
        bool has_hinge = false;
        if (apply_step && apply_screen_share && screen_share_max != nullptr &&
            prim < screen_share_n && screen_share_limit > 0.0f &&
            screen_share_limit < 1.0f && screen_share_penalty > 0.0f) {
            screen_share_val = screen_share_max[prim];
            has_hinge = (screen_share_val > screen_share_limit);
        }

        if (in_range) {
            const int64_t row_base = static_cast<int64_t>(prim) * n_attr;
#pragma unroll
            for (int i = 0; i < kBuf; ++i) {
                if constexpr (FIXED_ATTR == 0) {
                    if (i >= row)
                        break;
                }
                const int64_t cell = row_base + i;
                uint32_t word = 0u;
                uint32_t u_q = 0u;
                uint32_t s_q = 0u;
                if constexpr (BITS == 16) {
                    word = reinterpret_cast<const uint32_t*>(packed)[cell];
                    u_q = word & 0xffffu;
                    s_q = word >> 16u;
                } else {
                    word = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(packed)[cell]);
                    u_q = word & 0xffu;
                    s_q = word >> 8u;
                }
                old_words[i] = word;

                float mv_x = 0.0f;
                float mv_y = 0.0f;
                if (s_q != 0u || old_mm.z != 0.0f) {
                    const float u_val = old_mm.x + static_cast<float>(u_q) * old_u_dec;
                    const float s_val = old_mm.z + static_cast<float>(s_q) * old_s_dec;
                    const float sqrt_g2 = C::inverse_sqrt_g2(s_val);
                    mv_y = sqrt_g2 * sqrt_g2;
                    mv_x = (mv_y == 0.0f) ? 0.0f : u_val * (sqrt_g2 + lfs::training::joint_adam::kEpsDevice);
                }

                float grad = 0.0f;
                if (apply_step || ZERO_GRAD) {
                    grad = param_grad[cell];
                    if constexpr (ZERO_GRAD) {
                        if (__float_as_uint(grad) != 0u) {
                            param_grad[cell] = 0.0f;
                        }
                    }
                }

                float2 prim_us;
                if (apply_step) {
                    float hinge = 0.0f;
                    if (has_hinge) {
                        hinge = lfs::training::screen_share_hinge_extra_grad(
                            screen_share_val, screen_share_limit, screen_share_penalty,
                            mv_y, bias_correction2_sqrt_rcp, eps);
                    }
                    if (mv_y == 0.0f && grad == 0.0f && hinge == 0.0f) {
                        prim_us = make_float2(0.0f, 0.0f);
                    } else {
                        const float m = beta1 * mv_x + beta1_comp * (grad + hinge);
                        const float v = beta2 * mv_y + beta2_comp * grad * grad;
                        if (m != 0.0f && step_size != 0.0f) {
                            const float denom = sqrtf(v) * bias_correction2_sqrt_rcp + eps;
                            param[cell] -= step_size * m / denom;
                        }
                        prim_us = C::g1g2_to_us(m, v);
                    }
                } else {
                    prim_us = (mv_y == 0.0f) ? make_float2(0.0f, 0.0f) : C::g1g2_to_us(mv_x, mv_y);
                }
                us_u[i] = prim_us.x;
                us_s[i] = prim_us.y;
                local_u_min = fminf(local_u_min, prim_us.x);
                local_u_max = fmaxf(local_u_max, prim_us.x);
                local_s_min = fminf(local_s_min, prim_us.y);
                local_s_max = fmaxf(local_s_max, prim_us.y);
            }
        }

        const float4 red = lfs::core::warp_ops::block_reduce_min4(
            make_float4(local_u_min, -local_u_max, local_s_min, -local_s_max));
        const float u_min = red.x;
        const float u_max = -red.y;
        const float s_min = red.z;
        const float s_max = -red.w;

        __shared__ float4 sm_bounds;
        if (threadIdx.x == 0) {
            float4 nb;
            if (u_min > u_max) {
                nb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                nb = make_float4(u_min, u_max, s_min, s_max);
            }
            sm_bounds = nb;
            if (bounds != nullptr &&
                (nb.x != old_mm.x || nb.y != old_mm.y || nb.z != old_mm.z || nb.w != old_mm.w)) {
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = nb;
            }
        }
        __syncthreads();
        const float4 new_mm = sm_bounds;
        const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
        const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);

        if (in_range) {
            const int64_t row_base = static_cast<int64_t>(prim) * n_attr;
#pragma unroll
            for (int i = 0; i < kBuf; ++i) {
                if constexpr (FIXED_ATTR == 0) {
                    if (i >= row)
                        break;
                }
                const float u_qf = fminf(fmaxf(roundf(C::kQMax * (us_u[i] - new_mm.x) * inv_u), 0.0f), C::kQMax);
                const float s_qf = fminf(fmaxf(roundf(C::kQMax * (us_s[i] - new_mm.z) * inv_s), 0.0f), C::kQMax);
                if constexpr (BITS == 16) {
                    const uint32_t out_word = static_cast<uint32_t>(static_cast<uint16_t>(u_qf)) |
                                              (static_cast<uint32_t>(static_cast<uint16_t>(s_qf)) << 16u);
                    if (out_word != old_words[i]) {
                        reinterpret_cast<uint32_t*>(packed)[row_base + i] = out_word;
                    }
                } else {
                    const uint32_t out_word = static_cast<uint32_t>(static_cast<uint8_t>(u_qf)) |
                                              (static_cast<uint32_t>(static_cast<uint8_t>(s_qf)) << 8u);
                    if (out_word != old_words[i]) {
                        reinterpret_cast<uint16_t*>(packed)[row_base + i] = static_cast<uint16_t>(out_word);
                    }
                }
            }
        }
    }

    template <int BITS, int FIXED_ATTR = 0, bool ZERO_GRAD = false>
    __global__ void adam_step_joint_contiguous_cu(
        float* param,
        uint8_t* packed,
        float* bounds, // float4 per 256-splat block
        float* param_grad,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty) {
        adam_step_joint_contiguous_body<BITS, FIXED_ATTR, false, ZERO_GRAD>(
            param, packed, bounds, param_grad,
            frozen_mask, frozen_mask_size, frozen_lr_scale,
            crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
            n_prims, n_attr, lr, beta1, beta2, eps,
            bias_correction1_rcp, bias_correction2_sqrt_rcp,
            false, nullptr, 0, 0.0f, nullptr, 0,
            screen_share_max != nullptr, screen_share_max, screen_share_n,
            screen_share_limit, screen_share_penalty);
    }

    // Fast batched kernel specialized exclusively to n_attr in {1, 3, 4} so NVCC
    // allocates zero local-memory spill frame.
    template <int BITS, bool MEAN_STEP_ENABLED = true, bool ZERO_GRAD = false>
    __global__ void adam_step_joint_contiguous_batched_fast_cu(
        const __grid_constant__ JointContiguousBatch batch,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        const float* mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* mean_step_far_mask,
        const int mean_step_far_mask_n,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty) {
        const int e = static_cast<int>(blockIdx.y);
        const JointContiguousBatchEntry& ent = batch.entries[e];
        auto* const grad_ptr = const_cast<float*>(ent.grad);
        if (ent.n_attr == 3) {
            adam_step_joint_contiguous_body<BITS, 3, MEAN_STEP_ENABLED, ZERO_GRAD>(
                ent.param, ent.packed, ent.bounds, grad_ptr,
                frozen_mask, frozen_mask_size, frozen_lr_scale,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                ent.n_prims, 3, ent.lr, beta1, beta2, eps,
                ent.bias_correction1_rcp, ent.bias_correction2_sqrt_rcp,
                ent.apply_mean_step != 0, mean_step_scale_raw, mean_step_scale_n,
                mean_step_median_extent, mean_step_far_mask, mean_step_far_mask_n,
                ent.apply_screen_share != 0, screen_share_max, screen_share_n,
                screen_share_limit, screen_share_penalty);
        } else if (ent.n_attr == 4) {
            adam_step_joint_contiguous_body<BITS, 4, MEAN_STEP_ENABLED, ZERO_GRAD>(
                ent.param, ent.packed, ent.bounds, grad_ptr,
                frozen_mask, frozen_mask_size, frozen_lr_scale,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                ent.n_prims, 4, ent.lr, beta1, beta2, eps,
                ent.bias_correction1_rcp, ent.bias_correction2_sqrt_rcp,
                ent.apply_mean_step != 0, mean_step_scale_raw, mean_step_scale_n,
                mean_step_median_extent, mean_step_far_mask, mean_step_far_mask_n,
                ent.apply_screen_share != 0, screen_share_max, screen_share_n,
                screen_share_limit, screen_share_penalty);
        } else {
            adam_step_joint_contiguous_body<BITS, 1, MEAN_STEP_ENABLED, ZERO_GRAD>(
                ent.param, ent.packed, ent.bounds, grad_ptr,
                frozen_mask, frozen_mask_size, frozen_lr_scale,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                ent.n_prims, 1, ent.lr, beta1, beta2, eps,
                ent.bias_correction1_rcp, ent.bias_correction2_sqrt_rcp,
                ent.apply_mean_step != 0, mean_step_scale_raw, mean_step_scale_n,
                mean_step_median_extent, mean_step_far_mask, mean_step_far_mask_n,
                ent.apply_screen_share != 0, screen_share_max, screen_share_n,
                screen_share_limit, screen_share_penalty);
        }
    }

    template <int BITS, bool MEAN_STEP_ENABLED = true, bool ZERO_GRAD = false>
    __global__ void adam_step_joint_contiguous_batched_cu(
        const __grid_constant__ JointContiguousBatch batch,
        const bool* frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        const float* mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* mean_step_far_mask,
        const int mean_step_far_mask_n,
        const float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty) {
        const int e = static_cast<int>(blockIdx.y);
        const JointContiguousBatchEntry& ent = batch.entries[e];
        adam_step_joint_contiguous_body<BITS, 0, MEAN_STEP_ENABLED, ZERO_GRAD>(
            ent.param, ent.packed, ent.bounds, const_cast<float*>(ent.grad),
            frozen_mask, frozen_mask_size, frozen_lr_scale,
            crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
            ent.n_prims, ent.n_attr, ent.lr, beta1, beta2, eps,
            ent.bias_correction1_rcp, ent.bias_correction2_sqrt_rcp,
            ent.apply_mean_step != 0, mean_step_scale_raw, mean_step_scale_n,
            mean_step_median_extent, mean_step_far_mask, mean_step_far_mask_n,
            ent.apply_screen_share != 0, screen_share_max, screen_share_n,
            screen_share_limit, screen_share_penalty);
    }

    // Helper: prepare expand-only 16-bit bounds for one block in-place.
    template <int ATTR>
    __device__ __forceinline__ float4 prepare_lazy_block_bounds_16(
        uint8_t* __restrict__ packed,
        float* __restrict__ bounds,
        const int bidx,
        const int prim,
        const bool in_range) {
        using C = lfs::training::joint_adam::DeviceCodec<16>;
        __shared__ float4 sm_mm;
        __shared__ int sm_need_reencode;
        float4 old_mm;
        if (threadIdx.x == 0) {
            old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            if (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f) {
                const float4 init_mm = make_float4(-kSparseMinU16, kSparseMinU16 * kQ16ZeroExactHiRatio,
                                                   0.0f, kSparseMinS16);
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = init_mm;
                sm_mm = init_mm;
                sm_need_reencode = 0;
            } else if (old_mm.x > 0.0f || old_mm.y < 0.0f || old_mm.z > 0.0f ||
                       old_mm.y <= old_mm.x + 1e-6f || old_mm.w <= old_mm.z + 1e-6f) {
                const float cur_u = fmaxf(fabsf(old_mm.x), fabsf(old_mm.y) * kQ16ZeroExactHiInvRatio);
                const float new_u = fmaxf(cur_u, kSparseMinU16);
                const float new_s = fmaxf(old_mm.w, kSparseMinS16);
                sm_mm = make_float4(-new_u, new_u * kQ16ZeroExactHiRatio, 0.0f, new_s);
                sm_need_reencode = 1;
            } else {
                sm_mm = old_mm;
                sm_need_reencode = 0;
            }
        }
        __syncthreads();
        const float4 mm = sm_mm;
        if (sm_need_reencode != 0) {
            const float4 src_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            const float inv_u = 1.0f / fmaxf(mm.y - mm.x, lfs::training::joint_adam::kEpsDevice);
            const float inv_s = 1.0f / fmaxf(mm.w - mm.z, lfs::training::joint_adam::kEpsDevice);
            if (in_range) {
                const int64_t row_base = static_cast<int64_t>(prim) * ATTR;
#pragma unroll
                for (int i = 0; i < ATTR; ++i) {
                    const float2 us = C::decode_us(packed, row_base + i, src_mm);
                    C::encode_us(packed, row_base + i, us.x, us.y, mm.x, mm.z, inv_u, inv_s);
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = mm;
            }
            __syncthreads();
        }
        return mm;
    }

    template <int ATTR>
    __device__ __forceinline__ void rebound_lazy_block_16(
        uint8_t* __restrict__ packed,
        float* __restrict__ bounds,
        const float4 old_mm,
        const int bidx,
        const int prim,
        const bool in_range,
        const uint32_t need_u_bits,
        const uint32_t need_s_bits) {
        using C = lfs::training::joint_adam::DeviceCodec<16>;
        __shared__ float4 sm_new_mm;
        if (threadIdx.x == 0) {
            const float cur_u = fmaxf(fabsf(old_mm.x), fabsf(old_mm.y) * kQ16ZeroExactHiInvRatio);
            const float need_u = __uint_as_float(need_u_bits);
            const float need_s = __uint_as_float(need_s_bits);
            const float new_u = fmaxf(cur_u, fmaxf(need_u * kQ16ZeroExactHiInvRatio * 1.25f, kSparseMinU16));
            const float new_s = fmaxf(old_mm.w, fmaxf(need_s + 2.0f, kSparseMinS16));
            sm_new_mm = make_float4(-new_u, new_u * kQ16ZeroExactHiRatio, 0.0f, new_s);
        }
        __syncthreads();
        const float4 new_mm = sm_new_mm;
        const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
        const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);
        if (in_range) {
            const int64_t row_base = static_cast<int64_t>(prim) * ATTR;
#pragma unroll
            for (int i = 0; i < ATTR; ++i) {
                const float2 us = C::decode_us(packed, row_base + i, old_mm);
                C::encode_us(packed, row_base + i, us.x, us.y, new_mm.x, new_mm.z, inv_u, inv_s);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
        __syncthreads();
    }

    template <int ATTR>
    __device__ __forceinline__ void step_lazy_row_16(
        float* __restrict__ param,
        uint8_t* __restrict__ packed,
        const float4 mm,
        const float (&grads)[ATTR],
        const int prim,
        const float row_step_size,
        const float bc2_sqrt_rcp,
        const float beta1,
        const float beta2,
        const float eps,
        const LazyFactors16& lazy,
        uint32_t* __restrict__ s_over) {
        using C = lfs::training::joint_adam::DeviceCodec<16>;
        const float u_span = mm.y - mm.x;
        const float s_span = mm.w - mm.z;
        const float u_dec = u_span * C::kInvQMax;
        const float s_dec = s_span * C::kInvQMax;
        const float u_enc = C::kQMax / fmaxf(u_span, lfs::training::joint_adam::kEpsDevice);
        const float s_enc = C::kQMax / fmaxf(s_span, lfs::training::joint_adam::kEpsDevice);
        uint32_t* const packed_u32 = reinterpret_cast<uint32_t*>(packed);
        const int64_t row_base = static_cast<int64_t>(prim) * ATTR;
        const float beta1_comp = 1.0f - beta1;
        const float beta2_comp = 1.0f - beta2;
        const float d2 = lazy.decay2_half * lazy.decay2_half;

#pragma unroll
        for (int i = 0; i < ATTR; ++i) {
            const int64_t cell = row_base + i;
            const uint32_t word = packed_u32[cell];
            const uint32_t s_q_in = word >> 16u;
            float g1 = 0.0f;
            float g2 = 0.0f;
            float sqrt_g2 = 0.0f;
            if (s_q_in != 0u || mm.z != 0.0f) {
                const float u_val = mm.x + static_cast<float>(word & 0xffffu) * u_dec;
                const float log_s_val = mm.z + static_cast<float>(s_q_in) * s_dec;
                sqrt_g2 = C::inverse_sqrt_g2(log_s_val);
                g2 = sqrt_g2 * sqrt_g2;
                g1 = (g2 == 0.0f) ? 0.0f : u_val * (sqrt_g2 + lfs::training::joint_adam::kEpsDevice);
            }

            const float grad = grads[i];
            if (g2 == 0.0f && grad == 0.0f)
                continue;

            float p_val = param[cell];
            if (lazy.decay1 < 1.0f && g2 > 0.0f) {
                const float denom_old = sqrt_g2 * bc2_sqrt_rcp + eps;
                p_val -= row_step_size * (g1 / denom_old) * lazy.coast_sum;
                g1 *= lazy.decay1;
                g2 *= d2;
            }

            const float m = beta1 * g1 + beta1_comp * grad;
            const float v = beta2 * g2 + beta2_comp * grad * grad;
            const float sqrt_v = sqrtf(fmaxf(v, 0.0f));
            if (m != 0.0f && row_step_size != 0.0f) {
                const float denom = sqrt_v * bc2_sqrt_rcp + eps;
                p_val -= row_step_size * m / denom;
            }
            param[cell] = p_val;

            const float prim_x = m / (sqrt_v + lfs::training::joint_adam::kEpsDevice);
            const float prim_y = C::forward_sqrt_g2(sqrt_v);
            const float u_norm = (prim_x - mm.x) * u_enc;
            const float s_norm = (prim_y - mm.z) * s_enc;
            if (u_norm < 0.0f || u_norm > C::kQMax || s_norm < 0.0f || s_norm > C::kQMax) {
                atomicOr(&s_over[0], 1u);
                const float ax = fabsf(prim_x);
                if (isfinite(ax))
                    atomicMax(&s_over[1], __float_as_uint(ax));
                if (prim_y > 0.0f && isfinite(prim_y))
                    atomicMax(&s_over[2], __float_as_uint(prim_y));
            }
            const uint32_t u_q = static_cast<uint32_t>(fminf(fmaxf(roundf(u_norm), 0.0f), C::kQMax));
            const uint32_t s_q = static_cast<uint32_t>(fminf(fmaxf(roundf(s_norm), 0.0f), C::kQMax));
            const uint32_t out_word = u_q | (s_q << 16u);
            if (out_word != word)
                packed_u32[cell] = out_word;
        }
    }

    // Closed-form lazy 16-bit joint Adam for Sh0 (3 attrs) + Rotation (4 attrs) sharing
    // geom_last_step. Zero-grad rows skip both param/moment RMW completely; zero-grad blocks
    // exit after reading only 28 B/splat of grad.
    template <bool ZERO_GRAD>
    __global__ void adam_step_lazy_sh0_rot_cu(
        const JointContiguousBatchEntry sh0,
        const JointContiguousBatchEntry rot,
        uint16_t* __restrict__ geom_last_step,
        const int geom_last_step_n,
        const uint32_t current_step,
        const bool* __restrict__ frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* __restrict__ crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps) {
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int bidx = static_cast<int>(blockIdx.x);
        const int prim = bidx * kBS + static_cast<int>(threadIdx.x);
        const int n_prims = sh0.n_prims;
        const bool in_range = prim < n_prims;

        float g_sh0[3] = {0.0f, 0.0f, 0.0f};
        float g_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t nz_sh0 = 0u;
        uint32_t nz_rot = 0u;
        if (in_range) {
            const int64_t b3 = static_cast<int64_t>(prim) * 3;
            const int64_t b4 = static_cast<int64_t>(prim) * 4;
            g_sh0[0] = sh0.grad[b3 + 0];
            g_sh0[1] = sh0.grad[b3 + 1];
            g_sh0[2] = sh0.grad[b3 + 2];
            nz_sh0 = __float_as_uint(g_sh0[0]) | __float_as_uint(g_sh0[1]) | __float_as_uint(g_sh0[2]);
            g_rot[0] = rot.grad[b4 + 0];
            g_rot[1] = rot.grad[b4 + 1];
            g_rot[2] = rot.grad[b4 + 2];
            g_rot[3] = rot.grad[b4 + 3];
            nz_rot = __float_as_uint(g_rot[0]) | __float_as_uint(g_rot[1]) |
                     __float_as_uint(g_rot[2]) | __float_as_uint(g_rot[3]);
        }
        const bool has_grad = in_range && ((nz_sh0 | nz_rot) != 0u);
        if (__syncthreads_or(has_grad) == 0)
            return;

        if constexpr (ZERO_GRAD) {
            if (in_range) {
                if (nz_sh0 != 0u) {
                    float* const gptr = const_cast<float*>(sh0.grad) + static_cast<int64_t>(prim) * 3;
                    if (__float_as_uint(g_sh0[0]) != 0u)
                        gptr[0] = 0.0f;
                    if (__float_as_uint(g_sh0[1]) != 0u)
                        gptr[1] = 0.0f;
                    if (__float_as_uint(g_sh0[2]) != 0u)
                        gptr[2] = 0.0f;
                }
                if (nz_rot != 0u) {
                    float* const gptr = const_cast<float*>(rot.grad) + static_cast<int64_t>(prim) * 4;
                    if (__float_as_uint(g_rot[0]) != 0u)
                        gptr[0] = 0.0f;
                    if (__float_as_uint(g_rot[1]) != 0u)
                        gptr[1] = 0.0f;
                    if (__float_as_uint(g_rot[2]) != 0u)
                        gptr[2] = 0.0f;
                    if (__float_as_uint(g_rot[3]) != 0u)
                        gptr[3] = 0.0f;
                }
            }
        }

        const float4 mm_sh0 = prepare_lazy_block_bounds_16<3>(sh0.packed, sh0.bounds, bidx, prim, in_range);
        const float4 mm_rot = prepare_lazy_block_bounds_16<4>(rot.packed, rot.bounds, bidx, prim, in_range);

        __shared__ uint32_t s_over_sh0[3];
        __shared__ uint32_t s_over_rot[3];
        if (threadIdx.x < 3u) {
            s_over_sh0[threadIdx.x] = 0u;
            s_over_rot[threadIdx.x] = 0u;
        }
        __syncthreads();

        if (has_grad) {
            float lr_scale = 1.0f;
            bool apply_step = true;
            if (frozen_mask != nullptr && prim < frozen_mask_size && frozen_mask[prim]) {
                if (frozen_lr_scale == 0.0f)
                    apply_step = false;
                else
                    lr_scale *= frozen_lr_scale;
            }
            if (apply_step && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
                crop_damping_mask[prim]) {
                if (cropbox_lr_scale == 0.0f)
                    apply_step = false;
                else
                    lr_scale *= cropbox_lr_scale;
            }
            if (apply_step) {
                const uint32_t missed = lazy_missed_steps_opt(
                    geom_last_step, geom_last_step_n, static_cast<uint32_t>(prim), current_step);
                const LazyFactors16 lazy = compute_lazy_factors_opt(missed, beta1, beta2);
                step_lazy_row_16<3>(
                    sh0.param, sh0.packed, mm_sh0, g_sh0, prim,
                    sh0.lr * lr_scale * sh0.bias_correction1_rcp,
                    sh0.bias_correction2_sqrt_rcp, beta1, beta2, eps, lazy, s_over_sh0);
                step_lazy_row_16<4>(
                    rot.param, rot.packed, mm_rot, g_rot, prim,
                    rot.lr * lr_scale * rot.bias_correction1_rcp,
                    rot.bias_correction2_sqrt_rcp, beta1, beta2, eps, lazy, s_over_rot);
                if (geom_last_step != nullptr && current_step > 0u && prim < geom_last_step_n) {
                    geom_last_step[prim] = encode_lazy_step_opt(current_step);
                }
            }
        }

        __syncthreads();
        if (s_over_sh0[0] != 0u) {
            rebound_lazy_block_16<3>(
                sh0.packed, sh0.bounds, mm_sh0, bidx, prim, in_range, s_over_sh0[1], s_over_sh0[2]);
        }
        if (s_over_rot[0] != 0u) {
            rebound_lazy_block_16<4>(
                rot.packed, rot.bounds, mm_rot, bidx, prim, in_range, s_over_rot[1], s_over_rot[2]);
        }
    }

    template <int ATTR>
    __device__ __forceinline__ void flush_lazy_row_16(
        float* __restrict__ param,
        uint8_t* __restrict__ packed,
        const float* __restrict__ bounds,
        const int prim,
        const int bidx,
        const float row_step_size,
        const float bc2_sqrt_rcp,
        const float beta2,
        const float eps,
        const LazyFactors16& lazy,
        const uint32_t missed_steps,
        const uint32_t step_seed,
        const int slot_tag) {
        using C = lfs::training::joint_adam::DeviceCodec<16>;
        const float4 mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
        const float u_span = mm.y - mm.x;
        const float s_span = mm.w - mm.z;
        if (u_span <= 1e-6f || s_span <= 1e-6f)
            return;
        const float u_dec = u_span * C::kInvQMax;
        const float s_dec = s_span * C::kInvQMax;
        const float u_enc = C::kQMax / u_span;
        const float s_enc = C::kQMax / s_span;
        uint32_t* const packed_u32 = reinterpret_cast<uint32_t*>(packed);

        const float log_sqrt_b2 = __logf(sqrtf(beta2));
        const float d_log_s = static_cast<float>(missed_steps) * log_sqrt_b2;
        const float u_decay_dt = lazy.decay1 / fmaxf(lazy.decay2_half, 1e-30f);
        const float u_step_dt = (row_step_size / bc2_sqrt_rcp) * lazy.coast_sum;
        const bool eps_negligible = (eps <= 1e-14f);
        const float u_zero_tol = 1e-3f * u_dec;
        const int64_t row_base = static_cast<int64_t>(prim) * ATTR;
        const float d2 = lazy.decay2_half * lazy.decay2_half;

#pragma unroll
        for (int i = 0; i < ATTR; ++i) {
            const int64_t cell = row_base + i;
            const uint32_t word = packed_u32[cell];
            const uint32_t s_q_in = word >> 16u;
            if (s_q_in == 0u && mm.z == 0.0f)
                continue;

            const float u_raw = mm.x + static_cast<float>(word & 0xffffu) * u_dec;
            const float u_val = (fabsf(u_raw) <= u_zero_tol) ? 0.0f : u_raw;
            const float log_s_val = mm.z + static_cast<float>(s_q_in) * s_dec;

            float2 prim_us;
            if (eps_negligible && log_s_val > 16.0f) {
                if (u_val != 0.0f) {
                    param[cell] -= u_step_dt * u_val;
                }
                prim_us = make_float2(u_val * u_decay_dt, fmaxf(log_s_val + d_log_s, 0.0f));
            } else {
                const float sqrt_g2 = C::inverse_sqrt_g2(log_s_val);
                float g2 = sqrt_g2 * sqrt_g2;
                float g1 = (g2 == 0.0f) ? 0.0f : u_val * (sqrt_g2 + lfs::training::joint_adam::kEpsDevice);
                if (g2 > 0.0f) {
                    const float denom_old = sqrt_g2 * bc2_sqrt_rcp + eps;
                    param[cell] -= row_step_size * (g1 / denom_old) * lazy.coast_sum;
                    g1 *= lazy.decay1;
                    g2 *= d2;
                }
                prim_us = C::g1g2_to_us(g1, g2);
            }

            const float u_norm = (prim_us.x - mm.x) * u_enc;
            const float s_norm = (prim_us.y - mm.z) * s_enc;
            const uint32_t h = sparse_sr_hash_opt(
                step_seed, static_cast<uint32_t>(prim),
                (static_cast<uint32_t>(slot_tag) << 3u) | static_cast<uint32_t>(i));
            const float r_u = static_cast<float>(h & 0xffffu) * (1.0f / 65536.0f);
            const float r_s = static_cast<float>(h >> 16u) * (1.0f / 65536.0f);
            const bool use_sr_s = (log_s_val > 16.0f && s_norm >= 2.0f);
            const bool use_sr_u = (use_sr_s && prim_us.x != 0.0f && fabsf(u_val) < 16.0f * u_dec);
            const float u_qf = use_sr_u ? floorf(u_norm + r_u) : roundf(u_norm);
            const float s_qf = (use_sr_s && prim_us.y != 0.0f) ? floorf(s_norm + r_s) : roundf(s_norm);
            const uint32_t u_q = static_cast<uint32_t>(fminf(fmaxf(u_qf, 0.0f), C::kQMax));
            const uint32_t s_q = static_cast<uint32_t>(fminf(fmaxf(s_qf, 0.0f), C::kQMax));
            const uint32_t out_word = u_q | (s_q << 16u);
            if (out_word != word)
                packed_u32[cell] = out_word;
        }
    }

    __global__ void flush_lazy_geom_standalone_cu(
        float* __restrict__ sh0_param,
        uint8_t* __restrict__ sh0_packed,
        const float* __restrict__ sh0_bounds,
        const float sh0_step_size,
        const float sh0_bc2_sqrt_rcp,
        float* __restrict__ rot_param,
        uint8_t* __restrict__ rot_packed,
        const float* __restrict__ rot_bounds,
        const float rot_step_size,
        const float rot_bc2_sqrt_rcp,
        uint16_t* __restrict__ geom_last_step,
        const int geom_last_step_n,
        const uint32_t current_step,
        const bool* __restrict__ frozen_mask,
        const int frozen_mask_size,
        const float frozen_lr_scale,
        const bool* __restrict__ crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const float beta1,
        const float beta2,
        const float eps) {
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int bidx = static_cast<int>(blockIdx.x);
        const int prim = bidx * kBS + static_cast<int>(threadIdx.x);
        if (prim >= n_prims)
            return;
        const uint32_t dt = lazy_flush_steps_opt(
            geom_last_step, geom_last_step_n, static_cast<uint32_t>(prim), current_step);
        if (dt == 0u)
            return;
        float lr_scale = 1.0f;
        bool apply_step = true;
        if (frozen_mask != nullptr && prim < frozen_mask_size && frozen_mask[prim]) {
            if (frozen_lr_scale == 0.0f)
                apply_step = false;
            else
                lr_scale *= frozen_lr_scale;
        }
        if (apply_step && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
            crop_damping_mask[prim]) {
            if (cropbox_lr_scale == 0.0f)
                apply_step = false;
            else
                lr_scale *= cropbox_lr_scale;
        }
        if (apply_step) {
            const LazyFactors16 lazy = compute_lazy_factors_opt(dt, beta1, beta2);
            if (rot_param != nullptr && rot_packed != nullptr && rot_bounds != nullptr) {
                flush_lazy_row_16<4>(
                    rot_param, rot_packed, rot_bounds, prim, bidx,
                    rot_step_size * lr_scale, rot_bc2_sqrt_rcp,
                    beta2, eps, lazy, dt, current_step, 3);
            }
            if (sh0_param != nullptr && sh0_packed != nullptr && sh0_bounds != nullptr) {
                flush_lazy_row_16<3>(
                    sh0_param, sh0_packed, sh0_bounds, prim, bidx,
                    sh0_step_size * lr_scale, sh0_bc2_sqrt_rcp,
                    beta2, eps, lazy, dt, current_step, 1);
            }
        }
        geom_last_step[prim] = encode_lazy_step_opt(current_step);
    }

    __global__ void ray_depth_propose_cu(const RayDepthStepArgs args) {
        namespace rd = lfs::training::ray_depth;
        const int prim = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (prim >= args.n)
            return;
        const int64_t b3 = static_cast<int64_t>(prim) * 3;
        // Early-out before loading masks, log_scales, or expf for invisible/zero-grad splats.
        const float gx0 = args.means_grad[b3];
        const float gx1 = args.means_grad[b3 + 1];
        const float gx2 = args.means_grad[b3 + 2];
        if (!(gx0 != 0.0f || gx1 != 0.0f || gx2 != 0.0f)) {
            args.proposals[prim] = rd::kNotObserved;
            return;
        }
        const float lr_scale = rd::row_lr_scale(
            static_cast<unsigned>(prim), args.frozen_mask, args.frozen_mask_size, args.frozen_lr_scale,
            args.crop_damping_mask, args.crop_damping_mask_size, args.cropbox_lr_scale);
        float row_mean_lr = args.mean_lr * lr_scale;
        if (!(row_mean_lr > 0.0f)) {
            args.proposals[prim] = rd::kNotObserved;
            return;
        }
        if (args.mean_step_far_mask != nullptr && prim < args.mean_step_far_mask_n &&
            args.mean_step_far_mask[prim]) {
            row_mean_lr *= lfs::training::per_splat_mean_step_ratio(
                args.log_scales[b3], args.log_scales[b3 + 1], args.log_scales[b3 + 2],
                args.mean_step_median_extent);
        }
        const float g_x[3] = {gx0, gx1, gx2};
        const auto p = rd::propose(args.state + static_cast<int64_t>(prim) * rd::kStateStride,
                                   args.means + b3, args.log_scales + b3,
                                   args.rotations + static_cast<int64_t>(prim) * 4, args.camera,
                                   g_x, args.lr * lr_scale,
                                   rd::kSidewaysSteps * row_mean_lr);
        args.proposals[prim] = p.bperp2 >= 0.0f ? p.dt : rd::kNotObserved;
    }

    __global__ void ray_depth_commit_cu(const RayDepthStepArgs args) {
        namespace rd = lfs::training::ray_depth;
        const int prim = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (prim >= args.n)
            return;
        const float dt = args.proposals[prim];
        if (dt == rd::kNotObserved)
            return;
        const int64_t b3 = static_cast<int64_t>(prim) * 3;
        rd::commit(args.state + static_cast<int64_t>(prim) * rd::kStateStride, args.means + b3,
                   args.log_scales + b3, args.camera, dt, true, args.far_limit);
    }

    // Expand block bounds to include (u,log_s)=(0,0) so encode_us(0,0) is
    // representable. Raw zero codes under bounds that exclude 0 decode to the
    // block minimum, not (m,v)=(0,0).
    __device__ __forceinline__ float4 joint_expand_bounds_include_zero(const float4 mm) {
        return make_float4(fminf(mm.x, 0.0f), fmaxf(mm.y, 0.0f),
                           fminf(mm.z, 0.0f), fmaxf(mm.w, 0.0f));
    }

    __device__ __forceinline__ bool joint_bounds_equal(const float4 a, const float4 b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    }

    __global__ void joint_encode_zero_mark_cu(
        uint8_t* flags,
        uint8_t* block_touched,
        const int64_t* indices,
        const int n_indices,
        const int n_prims) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_indices)
            return;
        const int64_t prim = indices[idx];
        if (prim < 0 || prim >= static_cast<int64_t>(n_prims))
            return;
        flags[prim] = 1;
        const int bidx = static_cast<int>(prim / lfs::training::joint_adam::kBlockSizeDevice);
        const unsigned int word = static_cast<unsigned int>(bidx) >> 2;
        const unsigned int shift = (static_cast<unsigned int>(bidx) & 3u) * 8u;
        atomicOr(reinterpret_cast<unsigned int*>(block_touched) + word, 1u << shift);
    }

    // Each thread owns primitive p = blockIdx.x * 256 + threadIdx.x and only
    // that primitive's cells; no cross-thread overlap on packed data.
    template <int BITS>
    __global__ void joint_encode_zero_rows_cu(
        uint8_t* packed,
        float* bounds,
        const uint8_t* flags,
        const uint8_t* block_touched,
        const int n_attr,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int bidx = static_cast<int>(blockIdx.x);
        if (!block_touched[bidx])
            return;

        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                const float2 us = C::decode_us(packed, cell, old_mm);
                C::encode_us(packed, cell, us.x, us.y, new_mm);
            }
        }
        __syncthreads();

        if (valid && flags[p] != 0) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                C::encode_us(packed, cell, 0.0f, 0.0f, new_mm);
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // Batched variant across all contiguous groups sharing one flags/block_touched bitmap.
    template <int BITS>
    __global__ void joint_encode_zero_rows_batched_cu(
        const __grid_constant__ JointZeroBatch batch,
        const uint8_t* flags,
        const uint8_t* block_touched,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int bidx = static_cast<int>(blockIdx.x);
        if (!block_touched[bidx])
            return;
        const JointZeroBatchEntry& ent = batch.entries[blockIdx.y];
        uint8_t* const packed = ent.packed;
        float* const bounds = ent.bounds;
        const int n_attr = ent.n_attr;

        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                const float2 us = C::decode_us(packed, cell, old_mm);
                C::encode_us(packed, cell, us.x, us.y, new_mm);
            }
        }
        __syncthreads();

        if (valid && flags[p] != 0) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                C::encode_us(packed, cell, 0.0f, 0.0f, new_mm);
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // Contiguous range reset [start_prim, end_prim) launched ONLY on blocks overlapping the range.
    template <int BITS>
    __global__ void joint_encode_zero_rows_range_cu(
        uint8_t* packed,
        float* bounds,
        const int first_block,
        const int start_prim,
        const int end_prim,
        const int n_attr,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        const int bidx = first_block + static_cast<int>(blockIdx.x);
        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                const float2 us = C::decode_us(packed, cell, old_mm);
                C::encode_us(packed, cell, us.x, us.y, new_mm);
            }
        }
        __syncthreads();

        if (valid && p >= start_prim && p < end_prim) {
            for (int a = 0; a < n_attr; ++a) {
                const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                C::encode_us(packed, cell, 0.0f, 0.0f, new_mm);
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // Each thread owns primitive p = blockIdx.x * 256 + threadIdx.x and only
    // that primitive's swizzled shN cells; no cross-thread overlap on packed data.
    template <int BITS>
    __global__ void joint_encode_zero_shN_cu(
        uint8_t* packed,
        float* bounds,
        const uint8_t* flags,
        const uint8_t* block_touched,
        const int slots_per_primitive,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        constexpr uint32_t R = 32u;
        const int bidx = static_cast<int>(blockIdx.x);
        if (!block_touched[bidx])
            return;

        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;
        const uint32_t slots = static_cast<uint32_t>(slots_per_primitive);

        auto sh_cell = [&](const uint32_t prim, const uint32_t k, const int c) -> int64_t {
            const uint32_t slot = (prim / R) * (slots * R) + k * R + (prim % R);
            return static_cast<int64_t>(slot) * 4 + c;
        };

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid && slots > 0u) {
            for (uint32_t k = 0; k < slots; ++k) {
                for (int c = 0; c < 4; ++c) {
                    const int64_t cell = sh_cell(static_cast<uint32_t>(p), k, c);
                    const float2 us = C::decode_us(packed, cell, old_mm);
                    C::encode_us(packed, cell, us.x, us.y, new_mm);
                }
            }
        }
        __syncthreads();

        if (valid && flags[p] != 0 && slots > 0u) {
            for (uint32_t k = 0; k < slots; ++k) {
                for (int c = 0; c < 4; ++c) {
                    C::encode_us(packed, sh_cell(static_cast<uint32_t>(p), k, c),
                                 0.0f, 0.0f, new_mm);
                }
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    template <int BITS>
    __global__ void joint_encode_zero_shN_range_cu(
        uint8_t* packed,
        float* bounds,
        const int first_block,
        const int start_prim,
        const int end_prim,
        const int slots_per_primitive,
        const int n_prims) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = lfs::training::joint_adam::kBlockSizeDevice;
        constexpr uint32_t R = 32u;
        const int bidx = first_block + static_cast<int>(blockIdx.x);
        const int t = static_cast<int>(threadIdx.x);
        const int p = bidx * kBS + t;
        const bool valid = p < n_prims;
        const uint32_t slots = static_cast<uint32_t>(slots_per_primitive);

        auto sh_cell = [&](const uint32_t prim, const uint32_t k, const int c) -> int64_t {
            const uint32_t slot = (prim / R) * (slots * R) + k * R + (prim % R);
            return static_cast<int64_t>(slot) * 4 + c;
        };

        __shared__ float4 sm_old;
        __shared__ float4 sm_new;
        if (t == 0) {
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            sm_old = old_mm;
            sm_new = joint_expand_bounds_include_zero(old_mm);
        }
        __syncthreads();

        const float4 old_mm = sm_old;
        const float4 new_mm = sm_new;
        if (!joint_bounds_equal(old_mm, new_mm) && valid && slots > 0u) {
            for (uint32_t k = 0; k < slots; ++k) {
                for (int c = 0; c < 4; ++c) {
                    const int64_t cell = sh_cell(static_cast<uint32_t>(p), k, c);
                    const float2 us = C::decode_us(packed, cell, old_mm);
                    C::encode_us(packed, cell, us.x, us.y, new_mm);
                }
            }
        }
        __syncthreads();

        if (valid && p >= start_prim && p < end_prim && slots > 0u) {
            for (uint32_t k = 0; k < slots; ++k) {
                for (int c = 0; c < 4; ++c) {
                    C::encode_us(packed, sh_cell(static_cast<uint32_t>(p), k, c),
                                 0.0f, 0.0f, new_mm);
                }
            }
        }
        if (t == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // after raw gather of packed codes across blocks, re-encode each new
    // row under its destination block bounds (decode under source bounds).
    template <int BITS>
    __global__ void joint_transcode_gathered_rows_cu(
        uint8_t* packed,
        const float* bounds,
        const int64_t* indices,
        const int n_new,
        const int old_N,
        const int n_attr) {
        using C = lfs::training::joint_adam::DeviceCodec<BITS>;
        const int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= n_new)
            return;
        const int64_t src = indices[k];
        const int64_t dst = static_cast<int64_t>(old_N) + k;
        if (src < 0)
            return;
        const float4 src_mm = *reinterpret_cast<const float4*>(bounds + 4 * static_cast<int>(src / 256));
        const float4 dst_mm = *reinterpret_cast<const float4*>(bounds + 4 * static_cast<int>(dst / 256));
        // Same block + identical bounds: codes already correct after raw gather.
        if (src_mm.x == dst_mm.x && src_mm.y == dst_mm.y &&
            src_mm.z == dst_mm.z && src_mm.w == dst_mm.w &&
            (src / 256) == (dst / 256)) {
            return;
        }
        for (int a = 0; a < n_attr; ++a) {
            // Raw gather left src codes at dst; decode with src bounds, encode with dst.
            const int64_t dst_cell = dst * n_attr + a;
            const float2 us = C::decode_us(packed, dst_cell, src_mm);
            C::encode_us(packed, dst_cell, us.x, us.y, dst_mm);
        }
    }

} // namespace fast_lfs::optimizer::kernels::adam
