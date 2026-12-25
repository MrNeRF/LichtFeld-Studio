/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>

#ifdef __CUDACC__
#include "lfs/training/joint_adam_codec.cuh"
#define LFS_LAZY_ADAM_HD __host__ __device__
#else
#define LFS_LAZY_ADAM_HD
#endif

// Lazy joint Adam: a row without a gradient is left alone and catches up in closed form when it next
// contributes or before anything reads the whole model. Every row keeps the step it was last brought up to
// as a u16: 0 means "never stepped", step s >= 1 is stored as 1 + (s - 1) % 65535. FastGS, 3DGUT and the
// host all read and write these buffers, so this file holds the only definition of the format.
namespace lfs::training::lazy_adam {

    inline constexpr std::uint32_t kStepPeriod = 65535u;
    // A row that waited longer is treated as if it had waited this long; its moments are zero by then.
    inline constexpr std::uint32_t kMaxPendingSteps = 4096u;

    [[nodiscard]] LFS_LAZY_ADAM_HD constexpr std::uint16_t encode_lazy_step(const std::uint32_t step) noexcept {
        return step == 0u ? std::uint16_t{0}
                          : static_cast<std::uint16_t>(1u + ((step - 1u) % kStepPeriod));
    }

    // Steps from the stored step to current_step; 0 for a row that never stepped.
    [[nodiscard]] LFS_LAZY_ADAM_HD constexpr std::uint32_t lazy_step_distance(
        const std::uint16_t stored, const std::uint32_t current_step) noexcept {
        if (stored == 0u)
            return 0u;
        const std::uint32_t prev = stored;
        const std::uint32_t cur = encode_lazy_step(current_step);
        return cur >= prev ? cur - prev : kStepPeriod - prev + cur;
    }

#ifdef __CUDACC__

    struct LazyAdamFactors {
        float decay1;      // beta1^dt (1.0f when dt == 0)
        float decay2_half; // beta2^(dt/2)
        float coast_sum;   // r * (1 - r^dt) / (1 - r), r = beta1 / sqrt(beta2)
        float reg_sum;     // dt - beta1 * (1 - beta1^dt) / (1 - beta1)
    };

    // Steps to catch up to current_step, including it: for a flush before the whole model is read.
    __device__ __forceinline__ uint32_t lazy_flush_steps(
        const uint16_t* __restrict__ last_step,
        const int last_step_n,
        const uint32_t primitive_idx,
        const uint32_t current_step) {
        if (last_step == nullptr || current_step == 0u ||
            primitive_idx >= static_cast<uint32_t>(last_step_n))
            return 0u;
        const uint32_t distance = lazy_step_distance(last_step[primitive_idx], current_step);
        return distance < kMaxPendingSteps ? distance : kMaxPendingSteps;
    }

    // Steps to catch up before current_step itself is applied: for a row that contributes to it.
    __device__ __forceinline__ uint32_t lazy_missed_steps(
        const uint16_t* __restrict__ last_step,
        const int last_step_n,
        const uint32_t primitive_idx,
        const uint32_t current_step) {
        if (last_step == nullptr || current_step == 0u ||
            primitive_idx >= static_cast<uint32_t>(last_step_n))
            return 0u;
        const uint32_t distance = lazy_step_distance(last_step[primitive_idx], current_step);
        if (distance <= 1u)
            return 0u;
        const uint32_t missed = distance - 1u;
        return missed < kMaxPendingSteps ? missed : kMaxPendingSteps;
    }

    __device__ __forceinline__ LazyAdamFactors compute_lazy_adam_factors(
        const uint32_t dt,
        const float beta1,
        const float beta2) {
        LazyAdamFactors f{1.0f, 1.0f, 0.0f, 0.0f};
        if (dt == 0u)
            return f;
        const float sqrt_b2 = sqrtf(beta2);
        if (dt == 1u) {
            f.decay1 = beta1;
            f.decay2_half = sqrt_b2;
            f.coast_sum = beta1 / sqrt_b2;
            f.reg_sum = 1.0f - beta1;
            return f;
        }
        const float dtf = static_cast<float>(dt);
        const float d1 = __powf(beta1, dtf);
        const float d2_half = __powf(sqrt_b2, dtf);
        const float r = beta1 / sqrt_b2;
        const float r_dt = d1 / fmaxf(d2_half, 1e-30f);
        const float coast_sum = r * (1.0f - r_dt) / fmaxf(1.0f - r, 1e-6f);
        const float reg_sum = dtf - beta1 * (1.0f - d1) / fmaxf(1.0f - beta1, 1e-6f);
        f.decay1 = d1;
        f.decay2_half = d2_half;
        f.coast_sum = coast_sum;
        f.reg_sum = fmaxf(reg_sum, 0.0f);
        return f;
    }

    // Per-cell random bits for the unbiased stochastic rounding of decayed moments.
    __device__ __forceinline__ uint32_t sparse_sr_hash(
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

    // Brings one 16-bit joint Adam row up to date after missed_steps steps without a gradient. Bounds are read
    // only. param and packed cells row_base .. row_base + row_len are updated; row_len <= ROW_DIM. HAS_DC_REG
    // adds the pull of |param| > dc_limit back to dc_limit that those steps would have applied.
    template <int ROW_DIM, bool HAS_DC_REG = false>
    __device__ __forceinline__ void catch_up_row_16(
        float* const param,
        uint8_t* const packed,
        const float4 mm,
        const int64_t row_base,
        const int row_len,
        const uint32_t primitive_idx,
        const float row_step_size,
        const float bias_correction2_sqrt_rcp,
        const float beta2,
        const float eps,
        const LazyAdamFactors& lazy,
        const uint32_t missed_steps,
        const uint32_t step_seed,
        const int slot_tag,
        const bool hold_param,
        const float dc_limit = 0.0f,
        const float dc_grad_scale = 0.0f) {
        using C = joint_adam::DeviceCodec<16>;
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
        const float u_step_dt = (row_step_size / bias_correction2_sqrt_rcp) * lazy.coast_sum;
        const bool eps_negligible = (eps <= 1e-14f);
        const float u_zero_tol = 1e-3f * u_dec;

#pragma unroll
        for (int i = 0; i < ROW_DIM; ++i) {
            if (i >= row_len)
                continue;
            const int64_t cell = row_base + i;
            const uint32_t word = packed_u32[cell];
            const uint32_t s_q_in = word >> 16u;

            float g_reg_miss = 0.0f;
            float delta_miss = 0.0f;
            float p_val = 0.0f;
            bool p_loaded = false;
            if constexpr (HAS_DC_REG) {
                if (dc_grad_scale > 0.0f) {
                    p_val = param[cell];
                    p_loaded = true;
                    delta_miss = (p_val > dc_limit)
                                     ? (p_val - dc_limit)
                                     : ((p_val < -dc_limit) ? (p_val + dc_limit) : 0.0f);
                    g_reg_miss = dc_grad_scale * delta_miss;
                }
            }
            if (s_q_in == 0u && mm.z == 0.0f && g_reg_miss == 0.0f)
                continue;

            const float u_raw = mm.x + static_cast<float>(word & 0xffffu) * u_dec;
            const float u_val = (fabsf(u_raw) <= u_zero_tol) ? 0.0f : u_raw;
            const float log_s_val = mm.z + static_cast<float>(s_q_in) * s_dec;

            float2 prim;
            if (__builtin_expect(g_reg_miss == 0.0f && eps_negligible && log_s_val > 16.0f, 1)) {
                if (!hold_param && u_val != 0.0f) {
                    if (!p_loaded)
                        p_val = param[cell];
                    param[cell] = p_val - u_step_dt * u_val;
                }
                prim = make_float2(u_val * u_decay_dt, fmaxf(log_s_val + d_log_s, 0.0f));
            } else {
                if (!p_loaded && !hold_param)
                    p_val = param[cell];
                const float sqrt_g2 = C::inverse_sqrt_g2(log_s_val);
                float g2 = sqrt_g2 * sqrt_g2;
                float g1 = (g2 == 0.0f) ? 0.0f : u_val * (sqrt_g2 + joint_adam::kEpsDevice);
                if constexpr (HAS_DC_REG) {
                    float step_miss = 0.0f;
                    if (g2 > 0.0f) {
                        const float denom_old = sqrt_g2 * bias_correction2_sqrt_rcp + eps;
                        step_miss = row_step_size * (g1 / denom_old) * lazy.coast_sum;
                    }
                    float g_reg_eff = g_reg_miss;
                    if (g_reg_miss != 0.0f) {
                        const float v_mid =
                            g2 * lazy.decay2_half + g_reg_miss * g_reg_miss * (1.0f - lazy.decay2_half);
                        const float denom_reg = sqrtf(v_mid) * bias_correction2_sqrt_rcp + eps;
                        const float raw_reg_step = row_step_size * (g_reg_miss / denom_reg) * lazy.reg_sum;
                        float reg_step = raw_reg_step;
                        if (fabsf(raw_reg_step) >= fabsf(delta_miss)) {
                            reg_step = copysignf(fabsf(delta_miss), raw_reg_step);
                            g_reg_eff = 0.0f;
                        }
                        step_miss += reg_step;
                    }
                    if (!hold_param && step_miss != 0.0f) {
                        p_val -= step_miss;
                        param[cell] = p_val;
                    }
                    g1 = g1 * lazy.decay1 + g_reg_eff * (1.0f - lazy.decay1);
                    const float d2 = lazy.decay2_half * lazy.decay2_half;
                    g2 = g2 * d2 + g_reg_miss * g_reg_miss * (1.0f - d2);
                } else if (g2 > 0.0f) {
                    if (!hold_param) {
                        const float denom_old = sqrt_g2 * bias_correction2_sqrt_rcp + eps;
                        p_val -= row_step_size * (g1 / denom_old) * lazy.coast_sum;
                        param[cell] = p_val;
                    }
                    g1 *= lazy.decay1;
                    const float d2 = lazy.decay2_half * lazy.decay2_half;
                    g2 *= d2;
                }
                prim = C::g1g2_to_us(g1, g2);
            }

            const float u_norm = (prim.x - mm.x) * u_enc;
            const float s_norm = (prim.y - mm.z) * s_enc;
            const uint32_t h = sparse_sr_hash(step_seed, primitive_idx,
                                              (static_cast<uint32_t>(slot_tag) << 3u) | static_cast<uint32_t>(i));
            const float r_u = static_cast<float>(h & 0xffffu) * (1.0f / 65536.0f);
            const float r_s = static_cast<float>(h >> 16u) * (1.0f / 65536.0f);
            const bool use_sr_s = (g_reg_miss == 0.0f && log_s_val > 16.0f && s_norm >= 2.0f);
            const bool use_sr_u = (use_sr_s && prim.x != 0.0f && fabsf(u_val) < 16.0f * u_dec);
            const float u_qf = use_sr_u ? floorf(u_norm + r_u) : roundf(u_norm);
            const float s_qf = (use_sr_s && prim.y != 0.0f) ? floorf(s_norm + r_s) : roundf(s_norm);
            const uint32_t u_q = static_cast<uint32_t>(fminf(fmaxf(u_qf, 0.0f), C::kQMax));
            const uint32_t s_q = static_cast<uint32_t>(fminf(fmaxf(s_qf, 0.0f), C::kQMax));
            const uint32_t out_word = u_q | (s_q << 16u);
            if (out_word != word)
                packed_u32[cell] = out_word;
        }
    }

#endif // __CUDACC__

} // namespace lfs::training::lazy_adam

#undef LFS_LAZY_ADAM_HD
