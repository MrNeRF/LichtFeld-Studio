/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/sigmoid.cuh"
#include "core/cuda_error.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/kernels/regularization.cuh"
#include "lfs/training/joint_adam_codec.cuh"

#include "kernel_stream.hpp"
#include <cmath>
#include <cstdint>

namespace lfs::training::kernels {

    // =============================================================================
    // SCALE REGULARIZATION (exp-based)
    // =============================================================================

    /**
     * Fused kernel: computes exp(x), accumulates gradient, and sums for loss
     * OPTIMIZED: Uses warp-level reductions (5-10× faster than CUB!)
     */
    __global__ void fused_scale_regularization_kernel(
        const float* __restrict__ params,
        float* __restrict__ param_grads,
        float* __restrict__ partial_sums,
        size_t n,
        float grad_scale) { // weight / n

        float local_sum = 0.0f;

        // Grid-stride loop for coalesced memory access
        for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < n;
             idx += blockDim.x * gridDim.x) {

            const float x = params[idx];
            const float exp_x = expf(x); // exp(scaling_raw)

            // Accumulate for loss
            local_sum += exp_x;

            if (param_grads != nullptr) {
                atomicAdd(&param_grads[idx], grad_scale * exp_x);
            }
        }

        // Block-level warp reduction (tiny-cuda-nn style - much faster!)
        local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);

        if (threadIdx.x == 0) {
            partial_sums[blockIdx.x] = local_sum;
        }
    }

    /**
     * Final reduction kernel
     * OPTIMIZED: Uses warp-level reductions
     */
    __global__ void final_scale_reduce_kernel(
        const float* __restrict__ partial_sums,
        float* __restrict__ result,
        int num_blocks,
        float weight,
        size_t n) {

        // Grid-stride loop to handle more than blockDim.x partial sums
        float sum = 0.0f;
        for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
            sum += partial_sums[i];
        }

        // Block-level warp reduction
        sum = lfs::core::warp_ops::block_reduce_sum(sum);

        if (threadIdx.x == 0) {
            result[0] = weight * (sum / static_cast<float>(n)); // loss = weight * mean
        }
    }

    void launch_fused_scale_regularization(
        const float* params,
        float* param_grads,
        float* loss_out,
        float* temp_buffer,
        size_t n,
        float weight,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        if (n == 0 || weight == 0.0f) {
            return;
        }

        const int block_size = 256;
        const int num_blocks = std::min((n + block_size - 1) / block_size, size_t(1024));

        float grad_scale = weight / static_cast<float>(n);

        // Launch fused kernel
        fused_scale_regularization_kernel<<<num_blocks, block_size, 0, stream>>>(
            params, param_grads, temp_buffer, n, grad_scale);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.scale");

        // Launch final reduction
        final_scale_reduce_kernel<<<1, block_size, 0, stream>>>(
            temp_buffer, loss_out, num_blocks, weight, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.scale_reduce");
    }

    // =============================================================================
    // OPACITY REGULARIZATION (sigmoid-based)
    // =============================================================================

    /**
     * Fused kernel: computes sigmoid(x), accumulates gradient, and sums for loss
     * OPTIMIZED: Uses warp-level reductions
     */
    __global__ void fused_opacity_regularization_kernel(
        const float* __restrict__ params,
        float* __restrict__ param_grads,
        float* __restrict__ partial_sums,
        size_t n,
        float grad_scale) { // weight / n

        float local_sum = 0.0f;

        // Grid-stride loop for coalesced memory access
        for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < n;
             idx += blockDim.x * gridDim.x) {

            const float x = params[idx];
            const float sigmoid_x = 1.0f / (1.0f + expf(-x)); // sigmoid(opacity_raw)

            // Accumulate for loss
            local_sum += sigmoid_x;

            if (param_grads != nullptr) {
                atomicAdd(&param_grads[idx], grad_scale * lfs::core::sigmoid_derivative_from_logit(x));
            }
        }

        // Block-level warp reduction (tiny-cuda-nn style - much faster!)
        local_sum = lfs::core::warp_ops::block_reduce_sum(local_sum);

        if (threadIdx.x == 0) {
            partial_sums[blockIdx.x] = local_sum;
        }
    }

    /**
     * Final reduction kernel
     * OPTIMIZED: Uses warp-level reductions
     */
    __global__ void final_opacity_reduce_kernel(
        const float* __restrict__ partial_sums,
        float* __restrict__ result,
        int num_blocks,
        float weight,
        size_t n) {

        // Grid-stride loop to handle more than blockDim.x partial sums
        float sum = 0.0f;
        for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
            sum += partial_sums[i];
        }

        // Block-level warp reduction
        sum = lfs::core::warp_ops::block_reduce_sum(sum);

        if (threadIdx.x == 0) {
            result[0] = weight * (sum / static_cast<float>(n)); // loss = weight * mean
        }
    }

    void launch_fused_opacity_regularization(
        const float* params,
        float* param_grads,
        float* loss_out,
        float* temp_buffer,
        size_t n,
        float weight,
        cudaStream_t stream) {
        stream = resolve_stream(stream);

        if (n == 0 || weight == 0.0f) {
            return;
        }

        const int block_size = 256;
        const int num_blocks = std::min((n + block_size - 1) / block_size, size_t(1024));

        float grad_scale = weight / static_cast<float>(n);

        // Launch fused kernel
        fused_opacity_regularization_kernel<<<num_blocks, block_size, 0, stream>>>(
            params, param_grads, temp_buffer, n, grad_scale);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.opacity");

        // Launch final reduction
        final_opacity_reduce_kernel<<<1, block_size, 0, stream>>>(
            temp_buffer, loss_out, num_blocks, weight, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.opacity_reduce");
    }

    // =============================================================================
    // ELONGATION CAP (needle taming: clamp s_max <= s_mid * R without inflating s_mid)
    // =============================================================================

    namespace {

        __device__ __forceinline__ void clamp_joint16_scaling_outward_moments(
            uint8_t* __restrict__ packed,
            float* __restrict__ bounds,
            const size_t prim,
            const size_t num_splats,
            const uint32_t clamped_mask) {
            if (packed == nullptr || bounds == nullptr)
                return;
            if (!__syncthreads_or(clamped_mask != 0u))
                return;

            using C = lfs::training::joint_adam::DeviceCodec<16>;
            constexpr float kQ16ZeroExactHiRatio = 32767.0f / 32768.0f;
            constexpr float kQ16ZeroExactHiInvRatio = 32768.0f / 32767.0f;
            constexpr float kMinZeroExactU = 1e-4f;
            constexpr float kMinZeroExactS = 1e-4f;

            const int bidx = static_cast<int>(blockIdx.x);
            const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
            if (!isfinite(old_mm.x) || !isfinite(old_mm.y) || !isfinite(old_mm.z) || !isfinite(old_mm.w))
                return;
            const bool old_all_zero =
                (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f);
            if (old_all_zero)
                return;

            const bool in_range = prim < num_splats;
            uint32_t changed_mask = 0u;

            if (in_range && clamped_mask != 0u) {
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    if (clamped_mask & (1u << a)) {
                        const float2 raw_us = C::decode_us(packed, static_cast<int64_t>(prim) * 3 + a, old_mm);
                        const float sqrt_g2 = C::inverse_sqrt_g2(raw_us.y);
                        // Negative first moment (u < 0 with non-zero variance) pushes log-scale up under param -= step.
                        if (raw_us.x < 0.0f && sqrt_g2 * sqrt_g2 > 0.0f) {
                            changed_mask |= (1u << a);
                        }
                    }
                }
            }

            if (!__syncthreads_or(changed_mask != 0u))
                return;

            // Fast path: when old_mm already brackets u=0 with non-degenerate span (both FastGS zero-exact
            // and typical GUT tight bounds), clamp ONLY the u_q lane of the clamped axis, keeping variance,
            // other axes, and all neighbors bit-exact.
            const float u_span = old_mm.y - old_mm.x;
            const bool zero_in_u_bounds =
                (u_span >= lfs::training::joint_adam::kEpsDevice && old_mm.x <= 0.0f && 0.0f <= old_mm.y);
            if (zero_in_u_bounds) {
                if (in_range && changed_mask != 0u) {
                    const float inv_u = 1.0f / u_span;
                    uint16_t u0_q = static_cast<uint16_t>(
                        fminf(fmaxf(roundf(C::kQMax * (-old_mm.x) * inv_u), 0.0f), C::kQMax));
                    // Guarantee decoded u >= 0.0f (strictly non-outward and idempotent) even when tight
                    // bounds do not have an exact zero codepoint.
                    const float u_dec = old_mm.x + u_span * (static_cast<float>(u0_q) * C::kInvQMax);
                    if (u_dec < 0.0f && u0_q < 65535u) {
                        ++u0_q;
                    }
                    auto* const p16 = reinterpret_cast<uint16_t*>(packed);
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
                        if (changed_mask & (1u << a)) {
                            const int64_t cell = static_cast<int64_t>(prim) * 3 + a;
                            p16[cell * 2 + 0] = u0_q;
                        }
                    }
                }
                return;
            }

            // Rebound path: tight bounds excluded u=0 (e.g. all-negative block) or degenerate u bounds.
            float us_u[3];
            float us_s[3];
            float local_max_u = 0.0f;
            float local_max_s = 0.0f;
            if (in_range) {
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    const float2 prim_us = C::decode_us(packed, static_cast<int64_t>(prim) * 3 + a, old_mm);
                    us_u[a] = (changed_mask & (1u << a)) ? 0.0f : prim_us.x;
                    us_s[a] = fmaxf(prim_us.y, 0.0f);
                    local_max_u = fmaxf(local_max_u, fabsf(us_u[a]));
                    local_max_s = fmaxf(local_max_s, us_s[a]);
                }
            }

            const float2 red = lfs::core::warp_ops::block_reduce_min2(make_float2(-local_max_u, -local_max_s));
            __shared__ float4 sm_bounds;
            if (threadIdx.x == 0) {
                const float max_u = -red.x;
                const float max_s = -red.y;
                float4 nb;
                if (max_u <= 0.0f && max_s <= 0.0f) {
                    nb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                } else {
                    const float u_lim = fmaxf(max_u * kQ16ZeroExactHiInvRatio, kMinZeroExactU);
                    nb = make_float4(-u_lim, u_lim * kQ16ZeroExactHiRatio, 0.0f, fmaxf(max_s, kMinZeroExactS));
                }
                sm_bounds = nb;
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = nb;
            }
            __syncthreads();
            const float4 new_mm = sm_bounds;
            const float inv_u = 1.0f / fmaxf(new_mm.y - new_mm.x, lfs::training::joint_adam::kEpsDevice);
            const float inv_s = 1.0f / fmaxf(new_mm.w - new_mm.z, lfs::training::joint_adam::kEpsDevice);
            if (in_range) {
                auto* const p16 = reinterpret_cast<uint16_t*>(packed);
                const float new_u_span = new_mm.y - new_mm.x;
#pragma unroll
                for (int a = 0; a < 3; ++a) {
                    const int64_t cell = static_cast<int64_t>(prim) * 3 + a;
                    C::encode_us(packed, cell,
                                 us_u[a], us_s[a], new_mm.x, new_mm.z, inv_u, inv_s);
                    if (changed_mask & (1u << a)) {
                        const uint16_t u_q = p16[cell * 2 + 0];
                        const float u_dec = new_mm.x + new_u_span * (static_cast<float>(u_q) * C::kInvQMax);
                        if (u_dec < 0.0f && u_q < 65535u) {
                            p16[cell * 2 + 0] = static_cast<uint16_t>(u_q + 1u);
                        }
                    }
                }
            }
            __syncthreads();
        }

        __global__ void enforce_elongation_scales_kernel(
            float* __restrict__ scaling,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_size,
            const bool* __restrict__ deleted_mask,
            const size_t deleted_size,
            const bool* __restrict__ skip_mask,
            const size_t skip_size,
            const size_t n,
            const float log_max_ratio,
            uint8_t* __restrict__ adam_packed,
            float* __restrict__ adam_bounds,
            float* __restrict__ adam_exp_avg_fp32) {
            constexpr size_t kBS = static_cast<size_t>(lfs::training::joint_adam::kBlockSizeDevice);
            const size_t i = static_cast<size_t>(blockIdx.x) * kBS + threadIdx.x;

            uint32_t clamped_mask = 0u;
            if (i < n &&
                !(frozen_mask != nullptr && i < frozen_size && frozen_mask[i]) &&
                !(deleted_mask != nullptr && i < deleted_size && deleted_mask[i]) &&
                !(skip_mask != nullptr && i < skip_size && skip_mask[i])) {
                float* const s = scaling + i * 3;
                const float s0 = s[0];
                const float s1 = s[1];
                const float s2 = s[2];
                if (isfinite(s0) && isfinite(s1) && isfinite(s2)) {
                    int max_ax = 0;
                    float s_max = s0;
                    float s_a = s1;
                    float s_b = s2;
                    if (s1 > s_max) {
                        max_ax = 1;
                        s_max = s1;
                        s_a = s0;
                        s_b = s2;
                    }
                    if (s2 > s_max) {
                        max_ax = 2;
                        s_max = s2;
                        s_a = s0;
                        s_b = s1;
                    }
                    const float s_mid = fmaxf(s_a, s_b);
                    const float cap = s_mid + log_max_ratio;
                    if (s_max > cap) {
                        s[max_ax] = cap;
                        clamped_mask = (1u << max_ax);
                    }
                }
            }

            if (adam_exp_avg_fp32 != nullptr && clamped_mask != 0u) {
                float* const m = adam_exp_avg_fp32 + i * 3;
                if (clamped_mask & 1u)
                    m[0] = fmaxf(m[0], 0.0f);
                if (clamped_mask & 2u)
                    m[1] = fmaxf(m[1], 0.0f);
                if (clamped_mask & 4u)
                    m[2] = fmaxf(m[2], 0.0f);
            }

            clamp_joint16_scaling_outward_moments(adam_packed, adam_bounds, i, n, clamped_mask);
        }

    } // namespace

    void launch_enforce_elongation_scales(
        float* scaling_raw,
        const bool* frozen_mask,
        const size_t frozen_size,
        const bool* deleted_mask,
        const size_t deleted_size,
        const size_t n,
        const float max_elongation_ratio,
        uint8_t* adam_scaling_packed,
        float* adam_scaling_bounds,
        float* adam_scaling_exp_avg_fp32,
        cudaStream_t stream,
        const bool* skip_mask,
        const size_t skip_size) {
        if (scaling_raw == nullptr || n == 0 ||
            !std::isfinite(max_elongation_ratio) || !(max_elongation_ratio > 1.0f)) {
            return;
        }
        stream = resolve_stream(stream);
        constexpr int kThreads = lfs::training::joint_adam::kBlockSizeDevice;
        const int num_blocks = static_cast<int>((n + static_cast<size_t>(kThreads) - 1) / static_cast<size_t>(kThreads));
        enforce_elongation_scales_kernel<<<num_blocks, kThreads, 0, stream>>>(
            scaling_raw,
            frozen_mask,
            frozen_size,
            deleted_mask,
            deleted_size,
            skip_mask,
            skip_size,
            n,
            std::log(max_elongation_ratio),
            adam_scaling_packed,
            adam_scaling_bounds,
            adam_scaling_exp_avg_fp32);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.enforce_elongation");
    }

} // namespace lfs::training::kernels
