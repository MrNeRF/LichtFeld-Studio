/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: GPL-3.0-or-later AND Apache-2.0
 *
 * Based on NVIDIA PPISP implementation.
 */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "lfs/kernels/ppisp.cuh"
#include "ppisp_math.cuh"
#include "ppisp_math_bwd.cuh"
#include <cassert>
#include <cub/cub.cuh>
#include <type_traits>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {

    namespace {
        constexpr int PPISP_BLOCK_SIZE = 256;
        // About 8 blocks per SM on the largest GPUs keeps every SM refilled, while each block still ends in
        // only 36 atomics.
        constexpr int PPISP_BACKWARD_MAX_BLOCKS = 1024;

        inline int divUp(int a, int b) { return (a + b - 1) / b; }
    } // namespace

    // Forward kernel (CHW layout). Processes a full-width row band starting at
    // y_offset within an image of full_height rows; vignetting is evaluated in
    // full-image coordinates so banded application matches the full-image pass.
    // rgb_in and rgb_out may alias (all 3 channels are read before any write).
    __global__ void ppisp_forward_chw_kernel(int height, int width, int y_offset, int full_height, int num_cameras,
                                             int num_frames, const float* __restrict__ exposure_params,
                                             const VignettingChannelParams* __restrict__ vignetting_params,
                                             const ColorPPISPParams* __restrict__ color_params,
                                             const CRFPPISPChannelParams* __restrict__ crf_params,
                                             FloatImageView rgb_in, MutableFloatImageView rgb_out,
                                             int camera_idx, int frame_idx, bool clamp_01) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int num_pixels = height * width;
        if (idx >= num_pixels)
            return;

        int y = idx / width;
        int x = idx % width;

        // Load RGB from CHW layout
        const size_t n = static_cast<size_t>(num_pixels);
        const size_t p = static_cast<size_t>(idx);
        float3 rgb = make_float3(rgb_in.load(p), rgb_in.load(n + p), rgb_in.load(2u * n + p));

        // Pixel coordinates (center of pixel, full-image space)
        float2 pixel_coord = make_float2(x + 0.5f, y_offset + y + 0.5f);

        // ISP Pipeline
        if (frame_idx != -1) {
            ppisp_apply_exposure(rgb, exposure_params[frame_idx], rgb);
        }

        if (camera_idx != -1) {
            ppisp_apply_vignetting(rgb, &vignetting_params[camera_idx * 3], pixel_coord, (float)width,
                                   (float)full_height, rgb);
        }

        if (frame_idx != -1) {
            ppisp_apply_color_correction(rgb, &color_params[frame_idx], rgb);
        }

        if (camera_idx != -1) {
            ppisp_apply_crf(rgb, &crf_params[camera_idx * 3], rgb);
        }

        if (clamp_01) {
            rgb.x = isnan(rgb.x) ? rgb.x : fminf(1.0f, fmaxf(0.0f, rgb.x));
            rgb.y = isnan(rgb.y) ? rgb.y : fminf(1.0f, fmaxf(0.0f, rgb.y));
            rgb.z = isnan(rgb.z) ? rgb.z : fminf(1.0f, fmaxf(0.0f, rgb.z));
        }

        // Store output (CHW layout)
        rgb_out.store(p, rgb.x);
        rgb_out.store(n + p, rgb.y);
        rgb_out.store(2u * n + p, rgb.z);
    }

    // Backward kernel (CHW layout): grid-stride pixel loop with warp-shuffle + single-barrier
    // shared reduction across all 36 parameter gradients (one __syncthreads).
    // A null grad_rgb_in skips the input gradient.
    // The launch bounds keep it at 128 registers, so two 256-thread blocks fit on an SM.
    template <int BLOCK_SIZE, bool kGated>
    __global__ __launch_bounds__(BLOCK_SIZE, 2) void ppisp_backward_chw_kernel(
        int height, int width, int num_cameras, int num_frames,
        const float* __restrict__ exposure_params,
        const VignettingChannelParams* __restrict__ vignetting_params,
        const ColorPPISPParams* __restrict__ color_params,
        const CRFPPISPChannelParams* __restrict__ crf_params,
        FloatImageView rgb_in, const float* grad_rgb_out,
        float* __restrict__ grad_exposure_params,
        VignettingChannelParams* __restrict__ grad_vignetting_params,
        ColorPPISPParams* __restrict__ grad_color_params,
        CRFPPISPChannelParams* __restrict__ grad_crf_params,
        float* grad_rgb_in, int camera_idx, int frame_idx,
        bool restoring_highlight_clamp, AppearanceGradientGate gate) {
        static_assert(BLOCK_SIZE >= 64 && (BLOCK_SIZE % 32) == 0, "PPISP backward expects full warps");
        constexpr int kWarps = BLOCK_SIZE / 32;
        const int num_pixels = height * width;
        const int stride = gridDim.x * blockDim.x;

        // Per-thread gradient accumulators across grid-stride pixels.
        float grad_exposure_local = 0.0f;
        VignettingChannelParams grad_vignetting_local[3] = {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}};
        ColorPPISPParams grad_color_local = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        CRFPPISPChannelParams grad_crf_local[3] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

        // Frame and camera parameters are constant over the image: load them once.
        float exposure = 0.0f;
        ColorPPISPParams color = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
        VignettingChannelParams vignetting[3] = {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}};
        CRFPPISPChannelParams crf[3] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
        if (frame_idx != -1) {
            exposure = exposure_params[frame_idx];
            color = color_params[frame_idx];
        }
        if (camera_idx != -1) {
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                vignetting[ch] = vignetting_params[camera_idx * 3 + ch];
                crf[ch] = crf_params[camera_idx * 3 + ch];
            }
        }

        const size_t n = static_cast<size_t>(num_pixels);
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_pixels; idx += stride) {
            const int y = idx / width;
            const int x = idx % width;
            bool train_params = true;
            if constexpr (kGated)
                train_params = appearance_parameters_trainable(gate, x, y, width);

            // Load input from CHW
            const size_t p = static_cast<size_t>(idx);
            const float3 rgb_input = make_float3(rgb_in.load(p), rgb_in.load(n + p), rgb_in.load(2u * n + p));
            const float2 pixel_coord = make_float2(x + 0.5f, y + 0.5f);

            // Recompute forward pass
            float3 rgb = rgb_input;
            float3 rgb_after_exp = rgb;
            float3 rgb_after_vig = rgb;
            float3 rgb_after_color = rgb;

            if (frame_idx != -1) {
                ppisp_apply_exposure(rgb, exposure, rgb_after_exp);
                rgb = rgb_after_exp;
            }

            if (camera_idx != -1) {
                ppisp_apply_vignetting(rgb, vignetting, pixel_coord, (float)width,
                                       (float)height, rgb_after_vig);
                rgb = rgb_after_vig;
            } else {
                rgb_after_vig = rgb;
            }

            if (frame_idx != -1) {
                ppisp_apply_color_correction(rgb, &color, rgb_after_color);
                rgb = rgb_after_color;
            } else {
                rgb_after_color = rgb;
            }

            // Backward pass (reverse order)
            float3 grad_rgb = make_float3(grad_rgb_out[p], grad_rgb_out[n + p], grad_rgb_out[2u * n + p]);

            if (camera_idx != -1) {
                ppisp_apply_crf_bwd(rgb_after_color, crf, grad_rgb, grad_rgb, grad_crf_local,
                                    restoring_highlight_clamp, train_params);
            }

            if (frame_idx != -1) {
                ppisp_apply_color_correction_bwd(rgb_after_vig, &color, grad_rgb, grad_rgb,
                                                 &grad_color_local, train_params);
            }

            if (camera_idx != -1) {
                ppisp_apply_vignetting_bwd(rgb_after_exp, vignetting, pixel_coord, (float)width,
                                           (float)height, grad_rgb, grad_rgb, grad_vignetting_local, train_params);
            }

            if (frame_idx != -1) {
                // ppisp_apply_exposure_bwd assigns (does not +=) its output scalar.
                float grad_exp_px = 0.0f;
                ppisp_apply_exposure_bwd(rgb_input, exposure, grad_rgb, grad_rgb, grad_exp_px);
                if (train_params)
                    grad_exposure_local += grad_exp_px;
            }

            // Store RGB input gradient (CHW)
            if (grad_rgb_in != nullptr) {
                grad_rgb_in[p] = grad_rgb.x;
                grad_rgb_in[n + p] = grad_rgb.y;
                grad_rgb_in[2u * n + p] = grad_rgb.z;
            }
        }

        // Single-barrier block reduction across all 36 parameter gradients.
        __shared__ float s_warp[kWarps][36];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        auto warp_sum_to_smem = [&](const int slot, float v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, offset);
            if (lane == 0)
                s_warp[warp][slot] = v;
        };

        if (frame_idx != -1) {
            warp_sum_to_smem(0, grad_exposure_local);
            warp_sum_to_smem(1, grad_color_local.b.x);
            warp_sum_to_smem(2, grad_color_local.b.y);
            warp_sum_to_smem(3, grad_color_local.r.x);
            warp_sum_to_smem(4, grad_color_local.r.y);
            warp_sum_to_smem(5, grad_color_local.g.x);
            warp_sum_to_smem(6, grad_color_local.g.y);
            warp_sum_to_smem(7, grad_color_local.n.x);
            warp_sum_to_smem(8, grad_color_local.n.y);
        }
        if (camera_idx != -1) {
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const int base = 9 + ch * 5;
                warp_sum_to_smem(base + 0, grad_vignetting_local[ch].cx);
                warp_sum_to_smem(base + 1, grad_vignetting_local[ch].cy);
                warp_sum_to_smem(base + 2, grad_vignetting_local[ch].alpha0);
                warp_sum_to_smem(base + 3, grad_vignetting_local[ch].alpha1);
                warp_sum_to_smem(base + 4, grad_vignetting_local[ch].alpha2);
            }
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const int base = 24 + ch * 4;
                warp_sum_to_smem(base + 0, grad_crf_local[ch].toe);
                warp_sum_to_smem(base + 1, grad_crf_local[ch].shoulder);
                warp_sum_to_smem(base + 2, grad_crf_local[ch].gamma);
                warp_sum_to_smem(base + 3, grad_crf_local[ch].center);
            }
        }
        __syncthreads();

        const int tid = threadIdx.x;
        if (tid < 9 && frame_idx != -1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                sum += s_warp[w][tid];
            if (sum != 0.0f) {
                ColorPPISPParams* grad_color_out = &grad_color_params[frame_idx];
                switch (tid) {
                case 0: atomicAdd(&grad_exposure_params[frame_idx], sum); break;
                case 1: atomicAdd(&grad_color_out->b.x, sum); break;
                case 2: atomicAdd(&grad_color_out->b.y, sum); break;
                case 3: atomicAdd(&grad_color_out->r.x, sum); break;
                case 4: atomicAdd(&grad_color_out->r.y, sum); break;
                case 5: atomicAdd(&grad_color_out->g.x, sum); break;
                case 6: atomicAdd(&grad_color_out->g.y, sum); break;
                case 7: atomicAdd(&grad_color_out->n.x, sum); break;
                case 8: atomicAdd(&grad_color_out->n.y, sum); break;
                }
            }
        } else if (tid >= 9 && tid < 36 && camera_idx != -1) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w)
                sum += s_warp[w][tid];
            if (sum != 0.0f) {
                if (tid < 24) {
                    const int rel = tid - 9;
                    const int ch = rel / 5;
                    const int field = rel % 5;
                    VignettingChannelParams* vig = &grad_vignetting_params[camera_idx * 3 + ch];
                    switch (field) {
                    case 0: atomicAdd(&vig->cx, sum); break;
                    case 1: atomicAdd(&vig->cy, sum); break;
                    case 2: atomicAdd(&vig->alpha0, sum); break;
                    case 3: atomicAdd(&vig->alpha1, sum); break;
                    case 4: atomicAdd(&vig->alpha2, sum); break;
                    }
                } else {
                    const int rel = tid - 24;
                    const int ch = rel / 4;
                    const int field = rel % 4;
                    CRFPPISPChannelParams* crf_out = &grad_crf_params[camera_idx * 3 + ch];
                    switch (field) {
                    case 0: atomicAdd(&crf_out->toe, sum); break;
                    case 1: atomicAdd(&crf_out->shoulder, sum); break;
                    case 2: atomicAdd(&crf_out->gamma, sum); break;
                    case 3: atomicAdd(&crf_out->center, sum); break;
                    }
                }
            }
        }
    }

    __device__ __forceinline__ void ppisp_adam_one(float* params, float* exp_avg, float* exp_avg_sq,
                                                   const float* grad, int idx, float lr, float beta1,
                                                   float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps) {
        const bool valid_param = isfinite(params[idx]);
        const float parameter = valid_param ? params[idx] : 0.0f;
        const float g = valid_param && isfinite(grad[idx]) ? grad[idx] : 0.0f;
        float m = valid_param && isfinite(exp_avg[idx]) ? exp_avg[idx] : 0.0f;
        float v = valid_param && isfinite(exp_avg_sq[idx]) && exp_avg_sq[idx] >= 0.0f
                      ? exp_avg_sq[idx]
                      : 0.0f;

        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;

        const float m_hat = m * bc1_rcp;
        const float v_hat_sqrt = sqrtf(v) * bc2_sqrt_rcp;
        const float updated = parameter - lr * m_hat / (v_hat_sqrt + eps);

        if (isfinite(updated) && isfinite(m) && isfinite(v)) {
            params[idx] = updated;
            exp_avg[idx] = m;
            exp_avg_sq[idx] = v;
        } else {
            params[idx] = parameter;
            exp_avg[idx] = 0.0f;
            exp_avg_sq[idx] = 0.0f;
        }
    }

    __device__ __forceinline__ void ppisp_sparse_adam_one(float* params, float* exp_avg, float* exp_avg_sq,
                                                          const float* grad, int32_t* param_steps, int idx, float lr,
                                                          float beta1, float beta2, float eps) {
        const bool valid_param = isfinite(params[idx]);
        if (!valid_param) {
            params[idx] = 0.0f;
            exp_avg[idx] = 0.0f;
            exp_avg_sq[idx] = 0.0f;
            return;
        }
        const float raw_g = grad[idx];
        if (raw_g == 0.0f || !isfinite(raw_g))
            return;
        const float parameter = params[idx];
        const float g = raw_g;

        constexpr int32_t kMaxSparseSteps = 1'000'000'000;
        const int32_t cur_step = param_steps[idx];
        const int32_t next_step =
            (cur_step < 0) ? 1 : (cur_step < kMaxSparseSteps ? (cur_step + 1) : kMaxSparseSteps);
        param_steps[idx] = next_step;
        float m = isfinite(exp_avg[idx]) ? exp_avg[idx] : 0.0f;
        float v = isfinite(exp_avg_sq[idx]) && exp_avg_sq[idx] >= 0.0f ? exp_avg_sq[idx] : 0.0f;

        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;

        const float s = static_cast<float>(next_step);
        const float bc1_rcp = 1.0f / fmaxf(1.0f - powf(beta1, s), 1.0e-7f);
        const float bc2_sqrt_rcp = rsqrtf(fmaxf(1.0f - powf(beta2, s), 1.0e-7f));
        const float m_hat = m * bc1_rcp;
        const float v_hat_sqrt = sqrtf(v) * bc2_sqrt_rcp;
        const float updated = parameter - lr * m_hat / (v_hat_sqrt + eps);

        if (isfinite(updated) && isfinite(m) && isfinite(v)) {
            params[idx] = updated;
            exp_avg[idx] = m;
            exp_avg_sq[idx] = v;
        } else {
            params[idx] = parameter;
            exp_avg[idx] = 0.0f;
            exp_avg_sq[idx] = 0.0f;
        }
    }

    // Adam update kernel
    __global__ void ppisp_adam_update_kernel(float* params, float* exp_avg, float* exp_avg_sq, const float* grad,
                                             int num_elements, float lr, float beta1, float beta2, float bc1_rcp,
                                             float bc2_sqrt_rcp, float eps) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= num_elements)
            return;
        ppisp_adam_one(params, exp_avg, exp_avg_sq, grad, idx, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);
    }

    __global__ void ppisp_adam_update_batched_kernel(PPISPAdamGroup g0, PPISPAdamGroup g1, PPISPAdamGroup g2,
                                                     PPISPAdamGroup g3, float lr, float beta1, float beta2,
                                                     float bc1_rcp, float bc2_sqrt_rcp, float eps) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int n0 = g0.n > 0 ? g0.n : 0;
        const int n1 = g1.n > 0 ? g1.n : 0;
        const int n2 = g2.n > 0 ? g2.n : 0;
        const int n3 = g3.n > 0 ? g3.n : 0;
        const int t01 = n0 + n1;
        const int t012 = t01 + n2;
        const int total = t012 + n3;
        if (idx >= total)
            return;

        const auto step_group = [&](const PPISPAdamGroup& g, const int local_idx) {
            const float group_lr = lr * g.lr_scale;
            if (g.sparse_steps != nullptr) {
                ppisp_sparse_adam_one(g.params, g.exp_avg, g.exp_avg_sq, g.grad, g.sparse_steps, local_idx, group_lr,
                                      beta1, beta2, eps);
            } else {
                ppisp_adam_one(g.params, g.exp_avg, g.exp_avg_sq, g.grad, local_idx, group_lr, beta1, beta2, bc1_rcp,
                               bc2_sqrt_rcp, eps);
            }
        };

        if (idx < n0) {
            step_group(g0, idx);
        } else if (idx < t01) {
            step_group(g1, idx - n0);
        } else if (idx < t012) {
            step_group(g2, idx - t01);
        } else {
            step_group(g3, idx - t012);
        }
    }

    __device__ __forceinline__ bool ppisp_warm_start_pending(const int32_t* warm_started,
                                                             const int32_t* exposure_steps, int frame_idx) {
        return warm_started[frame_idx] == 0 && (exposure_steps == nullptr || exposure_steps[frame_idx] <= 0);
    }

    __device__ __forceinline__ void ppisp_warm_start_commit(float ev_sum, int count, float* exposure_params,
                                                            int32_t* warm_started, int frame_idx,
                                                            int min_valid_pixels, float damping, float max_abs_ev) {
        if (count < min_valid_pixels)
            return;
        const float mean_ev = ev_sum / static_cast<float>(count);
        if (isfinite(mean_ev)) {
            exposure_params[frame_idx] = fminf(max_abs_ev, fmaxf(-max_abs_ev, damping * mean_ev));
            warm_started[frame_idx] = 1;
        }
    }

    // Each block writes its own partial, so the final sum does not depend on block scheduling.
    // With null partials the single launched block commits the result itself.
    template <typename TargetT>
    __global__ void ppisp_warm_start_exposure_kernel(const float* __restrict__ raw_rgb,
                                                     const TargetT* __restrict__ gt_rgb,
                                                     const float* __restrict__ alpha,
                                                     const float* __restrict__ mask_f32,
                                                     const uint8_t* __restrict__ mask_u8,
                                                     const float* __restrict__ roi_weight,
                                                     bool segment_and_ignore,
                                                     float* __restrict__ exposure_params,
                                                     int32_t* __restrict__ warm_started,
                                                     const int32_t* __restrict__ exposure_steps,
                                                     int frame_idx,
                                                     int num_pixels,
                                                     int width,
                                                     int min_valid_pixels,
                                                     float damping,
                                                     float max_abs_ev,
                                                     AppearanceGradientGate gate,
                                                     PPISPWarmStartPartial* __restrict__ partials) {
        if (!ppisp_warm_start_pending(warm_started, exposure_steps, frame_idx))
            return;

        using FloatReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        using IntReduce = cub::BlockReduce<int, PPISP_BLOCK_SIZE>;
        __shared__ union {
            typename FloatReduce::TempStorage f;
            typename IntReduce::TempStorage i;
        } temp;

        constexpr float kLo = 16.0f / 255.0f;
        constexpr float kHi = 239.0f / 255.0f;
        constexpr float kMaskKeepMin = 250.5f / 255.0f;

        float local_sum = 0.0f;
        int local_count = 0;

        const int stride = static_cast<int>(gridDim.x * blockDim.x);
        for (int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); p < num_pixels; p += stride) {
            if (mask_u8 != nullptr) {
                const uint8_t mv = mask_u8[p];
                if (segment_and_ignore ? (mv <= 250) : (mv == 0))
                    continue;
            } else if (mask_f32 != nullptr) {
                const float mv = mask_f32[p];
                if (segment_and_ignore ? (mv <= kMaskKeepMin) : (mv <= 0.5f))
                    continue;
            }
            if (roi_weight != nullptr && roi_weight[p] <= 0.5f)
                continue;
            if (alpha != nullptr && alpha[p] < 0.85f)
                continue;
            if (gate.seal != nullptr && !appearance_parameters_trainable(gate, p % width, p / width, width))
                continue;

            float gr, gg, gb;
            if constexpr (std::is_same_v<TargetT, uint8_t>) {
                constexpr float kInv255 = 1.0f / 255.0f;
                gr = static_cast<float>(gt_rgb[p]) * kInv255;
                gg = static_cast<float>(gt_rgb[num_pixels + p]) * kInv255;
                gb = static_cast<float>(gt_rgb[2 * num_pixels + p]) * kInv255;
            } else {
                gr = gt_rgb[p];
                gg = gt_rgb[num_pixels + p];
                gb = gt_rgb[2 * num_pixels + p];
            }

            const float c_min = fminf(gr, fminf(gg, gb));
            const float c_max = fmaxf(gr, fmaxf(gg, gb));
            if (!(c_min > kLo && c_max < kHi))
                continue;

            const float rr = raw_rgb[p];
            const float rg = raw_rgb[num_pixels + p];
            const float rb = raw_rgb[2 * num_pixels + p];
            const float raw_luma = 0.2126f * rr + 0.7152f * rg + 0.0722f * rb;
            const float gt_luma = 0.2126f * gr + 0.7152f * gg + 0.0722f * gb;
            if (!isfinite(raw_luma) || !isfinite(gt_luma) || raw_luma <= 0.04f || raw_luma >= 0.95f ||
                gt_luma <= 0.04f)
                continue;

            const float ev = fminf(4.0f, fmaxf(-4.0f, log2f(gt_luma / raw_luma)));
            local_sum += ev;
            ++local_count;
        }

        const float total_sum = FloatReduce(temp.f).Sum(local_sum);
        __syncthreads();
        const int total_count = IntReduce(temp.i).Sum(local_count);

        if (threadIdx.x != 0)
            return;
        if (partials != nullptr) {
            partials[blockIdx.x].ev_sum = total_sum;
            partials[blockIdx.x].count = total_count;
        } else {
            ppisp_warm_start_commit(total_sum, total_count, exposure_params, warm_started, frame_idx,
                                    min_valid_pixels, damping, max_abs_ev);
        }
    }

    // Repeats the scan's early-out: a skipped scan leaves partials unwritten.
    __global__ void ppisp_warm_start_finalize_kernel(const PPISPWarmStartPartial* __restrict__ partials,
                                                     int num_partials, float* __restrict__ exposure_params,
                                                     int32_t* __restrict__ warm_started,
                                                     const int32_t* __restrict__ exposure_steps, int frame_idx,
                                                     int min_valid_pixels, float damping, float max_abs_ev) {
        if (!ppisp_warm_start_pending(warm_started, exposure_steps, frame_idx))
            return;

        using FloatReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        using IntReduce = cub::BlockReduce<int, PPISP_BLOCK_SIZE>;
        __shared__ union {
            typename FloatReduce::TempStorage f;
            typename IntReduce::TempStorage i;
        } temp;

        float local_sum = 0.0f;
        int local_count = 0;
        for (int b = static_cast<int>(threadIdx.x); b < num_partials; b += PPISP_BLOCK_SIZE) {
            local_sum += partials[b].ev_sum;
            local_count += partials[b].count;
        }
        const float total_sum = FloatReduce(temp.f).Sum(local_sum);
        __syncthreads();
        const int total_count = IntReduce(temp.i).Sum(local_count);
        if (threadIdx.x == 0) {
            ppisp_warm_start_commit(total_sum, total_count, exposure_params, warm_started, frame_idx,
                                    min_valid_pixels, damping, max_abs_ev);
        }
    }

    // One thread owns one camera's 15 vignetting params so grad += needs no atomics.
    __global__ void ppisp_vignetting_reg_kernel(const float* __restrict__ vig, float* __restrict__ grad,
                                                float* __restrict__ loss, int num_cameras, float w_center,
                                                float w_channel, float w_non_pos, float w_magnitude,
                                                float mag_r2) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;

        float local_loss = 0.0f;
        const int cam = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (cam < num_cameras) {
            const float* p = vig + static_cast<size_t>(cam) * 15;
            float* g = grad ? grad + static_cast<size_t>(cam) * 15 : nullptr;
            const float inv_center = 1.0f / static_cast<float>(num_cameras * 3);
            const float inv_non_pos = 1.0f / static_cast<float>(num_cameras * 3 * 3);
            const float inv_channel = 1.0f / static_cast<float>(num_cameras * 5 * 3);

            if (w_center != 0.0f) {
                const float s = w_center * 2.0f * inv_center;
                for (int ch = 0; ch < 3; ++ch) {
                    const float cx = p[ch * 5 + 0];
                    const float cy = p[ch * 5 + 1];
                    local_loss += w_center * (cx * cx + cy * cy) * inv_center;
                    if (g) {
                        g[ch * 5 + 0] += s * cx;
                        g[ch * 5 + 1] += s * cy;
                    }
                }
            }
            if (w_non_pos != 0.0f) {
                for (int ch = 0; ch < 3; ++ch) {
                    for (int a = 0; a < 3; ++a) {
                        const float alpha = p[ch * 5 + 2 + a];
                        if (alpha > 0.0f) {
                            local_loss += w_non_pos * alpha * inv_non_pos;
                            if (g)
                                g[ch * 5 + 2 + a] += w_non_pos * inv_non_pos;
                        }
                    }
                }
            }
            if (w_magnitude != 0.0f) {
                const float s = w_magnitude * 2.0f * inv_non_pos;
                for (int ch = 0; ch < 3; ++ch) {
                    float rp = (mag_r2 > 0.0f) ? mag_r2 : 1.0f;
                    for (int a = 0; a < 3; ++a) {
                        const float alpha = p[ch * 5 + 2 + a];
                        const float scaled = alpha * rp;
                        local_loss += w_magnitude * scaled * scaled * inv_non_pos;
                        if (g)
                            g[ch * 5 + 2 + a] += s * scaled * rp;
                        if (mag_r2 > 0.0f)
                            rp *= mag_r2;
                    }
                }
            }
            if (w_channel != 0.0f) {
                const float s = w_channel * 2.0f * inv_channel;
                for (int param = 0; param < 5; ++param) {
                    float vals[3];
                    float mean = 0.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        vals[ch] = p[ch * 5 + param];
                        mean += vals[ch];
                    }
                    mean /= 3.0f;
                    for (int ch = 0; ch < 3; ++ch) {
                        const float diff = vals[ch] - mean;
                        local_loss += w_channel * diff * diff * inv_channel;
                        if (g)
                            g[ch * 5 + param] += s * diff;
                    }
                }
            }
        }

        const float block_loss = BlockReduce(temp).Sum(local_loss);
        if (loss && threadIdx.x == 0 && block_loss != 0.0f)
            atomicAdd(loss, block_loss);
    }

    // Smooth L1: 0.5 * x^2 / beta if |x| < beta, else |x| - 0.5 * beta.
    __device__ __forceinline__ float ppisp_smooth_l1(float x, float beta) {
        const float abs_x = fabsf(x);
        return abs_x < beta ? 0.5f * x * x / beta : abs_x - 0.5f * beta;
    }

    __device__ __forceinline__ float ppisp_smooth_l1_grad(float x, float beta) {
        if (fabsf(x) < beta)
            return x / beta;
        return x > 0.0f ? 1.0f : -1.0f;
    }

    // Block 0 owns the exposure mean, block 1 the mean ZCA colour offsets.
    __global__ void ppisp_frame_mean_reg_kernel(const float* __restrict__ exposure, const float* __restrict__ color,
                                                float* __restrict__ exposure_grad, float* __restrict__ color_grad,
                                                float* __restrict__ loss, int n, float w_exposure, float w_color) {
        constexpr float kExposureBeta = 0.1f;
        constexpr float kColorBeta = 0.005f;
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;
        __shared__ float col_mean[8];
        __shared__ float grad[8];
        const int tid = static_cast<int>(threadIdx.x);
        const float inv_n = 1.0f / static_cast<float>(n);

        if (blockIdx.x == 0) {
            if (!(w_exposure > 0.0f))
                return;
            float local = 0.0f;
            for (int i = tid; i < n; i += PPISP_BLOCK_SIZE)
                local += exposure[i];
            const float sum = BlockReduce(temp).Sum(local);
            if (tid == 0) {
                const float mean = sum * inv_n;
                grad[0] = w_exposure * ppisp_smooth_l1_grad(mean, kExposureBeta) * inv_n;
                if (loss != nullptr)
                    atomicAdd(loss, w_exposure * ppisp_smooth_l1(mean, kExposureBeta));
            }
            if (exposure_grad == nullptr)
                return;
            __syncthreads();
            for (int i = tid; i < n; i += PPISP_BLOCK_SIZE)
                exposure_grad[i] += grad[0];
        } else {
            if (!(w_color > 0.0f))
                return;
            for (int c = 0; c < 8; ++c) {
                float local = 0.0f;
                for (int f = tid; f < n; f += PPISP_BLOCK_SIZE)
                    local += color[f * 8 + c];
                const float sum = BlockReduce(temp).Sum(local);
                if (tid == 0)
                    col_mean[c] = sum * inv_n;
                __syncthreads();
            }
            // mean(color @ pinv) == mean(color) @ pinv, and pinv is block-diagonal: one thread per 2x2 block.
            if (tid < 4) {
                const float m00 = PPISP_COLOR_PINV_BLOCKS[tid][0];
                const float m01 = PPISP_COLOR_PINV_BLOCKS[tid][1];
                const float m10 = PPISP_COLOR_PINV_BLOCKS[tid][2];
                const float m11 = PPISP_COLOR_PINV_BLOCKS[tid][3];
                const float c0 = col_mean[tid * 2 + 0];
                const float c1 = col_mean[tid * 2 + 1];
                const float offset0 = c0 * m00 + c1 * m10;
                const float offset1 = c0 * m01 + c1 * m11;
                const float w = w_color / 8.0f;
                const float g0 = w * ppisp_smooth_l1_grad(offset0, kColorBeta);
                const float g1 = w * ppisp_smooth_l1_grad(offset1, kColorBeta);
                grad[tid * 2 + 0] = (g0 * m00 + g1 * m01) * inv_n;
                grad[tid * 2 + 1] = (g0 * m10 + g1 * m11) * inv_n;
                if (loss != nullptr) {
                    atomicAdd(loss, w * (ppisp_smooth_l1(offset0, kColorBeta) +
                                         ppisp_smooth_l1(offset1, kColorBeta)));
                }
            }
            if (color_grad == nullptr)
                return;
            __syncthreads();
            for (int i = tid; i < n * 8; i += PPISP_BLOCK_SIZE)
                color_grad[i] += grad[i % 8];
        }
    }

    // One thread owns one camera's 12 CRF params so grad += needs no atomics.
    __global__ void ppisp_crf_reg_kernel(const float* __restrict__ crf, float* __restrict__ grad,
                                         float* __restrict__ loss, int num_cameras, float w_channel) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;

        float local_loss = 0.0f;
        const int cam = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (cam < num_cameras) {
            const float* p = crf + static_cast<size_t>(cam) * 12;
            float* g = grad ? grad + static_cast<size_t>(cam) * 12 : nullptr;
            const float w = w_channel / (static_cast<float>(num_cameras) * 4.0f * 3.0f);
            for (int param = 0; param < 4; ++param) {
                const float mean = (p[param] + p[4 + param] + p[8 + param]) / 3.0f;
                for (int ch = 0; ch < 3; ++ch) {
                    const float diff = p[ch * 4 + param] - mean;
                    local_loss += w * diff * diff;
                    if (g)
                        g[ch * 4 + param] += 2.0f * w * diff;
                }
            }
        }

        const float block_loss = BlockReduce(temp).Sum(local_loss);
        if (loss && threadIdx.x == 0 && block_loss != 0.0f)
            atomicAdd(loss, block_loss);
    }

    // One thread owns one camera channel: Adam on its 5 params, then its alphas are projected onto
    // alpha <= 0 with falloff(eff_r2) >= min_falloff. The uniform scale keeps the curve monotone.
    __global__ void ppisp_vignetting_step_kernel(float* params, float* exp_avg, float* exp_avg_sq, const float* grad,
                                                 int num_channels, float lr, float beta1, float beta2, float bc1_rcp,
                                                 float bc2_sqrt_rcp, float eps, float bound_r2, float min_falloff,
                                                 bool include_center_offset) {
        const int channel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (channel >= num_channels)
            return;
        const int base = channel * 5;
        for (int k = 0; k < 5; ++k)
            ppisp_adam_one(params, exp_avg, exp_avg_sq, grad, base + k, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);

        float eff_r2 = bound_r2;
        if (include_center_offset) {
            constexpr float kMaxCenterOffset = 0.15f;
            float cx = isfinite(params[base + 0]) ? params[base + 0] : 0.0f;
            float cy = isfinite(params[base + 1]) ? params[base + 1] : 0.0f;
            float c_norm = hypotf(cx, cy);
            if (c_norm > kMaxCenterOffset) {
                const float c_scale = kMaxCenterOffset / c_norm;
                cx *= c_scale;
                cy *= c_scale;
                c_norm = kMaxCenterOffset;
            }
            params[base + 0] = cx;
            params[base + 1] = cy;
            const float eff_r = sqrtf(bound_r2) + c_norm;
            eff_r2 = eff_r * eff_r;
        }

        float* const alpha = params + base + 2;
        float darkening = 0.0f;
        float radius_power = eff_r2;
        for (int k = 0; k < 3; ++k) {
            alpha[k] = fminf(alpha[k], 0.0f);
            darkening -= alpha[k] * radius_power;
            radius_power *= eff_r2;
        }
        const float max_darkening = 1.0f - min_falloff;
        if (darkening > max_darkening) {
            const float scale = max_darkening / darkening;
            for (int k = 0; k < 3; ++k)
                alpha[k] *= scale;
        }
    }

    __global__ void ppisp_project_mean_kernel(float* __restrict__ exposure, float* __restrict__ color, int n) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;
        __shared__ float smean;
        __shared__ float col_mean[8];

        if (blockIdx.x == 0) {
            float local = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += PPISP_BLOCK_SIZE)
                local += exposure[i];
            const float sum = BlockReduce(temp).Sum(local);
            if (threadIdx.x == 0)
                smean = n > 0 ? sum / static_cast<float>(n) : 0.0f;
            __syncthreads();
            const float mean = smean;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += PPISP_BLOCK_SIZE)
                exposure[i] -= mean;
        } else {
            for (int c = 0; c < 8; ++c) {
                float local = 0.0f;
                for (int f = static_cast<int>(threadIdx.x); f < n; f += PPISP_BLOCK_SIZE)
                    local += color[f * 8 + c];
                const float sum = BlockReduce(temp).Sum(local);
                if (threadIdx.x == 0)
                    col_mean[c] = n > 0 ? sum / static_cast<float>(n) : 0.0f;
                __syncthreads();
            }
            for (int i = static_cast<int>(threadIdx.x); i < n * 8; i += PPISP_BLOCK_SIZE)
                color[i] -= col_mean[i % 8];
        }
    }

    // Inverse of bounded_positive_forward: find raw value that produces target
    // bounded_positive_forward(raw, min_value) = min_value + log(1 + exp(raw))
    // Inverse: raw = log(exp(target - min_value) - 1)
    __device__ __forceinline__ float bounded_positive_inverse(float target, float min_value) {
        float delta = target - min_value;
        return __logf(__expf(delta) - 1.0f);
    }

    // Initialize parameters to zero/identity
    __global__ void ppisp_init_identity_kernel(float* exposure, float* vignetting, float* color, float* crf,
                                               int num_cameras, int num_frames) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < num_frames) {
            exposure[idx] = 0.0f;
        }

        int vig_total = num_cameras * 3 * 5;
        if (idx < vig_total) {
            vignetting[idx] = 0.0f;
        }

        int color_total = num_frames * 8;
        if (idx < color_total) {
            color[idx] = 0.0f;
        }

        // CRF: Initialize to identity curve (toe=1, shoulder=1, gamma=1, center=0.5)
        // CRF layout: [num_cameras * 3 channels * 4 params] where params are [toe, shoulder, gamma, center]
        int crf_total = num_cameras * 3 * 4;
        if (idx < crf_total) {
            int param_idx = idx % 4; // Which of the 4 CRF params
            float raw_value;
            switch (param_idx) {
            case 0: // toe: target=1.0, min_value=0.3
                raw_value = bounded_positive_inverse(1.0f, 0.3f);
                break;
            case 1: // shoulder: target=1.0, min_value=0.3
                raw_value = bounded_positive_inverse(1.0f, 0.3f);
                break;
            case 2: // gamma: target=1.0, min_value=0.1
                raw_value = bounded_positive_inverse(1.0f, 0.1f);
                break;
            default: // case 3: center: sigmoid(0) = 0.5 (identity)
                raw_value = 0.0f;
                break;
            }
            crf[idx] = raw_value;
        }
    }

    // Launch functions
    void launch_ppisp_forward_chw_region(const float* exposure_params, const float* vignetting_params,
                                         const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                         MutableFloatImageView rgb_out, int band_height, int width, int y_offset,
                                         int full_height, int num_cameras, int num_frames, int camera_idx,
                                         int frame_idx, cudaStream_t stream, bool clamp_01) {
        LFS_ASSERT_MSG(band_height > 0 && width > 0 && y_offset >= 0 &&
                           band_height <= full_height && y_offset <= full_height - band_height,
                       "PPISP forward region out of bounds");
        LFS_ASSERT_MSG(static_cast<bool>(rgb_in) && static_cast<bool>(rgb_out),
                       "PPISP forward requires valid input and output image pointers");
        LFS_ASSERT_MSG(!(rgb_in.data == rgb_out.data && rgb_in.fp16 != rgb_out.fp16),
                       "PPISP forward does not support mixed-width in-place aliasing");
        stream = resolve_stream(stream);
        int num_pixels = band_height * width;
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(num_pixels, threads);

        ppisp_forward_chw_kernel<<<blocks, threads, 0, stream>>>(
            band_height, width, y_offset, full_height, num_cameras, num_frames, exposure_params,
            reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
            reinterpret_cast<const ColorPPISPParams*>(color_params),
            reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, rgb_out, camera_idx, frame_idx,
            clamp_01);

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP forward kernel launch failed");
    }

    void launch_ppisp_forward_chw(const float* exposure_params, const float* vignetting_params,
                                  const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                  MutableFloatImageView rgb_out, int height, int width, int num_cameras, int num_frames,
                                  int camera_idx, int frame_idx, cudaStream_t stream, bool clamp_01) {
        launch_ppisp_forward_chw_region(exposure_params, vignetting_params, color_params, crf_params, rgb_in, rgb_out,
                                        height, width, 0, height, num_cameras, num_frames, camera_idx, frame_idx,
                                        stream, clamp_01);
    }

    void launch_ppisp_backward_chw(const float* exposure_params, const float* vignetting_params,
                                   const float* color_params, const float* crf_params, FloatImageView rgb_in,
                                   const float* grad_rgb_out, float* grad_exposure_params,
                                   float* grad_vignetting_params, float* grad_color_params, float* grad_crf_params,
                                   float* grad_rgb_in, int height, int width, int num_cameras, int num_frames,
                                   int camera_idx, int frame_idx, cudaStream_t stream,
                                   bool restoring_highlight_clamp, AppearanceGradientGate gate) {
        LFS_ASSERT_MSG(appearance_gradient_gate_valid(gate, width, height), "PPISP appearance gate is incomplete");
        const int num_pixels = height * width;
        if (num_pixels <= 0)
            return;
        stream = resolve_stream(stream);
        const int threads = PPISP_BLOCK_SIZE;
        const int blocks = std::min(divUp(num_pixels, threads), PPISP_BACKWARD_MAX_BLOCKS);

        const auto launch = [&]<bool Gated>() {
            ppisp_backward_chw_kernel<PPISP_BLOCK_SIZE, Gated><<<blocks, threads, 0, stream>>>(
                height, width, num_cameras, num_frames, exposure_params,
                reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, grad_rgb_out, grad_exposure_params,
                reinterpret_cast<VignettingChannelParams*>(grad_vignetting_params),
                reinterpret_cast<ColorPPISPParams*>(grad_color_params),
                reinterpret_cast<CRFPPISPChannelParams*>(grad_crf_params), grad_rgb_in, camera_idx, frame_idx,
                restoring_highlight_clamp, gate);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP backward kernel launch failed");
        };
        if (gate.seal)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    void launch_ppisp_adam_update(float* params, float* exp_avg, float* exp_avg_sq, const float* grad, int num_elements,
                                  float lr, float beta1, float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                  cudaStream_t stream) {
        stream = resolve_stream(stream);
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(num_elements, threads);

        ppisp_adam_update_kernel<<<blocks, threads, 0, stream>>>(params, exp_avg, exp_avg_sq, grad, num_elements, lr,
                                                                 beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP Adam update kernel launch failed");
    }

    void launch_ppisp_adam_update_batched(PPISPAdamGroup exposure, PPISPAdamGroup vignetting, PPISPAdamGroup color,
                                          PPISPAdamGroup crf, float lr, float beta1, float beta2, float bc1_rcp,
                                          float bc2_sqrt_rcp, float eps, cudaStream_t stream) {
        const int n0 = exposure.n > 0 ? exposure.n : 0;
        const int n1 = vignetting.n > 0 ? vignetting.n : 0;
        const int n2 = color.n > 0 ? color.n : 0;
        const int n3 = crf.n > 0 ? crf.n : 0;
        const int total = n0 + n1 + n2 + n3;
        if (total <= 0)
            return;
        stream = resolve_stream(stream);
        const int threads = PPISP_BLOCK_SIZE;
        const int blocks = divUp(total, threads);
        ppisp_adam_update_batched_kernel<<<blocks, threads, 0, stream>>>(
            exposure, vignetting, color, crf, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP batched Adam update kernel launch failed");
    }

    namespace {
        template <typename TargetT>
        void launch_warm_start_exposure(const float* raw_rgb, const TargetT* gt_rgb, const float* alpha,
                                        const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                        bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                        const int32_t* exposure_steps, int frame_idx, int num_pixels, int width,
                                        int min_valid_pixels, float damping, float max_abs_ev, cudaStream_t stream,
                                        AppearanceGradientGate gate, PPISPWarmStartPartial* partials) {
            LFS_ASSERT_MSG(!gate.seal || (width > 0 && num_pixels > 0 && num_pixels % width == 0 &&
                                          appearance_gradient_gate_valid(gate, width, num_pixels / width)),
                           "PPISP warm-start appearance gate is incomplete");
            if (num_pixels <= 0 || frame_idx < 0)
                return;
            stream = resolve_stream(stream);
            const int blocks =
                partials ? std::min(divUp(num_pixels, PPISP_BLOCK_SIZE), kPPISPWarmStartMaxBlocks) : 1;
            ppisp_warm_start_exposure_kernel<TargetT><<<blocks, PPISP_BLOCK_SIZE, 0, stream>>>(
                raw_rgb, gt_rgb, alpha, mask_f32, mask_u8, roi_weight, segment_and_ignore, exposure_params,
                warm_started, exposure_steps, frame_idx, num_pixels, width, min_valid_pixels, damping, max_abs_ev,
                gate, partials);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP exposure warm-start kernel launch failed");
            if (!partials)
                return;
            ppisp_warm_start_finalize_kernel<<<1, PPISP_BLOCK_SIZE, 0, stream>>>(
                partials, blocks, exposure_params, warm_started, exposure_steps, frame_idx, min_valid_pixels, damping,
                max_abs_ev);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP exposure warm-start finalize kernel launch failed");
        }
    } // namespace

    void launch_ppisp_warm_start_exposure_f32(const float* raw_rgb, const float* gt_rgb, const float* alpha,
                                              const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                              bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                              const int32_t* exposure_steps, int frame_idx, int num_pixels,
                                              int width, int min_valid_pixels, float damping, float max_abs_ev,
                                              cudaStream_t stream, AppearanceGradientGate gate,
                                              PPISPWarmStartPartial* partials) {
        launch_warm_start_exposure(raw_rgb, gt_rgb, alpha, mask_f32, mask_u8, roi_weight, segment_and_ignore,
                                   exposure_params, warm_started, exposure_steps, frame_idx, num_pixels, width,
                                   min_valid_pixels, damping, max_abs_ev, stream, gate, partials);
    }

    void launch_ppisp_warm_start_exposure_u8(const float* raw_rgb, const uint8_t* gt_rgb, const float* alpha,
                                             const float* mask_f32, const uint8_t* mask_u8, const float* roi_weight,
                                             bool segment_and_ignore, float* exposure_params, int32_t* warm_started,
                                             const int32_t* exposure_steps, int frame_idx, int num_pixels,
                                             int width, int min_valid_pixels, float damping, float max_abs_ev,
                                             cudaStream_t stream, AppearanceGradientGate gate,
                                             PPISPWarmStartPartial* partials) {
        launch_warm_start_exposure(raw_rgb, gt_rgb, alpha, mask_f32, mask_u8, roi_weight, segment_and_ignore,
                                   exposure_params, warm_started, exposure_steps, frame_idx, num_pixels, width,
                                   min_valid_pixels, damping, max_abs_ev, stream, gate, partials);
    }

    void launch_ppisp_vignetting_reg(const float* vignetting_params, float* vignetting_grad, float* loss,
                                     int num_cameras, float vig_center, float vig_channel, float vig_non_pos,
                                     float vig_magnitude, cudaStream_t stream, float vig_magnitude_r2) {
        if (num_cameras <= 0)
            return;
        stream = resolve_stream(stream);
        const int threads = PPISP_BLOCK_SIZE;
        const int blocks = divUp(num_cameras, threads);
        ppisp_vignetting_reg_kernel<<<blocks, threads, 0, stream>>>(
            vignetting_params, vignetting_grad, loss, num_cameras, vig_center, vig_channel, vig_non_pos,
            vig_magnitude, vig_magnitude_r2);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP vignetting reg kernel launch failed");
    }

    void launch_ppisp_frame_mean_reg(const float* exposure_params, const float* color_params, float* exposure_grad,
                                     float* color_grad, float* loss, int num_frames, float exposure_mean,
                                     float color_mean, cudaStream_t stream) {
        if (num_frames <= 0)
            return;
        stream = resolve_stream(stream);
        ppisp_frame_mean_reg_kernel<<<2, PPISP_BLOCK_SIZE, 0, stream>>>(
            exposure_params, color_params, exposure_grad, color_grad, loss, num_frames, exposure_mean, color_mean);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP frame mean reg kernel launch failed");
    }

    void launch_ppisp_crf_reg(const float* crf_params, float* crf_grad, float* loss, int num_cameras,
                              float crf_channel, cudaStream_t stream) {
        if (num_cameras <= 0)
            return;
        stream = resolve_stream(stream);
        ppisp_crf_reg_kernel<<<divUp(num_cameras, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
            crf_params, crf_grad, loss, num_cameras, crf_channel);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP CRF reg kernel launch failed");
    }

    void launch_ppisp_vignetting_step(float* params, float* exp_avg, float* exp_avg_sq, const float* grad,
                                      int num_cameras, float lr, float beta1, float beta2, float bc1_rcp,
                                      float bc2_sqrt_rcp, float eps, float bound_r2, float min_falloff,
                                      cudaStream_t stream, bool include_center_offset) {
        if (num_cameras <= 0)
            return;
        assert(bound_r2 > 0.0f && min_falloff > 0.0f && min_falloff <= 1.0f);
        stream = resolve_stream(stream);
        const int channels = num_cameras * 3;
        ppisp_vignetting_step_kernel<<<divUp(channels, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
            params, exp_avg, exp_avg_sq, grad, channels, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps, bound_r2,
            min_falloff, include_center_offset);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP vignetting step kernel launch failed");
    }

    void launch_ppisp_project_mean(float* exposure_params, float* color_params, int num_frames, cudaStream_t stream) {
        if (num_frames <= 0)
            return;
        stream = resolve_stream(stream);
        ppisp_project_mean_kernel<<<2, PPISP_BLOCK_SIZE, 0, stream>>>(exposure_params, color_params, num_frames);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP project_mean kernel launch failed");
    }

    void launch_ppisp_init_identity(float* exposure, float* vignetting, float* color, float* crf, int num_cameras,
                                    int num_frames, cudaStream_t stream) {
        stream = resolve_stream(stream);
        int a = num_frames;
        int b = num_cameras * 3 * 5;
        int c = num_frames * 8;
        int d = num_cameras * 3 * 4;
        int max_elements = std::max(std::max(a, b), std::max(c, d));
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(max_elements, threads);

        ppisp_init_identity_kernel<<<blocks, threads, 0, stream>>>(exposure, vignetting, color, crf, num_cameras,
                                                                   num_frames);

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP init kernel launch failed");
    }

} // namespace lfs::training::kernels
