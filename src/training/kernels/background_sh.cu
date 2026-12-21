/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"

#include "background_sh_math.hpp"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "kernel_stream.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "mask_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

namespace lfs::training::kernels {
    namespace {

        namespace sky = lfs::training::background_sh;

        constexpr int kThreads = 256;
        constexpr int kWarps = kThreads / 32;
        constexpr int kMaxForwardBlocks = 65535;
        // Enough blocks to fill the GPU while each adds its sums once per coefficient.
        constexpr int kMaxBackwardBlocks = 512;

        __device__ __forceinline__ float kept_share(const BackgroundShMask& mask, const size_t idx) {
            if (mask.mask_f32 != nullptr) {
                const float value = mask.mask_f32[idx];
                if (mask.segment_and_ignore)
                    return value > kMaskKeepMin ? 1.0f : 0.0f;
                return fminf(fmaxf(value, 0.0f), 1.0f);
            }
            if (mask.mask_u8 != nullptr) {
                const uint8_t value = mask.mask_u8[idx];
                return (mask.segment_and_ignore ? value > 250 : value != 0) ? 1.0f : 0.0f;
            }
            return 0.0f;
        }

        constexpr float kPiF = 3.14159265358979323846f;
        constexpr float kHalfPiF = 0.5f * kPiF;

        __device__ __forceinline__ float smoothstep_f(const float edge0, const float edge1, const float x) {
            const float t = fminf(fmaxf((x - edge0) / fmaxf(edge1 - edge0, 1e-6f), 0.0f), 1.0f);
            return t * t * (3.0f - 2.0f * t);
        }

        __device__ __forceinline__ float sample_prior_p_bilinear(
            const float* __restrict__ prior_p,
            const int az_bins,
            const int el_bins,
            const float az,
            const float el) {
            const float uf = (az + kPiF) / (2.0f * kPiF) * static_cast<float>(az_bins) - 0.5f;
            const float vf = (el + kHalfPiF) / kPiF * static_cast<float>(el_bins) - 0.5f;
            const int x0_raw = static_cast<int>(floorf(uf));
            const float fx = uf - static_cast<float>(x0_raw);
            const int x0 = ((x0_raw % az_bins) + az_bins) % az_bins;
            const int x1 = (x0 + 1) % az_bins;
            const int y0 = max(0, min(el_bins - 1, static_cast<int>(floorf(vf))));
            const int y1 = min(y0 + 1, el_bins - 1);
            const float fy = fminf(fmaxf(vf - static_cast<float>(y0), 0.0f), 1.0f);
            const float p00 = prior_p[y0 * az_bins + x0];
            const float p10 = prior_p[y0 * az_bins + x1];
            const float p01 = prior_p[y1 * az_bins + x0];
            const float p11 = prior_p[y1 * az_bins + x1];
            return (1.0f - fx) * (1.0f - fy) * p00 + fx * (1.0f - fy) * p10 +
                   (1.0f - fx) * fy * p01 + fx * fy * p11;
        }

        struct ResBilinearTap {
            float gate = 0.0f;
            int i00 = 0, i10 = 0, i01 = 0, i11 = 0;
            float w00 = 0.0f, w10 = 0.0f, w01 = 0.0f, w11 = 0.0f;
        };

        __device__ __forceinline__ ResBilinearTap compute_sky_res_tap(
            const SkyResidualGrid& res,
            const float wx,
            const float wy,
            const float wz) {
            ResBilinearTap tap{};
            if (res.res_rgb == nullptr || res.width <= 0 || res.height <= 0 || !(res.strength > 0.0f))
                return tap;
            const float sin_el = fminf(fmaxf(wx * res.u[0] + wy * res.u[1] + wz * res.u[2], -1.0f), 1.0f);
            const float el = asinf(sin_el);
            if (el < res.el_min)
                return tap;
            const float w_el = res.el_min <= -kHalfPiF ? 1.f : smoothstep_f(-0.02f, 0.06f, el);
            if (!(w_el > 0.0f))
                return tap;
            const float ex = wx * res.e1[0] + wy * res.e1[1] + wz * res.e1[2];
            const float ey = wx * res.e2[0] + wy * res.e2[1] + wz * res.e2[2];
            const float az = atan2f(ey, ex);
            float w_prior = 1.0f;
            if (res.prior_p != nullptr && res.prior_az_bins > 0 && res.prior_el_bins > 0) {
                const float p_val = sample_prior_p_bilinear(res.prior_p, res.prior_az_bins, res.prior_el_bins, az, el);
                w_prior = smoothstep_f(0.10f, 0.35f, p_val);
                // Moving cumulus clouds high in open sky can lower multi-view parallax consensus p_val;
                // above 10 deg elevation let R_sky learn clouds cleanly while keeping horizon/mountains gated.
                w_prior = fmaxf(w_prior, smoothstep_f(0.16f, 0.26f, el));
                if (!(w_prior > 0.0f))
                    return tap;
            }
            const int W = res.width;
            const int H = res.height;
            const float el_span = fmaxf(kHalfPiF - res.el_min, 1e-4f);
            const float uf = (az + kPiF) / (2.0f * kPiF) * static_cast<float>(W) - 0.5f;
            const float vf = fminf(fmaxf((el - res.el_min) / el_span * static_cast<float>(H - 1), 0.0f),
                                   static_cast<float>(H - 1));
            const int x0_raw = static_cast<int>(floorf(uf));
            const float fx = uf - static_cast<float>(x0_raw);
            const int x0 = ((x0_raw % W) + W) % W;
            const int x1 = (x0 + 1) % W;
            const int y0 = max(0, min(H - 1, static_cast<int>(floorf(vf))));
            const int y1 = min(y0 + 1, H - 1);
            const float fy = vf - static_cast<float>(y0);
            tap.gate = res.strength * w_el * w_prior;
            tap.i00 = y0 * W + x0;
            tap.i10 = y0 * W + x1;
            tap.i01 = y1 * W + x0;
            tap.i11 = y1 * W + x1;
            tap.w00 = (1.0f - fx) * (1.0f - fy);
            tap.w10 = fx * (1.0f - fy);
            tap.w01 = (1.0f - fx) * fy;
            tap.w11 = fx * fy;
            return tap;
        }

        __device__ __forceinline__ float eval_sky_res_channel(
            const float* __restrict__ res_rgb,
            const ResBilinearTap& tap,
            const int c) {
            return tap.w00 * res_rgb[tap.i00 * 3 + c] + tap.w10 * res_rgb[tap.i10 * 3 + c] +
                   tap.w01 * res_rgb[tap.i01 * 3 + c] + tap.w11 * res_rgb[tap.i11 * 3 + c];
        }

        // Unit world direction of the ray through pixel idx and the basis there; false where the lens has no ray.
        template <int Degree>
        __device__ __forceinline__ bool pixel_dir_and_basis(
            const BackgroundShCamera& camera,
            const float* w2c,
            const size_t idx,
            float* out_dir,
            float* basis) {
            const size_t w = static_cast<size_t>(camera.width);
            const int x = static_cast<int>(idx % w);
            const int y = static_cast<int>(idx / w);
            float cam[3];
            const bool valid = calibrated_camera_ray(camera, x, y, cam);
            float world[3];
            sky::world_direction<float>(w2c, cam, world);
            const float inv = rsqrtf(fmaxf(world[0] * world[0] + world[1] * world[1] + world[2] * world[2], 1e-20f));
            out_dir[0] = world[0] * inv;
            out_dir[1] = world[1] * inv;
            out_dir[2] = world[2] * inv;
            sky::eval_basis<Degree, float>(out_dir[0], out_dir[1], out_dir[2], basis);
            return valid;
        }

        template <int Degree>
        __device__ __forceinline__ float sky_channel(const float* coeffs, const float* basis, const int channel) {
            constexpr int K = sky::num_coeffs(Degree);
            float raw = sky::kColorOffset;
#pragma unroll
            for (int k = 0; k < K; ++k)
                raw = fmaf(coeffs[3 * k + channel], basis[k], raw);
            return raw;
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) background_sh_forward_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ kept_background,
            const SkyResidualGrid residual,
            float* __restrict__ out) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float shared_coeffs[3 * K];
            __shared__ float shared_w2c[12];
            for (int i = threadIdx.x; i < 3 * K; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                const float kept = kept_share(mask, idx);
                float color[3] = {0.0f, 0.0f, 0.0f};
                if (kept < 1.0f) {
                    float dir[3];
                    float basis[K];
                    pixel_dir_and_basis<Degree>(camera, shared_w2c, idx, dir, basis);
                    ResBilinearTap tap{};
                    if (has_res)
                        tap = compute_sky_res_tap(residual, dir[0], dir[1], dir[2]);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        float raw = sky_channel<Degree>(shared_coeffs, basis, c);
                        if (tap.gate > 0.0f)
                            raw = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, c), raw);
                        color[c] = fmaxf(raw, 0.0f);
                    }
                }
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const size_t at = static_cast<size_t>(c) * n + idx;
                    out[at] = kept > 0.0f ? kept * kept_background[at] + (1.0f - kept) * color[c] : color[c];
                }
            }
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) background_sh_backward_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ grad_image,
            const float* __restrict__ alpha,
            float* __restrict__ grad_coeffs,
            const bool allow_negative_recovery,
            const SkyResidualGrid residual,
            float* __restrict__ grad_residual,
            float* __restrict__ residual_hits) {
            constexpr int K = sky::num_coeffs(Degree);
            constexpr int V = 3 * K;
            __shared__ float shared_coeffs[V];
            __shared__ float shared_w2c[12];
            __shared__ float partial[kWarps][V];
            for (int i = threadIdx.x; i < V; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i)
                acc[i] = 0.0f;

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const bool learn_res = has_res && grad_residual != nullptr && residual_hits != nullptr;
            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (mask.sky_fg_bwd_mask != nullptr && mask.sky_fg_bwd_mask[idx] != 0u)
                    continue;
                const float open_share = 1.0f - kept_share(mask, idx);
                if (!(open_share > 0.0f))
                    continue;
                // Derivative of image = colour + (1 - alpha) * max(raw, 0), with optional upward recovery for open sky.
                const float photo_w = fmaxf(1.0f - alpha[idx], 0.0f) * open_share;
                if (!(photo_w > 0.0f))
                    continue;
                float photo_g[3];
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    photo_g[c] = photo_w * grad_image[static_cast<size_t>(c) * n + idx];
                if (photo_g[0] == 0.0f && photo_g[1] == 0.0f && photo_g[2] == 0.0f)
                    continue;
                float dir[3];
                float basis[K];
                if (!pixel_dir_and_basis<Degree>(camera, shared_w2c, idx, dir, basis))
                    continue; // outside the lens: rendered from the ideal ray, learns nothing
                ResBilinearTap tap{};
                if (has_res)
                    tap = compute_sky_res_tap(residual, dir[0], dir[1], dir[2]);
                float g[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float raw_c = sky_channel<Degree>(shared_coeffs, basis, c);
                    if (tap.gate > 0.0f)
                        raw_c = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, c), raw_c);
                    g[c] = (raw_c > 0.0f || (allow_negative_recovery && photo_g[c] < 0.0f)) ? photo_g[c] : 0.0f;
                }
#pragma unroll
                for (int k = 0; k < K; ++k) {
#pragma unroll
                    for (int c = 0; c < 3; ++c)
                        acc[3 * k + c] = fmaf(g[c], basis[k], acc[3 * k + c]);
                }
                if (learn_res && tap.gate > 0.0f && photo_w > (residual.el_min <= -kHalfPiF ? 0.97f : 0.35f)) {
                    const float h00 = photo_w * tap.gate * tap.w00;
                    const float h10 = photo_w * tap.gate * tap.w10;
                    const float h01 = photo_w * tap.gate * tap.w01;
                    const float h11 = photo_w * tap.gate * tap.w11;
                    if (h00 > 0.0f)
                        atomicAdd(&residual_hits[tap.i00], h00);
                    if (h10 > 0.0f)
                        atomicAdd(&residual_hits[tap.i10], h10);
                    if (h01 > 0.0f)
                        atomicAdd(&residual_hits[tap.i01], h01);
                    if (h11 > 0.0f)
                        atomicAdd(&residual_hits[tap.i11], h11);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const float gc = g[c] * tap.gate;
                        if (gc != 0.0f) {
                            if (tap.w00 > 0.0f)
                                atomicAdd(&grad_residual[tap.i00 * 3 + c], gc * tap.w00);
                            if (tap.w10 > 0.0f)
                                atomicAdd(&grad_residual[tap.i10 * 3 + c], gc * tap.w10);
                            if (tap.w01 > 0.0f)
                                atomicAdd(&grad_residual[tap.i01 * 3 + c], gc * tap.w01);
                            if (tap.w11 > 0.0f)
                                atomicAdd(&grad_residual[tap.i11 * 3 + c], gc * tap.w11);
                        }
                    }
                }
            }

            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const float sum = lfs::core::warp_ops::warp_reduce_sum(acc[i]);
                if (lane == 0)
                    partial[warp][i] = sum;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < V; i += blockDim.x) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w)
                    sum += partial[w][i];
                atomicAdd(&grad_coeffs[i], sum);
            }
        }

        __global__ void __launch_bounds__(64) background_sh_adam_kernel(
            float* __restrict__ state,
            float* __restrict__ grad,
            const float* __restrict__ c_init,
            const float* __restrict__ y_sphere,
            const int num_coeffs,
            const BackgroundShAdam adam) {
            const int n = 3 * num_coeffs;
            const int i = static_cast<int>(threadIdx.x);
            __shared__ float s_param[3 * sky::kMaxCoeffs];
            if (i < n)
                s_param[i] = state[i];
            __syncthreads();
            if (i >= n)
                return;

            const int k = i / 3;
            const int c = i - 3 * k;
            const float c_val = s_param[i];
            float g = grad[i];

            if (adam.lambda_anc > 0.0f) {
                const float anchor = c_init != nullptr ? c_init[i] : 0.0f;
                g = fmaf(adam.lambda_anc, c_val - anchor, g);
            }
            if (adam.lambda_lap > 0.0f && k > 0) {
                // Dirichlet spherical energy weight l(l + 1): 2 (l=1), 6 (l=2), 12 (l=3).
                const float ell = k < 4 ? 2.0f : (k < 9 ? 6.0f : 12.0f);
                g = fmaf(adam.lambda_lap * ell, c_val, g);
            }
            if ((adam.lambda_floor > 0.0f || adam.lambda_lower_soft > 0.0f) && y_sphere != nullptr) {
                constexpr float kInvFloorSamples = 1.0f / static_cast<float>(kBackgroundShFloorSamples);
                constexpr float kInvLowerCapCount = 1.0f / static_cast<float>(kBackgroundShLowerCapCount);
                float floor_sum = 0.0f;
                float lower_sum = 0.0f;
                for (int m = 0; m < kBackgroundShFloorSamples; ++m) {
                    const float* const ym = y_sphere + m * num_coeffs;
                    float raw = sky::kColorOffset;
                    for (int j = 0; j < num_coeffs; ++j)
                        raw = fmaf(s_param[3 * j + c], ym[j], raw);
                    if (adam.lambda_floor > 0.0f) {
                        const float deficit = adam.floor_min - raw;
                        if (deficit > 0.0f)
                            floor_sum = fmaf(-deficit, ym[k], floor_sum);
                    }
                    if (adam.lambda_lower_soft > 0.0f &&
                        m >= kBackgroundShLowerCapStart &&
                        m < kBackgroundShLowerCapStart + kBackgroundShLowerCapCount) {
                        lower_sum = fmaf(raw - adam.lower_target, ym[k], lower_sum);
                    }
                }
                if (adam.lambda_floor > 0.0f)
                    g = fmaf(adam.lambda_floor * kInvFloorSamples, floor_sum, g);
                if (adam.lambda_lower_soft > 0.0f)
                    g = fmaf(adam.lambda_lower_soft * kInvLowerCapCount, lower_sum, g);
            }

            float* const exp_avg = state + n;
            float* const exp_avg_sq = state + 2 * n;
            const float m = adam.beta1 * exp_avg[i] + (1.0f - adam.beta1) * g;
            const float v = adam.beta2 * exp_avg_sq[i] + (1.0f - adam.beta2) * g * g;
            exp_avg[i] = m;
            exp_avg_sq[i] = v;
            const float lr = k == 0 ? adam.lr_dc : adam.lr_rest;
            state[i] = c_val - lr * (m * adam.bias_correction1_rcp) /
                                   (sqrtf(v) * adam.bias_correction2_sqrt_rcp + adam.eps);
            grad[i] = 0.0f;
        }

        void check_inputs(const float* coeffs, const int degree, const BackgroundShCamera& camera) {
            LFS_ASSERT_MSG(coeffs != nullptr, "sky coefficients must not be null");
            LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
            LFS_ASSERT_MSG(camera.world_to_camera != nullptr, "sky world-to-camera pointer must not be null");
            LFS_ASSERT_MSG(camera.width > 0 && camera.height > 0, "sky render dimensions must be positive");
            const bool needs_focal = camera.model != sky::kModelOrtho && camera.model != sky::kModelEquirectangular;
            LFS_ASSERT_MSG(!needs_focal || (std::isfinite(camera.fx) && camera.fx > 0.0f &&
                                            std::isfinite(camera.fy) && camera.fy > 0.0f &&
                                            std::isfinite(camera.cx) && std::isfinite(camera.cy)),
                           "sky camera intrinsics must be finite with positive focal lengths");
        }

        [[nodiscard]] int blocks_for(const BackgroundShCamera& camera, const int cap) {
            const size_t pixels = static_cast<size_t>(camera.width) * camera.height;
            return static_cast<int>(std::min<size_t>((pixels + kThreads - 1) / kThreads, static_cast<size_t>(cap)));
        }

        using ForwardKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask, const float*, SkyResidualGrid, float*);
        using BackwardKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask, const float*, const float*,
                                        float*, bool, SkyResidualGrid, float*, float*);

        constexpr ForwardKernel kForwardKernels[] = {
            background_sh_forward_kernel<0>, background_sh_forward_kernel<1>, background_sh_forward_kernel<2>,
            background_sh_forward_kernel<3>};
        constexpr BackwardKernel kBackwardKernels[] = {
            background_sh_backward_kernel<0>, background_sh_backward_kernel<1>, background_sh_backward_kernel<2>,
            background_sh_backward_kernel<3>};
        static_assert(sizeof(kForwardKernels) / sizeof(kForwardKernels[0]) == sky::kMaxDegree + 1);
        static_assert(sizeof(kBackwardKernels) / sizeof(kBackwardKernels[0]) == sky::kMaxDegree + 1);

        // Pre-pass: accumulate anisotropic TV gradient into grad[p] from read-only state before Adam
        // mutates state in place, avoiding cross-block read/write races on neighbor texels.
        __global__ void __launch_bounds__(kThreads) background_sh_res_tv_grad_kernel(
            const float* __restrict__ state,
            float* __restrict__ grad,
            const float* __restrict__ hits,
            const int W,
            const int H,
            const SkyResidualAdam adam) {
            const size_t n_tex = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_tex)
                return;
            if (hits[idx] < adam.min_hits)
                return;

            const int x = static_cast<int>(idx % static_cast<size_t>(W));
            const int y = static_cast<int>(idx / static_cast<size_t>(W));
            const int xl = (x + W - 1) % W;
            const int xr = (x + 1) % W;
            const int yd = max(0, y - 1);
            const int yu = min(H - 1, y + 1);

            const float el_span = fmaxf(kHalfPiF - adam.el_min, 1e-4f);
            const float el = adam.el_min + (static_cast<float>(y) / fmaxf(static_cast<float>(H - 1), 1.0f)) * el_span;
            const float inv_cos = 1.0f / fmaxf(cosf(el), 0.12f);

            const size_t il = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xl)) * 3u;
            const size_t ir = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xr)) * 3u;
            const size_t id = (static_cast<size_t>(yd) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;
            const size_t iu = (static_cast<size_t>(yu) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3u;

            float rc[3], rl[3], rr[3], rd[3], ru[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                rc[c] = state[idx * 3u + c];
                rl[c] = state[il + c];
                rr[c] = state[ir + c];
                rd[c] = state[id + c];
                ru[c] = state[iu + c];
            }

            const float eps2 = adam.tv_eps * adam.tv_eps;
            float n2_l = 0.0f, n2_r = 0.0f, n2_d = 0.0f, n2_u = 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float dl = (rc[c] - rl[c]) * inv_cos;
                const float dr = (rc[c] - rr[c]) * inv_cos;
                const float dd = rc[c] - rd[c];
                const float du = rc[c] - ru[c];
                n2_l += dl * dl;
                n2_r += dr * dr;
                n2_d += dd * dd;
                n2_u += du * du;
            }
            const float wl = rsqrtf(n2_l + eps2) * inv_cos;
            const float wr = rsqrtf(n2_r + eps2) * inv_cos;
            const float wd = (y > 0) ? rsqrtf(n2_d + eps2) : 0.0f;
            const float wu = (y + 1 < H) ? rsqrtf(n2_u + eps2) : 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const size_t p = idx * 3u + static_cast<size_t>(c);
                const float g_tv =
                    adam.lambda_tv * (wl * (rc[c] - rl[c]) + wr * (rc[c] - rr[c]) +
                                      wd * (rc[c] - rd[c]) + wu * (rc[c] - ru[c]));
                grad[p] += g_tv;
            }
        }

        __global__ void __launch_bounds__(kThreads) background_sh_res_adam_kernel(
            float* __restrict__ state,
            float* __restrict__ grad,
            float* __restrict__ hits,
            const int W,
            const int H,
            const SkyResidualAdam adam) {
            const size_t n_tex = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_tex)
                return;

            const size_t stride_state = n_tex * 3u;
            const float hit = hits[idx];
            hits[idx] = 0.0f;
            if (adam.confidence) {
                // Cap each view's influence independently of its focal length.
                // Finite memory allows old, contaminated observations to expire.
                const float weight = hit >= adam.min_hits ? fminf(1.f, hit / 4.f) : 0.f;
                // Limit memory to one pass so a frequently revisited
                // photograph cannot indefinitely certify its own residual.
                const float decay = 1.f - 1.f / fminf(2000.f, fmaxf(1.f, adam.view_count));
                adam.confidence[idx] = adam.confidence[idx] * decay + weight;
            }

            if (hit < adam.min_hits) {
                for (int c = 0; c < 3; ++c) {
                    const size_t p = idx * 3u + static_cast<size_t>(c);
                    state[p] *= adam.unhit_decay;
                    grad[p] = 0.0f;
                }
                return;
            }

            float* const exp_avg = state + stride_state;
            float* const exp_avg_sq = state + 2u * stride_state;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const size_t p = idx * 3u + static_cast<size_t>(c);
                const float rc = state[p];
                // Penalize disagreement with the screened field. Without
                // this term the optimizer can learn an inverse filter that
                // amplifies a single photograph's exposure at its boundary.
                const float disagreement = adam.consensus ? rc - adam.consensus[p] : 0.f;
                const float g = grad[p] + adam.lambda_l2 * rc + adam.repeat * hit * disagreement / n_tex;
                grad[p] = 0.0f;
                if (!isfinite(g))
                    continue;
                const float m = adam.beta1 * exp_avg[p] + (1.0f - adam.beta1) * g;
                const float v = adam.beta2 * exp_avg_sq[p] + (1.0f - adam.beta2) * g * g;
                exp_avg[p] = m;
                exp_avg_sq[p] = v;
                const float updated =
                    rc - adam.lr * (m * adam.bias_correction1_rcp) /
                             (sqrtf(v) * adam.bias_correction2_sqrt_rcp + adam.eps);
                if (isfinite(updated))
                    state[p] = fminf(fmaxf(updated, -1.5f), 4.0f);
            }
        }

        __global__ void __launch_bounds__(kThreads) bake_sky_residual_kernel(
            const SkyResidualGrid res,
            float* __restrict__ out_baked) {
            const size_t n_tex = static_cast<size_t>(res.width) * static_cast<size_t>(res.height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n_tex)
                return;
            const int x = static_cast<int>(idx % static_cast<size_t>(res.width));
            const int y = static_cast<int>(idx / static_cast<size_t>(res.width));
            const float el_span = fmaxf(kHalfPiF - res.el_min, 1e-4f);
            const float el = res.el_min + (static_cast<float>(y) / fmaxf(static_cast<float>(res.height - 1), 1.0f)) * el_span;
            const float az = (static_cast<float>(x) + 0.5f) / static_cast<float>(res.width) * (2.0f * kPiF) - kPiF;
            const float w_el = res.el_min <= -kHalfPiF ? 1.f : smoothstep_f(-0.02f, 0.06f, el);
            float w_prior = 1.0f;
            if (res.prior_p != nullptr && res.prior_az_bins > 0 && res.prior_el_bins > 0) {
                const float p_val = sample_prior_p_bilinear(res.prior_p, res.prior_az_bins, res.prior_el_bins, az, el);
                w_prior = smoothstep_f(0.10f, 0.35f, p_val);
                // Match compute_sky_res_tap: allow high-elevation clouds/sun even where parallax prior is sparse.
                w_prior = fmaxf(w_prior, smoothstep_f(0.16f, 0.26f, el));
            }
            const float gate = res.strength * w_el * w_prior;
#pragma unroll
            for (int c = 0; c < 3; ++c)
                out_baked[idx * 3u + c] = gate * res.res_rgb[idx * 3u + c];
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) classify_sfm_sky_raw_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const SfmSkyPriorGrid prior,
            const SkyResidualGrid residual,
            const float* __restrict__ photo_chw,
            const uint8_t* __restrict__ valid,
            uint8_t* __restrict__ raw_state_out,
            uint8_t* __restrict__ clear_sky_out) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float shared_coeffs[3 * K];
            __shared__ float shared_w2c[12];
            for (int i = threadIdx.x; i < 3 * K; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const bool res_active = has_res && residual.strength > 0.25f;
            const int W = camera.width;
            const int H = camera.height;
            const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                const int x = static_cast<int>(idx % static_cast<size_t>(W));
                const int y = static_cast<int>(idx / static_cast<size_t>(W));
                float cam[3];
                if ((valid != nullptr && valid[idx] == 0u) || !calibrated_camera_ray(camera, x, y, cam)) {
                    raw_state_out[idx] = 128u;
                    clear_sky_out[idx] = 0u;
                    continue;
                }
                float w[3];
                sky::world_direction<float>(shared_w2c, cam, w);
                const float inv_n = rsqrtf(fmaxf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2], 1e-20f));
                const float wx = w[0] * inv_n;
                const float wy = w[1] * inv_n;
                const float wz = w[2] * inv_n;

                const float elev_sin = wx * prior.u[0] + wy * prior.u[1] + wz * prior.u[2];
                if (elev_sin <= 0.0f) {
                    raw_state_out[idx] = 255u;
                    clear_sky_out[idx] = 0u;
                    continue;
                }

                const float e1_proj = wx * prior.e1[0] + wy * prior.e1[1] + wz * prior.e1[2];
                const float e2_proj = wx * prior.e2[0] + wy * prior.e2[1] + wz * prior.e2[2];
                const float el = asinf(fminf(fmaxf(elev_sin, -1.0f), 1.0f));
                const float az = atan2f(e2_proj, e1_proj);
                const int iel = max(0, min(prior.el_bins - 1,
                                           static_cast<int>(floorf((el + 0.5f * kPiF) / kPiF * static_cast<float>(prior.el_bins)))));
                const int iaz = max(0, min(prior.az_bins - 1,
                                           static_cast<int>(floorf((az + kPiF) / (2.0f * kPiF) * static_cast<float>(prior.az_bins)))));

                // Query azimuthal neighborhood at the exact elevation bin (NO downward de=-1 bleed onto
                // mountains or low valley fog beneath the horizon).
                float p_max = 0.0f;
                float p_sum = 0.0f;
                float mu_r = 0.0f, mu_g = 0.0f, mu_b = 0.0f;
                for (int da = -1; da <= 1; ++da) {
                    const int na = (iaz + da + prior.az_bins) % prior.az_bins;
                    const int b = iel * prior.az_bins + na;
                    const float pb = prior.p_sky[b];
                    if (pb > p_max)
                        p_max = pb;
                    if (pb > 0.0f) {
                        p_sum += pb;
                        mu_r += pb * prior.rgb_sky[b * 3 + 0];
                        mu_g += pb * prior.rgb_sky[b * 3 + 1];
                        mu_b += pb * prior.rgb_sky[b * 3 + 2];
                    }
                }
                const bool has_prior_bin = (p_max > 0.05f);
                if (!has_prior_bin && elev_sin <= 0.10f) {
                    // Low-elevation direction never parallax-verified as sky (valley fog, low mountains, buildings).
                    raw_state_out[idx] = 255u;
                    clear_sky_out[idx] = 0u;
                    continue;
                }
                if (has_prior_bin) {
                    const float inv_ps = 1.0f / fmaxf(p_sum, 1e-6f);
                    mu_r *= inv_ps;
                    mu_g *= inv_ps;
                    mu_b *= inv_ps;
                }

                // Evaluate current full sky color (SH3 + gated residual map) for this ray direction.
                float basis[K];
                sky::eval_basis<Degree, float>(wx, wy, wz, basis);
                float bg_r = sky_channel<Degree>(shared_coeffs, basis, 0);
                float bg_g = sky_channel<Degree>(shared_coeffs, basis, 1);
                float bg_b = sky_channel<Degree>(shared_coeffs, basis, 2);
                if (has_res) {
                    const ResBilinearTap tap = compute_sky_res_tap(residual, wx, wy, wz);
                    if (tap.gate > 0.0f) {
                        bg_r = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 0), bg_r);
                        bg_g = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 1), bg_g);
                        bg_b = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 2), bg_b);
                    }
                }
                bg_r = fmaxf(bg_r, 0.0f);
                bg_g = fmaxf(bg_g, 0.0f);
                bg_b = fmaxf(bg_b, 0.0f);

                // Local RGB value & smoothness (3x3 + 2px central gradient magnitude).
                const float r = photo_chw[idx];
                const float g = photo_chw[n + idx];
                const float b = photo_chw[2 * n + idx];
                const float lum = fmaxf(r, fmaxf(g, b));
                const float cmin = fminf(r, fminf(g, b));

                float max_grad_sq = 0.0f;
                const int xm = max(0, x - 1);
                const int xp = min(W - 1, x + 1);
                const int ym = max(0, y - 1);
                const int yp = min(H - 1, y + 1);
                {
                    const size_t il = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xm);
                    const size_t ir = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xp);
                    const size_t iu = static_cast<size_t>(ym) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const size_t id = static_cast<size_t>(yp) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const bool use_dx = valid == nullptr || (valid[il] != 0u && valid[ir] != 0u);
                    const bool use_dy = valid == nullptr || (valid[iu] != 0u && valid[id] != 0u);
                    const float dxr = use_dx ? 0.5f * (photo_chw[ir] - photo_chw[il]) : 0.0f;
                    const float dxg = use_dx ? 0.5f * (photo_chw[n + ir] - photo_chw[n + il]) : 0.0f;
                    const float dxb = use_dx ? 0.5f * (photo_chw[2 * n + ir] - photo_chw[2 * n + il]) : 0.0f;
                    const float dyr = use_dy ? 0.5f * (photo_chw[id] - photo_chw[iu]) : 0.0f;
                    const float dyg = use_dy ? 0.5f * (photo_chw[n + id] - photo_chw[n + iu]) : 0.0f;
                    const float dyb = use_dy ? 0.5f * (photo_chw[2 * n + id] - photo_chw[2 * n + iu]) : 0.0f;
                    max_grad_sq = (dxr * dxr + dxg * dxg + dxb * dxb + dyr * dyr + dyg * dyg + dyb * dyb) / 3.0f;
                }
                if (x >= 2 && x + 2 < W && y >= 2 && y + 2 < H) {
                    const size_t il2 = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x - 2);
                    const size_t ir2 = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x + 2);
                    const size_t iu2 = static_cast<size_t>(y - 2) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const size_t id2 = static_cast<size_t>(y + 2) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const bool use_dx2 = valid == nullptr || (valid[il2] != 0u && valid[ir2] != 0u);
                    const bool use_dy2 = valid == nullptr || (valid[iu2] != 0u && valid[id2] != 0u);
                    const float dr2 = use_dx2 ? 0.5f * (photo_chw[ir2] - photo_chw[il2]) : 0.0f;
                    const float dg2 = use_dx2 ? 0.5f * (photo_chw[n + ir2] - photo_chw[n + il2]) : 0.0f;
                    const float db2 = use_dx2 ? 0.5f * (photo_chw[2 * n + ir2] - photo_chw[2 * n + il2]) : 0.0f;
                    const float vr2 = use_dy2 ? 0.5f * (photo_chw[id2] - photo_chw[iu2]) : 0.0f;
                    const float vg2 = use_dy2 ? 0.5f * (photo_chw[n + id2] - photo_chw[n + iu2]) : 0.0f;
                    const float vb2 = use_dy2 ? 0.5f * (photo_chw[2 * n + id2] - photo_chw[2 * n + iu2]) : 0.0f;
                    const float g2 = (dr2 * dr2 + dg2 * dg2 + db2 * db2 + vr2 * vr2 + vg2 * vg2 + vb2 * vb2) / 3.0f;
                    max_grad_sq = fmaxf(max_grad_sq, 0.5f * g2);
                }

                const float diff_bg = sqrtf(((r - bg_r) * (r - bg_r) + (g - bg_g) * (g - bg_g) + (b - bg_b) * (b - bg_b)) / 3.0f);
                const bool is_smooth = (max_grad_sq < 0.018f * 0.018f);

                if (!has_prior_bin) {
                    // High-elevation (>~6 deg) smooth bright overcast/canyon sky missed by the sparse parallax
                    // prior (e.g. deep moats/streets): match against the learned sky dome so we don't seal
                    // open sky with random B/W noise and grow collapsing white sky-cloud sheets.
                    const bool neutral_bright_sky =
                        (lum >= 0.65f && (lum - cmin) <= 0.22f * lum && (r - b) < 0.10f);
                    if (is_smooth && neutral_bright_sky && diff_bg < 0.22f) {
                        raw_state_out[idx] = 0u;
                        clear_sky_out[idx] = (diff_bg < 0.15f) ? 1u : 0u;
                    } else {
                        raw_state_out[idx] = 255u;
                        clear_sky_out[idx] = 0u;
                    }
                    continue;
                }

                const float diff_mu = sqrtf(((r - mu_r) * (r - mu_r) + (g - mu_g) * (g - mu_g) + (b - mu_b) * (b - mu_b)) / 3.0f);
                const float mu_lum = fmaxf(mu_r, fmaxf(mu_g, mu_b));

                // Saturated solar disk / bright aureole above horizon inside parallax-verified sky bin.
                const bool is_sat_sky = (elev_sin > 0.04f && p_max > 0.20f && lum >= 0.92f && cmin >= 0.82f);
                // Smooth sky matching parallax prior or current sky model and not much darker than sky prior.
                // Require lum >= 0.82 * mu_lum and diff < 0.16 so sky-lit shaded white plaster walls and
                // cool-tinted roofs/domes stay classified as FG instead of open sky.
                const bool color_ok = (fminf(diff_mu, diff_bg) < 0.16f) && (lum >= 0.82f * mu_lum);
                // High-elevation cirrus/cumulus clouds in open sky: require either parallax-verified sky
                // support or genuinely bright neutral cloud white high above buildings (>20 deg), with
                // moderate smoothness so textured bright walls never trigger sky absorption or carving.
                const bool is_high_cloud =
                    (((elev_sin > 0.08f && p_max > 0.15f) ||
                      (elev_sin > 0.35f && lum >= 0.80f && cmin >= 0.72f && (lum - cmin) <= 0.15f)) &&
                     lum >= 0.68f && cmin >= 0.58f && (r - b) < 0.10f && max_grad_sq < 0.06f * 0.06f);

                if (is_sat_sky || (elev_sin > 0.015f && is_smooth && color_ok)) {
                    raw_state_out[idx] = 0u; // OPEN_SKY
                    clear_sky_out[idx] =
                        (is_sat_sky || (p_max > 0.20f && is_smooth && diff_bg < (res_active ? 0.14f : 0.12f))) ? 1u : 0u;
                } else if (is_high_cloud) {
                    if (res_active) {
                        raw_state_out[idx] = (p_max > 0.15f) ? 0u : 128u;
                        clear_sky_out[idx] = (p_max > 0.25f && is_smooth && diff_bg < 0.16f) ? 1u : 0u;
                    } else {
                        raw_state_out[idx] = 128u;
                        clear_sky_out[idx] = 0u;
                    }
                } else {
                    raw_state_out[idx] = 255u; // FG (mountains, buildings, bicycles, trees, ground)
                    clear_sky_out[idx] = 0u;
                }
            }
        }

        // Top-down column scan: any low-elevation pixel sitting strictly underneath a thick solid FG
        // band (>= 16 px, e.g., mountain ridges above valley fog/cloud sea) cannot be open infinity sky.
        // Thin bicycle bars/spokes (< 16 px) and high-elevation arches (elev_sin >= 0.08) stay unaffected.
        __global__ void __launch_bounds__(kThreads) seal_below_mountains_column_kernel(
            const BackgroundShCamera camera,
            const SfmSkyPriorGrid prior,
            const uint8_t* __restrict__ valid,
            uint8_t* __restrict__ raw_state,
            uint8_t* __restrict__ clear_sky) {
            __shared__ float shared_w2c[12];
            if (threadIdx.x < 12)
                shared_w2c[threadIdx.x] = camera.world_to_camera[threadIdx.x];
            __syncthreads();

            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int W = camera.width;
            const int H = camera.height;
            if (x >= W || H <= 1)
                return;

            auto ray_elev = [&](const int py, float& elev) -> bool {
                float cam[3];
                const bool ok = calibrated_camera_ray(camera, x, py, cam);
                float w[3];
                sky::world_direction<float>(shared_w2c, cam, w);
                const float inv_n = rsqrtf(fmaxf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2], 1e-20f));
                elev = (w[0] * prior.u[0] + w[1] * prior.u[1] + w[2] * prior.u[2]) * inv_n;
                return ok;
            };

            // A calibrated lens can lose both sensor rows and bend a column so that lower in the image is no longer
            // lower in the sky: orient by the valid pixels and leave columns whose elevation turns untouched. Elevations
            // are compared within runs of valid pixels only, as the scan below resets across gaps.
            const bool calibrated = camera.calibrated;
            bool top_down = true;
            if (calibrated) {
                int trend = 0; // +1 when elevation falls down the column, -1 when it rises
                bool seen = false;
                float last = 0.0f;
                for (int y = 0; y < H; ++y) {
                    float elev;
                    const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    if ((valid != nullptr && valid[idx] == 0u) || !ray_elev(y, elev)) {
                        seen = false;
                        continue;
                    }
                    if (seen && elev != last) {
                        const int sign = elev < last ? 1 : -1;
                        if (trend == -sign)
                            return;
                        trend = sign;
                    }
                    seen = true;
                    last = elev;
                }
                if (trend == 0)
                    return;
                top_down = trend > 0;
            } else {
                float top, bottom;
                ray_elev(0, top);
                ray_elev(H - 1, bottom);
                top_down = top >= bottom;
            }
            const int y_start = top_down ? 0 : (H - 1);
            const int y_step = top_down ? 1 : -1;

            int consec_fg = 0;
            bool below_thick_fg = false;
            for (int step = 0; step < H; ++step) {
                const int y = y_start + step * y_step;
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                float elev = 0.0f;
                if ((valid != nullptr && valid[idx] == 0u) || (calibrated && !ray_elev(y, elev))) {
                    consec_fg = 0;
                    below_thick_fg = false;
                    continue;
                }
                const uint8_t st = raw_state[idx];
                if (st == 255u) {
                    if (++consec_fg >= 16)
                        below_thick_fg = true;
                } else {
                    consec_fg = 0;
                    if (below_thick_fg && !calibrated)
                        ray_elev(y, elev);
                    if (below_thick_fg && elev < 0.08f) {
                        raw_state[idx] = 255u;
                        clear_sky[idx] = 0u;
                    }
                }
            }
        }

        constexpr uint8_t kCellSupport = 1u;
        constexpr uint8_t kCellOverhead = 2u;
        constexpr uint8_t kCellFiniteF = 4u;
        constexpr uint8_t kCellOpenAperture = 8u;
        // Unsupported in-frame cell holding two or more distant landmarks low over the horizon.
        constexpr uint8_t kCellLandscape = 16u;
        constexpr uint32_t kPatchValidSupport = 1u << 27;

        // Project frozen SfM landmarks into a resolution-scaled 2x-extent depth-buffered support grid,
        // plus near-top / near-bottom off-frame edge bins so close-up walls still see their roofline.
        // Landmarks past max_finite_depth stay out of that grid. In frame they count as distant landscape
        // in landscape_hits instead, out to 4x max_finite_depth at elevations up to +3 degrees, fading back
        // to max_finite_depth by +5 degrees.
        __global__ void __launch_bounds__(kThreads) project_support_field_kernel(
            BackgroundShCamera cam,
            float3 up,
            const float* __restrict__ points,
            const int count,
            const int sup_px,
            const int scols,
            const int srows,
            const int off_x,
            const int off_y,
            const float max_finite_depth,
            uint32_t* __restrict__ sup_count,
            uint32_t* __restrict__ sup_zmin_bits,
            uint32_t* __restrict__ edge_hits,
            float* __restrict__ landscape_hits) {
            __shared__ float m[12];
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count)
                return;
            const float x = points[3 * i];
            const float y = points[3 * i + 1];
            const float z = points[3 * i + 2];
            constexpr float min_depth = 1e-3f;
            const float X = m[0] * x + m[1] * y + m[2] * z + m[3];
            const float Y = m[4] * x + m[5] * y + m[6] * z + m[7];
            const float depth = m[8] * x + m[9] * y + m[10] * z + m[11];
            if (!(depth > min_depth) || !isfinite(depth))
                return;
            const float inv_d = 1.0f / depth;
            const float u = cam.fx * X * inv_d + cam.cx;
            const float v = cam.fy * Y * inv_d + cam.cy;
            const float inv_sup = 1.0f / static_cast<float>(sup_px);
            if (max_finite_depth > 0.0f && depth > max_finite_depth) {
                if (!(u >= 0.0f && u < static_cast<float>(cam.width) && v >= 0.0f && v < static_cast<float>(cam.height)))
                    return;
                const float d2 = X * X + Y * Y + depth * depth;
                const float far_limit = 4.0f * max_finite_depth;
                if (!isfinite(d2) || d2 > far_limit * far_limit)
                    return;
                const float local[3] = {X, Y, depth};
                float world[3];
                sky::world_direction<float>(m, local, world);
                const float el = (world[0] * up.x + world[1] * up.y + world[2] * up.z) * rsqrtf(d2);
                constexpr float sin3 = 0.05233596f;
                constexpr float sin5 = 0.08715574f;
                const float limit = max_finite_depth * (4.0f - 3.0f * smoothstep_f(sin3, sin5, el));
                if (d2 <= limit * limit) {
                    const int sx = min(scols - 1, static_cast<int>(u * inv_sup));
                    const int sy = min(srows - 1, static_cast<int>(v * inv_sup));
                    atomicAdd(&landscape_hits[sy * scols + sx], 1.0f);
                }
                return;
            }
            const int scols_ex = scols + 2 * off_x;
            const int srows_ex = srows + 2 * off_y;
            const float gx_f = floorf(u * inv_sup) + static_cast<float>(off_x);
            const float gy_f = floorf(v * inv_sup) + static_cast<float>(off_y);
            if (gx_f >= 0.0f && gx_f < static_cast<float>(scols_ex) &&
                gy_f >= 0.0f && gy_f < static_cast<float>(srows_ex)) {
                const int gx = static_cast<int>(gx_f);
                const int gy = static_cast<int>(gy_f);
                const int gidx = gy * scols_ex + gx;
                atomicAdd(&sup_count[gidx], 1u);
                atomicMin(&sup_zmin_bits[gidx], __float_as_uint(depth));
            }
            if (u >= 0.0f && u < static_cast<float>(cam.width)) {
                const int sx = min(scols - 1, max(0, static_cast<int>(u * inv_sup)));
                const float h_f = static_cast<float>(cam.height);
                if (v >= -0.35f * h_f && v < 0.0f) {
                    atomicAdd(&edge_hits[sx], 1u);
                } else if (v >= h_f && v < 1.35f * h_f) {
                    atomicAdd(&edge_hits[scols + sx], 1u);
                }
            }
        }

        // Per support cell: compute direct support, overhead support (along gravity up in the column),
        // and planar finite-surface interior F via 16-ray inverse-depth plane fitting on the 2x grid.
        __global__ void __launch_bounds__(kThreads) compute_finite_field_kernel(
            BackgroundShCamera cam,
            float3 up,
            const int sup_px,
            const int scols,
            const int srows,
            const int off_x,
            const int off_y,
            const float max_finite_depth,
            const uint32_t* __restrict__ sup_count,
            const uint32_t* __restrict__ sup_zmin_bits,
            const uint32_t* __restrict__ edge_hits,
            const float* __restrict__ landscape_hits,
            uint8_t* __restrict__ cell_flags,
            float* __restrict__ cell_plane_z) {
            __shared__ float m[12];
            __shared__ int projected_up_inside;
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            if (threadIdx.x == 0) {
                const float up_x = m[0] * up.x + m[1] * up.y + m[2] * up.z;
                const float up_y = m[4] * up.x + m[5] * up.y + m[6] * up.z;
                const float up_z = m[8] * up.x + m[9] * up.y + m[10] * up.z;
                projected_up_inside = 0;
                if (up_z > 0.0f && isfinite(up_z)) {
                    const float up_u = cam.fx * up_x / up_z + cam.cx;
                    const float up_v = cam.fy * up_y / up_z + cam.cy;
                    projected_up_inside = isfinite(up_u) && isfinite(up_v) &&
                                          up_u >= 0.0f && up_u < static_cast<float>(cam.width) &&
                                          up_v >= 0.0f && up_v < static_cast<float>(cam.height);
                }
            }
            __syncthreads();

            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= scols * srows)
                return;
            const int sx = idx % scols;
            const int sy = idx / scols;
            const int scols_ex = scols + 2 * off_x;
            const int srows_ex = srows + 2 * off_y;
            const int gx = sx + off_x;
            const int gy = sy + off_y;

            const bool has_sup = sup_count[gy * scols_ex + gx] > 0u;
            uint8_t flags = has_sup ? kCellSupport : 0u;
            // Distant landscape only tightens the neutral band: it never enters the support counts, depths and
            // edge bins behind direct support, overhead protection and plane fitting.
            if (!has_sup && landscape_hits[idx] >= 2.0f)
                flags |= kCellLandscape;

            auto is_finite_cell = [&](const int cx_g, const int cy_g) -> bool {
                const int gidx = cy_g * scols_ex + cx_g;
                if (sup_count[gidx] < 2u)
                    return false;
                if (max_finite_depth > 0.0f) {
                    const float z = __uint_as_float(sup_zmin_bits[gidx]);
                    if (!(z > 0.0f) || z > max_finite_depth)
                        return false;
                }
                return true;
            };

            auto cell_elev = [&](const int px_cell, const int py_cell) -> float {
                const float px_f = (static_cast<float>(px_cell) + 0.5f) * static_cast<float>(sup_px);
                const float py_f = (static_cast<float>(py_cell) + 0.5f) * static_cast<float>(sup_px);
                const float u = (px_f - cam.cx) / cam.fx;
                const float v = (py_f - cam.cy) / cam.fy;
                const float rx = u * m[0] + v * m[4] + m[8];
                const float ry = u * m[1] + v * m[5] + m[9];
                const float rz = u * m[2] + v * m[6] + m[10];
                return (up.x * rx + up.y * ry + up.z * rz) * rsqrtf(fmaxf(rx * rx + ry * ry + rz * rz, 1e-20f));
            };

            // Check overhead support along dominant gravity-up image axis (supports both upright/inverted
            // landscape shots and 90-degree rolled portrait cameras). A connected roofline cell (>=1
            // adjacent perpendicular finite cell) counts as a solid roof eave (2 votes), while isolated
            // 1-cell SfM outliers require >=2 cells.
            float de_y = 0.0f;
            float de_x = 0.0f;
            if (!projected_up_inside) {
                de_y = cell_elev(sx, 0) - cell_elev(sx, srows - 1);
                de_x = cell_elev(0, sy) - cell_elev(scols - 1, sy);
            }
            int above_cnt = 0;
            if (!projected_up_inside && fabsf(de_y) >= fabsf(de_x)) {
                auto has_horiz_finite_neighbor = [&](const int cy_g) -> bool {
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = cy_g + dy;
                        if (ny < 0 || ny >= srows_ex)
                            continue;
                        if (gx > 0 && is_finite_cell(gx - 1, ny))
                            return true;
                        if (gx + 1 < scols_ex && is_finite_cell(gx + 1, ny))
                            return true;
                    }
                    return false;
                };
                const bool top_down = (de_y >= 0.0f);
                above_cnt = ((top_down ? edge_hits[sx] : edge_hits[scols + sx]) >= 3u) ? 3 : 0;
                if (top_down) {
                    for (int ry = 0; ry < sy && above_cnt < 2; ++ry) {
                        const int cy_g = ry + off_y;
                        if (is_finite_cell(gx, cy_g))
                            above_cnt += has_horiz_finite_neighbor(cy_g) ? 2 : 1;
                    }
                } else {
                    for (int ry = srows - 1; ry > sy && above_cnt < 2; --ry) {
                        const int cy_g = ry + off_y;
                        if (is_finite_cell(gx, cy_g))
                            above_cnt += has_horiz_finite_neighbor(cy_g) ? 2 : 1;
                    }
                }
            } else if (!projected_up_inside) {
                auto has_vert_finite_neighbor = [&](const int cx_g) -> bool {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = cx_g + dx;
                        if (nx < 0 || nx >= scols_ex)
                            continue;
                        if (gy > 0 && is_finite_cell(nx, gy - 1))
                            return true;
                        if (gy + 1 < srows_ex && is_finite_cell(nx, gy + 1))
                            return true;
                    }
                    return false;
                };
                const bool left_to_right = (de_x >= 0.0f);
                if (left_to_right) {
                    for (int rx = 0; rx < sx && above_cnt < 2; ++rx) {
                        const int cx_g = rx + off_x;
                        if (is_finite_cell(cx_g, gy))
                            above_cnt += has_vert_finite_neighbor(cx_g) ? 2 : 1;
                    }
                } else {
                    for (int rx = scols - 1; rx > sx && above_cnt < 2; --rx) {
                        const int cx_g = rx + off_x;
                        if (is_finite_cell(cx_g, gy))
                            above_cnt += has_vert_finite_neighbor(cx_g) ? 2 : 1;
                    }
                }
            }
            if (above_cnt >= 2)
                flags |= kCellOverhead;

            // Planar finite-surface interior F (unsupported cells only).
            float plane_z = 0.0f;
            if (!has_sup) {
                constexpr float kRayDx[16] = {
                    1.0000000f, 0.9238795f, 0.7071068f, 0.3826834f,
                    0.0000000f, -0.3826834f, -0.7071068f, -0.9238795f,
                    -1.0000000f, -0.9238795f, -0.7071068f, -0.3826834f,
                    0.0000000f, 0.3826834f, 0.7071068f, 0.9238795f};
                constexpr float kRayDy[16] = {
                    0.0000000f, 0.3826834f, 0.7071068f, 0.9238795f,
                    1.0000000f, 0.9238795f, 0.7071068f, 0.3826834f,
                    0.0000000f, -0.3826834f, -0.7071068f, -0.9238795f,
                    -1.0000000f, -0.9238795f, -0.7071068f, -0.3826834f};
                int hit_cell[16];
                uint32_t hit_k_mask[16];
                float hit_u[16], hit_v[16], hit_w[16];
                int nh = 0;
                for (int k = 0; k < 16; ++k) {
                    const float dx = kRayDx[k];
                    const float dy = kRayDy[k];
                    for (int s = 1; s <= 24; ++s) {
                        const int nx = gx + __float2int_rn(dx * static_cast<float>(s));
                        const int ny = gy + __float2int_rn(dy * static_cast<float>(s));
                        if (nx < 0 || nx >= scols_ex || ny < 0 || ny >= srows_ex)
                            break;
                        if (is_finite_cell(nx, ny)) {
                            const int cid = ny * scols_ex + nx;
                            const float z = __uint_as_float(sup_zmin_bits[cid]);
                            if (z > 0.0f) {
                                int dup = -1;
                                for (int h = 0; h < nh; ++h) {
                                    if (hit_cell[h] == cid) {
                                        dup = h;
                                        break;
                                    }
                                }
                                if (dup >= 0) {
                                    hit_k_mask[dup] |= (1u << k);
                                } else {
                                    hit_cell[nh] = cid;
                                    hit_k_mask[nh] = (1u << k);
                                    hit_u[nh] = static_cast<float>(nx - gx);
                                    hit_v[nh] = static_cast<float>(ny - gy);
                                    hit_w[nh] = 1.0f / z;
                                    ++nh;
                                }
                            }
                            break;
                        }
                    }
                }
                if (nh >= 5) {
                    constexpr float kRelTol = 0.06f;
                    uint32_t best_mask = 0u;
                    int best_cnt = 0;
                    for (int t = 0; t < 24; ++t) {
                        const int i0 = t % nh;
                        const int pass = t / nh;
                        const int i1 = (i0 + max(1, nh / 3) + pass) % nh;
                        const int i2 = (i0 + max(2, (2 * nh) / 3) + 2 * pass) % nh;
                        if (i0 == i1 || i1 == i2 || i0 == i2)
                            continue;
                        const float u0 = hit_u[i0], v0 = hit_v[i0], w0 = hit_w[i0];
                        const float du1 = hit_u[i1] - u0, dv1 = hit_v[i1] - v0, dw1 = hit_w[i1] - w0;
                        const float du2 = hit_u[i2] - u0, dv2 = hit_v[i2] - v0, dw2 = hit_w[i2] - w0;
                        const float det = du1 * dv2 - du2 * dv1;
                        if (fabsf(det) < 1e-3f)
                            continue;
                        const float inv_det = 1.0f / det;
                        const float a = (dw1 * dv2 - dw2 * dv1) * inv_det;
                        const float b = (du1 * dw2 - du2 * dw1) * inv_det;
                        const float c = w0 - a * u0 - b * v0;
                        if (!(c > 0.0f))
                            continue;
                        uint32_t mask = 0u;
                        int cnt = 0;
                        for (int h = 0; h < nh; ++h) {
                            const float pred = a * hit_u[h] + b * hit_v[h] + c;
                            if (pred > 0.0f && fabsf(pred - hit_w[h]) <= kRelTol * fmaxf(hit_w[h], pred)) {
                                mask |= (1u << h);
                                ++cnt;
                            }
                        }
                        if (cnt > best_cnt) {
                            best_cnt = cnt;
                            best_mask = mask;
                        }
                    }
                    if (best_cnt >= 5 && best_cnt * 10 >= 6 * nh) {
                        // Least-squares refit of 1/z = a*u + b*v + c on unique inlier cells.
                        double s00 = 0.0, s01 = 0.0, s02 = 0.0, s11 = 0.0, s12 = 0.0, s22 = 0.0;
                        double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                        for (int h = 0; h < nh; ++h) {
                            if ((best_mask & (1u << h)) == 0u)
                                continue;
                            const double hu = hit_u[h], hv = hit_v[h], hw = hit_w[h];
                            s00 += hu * hu;
                            s01 += hu * hv;
                            s02 += hu;
                            s11 += hv * hv;
                            s12 += hv;
                            s22 += 1.0;
                            r0 += hu * hw;
                            r1 += hv * hw;
                            r2 += hw;
                        }
                        const double c00 = s11 * s22 - s12 * s12;
                        const double c01 = -(s01 * s22 - s12 * s02);
                        const double c02 = s01 * s12 - s11 * s02;
                        const double c11 = s00 * s22 - s02 * s02;
                        const double c12 = -(s00 * s12 - s01 * s02);
                        const double c22 = s00 * s11 - s01 * s01;
                        const double det = s00 * c00 + s01 * c01 + s02 * c02;
                        if (fabs(det) > 1e-12) {
                            const double inv_d = 1.0 / det;
                            const float a = static_cast<float>((c00 * r0 + c01 * r1 + c02 * r2) * inv_d);
                            const float b = static_cast<float>((c01 * r0 + c11 * r1 + c12 * r2) * inv_d);
                            const float c = static_cast<float>((c02 * r0 + c12 * r1 + c22 * r2) * inv_d);
                            if (c > 0.0f) {
                                uint32_t k_mask = 0u;
                                int good_cnt = 0;
                                for (int h = 0; h < nh; ++h) {
                                    const float pred = a * hit_u[h] + b * hit_v[h] + c;
                                    if (pred > 0.0f && fabsf(pred - hit_w[h]) <= kRelTol * fmaxf(hit_w[h], pred)) {
                                        k_mask |= hit_k_mask[h];
                                        ++good_cnt;
                                    }
                                }
                                if (good_cnt >= 5 && good_cnt * 10 >= 6 * nh) {
                                    int first_k = -1, prev_k = -1, max_gap = 0;
                                    for (int k = 0; k < 16; ++k) {
                                        if ((k_mask & (1u << k)) != 0u) {
                                            if (first_k < 0)
                                                first_k = k;
                                            else
                                                max_gap = max(max_gap, k - prev_k);
                                            prev_k = k;
                                        }
                                    }
                                    if (first_k >= 0) {
                                        max_gap = max(max_gap, 16 + first_k - prev_k);
                                        if (max_gap <= 6) { // <= 135 degrees angular gap
                                            flags |= kCellFiniteF;
                                            plane_z = 1.0f / c;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cell_flags[idx] = flags;
            if (cell_plane_z != nullptr)
                cell_plane_z[idx] = plane_z;
        }

        // Multi-view plane-consistency verification on kCellFiniteF cells: reprojects each fitted 3D
        // plane point X into compact same-side training thumbnails (cos_ang in [0.45, 0.995]). Solid
        // walls (including clipped white plaster) are photo-consistent across views and stay
        // kCellFiniteF; empty apertures in coplanar frames (e.g. lattice frames, arches)
        // strongly disagree across >=1/3 of views and flip to kCellOpenAperture.
        __global__ void __launch_bounds__(kThreads) verify_finite_apertures_kernel(
            BackgroundShCamera cam,
            const int sup_px,
            const int sup_scale,
            const int cols,
            const int rows,
            const int scols,
            const int srows,
            const float4* __restrict__ patch_info,
            const float* __restrict__ cell_plane_z,
            const SfmMultiViewThumbs mv,
            uint8_t* __restrict__ cell_flags) {
            __shared__ float m[12];
            if (threadIdx.x < 12)
                m[threadIdx.x] = cam.world_to_camera[threadIdx.x];
            __syncthreads();

            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= scols * srows)
                return;
            const uint8_t flags = cell_flags[idx];
            if ((flags & kCellFiniteF) == 0u)
                return;
            constexpr float min_depth = 1e-3f;
            const float min_dist2 = min_depth * min_depth;
            const float z_p = cell_plane_z[idx];
            if (!(z_p > min_depth) || !isfinite(z_p))
                return;

            const int sx = idx % scols;
            const int sy = idx / scols;
            const int bx0 = sx * sup_scale;
            const int by0 = sy * sup_scale;
            const int bx1 = min(cols, bx0 + sup_scale);
            const int by1 = min(rows, by0 + sup_scale);
            float mn_r = 0.0f, mn_g = 0.0f, mn_b = 0.0f;
            int cnt = 0;
            for (int by = by0; by < by1; ++by) {
                for (int bx = bx0; bx < bx1; ++bx) {
                    const float4 p = patch_info[by * cols + bx];
                    if (p.x + p.y + p.z > 0.0f) {
                        mn_r += p.x;
                        mn_g += p.y;
                        mn_b += p.z;
                        ++cnt;
                    }
                }
            }
            if (cnt == 0)
                return;
            const float inv_c = 1.0f / static_cast<float>(cnt);
            mn_r *= inv_c;
            mn_g *= inv_c;
            mn_b *= inv_c;
            if (fmaxf(mn_r, fmaxf(mn_g, mn_b)) < 0.50f)
                return;

            const float x0_c = static_cast<float>(sx * sup_px);
            const float y0_c = static_cast<float>(sy * sup_px);
            const float x1_c = fminf(static_cast<float>((sx + 1) * sup_px), static_cast<float>(cam.width));
            const float y1_c = fminf(static_cast<float>((sy + 1) * sup_px), static_cast<float>(cam.height));
            const float px = 0.5f * (x0_c + x1_c);
            const float py = 0.5f * (y0_c + y1_c);
            const float xc = (px - cam.cx) / cam.fx * z_p;
            const float yc = (py - cam.cy) / cam.fy * z_p;
            const float zc = z_p;
            const float dxt = xc - m[3];
            const float dyt = yc - m[7];
            const float dzt = zc - m[11];
            const float Xx = m[0] * dxt + m[4] * dyt + m[8] * dzt;
            const float Xy = m[1] * dxt + m[5] * dyt + m[9] * dzt;
            const float Xz = m[2] * dxt + m[6] * dyt + m[10] * dzt;
            const float rix = m[0] * xc + m[4] * yc + m[8] * zc;
            const float riy = m[1] * xc + m[5] * yc + m[9] * zc;
            const float riz = m[2] * xc + m[6] * yc + m[10] * zc;
            const float inv_ri = rsqrtf(fmaxf(rix * rix + riy * riy + riz * riz, 1e-12f));
            const float dix = rix * inv_ri;
            const float diy = riy * inv_ri;
            const float diz = riz * inv_ri;

            const float max_dist = 3.5f * z_p;
            const float max_dist2 = max_dist * max_dist;
            constexpr float kInv255 = 1.0f / 255.0f;
            static_assert(kMaxSfmThumbCount % 32 == 0, "kMaxSfmThumbCount must be a multiple of 32");
            constexpr int kVoteBitWords = kMaxSfmThumbCount / 32;
            uint32_t visited_cam_bits[kVoteBitWords] = {};
            const int thumb_count = mv.count < kMaxSfmThumbCount ? mv.count : kMaxSfmThumbCount;
            int n_same = 0;
            int n_match = 0;
            int n_dis = 0;
            for (int j = 0; j < thumb_count; ++j) {
                if ((visited_cam_bits[j >> 5] & (1u << (j & 31))) != 0u)
                    continue;
                visited_cam_bits[j >> 5] |= (1u << (j & 31));
                const uint32_t photo_id = mv.cams[j].pad;
                const int k_end = photo_id != 0u ? thumb_count : (j + 1);

                bool have_best = false;
                float best_front = -2.0f;
                float best_margin = -1.0f;
                float best_r = 0.0f;
                float best_g = 0.0f;
                float best_b = 0.0f;

                for (int k = j; k < k_end; ++k) {
                    const SfmThumbCamera tc = mv.cams[k];
                    if (photo_id != 0u) {
                        if (tc.pad != photo_id)
                            continue;
                        visited_cam_bits[k >> 5] |= (1u << (k & 31));
                    }
                    const float djx = Xx - tc.c[0];
                    const float djy = Xy - tc.c[1];
                    const float djz = Xz - tc.c[2];
                    const float dist2 = djx * djx + djy * djy + djz * djz;
                    if (!(dist2 > min_dist2) || dist2 > max_dist2)
                        continue;
                    const float inv_dist = rsqrtf(dist2);
                    const float cos_ang = (dix * djx + diy * djy + diz * djz) * inv_dist;
                    if (cos_ang < 0.45f || cos_ang > 0.995f)
                        continue;
                    const float pz = tc.r[6] * djx + tc.r[7] * djy + tc.r[8] * djz;
                    if (!(pz > min_depth))
                        continue;
                    const float inv_pz = 1.0f / pz;
                    const float u_tex =
                        tc.fx * (tc.r[0] * djx + tc.r[1] * djy + tc.r[2] * djz) * inv_pz + tc.cx - 0.5f;
                    const float v_tex =
                        tc.fy * (tc.r[3] * djx + tc.r[4] * djy + tc.r[5] * djz) * inv_pz + tc.cy - 0.5f;
                    if (u_tex < 0.5f || u_tex >= static_cast<float>(tc.width) - 1.5f ||
                        v_tex < 0.5f || v_tex >= static_cast<float>(tc.height) - 1.5f)
                        continue;
                    const int x0 = static_cast<int>(floorf(u_tex));
                    const int y0 = static_cast<int>(floorf(v_tex));
                    const float fx_b = u_tex - static_cast<float>(x0);
                    const float fy_b = v_tex - static_cast<float>(y0);
                    const uint8_t* base = mv.rgb + tc.rgb_offset;
                    const int row_stride = tc.width * kSfmThumbChannels;
                    const int o00 = y0 * row_stride + x0 * kSfmThumbChannels;
                    const int o10 = o00 + kSfmThumbChannels;
                    const int o01 = o00 + row_stride;
                    const int o11 = o01 + kSfmThumbChannels;
                    if (base[o00 + 3] != kSfmThumbValid || base[o10 + 3] != kSfmThumbValid ||
                        base[o01 + 3] != kSfmThumbValid || base[o11 + 3] != kSfmThumbValid)
                        continue;
                    const float w00 = (1.0f - fx_b) * (1.0f - fy_b) * kInv255;
                    const float w10 = fx_b * (1.0f - fy_b) * kInv255;
                    const float w01 = (1.0f - fx_b) * fy_b * kInv255;
                    const float w11 = fx_b * fy_b * kInv255;
                    const float sr = w00 * base[o00] + w10 * base[o10] + w01 * base[o01] + w11 * base[o11];
                    const float sg =
                        w00 * base[o00 + 1] + w10 * base[o10 + 1] + w01 * base[o01 + 1] + w11 * base[o11 + 1];
                    const float sb =
                        w00 * base[o00 + 2] + w10 * base[o10 + 2] + w01 * base[o01 + 2] + w11 * base[o11 + 2];

                    // Deterministic order-independent representative across overlapping sibling faces:
                    // prefer the most front-facing chart (largest pz / dist), then interior border margin,
                    // then lexicographic RGB so any thumbnail permutation yields the identical vote.
                    const float front = pz * inv_dist;
                    const float margin = fminf(fminf(u_tex, static_cast<float>(tc.width - 1) - u_tex),
                                               fminf(v_tex, static_cast<float>(tc.height - 1) - v_tex));
                    const bool better =
                        !have_best || front > best_front ||
                        (front == best_front &&
                         (margin > best_margin ||
                          (margin == best_margin &&
                           (sr > best_r || (sr == best_r && (sg > best_g || (sg == best_g && sb > best_b)))))));
                    if (better) {
                        have_best = true;
                        best_front = front;
                        best_margin = margin;
                        best_r = sr;
                        best_g = sg;
                        best_b = sb;
                    }
                }
                if (!have_best)
                    continue;

                const float dr = best_r - mn_r;
                const float dg = best_g - mn_g;
                const float db = best_b - mn_b;
                const float raw_d2 = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
                const float s_sq = fmaxf(best_r * best_r + best_g * best_g + best_b * best_b, 1e-6f);
                const float k_g =
                    fminf(1.35f, fmaxf(0.75f, (best_r * mn_r + best_g * mn_g + best_b * mn_b) / s_sq));
                const float er = k_g * best_r - mn_r;
                const float eg = k_g * best_g - mn_g;
                const float eb = k_g * best_b - mn_b;
                const float exp_d2 = (er * er + eg * eg + eb * eb) * (1.0f / 3.0f);

                ++n_same;
                if (exp_d2 < 0.10f * 0.10f || raw_d2 < 0.14f * 0.14f)
                    ++n_match;
                if (raw_d2 > 0.22f * 0.22f && exp_d2 > 0.12f * 0.12f)
                    ++n_dis;
            }
            // Require strict majority disagreement (>50%, at least 3 views) and <50% matching so
            // foreground occluders in up to half of views cannot falsely flip a solid wall into an open aperture.
            if (n_same >= 4 && n_dis >= 3 && n_dis * 2 > n_same && n_match * 2 < n_same)
                cell_flags[idx] = static_cast<uint8_t>((flags & ~kCellFiniteF) | kCellOpenAperture);
        }

        // Candidate sky patches (16x16 smoothness + 8x8 quadrant uniformity) + dome comparison +
        // unobstructed exposure-gain histogram for self-calibrated per-photo sky scaling.
        __global__ void __launch_bounds__(256) candidate_patches_and_gain_kernel(
            BackgroundShCamera cam,
            float3 up,
            const uint8_t* __restrict__ cell_flags,
            const int sup_scale,
            const int scols,
            const int srows,
            const float* __restrict__ photo,
            const uint8_t* __restrict__ valid,
            float4* __restrict__ patch_info,
            float4* __restrict__ patch_dome,
            uint32_t* __restrict__ gain_hist,
            const float* __restrict__ sh_coeffs,
            const int sh_degree,
            const SfmSkyPriorGrid prior) {
            constexpr int side = kSupportPatch;
            const int bx = static_cast<int>(blockIdx.x);
            const int by = static_cast<int>(blockIdx.y);
            const int t = static_cast<int>(threadIdx.x);
            const int cell = by * static_cast<int>(gridDim.x) + bx;
            const int lx = t % side;
            const int ly = t / side;
            const int x = bx * side + lx;
            const int y = by * side + ly;
            const int n = cam.width * cam.height;
            const bool pixel_in_image = x < cam.width && y < cam.height;
            const int i = y * cam.width + x;
            const int valid_size = __syncthreads_count(
                pixel_in_image && (valid == nullptr || valid[i] != 0u));
            const int sx = min(bx / sup_scale, scols - 1);
            const int sy = min(by / sup_scale, srows - 1);
            const uint8_t flags = cell_flags[sy * scols + sx];

            __shared__ float4 pix_vals[side * side];
            __shared__ float4 red_vals[side * side];

            const float* m = cam.world_to_camera;
            const float u = (static_cast<float>(bx * side) + 0.5f * static_cast<float>(side) - cam.cx) / cam.fx;
            const float v = (static_cast<float>(by * side) + 0.5f * static_cast<float>(side) - cam.cy) / cam.fy;
            const float rx = u * m[0] + v * m[4] + m[8];
            const float ry = u * m[1] + v * m[5] + m[9];
            const float rz = u * m[2] + v * m[6] + m[10];
            const float inv_r = rsqrtf(fmaxf(rx * rx + ry * ry + rz * rz, 1e-20f));
            const float wx = rx * inv_r, wy = ry * inv_r, wz = rz * inv_r;
            const float el_sin = up.x * wx + up.y * wy + up.z * wz;

            if ((flags & kCellSupport) != 0u || el_sin <= 0.04f) {
                if (t == 0) {
                    patch_info[cell] = {};
                    uint32_t packed = 0u;
                    if (valid != nullptr)
                        packed = valid_size >= side * side / 2 ? kPatchValidSupport : 0u;
                    patch_dome[cell] = make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(packed));
                }
                return;
            }

            float4 a{};
            if (pixel_in_image) {
                if (valid == nullptr || valid[i] != 0u) {
                    const float r = photo[i], g = photo[i + n], b = photo[i + 2 * n];
                    a = make_float4(r, g, b, r * r + g * g + b * b);
                }
            }
            pix_vals[t] = a;
            red_vals[t] = a;
            __syncthreads();

            for (int k = side * side / 2; k > 0; k >>= 1) {
                if (t < k) {
                    const float4 b = red_vals[t + k];
                    a.x += b.x;
                    a.y += b.y;
                    a.z += b.z;
                    a.w += b.w;
                    red_vals[t] = a;
                }
                __syncthreads();
            }

            // Compute 4 quadrant means in parallel with threads 0..3 (64 reads each, zero atomics).
            __shared__ float4 q_mean[4];
            if (t < 4) {
                const int qx0 = (t & 1) ? (side / 2) : 0;
                const int qx1 = (t & 1) ? side : (side / 2);
                const int qy0 = (t & 2) ? (side / 2) : 0;
                const int qy1 = (t & 2) ? side : (side / 2);
                float qr = 0.f, qg = 0.f, qb = 0.f;
                int qn = 0;
                for (int py = qy0; py < qy1; ++py) {
                    if (by * side + py >= cam.height)
                        break;
                    for (int px = qx0; px < qx1; ++px) {
                        if (bx * side + px >= cam.width)
                            break;
                        if (valid != nullptr) {
                            const int pi = (by * side + py) * cam.width + bx * side + px;
                            if (valid[pi] == 0u)
                                continue;
                        }
                        const float4 pv = pix_vals[py * side + px];
                        qr += pv.x;
                        qg += pv.y;
                        qb += pv.z;
                        ++qn;
                    }
                }
                const float inv_q = qn > 0 ? (1.0f / static_cast<float>(qn)) : 0.0f;
                q_mean[t] = make_float4(qr * inv_q, qg * inv_q, qb * inv_q, static_cast<float>(qn));
            }
            __syncthreads();

            if (t == 0) {
                const int pw = min(side, cam.width - bx * side);
                const int ph = min(side, cam.height - by * side);
                int size = pw * ph;
                if (valid != nullptr)
                    size = valid_size;
                const float inv = size > 0 ? (1.0f / static_cast<float>(size)) : 0.0f;
                float4 mean = red_vals[0];
                mean.x *= inv;
                mean.y *= inv;
                mean.z *= inv;
                const float energy = mean.x * mean.x + mean.y * mean.y + mean.z * mean.z;
                const float variance = fmaxf(0.0f, mean.w * inv - energy);
                bool ok = (size >= side * side / 2) && (variance < 0.0009f * energy);
                // Restrict the 2.5% quadrant step-edge check to cells under overhead/finite structure
                // so unobstructed smooth sky gradients and soft cloud transitions match master.
                if (ok && (flags & (kCellOverhead | kCellFiniteF)) != 0u) {
                    const float q_thresh_sq = 0.025f * 0.025f * fmaxf(energy, 1e-6f);
                    for (int q = 0; q < 4; ++q) {
                        if (q_mean[q].w >= 8.0f) {
                            const float dr = q_mean[q].x - mean.x;
                            const float dg = q_mean[q].y - mean.y;
                            const float db = q_mean[q].z - mean.z;
                            if (dr * dr + dg * dg + db * db > q_thresh_sq) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }

                float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                uint32_t packed = 0u;
                if (valid != nullptr)
                    packed = size >= side * side / 2 ? kPatchValidSupport : 0u;
                if (ok) {
                    float p_max = 0.0f;
                    const bool has_prior = prior.p_sky != nullptr && prior.az_bins > 0 && prior.el_bins > 0;
                    if (has_prior) {
                        const float e1_proj = wx * prior.e1[0] + wy * prior.e1[1] + wz * prior.e1[2];
                        const float e2_proj = wx * prior.e2[0] + wy * prior.e2[1] + wz * prior.e2[2];
                        const float el = asinf(fminf(fmaxf(el_sin, -1.0f), 1.0f));
                        const float az = atan2f(e2_proj, e1_proj);
                        const int iel = max(0, min(prior.el_bins - 1,
                                                   static_cast<int>(floorf((el + 0.5f * kPiF) / kPiF * static_cast<float>(prior.el_bins)))));
                        const int iaz = max(0, min(prior.az_bins - 1,
                                                   static_cast<int>(floorf((az + kPiF) / (2.0f * kPiF) * static_cast<float>(prior.az_bins)))));
                        for (int da = -1; da <= 1; ++da) {
                            const int na = (iaz + da + prior.az_bins) % prior.az_bins;
                            p_max = fmaxf(p_max, prior.p_sky[iel * prior.az_bins + na]);
                        }
                    }
                    const uint32_t p_bits = static_cast<uint32_t>(fminf(fmaxf(p_max, 0.0f), 1.0f) * 65535.0f + 0.5f);
                    packed |= p_bits & 0xffffu;
                    const bool prior_gate_ok = !has_prior || p_max > 0.01f || el_sin > 0.15f;
                    if (prior_gate_ok)
                        packed |= (1u << 29);

                    if (sh_coeffs != nullptr && sh_degree >= 0 && sh_degree <= sky::kMaxDegree) {
                        float basis[sky::kMaxCoeffs]{};
                        int k_cnt = 1;
                        if (sh_degree == 0) {
                            sky::eval_basis<0, float>(wx, wy, wz, basis);
                            k_cnt = 1;
                        } else if (sh_degree == 1) {
                            sky::eval_basis<1, float>(wx, wy, wz, basis);
                            k_cnt = 4;
                        } else if (sh_degree == 2) {
                            sky::eval_basis<2, float>(wx, wy, wz, basis);
                            k_cnt = 9;
                        } else {
                            sky::eval_basis<3, float>(wx, wy, wz, basis);
                            k_cnt = 16;
                        }
                        sr = sg = sb = sky::kColorOffset;
                        for (int k = 0; k < k_cnt; ++k) {
                            sr += sh_coeffs[k * 3 + 0] * basis[k];
                            sg += sh_coeffs[k * 3 + 1] * basis[k];
                            sb += sh_coeffs[k * 3 + 2] * basis[k];
                        }
                        sr = fmaxf(sr, 0.0f);
                        sg = fmaxf(sg, 0.0f);
                        sb = fmaxf(sb, 0.0f);
                        const float s_sq = sr * sr + sg * sg + sb * sb;
                        const float p_sum = mean.x + mean.y + mean.z;
                        const float s_sum = sr + sg + sb;
                        if (s_sq > 1e-4f && p_sum > 1e-4f && s_sum > 1e-4f) {
                            const float ratio = (mean.x * sr + mean.y * sg + mean.z * sb) / s_sq;
                            const float k_exp = fminf(1.55f, fmaxf(0.65f, ratio));
                            const float dr = mean.x - k_exp * sr;
                            const float dg = mean.y - k_exp * sg;
                            const float db = mean.z - k_exp * sb;
                            const float mse = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
                            const float inv_ps = 1.0f / p_sum;
                            const float inv_ss = 1.0f / s_sum;
                            const float dcr = mean.x * inv_ps - sr * inv_ss;
                            const float dcg = mean.y * inv_ps - sg * inv_ss;
                            const float dcb = mean.z * inv_ps - sb * inv_ss;
                            const float d_ch2 = dcr * dcr + dcg * dcg + dcb * dcb;
                            const float min_mean = fminf(mean.x, fminf(mean.y, mean.z));
                            // Match master's clipped sunlit sky rule on unobstructed sky (secondary/overhead
                            // anchors explicitly pass allow_clipped=false so sunlit white walls never seed,
                            // and safe_sky_bwd suppresses R_sky learning on globally overexposed frames).
                            const bool clipped_sunlit =
                                (!has_prior || p_max > 0.05f) && min_mean >= 0.85f;
                            const bool ratio_in_range = (ratio >= 0.65f && ratio <= 1.55f);
                            // Per-patch exposure-tolerant dome match (matches master on Rayleigh blue skies
                            // and multi-tone overcast clouds without biasing R_sky bright).
                            const bool sky_color_ok = clipped_sunlit || (mse <= 0.020f);
                            // Strict chromaticity match used for secondary anchors under kCellOverhead and
                            // multi-view verified open apertures.
                            const bool ch_strict = ratio_in_range && d_ch2 <= 0.025f * 0.025f;
                            if (clipped_sunlit)
                                packed |= (1u << 28);
                            if (sky_color_ok) {
                                packed |= (1u << 31);
                                if (prior_gate_ok &&
                                    (flags & (kCellOverhead | kCellFiniteF)) == 0u) {
                                    const int bin = max(0, min(63, static_cast<int>((ratio - 0.65f) / 0.90f * 64.0f)));
                                    // Keep sun-clipped white glare (mse > 0.020) out of the primary gain histogram
                                    // so partial glare cannot skew k80/k50; fall back to [64..127] only when the
                                    // whole frame's sky is clipped (globally overexposed).
                                    const int hist_off = (mse <= 0.020f) ? 0 : 64;
                                    atomicAdd(&gain_hist[hist_off + bin], 1u);
                                }
                            }
                            if (ch_strict)
                                packed |= (1u << 30);
                        }
                    } else {
                        packed |= (1u << 31) | (1u << 30);
                    }
                }
                patch_info[cell] = make_float4(mean.x, mean.y, mean.z, ok ? energy : 0.0f);
                patch_dome[cell] = make_float4(sr, sg, sb, __uint_as_float(packed));
            }
        }

        __global__ void __launch_bounds__(64) compute_photo_gain_kernel(
            const uint32_t* __restrict__ gain_hist,
            float* __restrict__ photo_gain_out) {
            __shared__ uint32_t hist_u[64];
            __shared__ uint32_t hist_c[64];
            const int t = static_cast<int>(threadIdx.x);
            hist_u[t] = gain_hist[t];
            hist_c[t] = gain_hist[64 + t];
            __syncthreads();
            if (t == 0) {
                uint32_t total_u = 0u;
                uint32_t total_c = 0u;
                for (int b = 0; b < 64; ++b) {
                    total_u += hist_u[b];
                    total_c += hist_c[b];
                }
                const uint32_t* active = (total_u >= 4u) ? hist_u : hist_c;
                const uint32_t total = (total_u >= 4u) ? total_u : total_c;
                if (total >= 4u) {
                    auto pct_ratio = [&](const uint32_t target) -> float {
                        uint32_t acc = 0u;
                        int chosen = 31;
                        for (int b = 0; b < 64; ++b) {
                            acc += active[b];
                            if (acc >= target) {
                                chosen = b;
                                break;
                            }
                        }
                        const float ratio = 0.65f + (static_cast<float>(chosen) + 0.5f) / 64.0f * 0.90f;
                        return fminf(1.45f, fmaxf(0.70f, ratio));
                    };
                    // photo_gain_out[0]: 80th percentile locks onto bright sky over shaded walls under kCellOverhead.
                    // photo_gain_out[1]: 50th percentile (median, >=0.70 when valid) tracks unbiased frame exposure.
                    photo_gain_out[0] = pct_ratio((total * 4u + 4u) / 5u);
                    photo_gain_out[1] = pct_ratio((total + 1u) / 2u);
                } else {
                    photo_gain_out[0] = 1.0f;
                    photo_gain_out[1] = 0.0f;
                }
            }
        }

        __global__ void __launch_bounds__(kThreads) mark_anchors_and_links_kernel(
            const float4* __restrict__ patch_info,
            const float4* __restrict__ patch_dome,
            const uint8_t* __restrict__ valid,
            const uint8_t* __restrict__ cell_flags,
            const float* __restrict__ photo_gain,
            const int cols,
            const int rows,
            const int sup_scale,
            const int scols,
            const int srows,
            const bool has_sh,
            const bool has_prior,
            uint16_t* __restrict__ flood_links,
            uint8_t* __restrict__ flood_a,
            uint8_t* __restrict__ flood_b) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= cols * rows)
                return;
            const int x = i % cols;
            const int y = i / cols;
            const float4 a = patch_info[i];
            const auto flags_at = [&](const int px, const int py) -> uint8_t {
                const int sx = min(px / sup_scale, scols - 1);
                const int sy = min(py / sup_scale, srows - 1);
                return cell_flags[sy * scols + sx];
            };
            const uint8_t fl = flags_at(x, y);
            if (!(a.w > 0.0f)) {
                flood_links[i] = 0u;
                flood_a[i] = 0u;
                flood_b[i] = 0u;
                return;
            }

            const float k_photo = photo_gain[0];
            const float k_med = photo_gain[1];
            const bool has_primary_gain = k_med > 0.5f;
            auto dome_ok = [&](const int idx, const bool tight, const float lim_override = -1.0f,
                               const bool allow_clipped = true, const bool use_median_gain = false) -> bool {
                const float4 p = patch_info[idx];
                if (!(p.w > 0.0f))
                    return false;
                if (!has_sh)
                    return true;
                const float4 d = patch_dome[idx];
                const uint32_t packed = __float_as_uint(d.w);
                if (allow_clipped && ((packed & (1u << 28)) != 0u))
                    return true;
                if (tight ? ((packed & (1u << 30)) == 0u) : ((packed & (1u << 31)) == 0u))
                    return false;
                const float gain = use_median_gain ? k_med : k_photo;
                const float sr = gain * d.x;
                const float sg = gain * d.y;
                const float sb = gain * d.z;
                const float s_sq = sr * sr + sg * sg + sb * sb;
                if (!(s_sq > 1e-4f))
                    return false;
                const float dr = p.x - sr, dg = p.y - sg, db = p.z - sb;
                const float rel_sq = (dr * dr + dg * dg + db * db) / s_sq;
                const float lim = lim_override > 0.0f ? lim_override : (tight ? (0.07f * 0.07f) : (0.12f * 0.12f));
                return rel_sq <= lim;
            };

            const uint32_t packed_i = __float_as_uint(patch_dome[i].w);
            const bool prior_ok_i = !has_prior || ((packed_i & (1u << 29)) != 0u);
            const bool sky_ok_i = !has_sh || ((packed_i & (1u << 31)) != 0u);
            const bool ok07_strict = dome_ok(i, true, -1.0f, false);
            const bool ok14_strict = dome_ok(i, true, 0.14f * 0.14f, false);
            const bool is_open_ap = (fl & kCellOpenAperture) != 0u;
            // Any cell that remains kCellFiniteF strictly blocks open-sky carving regardless of
            // whether multi-view thumbnails are loaded; verified empty apertures clear kCellFiniteF
            // and set kCellOpenAperture so they can seed isolated pockets and bridge 1-cell bars.
            const bool f_blocks = (fl & kCellFiniteF) != 0u;
            if (f_blocks) {
                flood_links[i] = 0u;
                flood_a[i] = 0u;
                flood_b[i] = 0u;
                return;
            }

            // Primary unobstructed sky anchors: when a calibrated median frame sky gain is available,
            // seed from the median +/-15% exposure band (clipped sunlit sky >=0.85 passes via allow_clipped,
            // and smooth gradients outside +/-15% still flood via sky_ok_i) so disconnected shaded walls
            // whose roofline is far off-frame cannot self-seed; fall back to sky_ok_i on step-0 cold dome.
            const bool primary_match = sky_ok_i && (!has_primary_gain || dome_ok(i, false, 0.15f * 0.15f, true, true));
            const bool primary_ok = (fl & (kCellOverhead | kCellFiniteF)) == 0u && prior_ok_i && primary_match;
            // Secondary anchor recovers sky pockets separated by towers/blades/lattices (never via
            // clipped-white bypass) when k_photo was calibrated from primary sky and match <= 7%.
            const bool secondary_ok = !primary_ok && prior_ok_i && has_primary_gain && ok07_strict;
            bool is_anchor = false;
            if (is_open_ap && has_primary_gain && dome_ok(i, true, 0.145f * 0.145f, false)) {
                // Multi-view parallax already proved this coplanar aperture is empty air, not a solid wall.
                // Allow even isolated 1x2 aperture pockets matching calibrated sky chroma within 14.5% to seed.
                is_anchor = true;
            } else if (primary_ok || secondary_ok) {
                int votes = 0;
                for (int py = max(0, y - 1); py <= min(rows - 1, y + 1); ++py) {
                    for (int px = max(0, x - 1); px <= min(cols - 1, x + 1); ++px) {
                        const int nidx = py * cols + px;
                        const float4 b = patch_info[nidx];
                        if (!(b.w > 0.0f))
                            continue;
                        if (primary_ok) {
                            const uint32_t n_pk = __float_as_uint(patch_dome[nidx].w);
                            if (has_sh && ((n_pk & (1u << 31)) == 0u))
                                continue;
                            if (has_primary_gain && !dome_ok(nidx, false, 0.15f * 0.15f, true, true))
                                continue;
                        } else if (!dome_ok(nidx, false, 0.12f * 0.12f, false)) {
                            continue;
                        }
                        const float dr = a.x - b.x, dg = a.y - b.y, db = a.z - b.z;
                        if (dr * dr + dg * dg + db * db < 0.01f * a.w)
                            ++votes;
                    }
                }
                is_anchor = (votes >= 4);
            }

            // Precompute 4-connected flood links (6% color step). Flood requires exposure-tolerant sky dome
            // agreement (sky_color_ok) and parallax prior support on both endpoints; beneath an overhead
            // overhang (e.g. lattice beams, tree branches) continuous step-1 open sky may continue within
            // 14% calibrated sky chroma (no clipped-white bypass), while disconnected pockets under roofs
            // still require strict 7% secondary_ok. Crossing a 1-support-cell bar requires kCellOpenAperture.
            uint16_t links = 0u;
            const bool overhead_blocks_flood = ((fl & kCellOverhead) != 0u) && !is_open_ap && !ok14_strict;
            const int max_step = min(15, max(1, sup_scale + 1));
            if (!overhead_blocks_flood && (prior_ok_i || is_open_ap) && sky_ok_i) {
                constexpr int kDx[4] = {-1, 1, 0, 0};
                constexpr int kDy[4] = {0, 0, -1, 1};
                for (int dir = 0; dir < 4; ++dir) {
                    uint16_t chosen_step = 0u;
                    bool crossed_sup = false;
                    int sup_sx = -1, sup_sy = -1;
                    for (int step = 1; step <= max_step; ++step) {
                        const int nx = x + kDx[dir] * step;
                        const int ny = y + kDy[dir] * step;
                        if (nx < 0 || nx >= cols || ny < 0 || ny >= rows)
                            break;
                        if (step > 1) {
                            const int ix = x + kDx[dir] * (step - 1);
                            const int iy = y + kDy[dir] * (step - 1);
                            const int isx = min(ix / sup_scale, scols - 1);
                            const int isy = min(iy / sup_scale, srows - 1);
                            if ((cell_flags[isy * scols + isx] & kCellSupport) != 0u) {
                                if (!crossed_sup) {
                                    crossed_sup = true;
                                    sup_sx = isx;
                                    sup_sy = isy;
                                } else if (isx != sup_sx || isy != sup_sy) {
                                    break;
                                }
                            }
                        }
                        const int nb = ny * cols + nx;
                        const uint32_t nb_packed = __float_as_uint(patch_dome[nb].w);
                        if (valid != nullptr && (nb_packed & kPatchValidSupport) == 0u)
                            break;
                        const float4 b = patch_info[nb];
                        if (b.w > 0.0f) {
                            const uint8_t nb_fl = flags_at(nx, ny);
                            const bool nb_open_ap = (nb_fl & kCellOpenAperture) != 0u;
                            if (step > 1 && !(is_open_ap || nb_open_ap))
                                break;
                            const bool nb_prior_ok = !has_prior || ((nb_packed & (1u << 29)) != 0u);
                            const bool nb_sky_ok = !has_sh || ((nb_packed & (1u << 31)) != 0u);
                            const bool nb_f_blocks = (nb_fl & kCellFiniteF) != 0u;
                            if (!nb_f_blocks && (nb_prior_ok || nb_open_ap) && nb_sky_ok) {
                                const float dr = a.x - b.x, dg = a.y - b.y, db = a.z - b.z;
                                const float max_en = fmaxf(fmaxf(a.w, b.w), 1e-6f);
                                if (dr * dr + dg * dg + db * db <= 0.06f * 0.06f * max_en)
                                    chosen_step = static_cast<uint16_t>(step);
                            }
                            break;
                        }
                    }
                    links |= static_cast<uint16_t>(chosen_step << (4 * dir));
                }
            }
            flood_links[i] = links;
            flood_a[i] = is_anchor ? 1u : 0u;
            flood_b[i] = is_anchor ? 1u : 0u;
        }

        // Single-block race-free ping-pong open-sky flood from verified anchors, then emit verified seeds.
        __global__ void __launch_bounds__(1024) flood_open_sky_kernel(
            const uint16_t* __restrict__ flood_links,
            const float4* __restrict__ patch_info,
            uint8_t* __restrict__ flood_a,
            uint8_t* __restrict__ flood_b,
            float4* __restrict__ seeds_out,
            const int cols,
            const int rows,
            const int max_iters) {
            __shared__ uint32_t s_changed;
            const int tid = static_cast<int>(threadIdx.x);
            const int n_cells = cols * rows;
            const uint8_t* final_src = flood_a;

            for (int it = 0; it < max_iters; ++it) {
                const uint8_t* src = (it & 1) ? flood_b : flood_a;
                uint8_t* dst = (it & 1) ? flood_a : flood_b;
                if (tid == 0)
                    s_changed = 0u;
                __syncthreads();

                uint32_t local_changed = 0u;
                for (int i = tid; i < n_cells; i += 1024) {
                    uint8_t v = src[i];
                    if (v == 0u) {
                        const uint16_t links = flood_links[i];
                        if (links != 0u) {
                            const int x = i % cols;
                            const int y = i / cols;
                            const int sl = links & 15;
                            const int sr = (links >> 4) & 15;
                            const int su = (links >> 8) & 15;
                            const int sd = (links >> 12) & 15;
                            if ((sl && src[i - sl]) || (sr && src[i + sr]) ||
                                (su && src[(y - su) * cols + x]) || (sd && src[(y + sd) * cols + x])) {
                                v = 1u;
                                local_changed = 1u;
                            }
                        }
                    }
                    dst[i] = v;
                }
                if (local_changed != 0u)
                    atomicOr(&s_changed, 1u);
                __syncthreads();
                final_src = dst;
                const bool done = (s_changed == 0u);
                __syncthreads();
                if (done)
                    break;
            }
            for (int i = tid; i < n_cells; i += 1024)
                seeds_out[i] = final_src[i] ? patch_info[i] : float4{};
        }

        // Project the frozen landmarks, never the current fit. An opaque floater must
        // not be able to turn its own ray into evidence for a finite surface.
        __global__ void project_support(BackgroundShCamera cam, const float* points, int count,
                                        int stride, float* hits) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float* m = cam.world_to_camera;
            const float x = points[3 * i], y = points[3 * i + 1], z = points[3 * i + 2];
            const float depth = m[8] * x + m[9] * y + m[10] * z + m[11];
            if (!(depth > 0))
                return;
            const float u = cam.fx * (m[0] * x + m[1] * y + m[2] * z + m[3]) / depth + cam.cx;
            const float v = cam.fy * (m[4] * x + m[5] * y + m[6] * z + m[7]) / depth + cam.cy;
            if (u >= 0 && u < cam.width && v >= 0 && v < cam.height)
                atomicAdd(hits + (int(v) / kSupportPatch) * stride + int(u) / kSupportPatch, 1.f);
        }

        // Estimate a local infinity radiance in the photograph's own exposure.
        // Only unstructured, above-horizon patches without triangulated points vote, and when a
        // calibrated sky model/prior is available the patch must agree with the sky dome color
        // (exposure-tolerant) so smooth foreground surfaces (e.g. painted metal or walls) never
        // self-seed as infinity sky.
        __global__ void infinity_seeds(BackgroundShCamera cam, float3 up, const float* hits,
                                       const float* photo, const uint8_t* valid, float4* seeds,
                                       const float* sh_coeffs, int sh_degree, SfmSkyPriorGrid prior) {
            constexpr int side = kSupportPatch;
            const int bx = blockIdx.x, by = blockIdx.y, t = threadIdx.x;
            const int cell = by * gridDim.x + bx;
            const int x = bx * side + t % side, y = by * side + t / side;
            const int n = cam.width * cam.height, i = y * cam.width + x;
            const bool pixel_in_image = x < cam.width && y < cam.height;
            const int valid_size = __syncthreads_count(
                pixel_in_image && (valid == nullptr || valid[i] != 0u));
            const float* m = cam.world_to_camera;
            const float u = (bx * side + side / 2 - cam.cx) / cam.fx;
            const float v = (by * side + side / 2 - cam.cy) / cam.fy;
            const float rx = u * m[0] + v * m[4] + m[8];
            const float ry = u * m[1] + v * m[5] + m[9];
            const float rz = u * m[2] + v * m[6] + m[10];
            const float inv_r = rsqrtf(fmaxf(rx * rx + ry * ry + rz * rz, 1e-20f));
            const float wx = rx * inv_r, wy = ry * inv_r, wz = rz * inv_r;
            const float el_sin = up.x * wx + up.y * wy + up.z * wz;
            if (hits[cell] > 0.f || el_sin <= 0.04f) {
                if (t == 0)
                    seeds[cell] = {};
                return;
            }
            __shared__ float4 values[side * side];
            float4 a{};
            if (pixel_in_image) {
                if (valid == nullptr || valid[i] != 0u) {
                    const float r = photo[i], g = photo[i + n], b = photo[i + 2 * n];
                    a = make_float4(r, g, b, r * r + g * g + b * b);
                }
            }
            values[t] = a;
            __syncthreads();
            for (int k = side * side / 2; k; k /= 2) {
                if (t < k) {
                    const auto b = values[t + k];
                    a.x += b.x;
                    a.y += b.y;
                    a.z += b.z;
                    a.w += b.w;
                    values[t] = a;
                }
                __syncthreads();
            }
            if (t == 0) {
                const int pw = min(side, cam.width - bx * side);
                const int ph = min(side, cam.height - by * side);
                int size = pw * ph;
                if (valid != nullptr)
                    size = valid_size;
                const float inv = size > 0 ? 1.f / size : 0.f;
                a.x *= inv;
                a.y *= inv;
                a.z *= inv;
                const float energy = a.x * a.x + a.y * a.y + a.z * a.z;
                const float variance = fmaxf(0.f, a.w * inv - energy);
                bool ok = size >= side * side / 2 && variance < 0.0009f * energy;
                float p_max = 0.0f;
                const bool has_prior = prior.p_sky != nullptr && prior.az_bins > 0 && prior.el_bins > 0;
                if (ok && has_prior) {
                    const float e1_proj = wx * prior.e1[0] + wy * prior.e1[1] + wz * prior.e1[2];
                    const float e2_proj = wx * prior.e2[0] + wy * prior.e2[1] + wz * prior.e2[2];
                    const float el = asinf(fminf(fmaxf(el_sin, -1.0f), 1.0f));
                    const float az = atan2f(e2_proj, e1_proj);
                    const int iel = max(0, min(prior.el_bins - 1,
                                               static_cast<int>(floorf((el + 0.5f * kPiF) / kPiF * static_cast<float>(prior.el_bins)))));
                    const int iaz = max(0, min(prior.az_bins - 1,
                                               static_cast<int>(floorf((az + kPiF) / (2.0f * kPiF) * static_cast<float>(prior.az_bins)))));
                    for (int da = -1; da <= 1; ++da) {
                        const int na = (iaz + da + prior.az_bins) % prior.az_bins;
                        p_max = fmaxf(p_max, prior.p_sky[iel * prior.az_bins + na]);
                    }
                    if (p_max <= 0.01f && el_sin <= 0.15f)
                        ok = false;
                }
                const bool clipped_sunlit_sky =
                    has_prior && p_max > 0.05f && fminf(a.x, fminf(a.y, a.z)) >= 0.85f;
                if (ok && !clipped_sunlit_sky && sh_coeffs != nullptr && sh_degree >= 0 && sh_degree <= sky::kMaxDegree) {
                    float basis[sky::kMaxCoeffs]{};
                    int k_cnt = 1;
                    if (sh_degree == 0) {
                        sky::eval_basis<0, float>(wx, wy, wz, basis);
                        k_cnt = 1;
                    } else if (sh_degree == 1) {
                        sky::eval_basis<1, float>(wx, wy, wz, basis);
                        k_cnt = 4;
                    } else if (sh_degree == 2) {
                        sky::eval_basis<2, float>(wx, wy, wz, basis);
                        k_cnt = 9;
                    } else {
                        sky::eval_basis<3, float>(wx, wy, wz, basis);
                        k_cnt = 16;
                    }
                    float sr = sky::kColorOffset, sg = sky::kColorOffset, sb = sky::kColorOffset;
                    for (int k = 0; k < k_cnt; ++k) {
                        sr += sh_coeffs[k * 3 + 0] * basis[k];
                        sg += sh_coeffs[k * 3 + 1] * basis[k];
                        sb += sh_coeffs[k * 3 + 2] * basis[k];
                    }
                    sr = fmaxf(sr, 0.0f);
                    sg = fmaxf(sg, 0.0f);
                    sb = fmaxf(sb, 0.0f);
                    const float s_sq = sr * sr + sg * sg + sb * sb;
                    if (s_sq > 1e-4f) {
                        const float k_exp = fminf(1.55f, fmaxf(0.65f, (a.x * sr + a.y * sg + a.z * sb) / s_sq));
                        const float dr = a.x - k_exp * sr;
                        const float dg = a.y - k_exp * sg;
                        const float db = a.z - k_exp * sb;
                        const float mse = (dr * dr + dg * dg + db * db) / 3.0f;
                        if (mse > 0.020f)
                            ok = false;
                    }
                }
                a.w = ok ? energy : 0.f;
                seeds[cell] = a;
            }
        }

        // Requiring support on both image axes prevents an isolated, thin
        // surface from explaining itself as its own infinity reference.
        __global__ void consensus_seeds(const float4* seeds, float4* consensus, int cols, int rows) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= cols * rows)
                return;
            const int x = i % cols, y = i / cols;
            const float4 a = seeds[i];
            int votes = 0;
            for (int py = max(0, y - 1); py <= min(rows - 1, y + 1); ++py) {
                for (int px = max(0, x - 1); px <= min(cols - 1, x + 1); ++px) {
                    const auto b = seeds[py * cols + px];
                    const float dr = a.x - b.x, dg = a.y - b.y, db = a.z - b.z;
                    votes += b.w > 0.f && dr * dr + dg * dg + db * db < 0.01f * a.w;
                }
            }
            consensus[i] = votes >= 4 ? a : float4{};
        }

        // Wide support only proposes a local background color for matting.
        // It must never be sufficient for carving or a sky learning signal.
        __global__ void extend_seeds(const float4* seeds, float4* nearby, int cols, int rows, int radius) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= cols * rows)
                return;
            const int x = i % cols, y = i / cols;
            int best = radius * radius + 1;
            float4 nearest = seeds[i];
            if (nearest.w == 0.f) {
                for (int py = max(0, y - radius); py <= min(rows - 1, y + radius); ++py) {
                    for (int px = max(0, x - radius); px <= min(cols - 1, x + radius); ++px) {
                        const int d = (x - px) * (x - px) + (y - py) * (y - py);
                        const auto s = seeds[py * cols + px];
                        if (d < best && s.w > 0.f) {
                            nearest = s;
                            best = d;
                        }
                    }
                }
            }
            nearby[i] = nearest;
        }

        // A repeated transition between a dark occluder and the surrounding
        // sky contains information even when no whole patch sees through it.
        // Estimate coverage from the two local modes along a crossing.
        template <int Radius>
        __device__ float crossing_alpha(const float* photo, const uint8_t* valid, int n, int i, int stride,
                                        float value, float background) {
            float lo = value, hi = value;
            int dark = 0, light = 0;
            static_assert(Radius <= 15);
            for (int j = -Radius; j <= Radius; ++j) {
                const int p = i + j * stride;
                if (valid != nullptr && valid[p] == 0u)
                    return -1.f;
                const float v = photo[p] + photo[p + n] + photo[p + 2 * n];
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
                dark |= (v < 0.55f * background) << (j + Radius);
                light |= (v > 0.88f * background) << (j + Radius);
            }
            // At least two distinct dark runs separated by a verified sky-bright interval
            // (prevents dark window | pale plaster | dark window from triggering gap carving,
            // while keeping dark lattice | overcast sky | dark lattice responsive).
            if (!dark || !light || hi > 1.15f * background)
                return -1.f;
            const int first = __ffs(dark) - 1, last = 31 - __clz(dark);
            if (!(light & (((1 << last) - 1) & ~((1 << first) - 1))))
                return -1.f;
            return (hi - value) / (hi - lo);
        }

        // Local color propagation informs neutral uncertainty near boundaries.
        // Only directly observed, zero-support, non-finite-interior open-sky patches may emit clear sky,
        // and gap carving is restricted to zero-support rays above the horizon matching verified sky.
        __global__ void label_rays(BackgroundShCamera cam, float3 up, const float* hits, const float* photo,
                                   const float4* seeds, const float4* nearby, int cols, int rows, uint8_t* raw,
                                   uint8_t* clear, bool refine,
                                   const uint8_t* cell_flags, int sup_scale, int scols, int srows,
                                   const float* photo_gain, const uint8_t* valid) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            const int w = cam.width, h = cam.height, n = w * h;
            if (i >= n)
                return;
            if (valid != nullptr && valid[i] == 0u) {
                raw[i] = 128u;
                clear[i] = 0u;
                return;
            }
            const int x = i % w, y = i / w, bx = x / kSupportPatch, by = y / kSupportPatch;
            const int cell = by * cols + bx;
            bool has_sfm_support = false;
            bool finite_interior = false;
            bool open_aperture = false;
            bool near_open_aperture = false;
            bool landscape = false;
            if (cell_flags != nullptr) {
                const int sx = min(bx / sup_scale, scols - 1);
                const int sy = min(by / sup_scale, srows - 1);
                const uint8_t fl = cell_flags[sy * scols + sx];
                has_sfm_support = (fl & kCellSupport) != 0u;
                finite_interior = (fl & kCellFiniteF) != 0u;
                open_aperture = (fl & kCellOpenAperture) != 0u;
                landscape = (fl & kCellLandscape) != 0u;
                if (open_aperture) {
                    near_open_aperture = true;
                } else if (has_sfm_support) {
                    for (int dy = -1; dy <= 1 && !near_open_aperture; ++dy) {
                        const int nsy = sy + dy;
                        if (nsy < 0 || nsy >= srows)
                            continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int nsx = sx + dx;
                            if (nsx >= 0 && nsx < scols && (cell_flags[nsy * scols + nsx] & kCellOpenAperture) != 0u) {
                                near_open_aperture = true;
                                break;
                            }
                        }
                    }
                }
            } else {
                has_sfm_support = hits != nullptr && hits[cell] > 0.f;
            }
            const float* m = cam.world_to_camera;
            const float ux = (static_cast<float>(x) + 0.5f - cam.cx) / cam.fx;
            const float vy = (static_cast<float>(y) + 0.5f - cam.cy) / cam.fy;
            const float rx = ux * m[0] + vy * m[4] + m[8];
            const float ry = ux * m[1] + vy * m[5] + m[9];
            const float rz = ux * m[2] + vy * m[6] + m[10];
            const float el_sin = (up.x * rx + up.y * ry + up.z * rz) * rsqrtf(rx * rx + ry * ry + rz * rz);
            const bool above_horizon = el_sin > 0.04f;
            const float r = photo[i], g = photo[i + n], b = photo[i + 2 * n];
            const auto distance = [&](float4 s) {
                const float dr = s.x - r, dg = s.y - g, db = s.z - b;
                return s.w > 0 ? (dr * dr + dg * dg + db * db) / s.w : 1.f;
            };
            const float direct_cost = distance(seeds[cell]);
            float cost = direct_cost;
            constexpr int radius = 4;
            if (cost > 0.0025f) {
                for (int py = max(0, by - radius); py <= min(rows - 1, by + radius); ++py)
                    for (int px = max(0, bx - radius); px <= min(cols - 1, bx + radius); ++px)
                        cost = fminf(cost, distance(seeds[py * cols + px]));
            }
            const auto sky = nearby[cell];
            // Never trigger gap-carving crossings inside a verified planar finite interior F (e.g.
            // narrow white plaster pillar between two dark windows); open coplanar apertures clear F.
            if (!finite_interior && sky.w > 0.f && x >= 6 && y >= 6 && x + 6 < w && y + 6 < h) {
                const float background = sky.x + sky.y + sky.z;
                const float value = r + g + b;
                float coverage = crossing_alpha<6>(photo, valid, n, i, 1, value, background);
                if (coverage < 0.f)
                    coverage = crossing_alpha<6>(photo, valid, n, i, w, value, background);
                // Once initial visibility has been fitted, also check
                // intervals as wide as a support patch. Missing the second
                // transition at the fine scale is not evidence of a surface.
                if (refine && coverage < 0.f && distance(sky) < 0.0225f &&
                    x >= 15 && y >= 15 && x + 15 < w && y + 15 < h) {
                    coverage = crossing_alpha<15>(photo, valid, n, i, 1, value, background);
                    if (coverage < 0.f)
                        coverage = crossing_alpha<15>(photo, valid, n, i, w, value, background);
                }
                if (coverage >= 0.f) {
                    // Only an above-horizon, zero-support near-sky peak backed by nearby
                    // verified open-sky seeds may request a gap (12% RMS tolerance).
                    const bool gap = !has_sfm_support && above_horizon && coverage < 0.2f && cost < 0.0144f;
                    raw[i] = gap ? 64 : (coverage > 0.8f ? 192 : 128);
                    clear[i] = 0;
                    return;
                }
            }
            float contrast = 0.f;
            if (cost < 0.01f) {
                for (int c = 0; c < 3; ++c) {
                    const auto* channel = photo + c * n;
                    const int il = y * w + max(0, x - 1);
                    const int ir = y * w + min(w - 1, x + 1);
                    const int iu = max(0, y - 1) * w + x;
                    const int id = min(h - 1, y + 1) * w + x;
                    const bool use_dx = valid == nullptr || (valid[il] != 0u && valid[ir] != 0u);
                    const bool use_dy = valid == nullptr || (valid[iu] != 0u && valid[id] != 0u);
                    const float dx = use_dx ? channel[ir] - channel[il] : 0.0f;
                    const float dy = use_dy ? channel[id] - channel[iu] : 0.0f;
                    contrast += dx * dx + dy * dy;
                }
            }
            const bool low_contrast = contrast < 0.004f * (r * r + g * g + b * b);
            const bool low_contrast_match = cost < 0.01f && low_contrast;
            const bool direct_sky_seed = (seeds[cell].w > 0.f) && !has_sfm_support;
            const bool open = direct_sky_seed && above_horizon && direct_cost < 0.01f && low_contrast;
            // Inside supported cells or planar finite interiors F (that are not verified open sky),
            // tighten the neutral band from 15% to 12% so smooth white/cream plaster walls exit the
            // 128 photometric nullspace and seal as foreground (255), while real clouds/sky stay neutral.
            // Distant landscape tightens it too, unless the ray is open sky or an open aperture.
            const bool finite_protected = has_sfm_support || (finite_interior && seeds[cell].w == 0.f) ||
                                          (landscape && !open_aperture && !open);
            const float ref_cost = (refine || cell_flags != nullptr) ? fminf(cost, distance(sky)) : cost;
            const float neutral_thresh =
                (near_open_aperture && above_horizon) ? 0.04f : (finite_protected ? 0.0144f : 0.0225f);
            const bool uncertain = (!open && !finite_protected && low_contrast_match) || (ref_cost < neutral_thresh);
            // Block sky residual learning only on strongly overexposed frames (median gain > 1.22) so
            // auto-exposure blowouts cannot bake white blotches into R_sky, while keeping darker
            // overcast clouds (median gain < 1.0) and normal sun-side sky free to learn.
            const bool safe_sky_bwd = (photo_gain == nullptr) || (photo_gain[1] <= 1.22f);
            raw[i] = open ? 0 : (uncertain ? 128 : 255);
            clear[i] = open ? (safe_sky_bwd ? 3u : 2u) : 0u;
        }

        __global__ void route_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                            float* alpha_grad, float* error, int n, float repeat,
                                            const float* support, float carve_weight) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float weight = support ? support[i] : 1.f;
            if (!(weight > 0))
                return;
            // Penalize coverage defects in optical depth. At a silhouette
            // use both the color and occupancy residual for adaptive sampling.
            const float a = alpha[i];
            const float carve = fminf(fmaxf(carve_weight, 0.0f), 1.0f);
            const float lam = 0.75f * carve;
            const bool mixed = labels[i] == -1.25f || labels[i] == -0.25f;
            if (mixed) {
                const float gap = labels[i] == -0.25f ? 1.f : 0.f;
                const float defect = gap > 0.f ? a : 1.f - a;
                const float scale = gap > 0.f ? carve : 1.f;
                if (defect > 0.05f && scale > 0.f)
                    alpha_grad[i] += scale * weight * (2.f * gap - 1.f) / (n * fmaxf(1.f - defect, 0.05f));
                // Preserve the photometric edge derivative on both sides.
                // A gap should not attract new finite samples when carving is enabled.
                if (error)
                    error[i] = (1.f - gap * repeat * carve) * (error[i] + weight * 4.f * defect);
            } else if (labels[i] == -1.f && a < 0.995f) {
                // Bootstrap with the hit likelihood. After one pass also
                // minimize the remaining optical depth deficit. Unlike the
                // hit likelihood, this keeps a gradient on nearly solid rays.
                const float hit = 0.25f / fmaxf(a, 0.01f);
                const float density = 0.75f * repeat / fmaxf(1.f - a, 0.01f);
                alpha_grad[i] -= weight * (hit + density) / n;
                if (error)
                    error[i] += weight * 4.f * repeat * (1.f - a);
            }
            if (labels[i] >= -1.5f)
                return;
            // Suppress sky-floater densification/RGB updates and carve open-sky optical depth at 0.75*carve
            // (gentler than 1.0 so once repeat approaches 1.0, one sealed view (-0.25/a - 0.75*repeat/(1-a))
            // beats one stray open view while still keeping sky and thin lattices free of floaters from step 1).
            const float keep_photo = 1.f - carve;
            if (keep_photo == 0.f) {
                rgb_grad[i] = rgb_grad[n + i] = rgb_grad[2 * n + i] = 0.f;
                if (error)
                    error[i] = 0.f;
            } else {
                rgb_grad[i] *= keep_photo;
                rgb_grad[n + i] *= keep_photo;
                rgb_grad[2 * n + i] *= keep_photo;
                if (error)
                    error[i] *= keep_photo;
            }
            if (lam > 0.f)
                alpha_grad[i] += lam * weight / (n * fmaxf(1.f - a, 0.01f));
        }

        __global__ void __launch_bounds__(kThreads) finalize_sfm_sky_masks_kernel(
            const uint8_t* __restrict__ raw_state,
            const uint8_t* __restrict__ clear_sky,
            const uint8_t* __restrict__ valid,
            uint8_t* __restrict__ fg_seal_out,
            uint8_t* __restrict__ fg_bwd_out,
            float* __restrict__ seal_depth_out,
            const int W,
            const int H,
            const bool supervise_edges) {
            const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (valid != nullptr && valid[idx] == 0u) {
                    fg_seal_out[idx] = 0u;
                    fg_bwd_out[idx] = 255u;
                    seal_depth_out[idx] = 0.0f;
                    continue;
                }
                const int x = static_cast<int>(idx % static_cast<size_t>(W));
                const int y = static_cast<int>(idx / static_cast<size_t>(W));

                const uint8_t c = raw_state[idx];
                bool fg_eroded = (c == 255u);
                bool any_non_sky = (c != 0u);
                const int y0 = max(0, y - 2);
                const int y1 = min(H - 1, y + 2);
                const int x0 = max(0, x - 2);
                const int x1 = min(W - 1, x + 2);
                for (int ny = y0; ny <= y1 && (fg_eroded || !any_non_sky); ++ny) {
                    const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(W);
                    for (int nx = x0; nx <= x1; ++nx) {
                        const size_t nidx = row + static_cast<size_t>(nx);
                        if (valid != nullptr && valid[nidx] == 0u) {
                            fg_eroded = false;
                            any_non_sky = true;
                            continue;
                        }
                        const uint8_t v = raw_state[nidx];
                        if (v != 255u)
                            fg_eroded = false;
                        if (v != 0u)
                            any_non_sky = true;
                    }
                }

                fg_seal_out[idx] = fg_eroded ? 255u : 0u;
                fg_bwd_out[idx] = any_non_sky ? 255u : 0u;
                if (supervise_edges && (c == 64u || c == 192u)) {
                    seal_depth_out[idx] = c == 64u ? -0.25f : -1.25f;
                    continue;
                }

                // A one-pixel interior suffices for coverage supervision on
                // thin objects. Keep the wider margin for randomized compositing.
                bool interior = fg_eroded;
                if (supervise_edges && !fg_eroded && c == 255u) {
                    interior = true;
                    for (int ny = max(0, y - 1); ny <= min(H - 1, y + 1); ++ny) {
                        for (int nx = max(0, x - 1); nx <= min(W - 1, x + 1); ++nx) {
                            const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(W) +
                                                static_cast<size_t>(nx);
                            if (valid != nullptr && valid[nidx] == 0u) {
                                interior = false;
                                continue;
                            }
                            interior &= raw_state[nidx] == 255u;
                        }
                    }
                }
                if (supervise_edges)
                    fg_bwd_out[idx] = 255u;
                if (interior) {
                    seal_depth_out[idx] = supervise_edges && !fg_eroded ? -1.25f : -1.f;
                } else if (!any_non_sky && (supervise_edges ? clear_sky[idx] >= 2u : clear_sky[idx] != 0u)) {
                    const uint8_t min_clear = supervise_edges ? 2u : 1u;
                    bool clear_eroded = true;
                    bool bwd_eroded = supervise_edges;
                    const int cy0 = max(0, y - 3);
                    const int cy1 = min(H - 1, y + 3);
                    const int cx0 = max(0, x - 3);
                    const int cx1 = min(W - 1, x + 3);
                    for (int ny = cy0; ny <= cy1 && clear_eroded; ++ny) {
                        const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(W);
                        for (int nx = cx0; nx <= cx1; ++nx) {
                            const size_t nidx = row + static_cast<size_t>(nx);
                            if (valid != nullptr && valid[nidx] == 0u) {
                                clear_eroded = false;
                                bwd_eroded = false;
                                break;
                            }
                            const uint8_t cv = clear_sky[nidx];
                            if (cv < min_clear) {
                                clear_eroded = false;
                                bwd_eroded = false;
                                break;
                            }
                            if (cv < 3u)
                                bwd_eroded = false;
                        }
                    }
                    seal_depth_out[idx] = clear_eroded ? -2.0f : 0.0f;
                    if (supervise_edges && bwd_eroded)
                        fg_bwd_out[idx] = 0u;
                } else {
                    seal_depth_out[idx] = 0.0f;
                }
            }
        }

        __global__ void __launch_bounds__(kThreads) accumulate_sky_floater_votes_kernel(
            const float* __restrict__ means,
            const float* __restrict__ raw_opacities,
            const uint8_t* __restrict__ zone_flags,
            const int zone_flags_n,
            const bool* __restrict__ core_mask,
            const int core_mask_n,
            const size_t num_splats,
            const BackgroundShCamera camera,
            const float* __restrict__ seal_depth,
            const uint8_t* __restrict__ fg_bwd,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ rendered_depth,
            const float* __restrict__ cam_center,
            const float3 cap_center,
            const float min_cap_radius2,
            const float3 up_axis,
            uint32_t* __restrict__ vis_cnt,
            uint32_t* __restrict__ sky_cnt,
            uint32_t* __restrict__ fg_cnt) {
            __shared__ float s_w2c[12];
            __shared__ float s_cam_pos[3];
            if (threadIdx.x < 12)
                s_w2c[threadIdx.x] = camera.world_to_camera[threadIdx.x];
            if (threadIdx.x < 3)
                s_cam_pos[threadIdx.x] = cam_center[threadIdx.x];
            __syncthreads();

            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (raw_opacities[i] <= -4.6f) // op <= 0.01 already dead
                return;
            if (core_mask != nullptr && i < static_cast<size_t>(core_mask_n) && core_mask[i])
                return;
            if (zone_flags != nullptr && i < static_cast<size_t>(zone_flags_n) && (zone_flags[i] & 3u) == 0u)
                return; // A_solid LiDAR surface is never a sky floater

            const float mx = means[i * 3u + 0u];
            const float my = means[i * 3u + 1u];
            const float mz = means[i * 3u + 2u];
            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz))
                return;

            if (min_cap_radius2 > 0.0f) {
                const float dx = mx - cap_center.x;
                const float dy = my - cap_center.y;
                const float dz = mz - cap_center.z;
                if (dx * dx + dy * dy + dz * dz < min_cap_radius2)
                    return;
            }

            const float vx = mx - s_cam_pos[0];
            const float vy = my - s_cam_pos[1];
            const float vz = mz - s_cam_pos[2];
            const float dist2 = vx * vx + vy * vy + vz * vz;
            if (!(dist2 > 0.25f))
                return;
            const float el_sin = (vx * up_axis.x + vy * up_axis.y + vz * up_axis.z) * rsqrtf(dist2);
            if (el_sin <= 0.04f)
                return;

            const float cx_cam = s_w2c[0] * mx + s_w2c[1] * my + s_w2c[2] * mz + s_w2c[3];
            const float cy_cam = s_w2c[4] * mx + s_w2c[5] * my + s_w2c[6] * mz + s_w2c[7];
            const float cz_cam = s_w2c[8] * mx + s_w2c[9] * my + s_w2c[10] * mz + s_w2c[11];
            float2 pixel;
            float depth;
            if (!project_camera_point(camera, make_float3(cx_cam, cy_cam, cz_cam), pixel, depth) || !(depth > 0.5f))
                return;
            if (!(pixel.x >= 2.0f && pixel.x < static_cast<float>(camera.width - 2) && pixel.y >= 2.0f &&
                  pixel.y < static_cast<float>(camera.height - 2)))
                return;
            const int px = static_cast<int>(floorf(pixel.x));
            const int py = static_cast<int>(floorf(pixel.y));

            const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(camera.width) + static_cast<size_t>(px);
            if (camera.calibrated) {
                float pixel_ray[3];
                if (!calibrated_camera_ray(camera, px, py, pixel_ray))
                    return;
            }
            if (rendered_alpha != nullptr && rendered_depth != nullptr) {
                const float ra = rendered_alpha[pidx];
                if (ra > 0.50f) {
                    const float rd = rendered_depth[pidx] / ra;
                    if (isfinite(rd) && rd > 0.1f && depth > 1.35f * rd + 0.5f)
                        return; // occluded behind nearer foreground geometry
                }
            }
            vis_cnt[i] += 1u;
            if (fg_bwd[pidx] != 0u) {
                fg_cnt[i] += 1u;
            } else if (seal_depth[pidx] < -1.5f) {
                sky_cnt[i] += 1u;
            }
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) suppress_sky_floaters_kernel(
            const float* __restrict__ means,
            const float* __restrict__ sh0,
            float* __restrict__ raw_opacities,
            const uint32_t* __restrict__ vis_cnt,
            const uint32_t* __restrict__ sky_cnt,
            const uint32_t* __restrict__ fg_cnt,
            const size_t num_splats,
            const float* __restrict__ coeffs,
            const SkyResidualGrid residual,
            const float3 cap_center,
            const int min_vis,
            const float min_sky_ratio,
            const float far_uncond_r2,
            uint32_t* __restrict__ out_killed_count) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float shared_coeffs[3 * K];
            for (int t = threadIdx.x; t < 3 * K; t += blockDim.x)
                shared_coeffs[t] = coeffs[t];
            __syncthreads();

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;

            const int v = static_cast<int>(vis_cnt[i]);
            if (v < min_vis || fg_cnt[i] != 0u)
                return;
            if (static_cast<float>(sky_cnt[i]) < min_sky_ratio * static_cast<float>(v))
                return;

            // Direction from scene center to splat -> compare against sky model (protects dark wires/antennas).
            const float dx = means[i * 3u + 0u] - cap_center.x;
            const float dy = means[i * 3u + 1u] - cap_center.y;
            const float dz = means[i * 3u + 2u] - cap_center.z;
            const float dist2 = dx * dx + dy * dy + dz * dz;
            const bool is_far_uncond = (far_uncond_r2 > 0.0f && dist2 > far_uncond_r2);
            if (!is_far_uncond) {
                constexpr float kShC0 = 0.28209479177387814f;
                const float r = fminf(fmaxf(0.5f + kShC0 * sh0[i * 3u + 0u], 0.0f), 1.5f);
                const float g = fminf(fmaxf(0.5f + kShC0 * sh0[i * 3u + 1u], 0.0f), 1.5f);
                const float b = fminf(fmaxf(0.5f + kShC0 * sh0[i * 3u + 2u], 0.0f), 1.5f);
                const float lum = fmaxf(r, fmaxf(g, b));
                const float cmin = fminf(r, fminf(g, b));
                const float sat = (lum > 1e-4f) ? ((lum - cmin) / lum) : 0.0f;

                const float inv_n = rsqrtf(fmaxf(dist2, 1e-12f));
                const float wx = dx * inv_n;
                const float wy = dy * inv_n;
                const float wz = dz * inv_n;

                float basis[K];
                sky::eval_basis<Degree, float>(wx, wy, wz, basis);
                float bg_r = sky_channel<Degree>(shared_coeffs, basis, 0);
                float bg_g = sky_channel<Degree>(shared_coeffs, basis, 1);
                float bg_b = sky_channel<Degree>(shared_coeffs, basis, 2);
                if (has_res) {
                    const ResBilinearTap tap = compute_sky_res_tap(residual, wx, wy, wz);
                    if (tap.gate > 0.0f) {
                        bg_r = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 0), bg_r);
                        bg_g = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 1), bg_g);
                        bg_b = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 2), bg_b);
                    }
                }
                bg_r = fmaxf(bg_r, 0.0f);
                bg_g = fmaxf(bg_g, 0.0f);
                bg_b = fmaxf(bg_b, 0.0f);

                const float diff_bg =
                    sqrtf(((r - bg_r) * (r - bg_r) + (g - bg_g) * (g - bg_g) + (b - bg_b) * (b - bg_b)) / 3.0f);
                const bool sky_colored = (diff_bg < 0.30f) || (lum > 0.65f && sat < 0.25f);
                if (!sky_colored)
                    return;
            }

            raw_opacities[i] = -10.0f;
            if (out_killed_count != nullptr)
                atomicAdd(out_killed_count, 1u);
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) accumulate_sfm_sky_evidence_kernel(
            const float* __restrict__ means,
            const float* __restrict__ raw_opacities,
            const size_t num_splats,
            const BackgroundShCamera camera,
            const float* __restrict__ coeffs,
            const SkyResidualGrid residual,
            const float* __restrict__ raw_render_chw,
            const float* __restrict__ corr_render_chw,
            const float* __restrict__ photo_chw,
            const float* __restrict__ seal_depth,
            const uint8_t* __restrict__ fg_bwd_mask,
            const float* __restrict__ valid_mask,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ rendered_depth,
            const float* __restrict__ cam_center,
            const float3 up_axis,
            uint32_t* __restrict__ vis_cnt,
            uint32_t* __restrict__ sky_cnt,
            uint32_t* __restrict__ fg_cnt) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float s_w2c[12];
            __shared__ float s_cam_pos[3];
            __shared__ float shared_coeffs[3 * K];
            if (threadIdx.x < 12)
                s_w2c[threadIdx.x] = camera.world_to_camera[threadIdx.x];
            if (threadIdx.x < 3)
                s_cam_pos[threadIdx.x] = cam_center[threadIdx.x];
            for (int t = threadIdx.x; t < 3 * K; t += blockDim.x)
                shared_coeffs[t] = coeffs[t];
            __syncthreads();

            const bool has_res = (residual.res_rgb != nullptr && residual.width > 0 &&
                                  residual.height > 0 && residual.strength > 0.0f);
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (raw_opacities[i] <= -4.6f)
                return;

            const float mx = means[i * 3u + 0u];
            const float my = means[i * 3u + 1u];
            const float mz = means[i * 3u + 2u];
            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz))
                return;

            const float vx = mx - s_cam_pos[0];
            const float vy = my - s_cam_pos[1];
            const float vz = mz - s_cam_pos[2];
            const float dist2 = vx * vx + vy * vy + vz * vz;
            if (!(dist2 > 0.25f))
                return;

            const float cx_cam = s_w2c[0] * mx + s_w2c[1] * my + s_w2c[2] * mz + s_w2c[3];
            const float cy_cam = s_w2c[4] * mx + s_w2c[5] * my + s_w2c[6] * mz + s_w2c[7];
            const float cz_cam = s_w2c[8] * mx + s_w2c[9] * my + s_w2c[10] * mz + s_w2c[11];
            // Depth in the convention of the rendered depth: ray distance on a calibrated fisheye, z on a pinhole.
            float2 pixel;
            float depth;
            if (!project_camera_point(camera, make_float3(cx_cam, cy_cam, cz_cam), pixel, depth) || !(depth > 0.5f))
                return;
            // Bounds in float first: a rational lens projects finite pixels far past the int range.
            if (!(pixel.x >= 2.0f && pixel.x < static_cast<float>(camera.width - 2) && pixel.y >= 2.0f &&
                  pixel.y < static_cast<float>(camera.height - 2)))
                return;
            const int px = static_cast<int>(floorf(pixel.x));
            const int py = static_cast<int>(floorf(pixel.y));

            const size_t img_n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(camera.width) + static_cast<size_t>(px);
            if (valid_mask != nullptr && valid_mask[pidx] <= 0.0f)
                return; // masked-out / ignored pixel: abstain
            float pixel_ray[3];
            if (!calibrated_camera_ray(camera, px, py, pixel_ray))
                return; // the lens has no ray at this pixel (HOLD): abstain from both outcomes

            // Strictly abstain when rendered alpha or depth is missing, so occlusion
            // culling and foreground surface verification are never bypassed.
            if (rendered_alpha == nullptr || rendered_depth == nullptr)
                return;

            // Universal occlusion culling on every pixel (including OPEN_SKY): never allow a
            // misclassified front wall to vote against real surfaces behind it. If an opaque
            // pixel carries invalid/non-finite depth, abstain rather than bypassing occlusion.
            float rd = 0.0f;
            bool has_surface = false;
            const float ra = rendered_alpha[pidx];
            if (!isfinite(ra))
                return;
            if (ra > 0.50f) {
                const float d = rendered_depth[pidx] / ra;
                if (!isfinite(d) || d <= 0.1f)
                    return;
                if (depth > 1.25f * d + 0.5f)
                    return;
                rd = d;
                has_surface = true;
            }

            const float ir = photo_chw[pidx];
            const float ig = photo_chw[img_n + pidx];
            const float ib = photo_chw[2u * img_n + pidx];

            const float inv_d = rsqrtf(dist2);
            const float wx = vx * inv_d;
            const float wy = vy * inv_d;
            const float wz = vz * inv_d;
            const float el_sin = wx * up_axis.x + wy * up_axis.y + wz * up_axis.z;
            const bool direct_clear_sky = (fg_bwd_mask == nullptr || fg_bwd_mask[pidx] == 0u);
            const bool is_open_sky = direct_clear_sky && (seal_depth != nullptr && seal_depth[pidx] < -1.5f);

            // Outcome A: above-horizon eroded OPEN_SKY ray where the pre-PPISP 3DGS render does not
            // beat the unsealed skysphere S(w) by more than 5% RMS (exposure-invariant comparison).
            if (el_sin > 0.04f && is_open_sky) {
                float basis[K];
                sky::eval_basis<Degree, float>(wx, wy, wz, basis);
                float sr = sky_channel<Degree>(shared_coeffs, basis, 0);
                float sg = sky_channel<Degree>(shared_coeffs, basis, 1);
                float sb = sky_channel<Degree>(shared_coeffs, basis, 2);
                if (has_res) {
                    const ResBilinearTap tap = compute_sky_res_tap(residual, wx, wy, wz);
                    if (tap.gate > 0.0f) {
                        sr = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 0), sr);
                        sg = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 1), sg);
                        sb = fmaf(tap.gate, eval_sky_res_channel(residual.res_rgb, tap, 2), sb);
                    }
                }
                sr = fmaxf(sr, 0.0f);
                sg = fmaxf(sg, 0.0f);
                sb = fmaxf(sb, 0.0f);
                const float e_sky = ((ir - sr) * (ir - sr) + (ig - sg) * (ig - sg) + (ib - sb) * (ib - sb)) / 3.0f;
                const float rr = raw_render_chw[pidx];
                const float rg = raw_render_chw[img_n + pidx];
                const float rb = raw_render_chw[2u * img_n + pidx];
                const float e_raw = ((ir - rr) * (ir - rr) + (ig - rg) * (ig - rg) + (ib - rb) * (ib - rb)) / 3.0f;
                constexpr float kSkyBeatMargin = 0.0025f; // 0.05^2 RMS
                if (e_sky - e_raw <= kSkyBeatMargin) {
                    vis_cnt[i] += 1u;
                    sky_cnt[i] += 1u;
                    return;
                }
            }

            // Outcome B: verified physical surface support (splat lies on the rendered opaque surface
            // AND the post-PPISP render photometrically matches the photo within 0.15 RMS).
            if (has_surface && fabsf(depth - rd) <= 0.25f * rd + 0.5f) {
                const float cr = corr_render_chw[pidx];
                const float cg = corr_render_chw[img_n + pidx];
                const float cb = corr_render_chw[2u * img_n + pidx];
                const float e_corr = ((ir - cr) * (ir - cr) + (ig - cg) * (ig - cg) + (ib - cb) * (ib - cb)) / 3.0f;
                constexpr float kSurfaceMatchMse = 0.0225f; // 0.15^2 RMS
                if (e_corr <= kSurfaceMatchMse) {
                    vis_cnt[i] += 1u;
                    fg_cnt[i] += 1u;
                }
            }
        }

        __global__ void __launch_bounds__(kThreads) suppress_sfm_sky_redundant_kernel(
            float* __restrict__ raw_opacities,
            const uint32_t* __restrict__ vis_cnt,
            const uint32_t* __restrict__ sky_cnt,
            const uint32_t* __restrict__ fg_cnt,
            const size_t num_splats,
            const int min_vis,
            const int min_sky_hits,
            const int min_sky_to_fg_ratio,
            uint32_t* __restrict__ out_killed_count,
            const bool* __restrict__ frozen_mask,
            const size_t frozen_n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (frozen_mask != nullptr && i < frozen_n && frozen_mask[i])
                return;
            if (raw_opacities[i] <= -4.6f)
                return;
            const int v = static_cast<int>(vis_cnt[i]);
            const int s = static_cast<int>(sky_cnt[i]);
            const int f = static_cast<int>(fg_cnt[i]);
            if (v < min_vis || s < min_sky_hits || s < min_sky_to_fg_ratio * f)
                return;
            raw_opacities[i] = -10.0f;
            if (out_killed_count != nullptr)
                atomicAdd(out_killed_count, 1u);
        }

        using ClassifySfmKernel = void (*)(const float*, BackgroundShCamera, SfmSkyPriorGrid, SkyResidualGrid,
                                           const float*, const uint8_t*, uint8_t*, uint8_t*);
        constexpr ClassifySfmKernel kClassifySfmKernels[] = {
            classify_sfm_sky_raw_kernel<0>, classify_sfm_sky_raw_kernel<1>,
            classify_sfm_sky_raw_kernel<2>, classify_sfm_sky_raw_kernel<3>};
        static_assert(sizeof(kClassifySfmKernels) / sizeof(kClassifySfmKernels[0]) == sky::kMaxDegree + 1);

        using SuppressSkyKernel = void (*)(const float*, const float*, float*, const uint32_t*, const uint32_t*,
                                           const uint32_t*, size_t, const float*, SkyResidualGrid, float3,
                                           int, float, float, uint32_t*);
        constexpr SuppressSkyKernel kSuppressSkyKernels[] = {
            suppress_sky_floaters_kernel<0>, suppress_sky_floaters_kernel<1>,
            suppress_sky_floaters_kernel<2>, suppress_sky_floaters_kernel<3>};
        static_assert(sizeof(kSuppressSkyKernels) / sizeof(kSuppressSkyKernels[0]) == sky::kMaxDegree + 1);

        using SfmEvidenceKernel = void (*)(const float*, const float*, size_t, BackgroundShCamera, const float*,
                                           SkyResidualGrid, const float*, const float*, const float*, const float*,
                                           const uint8_t*, const float*, const float*, const float*, const float*, float3,
                                           uint32_t*, uint32_t*, uint32_t*);
        constexpr SfmEvidenceKernel kSfmEvidenceKernels[] = {
            accumulate_sfm_sky_evidence_kernel<0>, accumulate_sfm_sky_evidence_kernel<1>,
            accumulate_sfm_sky_evidence_kernel<2>, accumulate_sfm_sky_evidence_kernel<3>};
        static_assert(sizeof(kSfmEvidenceKernels) / sizeof(kSfmEvidenceKernels[0]) == sky::kMaxDegree + 1);

    } // namespace

    void launch_background_sh_forward(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        float* out,
        cudaStream_t stream,
        const SkyResidualGrid* residual) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(out != nullptr, "sky output must not be null");
        LFS_ASSERT_MSG((mask.mask_f32 == nullptr && mask.mask_u8 == nullptr) || kept_background != nullptr,
                       "a masked sky needs the background of its kept pixels");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = blocks_for(camera, kMaxForwardBlocks);
        kForwardKernels[degree]<<<blocks, kThreads, 0, stream>>>(coeffs, camera, mask, kept_background, res, out);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.forward");
    }

    void launch_background_sh_backward(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* grad_image,
        const float* alpha,
        float* grad_coeffs,
        const bool allow_negative_recovery,
        cudaStream_t stream,
        const SkyResidualGrid* residual,
        float* grad_residual,
        float* residual_hits) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(grad_image != nullptr && alpha != nullptr, "sky backward needs the image gradient and alpha");
        LFS_ASSERT_MSG(grad_coeffs != nullptr, "sky coefficient gradient must not be null");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = blocks_for(camera, kMaxBackwardBlocks);
        kBackwardKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            coeffs, camera, mask, grad_image, alpha, grad_coeffs, allow_negative_recovery, res, grad_residual,
            residual_hits);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.backward");
    }

    void launch_background_sh_adam(
        float* state,
        float* grad,
        const float* c_init,
        const float* y_sphere,
        const int num_coeffs,
        const BackgroundShAdam& adam,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(state != nullptr && grad != nullptr, "sky Adam state and gradient must not be null");
        LFS_ASSERT_MSG(num_coeffs > 0 && num_coeffs <= sky::kMaxCoeffs, "sky coefficient count must be within 1..16");
        stream = resolve_stream(stream);
        background_sh_adam_kernel<<<1, 64, 0, stream>>>(state, grad, c_init, y_sphere, num_coeffs, adam);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.adam");
    }

    void launch_background_sh_res_adam(
        float* state,
        float* grad,
        float* hits,
        const int width,
        const int height,
        const SkyResidualAdam& adam,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(state != nullptr && grad != nullptr && hits != nullptr,
                       "sky residual Adam buffers must not be null");
        if (width <= 0 || height <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t n_tex = static_cast<size_t>(width) * static_cast<size_t>(height);
        const int blocks = static_cast<int>((n_tex + kThreads - 1) / kThreads);
        background_sh_res_tv_grad_kernel<<<blocks, kThreads, 0, stream>>>(state, grad, hits, width, height, adam);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.res_tv_grad");
        background_sh_res_adam_kernel<<<blocks, kThreads, 0, stream>>>(state, grad, hits, width, height, adam);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.res_adam");
    }

    void launch_bake_sky_residual(
        const SkyResidualGrid& residual,
        float* out_baked,
        cudaStream_t stream) {
        if (residual.res_rgb == nullptr || out_baked == nullptr || residual.width <= 0 || residual.height <= 0)
            return;
        stream = resolve_stream(stream);
        const size_t n_tex = static_cast<size_t>(residual.width) * static_cast<size_t>(residual.height);
        const int blocks = static_cast<int>((n_tex + kThreads - 1) / kThreads);
        bake_sky_residual_kernel<<<blocks, kThreads, 0, stream>>>(residual, out_baked);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.bake_residual");
    }

    namespace {
        // Completion acts on radiance, not SH coefficients. A constant sky is
        // therefore a fixed point even if the SH extrapolant is nonuniform.
        __device__ float3 sky_base(const SkyResidualGrid& grid, const float* coeffs, int degree, int x, int y) {
            const float az = (x + 0.5f) * (2 * kPiF / grid.width) - kPiF;
            const float el = y * (kPiF / (grid.height - 1)) - kHalfPiF;
            const float a = cosf(az) * cosf(el), b = sinf(az) * cosf(el), c = sinf(el);
            float dir[3], rgb[3];
            for (int j = 0; j < 3; ++j)
                dir[j] = a * grid.e1[j] + b * grid.e2[j] + c * grid.u[j];
            lfs::core::eval_skybox_sh_rgb_unclamped(coeffs, degree, dir[0], dir[1], dir[2], rgb);
            return make_float3(rgb[0], rgb[1], rgb[2]);
        }

        __device__ float4 blend(float4 a, float4 b, float t) {
            return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                               a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
        }

        __global__ void sphere_observations(SkyResidualGrid grid, const float* coeffs, int degree,
                                            const float* confidence, float4* observations) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= grid.width * grid.height)
                return;
            const int y = i / grid.width;
            const auto base = sky_base(grid, coeffs, degree, i % grid.width, y);
            const auto* r = grid.res_rgb + 3 * i;
            // Require repeated open observations. The solid angle of a cell
            // shrinks towards the poles, which must not dominate coarser levels.
            const float mass = sinf(kPiF * (y + 0.5f) / grid.height) * smoothstep_f(1.f, 8.f, confidence[i]);
            observations[i] = make_float4(base.x + r[0], base.y + r[1], base.z + r[2], mass);
        }

        __global__ void restrict_sphere(const float4* src, float4* dst, int w, int h) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= w * h)
                return;
            const int p = 2 * (i % w) + 4 * w * (i / w);
            float4 sum{};
            for (int j = 0; j < 4; ++j) {
                const float4 s = src[p + (j & 1) + (j >> 1) * 2 * w];
                sum.x += s.x * s.w;
                sum.y += s.y * s.w;
                sum.z += s.z * s.w;
                sum.w += s.w;
            }
            const float inv = 1.f / fmaxf(sum.w, 1.e-12f);
            dst[i] = make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * 0.25f);
        }

        __global__ void solve_sphere_level(const float4* observations, const float4* src, float4* dst,
                                           int w, int h, bool prolong) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= w * h)
                return;
            const int x = i % w, y = i / w;
            const float d = kPiF / h;
            const float cos_el = sinf(d * (y + 0.5f));
            float4 estimate;
            if (prolong) {
                const int pw = w / 2, ph = h / 2;
                const int l = x / 2, r = (l + ((x & 1) ? 1 : pw - 1)) % pw;
                const int a = y / 2, b = max(0, min(ph - 1, a + ((y & 1) ? 1 : -1)));
                estimate = blend(blend(src[a * pw + l], src[a * pw + r], 0.25f),
                                 blend(src[b * pw + l], src[b * pw + r], 0.25f), 0.25f);
                if (ph == 1)
                    estimate = blend(src[0], src[1], src[1].w / fmaxf(src[0].w + src[1].w, 1.e-12f));
            } else {
                // Finite-volume Laplace-Beltrami stencil. Take a longer
                // longitude step near the poles to keep angular lengths similar.
                const int dx = min(w / 2, __float2int_rn(1.f / cos_el));
                const float lon = 1.f / (cos_el * dx * dx);
                const float south = y ? sinf(y * d) : 0.f;
                const float north = y + 1 < h ? sinf((y + 1) * d) : 0.f;
                const float4 ew = blend(src[y * w + (x + w - dx) % w], src[y * w + (x + dx) % w], 0.5f);
                const float4 ns = blend(src[max(y - 1, 0) * w + x], src[min(y + 1, h - 1) * w + x], north / (south + north));
                estimate = blend(ew, ns, (south + north) / (south + north + 2 * lon));
                estimate = blend(src[i], estimate, 0.8f);
            }
            const auto sample = observations[i];
            // Screened diffusion. The data precision scales with the
            // observed solid angle. Stiffness scales inversely with squared
            // angular spacing, keeping smoothing independent of resolution.
            const float precision = fminf(sample.w / cos_el, 1.f);
            const float stiffness = (h / 64.f) * (h / 64.f);
            dst[i] = blend(estimate, sample, precision / (precision + stiffness));
        }

        // All azimuths at an end point of the latitude grid are the same ray.
        __global__ void collapse_poles(float4* field, int w, int h) {
            __shared__ float3 sums[256];
            const int t = threadIdx.x;
            const int row = blockIdx.x * (h - 1) * w;
            float3 s{};
            for (int x = t; x < w; x += blockDim.x) {
                const auto c = field[row + x];
                s.x += c.x;
                s.y += c.y;
                s.z += c.z;
            }
            sums[t] = s;
            __syncthreads();
            for (int step = blockDim.x / 2; step; step /= 2) {
                if (t < step) {
                    sums[t].x += sums[t + step].x;
                    sums[t].y += sums[t + step].y;
                    sums[t].z += sums[t + step].z;
                }
                __syncthreads();
            }
            for (int x = t; x < w; x += blockDim.x)
                field[row + x] = make_float4(sums[0].x / w, sums[0].y / w, sums[0].z / w, 1.f);
        }

        __global__ void sphere_to_residual(SkyResidualGrid grid, const float* coeffs, int degree,
                                           const float4* root, const float4* field, float* result) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= grid.width * grid.height)
                return;
            const auto base = sky_base(grid, coeffs, degree, i % grid.width, i / grid.width);
            const float scale = root[0].w + root[1].w > 0.f ? grid.strength : 0.f;
            result[3 * i] = scale * (field[i].x - base.x);
            result[3 * i + 1] = scale * (field[i].y - base.y);
            result[3 * i + 2] = scale * (field[i].z - base.z);
        }
    } // namespace

    void launch_complete_sphere(const SkyResidualGrid& grid, const float* coefficients, int degree,
                                const float* confidence, float* scratch, float* output, bool bake, cudaStream_t stream) {
        int w = grid.width, h = grid.height;
        LFS_ASSERT_MSG(w == 2 * h && h >= 2 && (h & (h - 1)) == 0, "invalid spherical grid dimensions");
        const int count = w * h;
        auto* level = reinterpret_cast<float4*>(scratch);
        auto* a = level + 2 * count;
        auto* b = a + count;
        sphere_observations<<<(count + 255) / 256, 256, 0, stream>>>(grid, coefficients, degree, confidence, level);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.observations");
        while (h > 1) {
            auto* parent = level + w * h;
            w /= 2;
            h /= 2;
            restrict_sphere<<<(w * h + 255) / 256, 256, 0, stream>>>(level, parent, w, h);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.restrict");
            level = parent;
        }
        // Start the solve at the weighted global mean even when only
        // one side of the longitude seam has been observed.
        const auto* root = level;
        while (h < grid.height) {
            w *= 2;
            h *= 2;
            level -= w * h;
            const int blocks = (w * h + 255) / 256;
            solve_sphere_level<<<blocks, 256, 0, stream>>>(level, h == 2 ? root : a, b, w, h, true);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.prolong");
            std::swap(a, b);
            for (int j = 0; j < (bake ? 48 : 6); ++j) {
                solve_sphere_level<<<blocks, 256, 0, stream>>>(level, a, b, w, h, false);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.relax");
                std::swap(a, b);
            }
            collapse_poles<<<2, 256, 0, stream>>>(a, w, h);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere.poles");
        }
        sphere_to_residual<<<(count + 255) / 256, 256, 0, stream>>>(grid, coefficients, degree, root, a, output);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.complete_sphere");
    }

    void launch_sfm_ray_labels(const BackgroundShCamera& camera, float3 up, const float* points,
                               int count, bool enclosed, float* scratch, const float* photo,
                               uint8_t* raw, uint8_t* clear, uint8_t* seal, uint8_t* blocked,
                               float* labels, cudaStream_t stream, bool refine,
                               const float* sh_coeffs, int sh_degree, const SfmSkyPriorGrid* prior,
                               const SfmSupportGeometry* geom, const uint8_t* valid) {
        const int w = camera.width, h = camera.height;
        const int cols = (w + kSupportPatch - 1) / kSupportPatch, rows = (h + kSupportPatch - 1) / kSupportPatch;
        if (enclosed) {
            LFS_CUDA_CHECK(cudaMemsetAsync(raw, 255, w * h, stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(clear, 0, w * h, stream));
        } else if (geom != nullptr && geom->sup_count != nullptr && geom->sup_zmin_bits != nullptr &&
                   geom->edge_hits != nullptr && geom->cell_flags != nullptr && geom->patch_dome != nullptr &&
                   geom->gain_hist != nullptr && geom->photo_gain != nullptr && geom->flood_links != nullptr &&
                   geom->flood_a != nullptr && geom->flood_b != nullptr &&
                   geom->sup_scale >= 1 && geom->scols > 0 && geom->srows > 0) {
            auto* patch_info = reinterpret_cast<float4*>(scratch);
            auto* seeds = patch_info + cols * rows;
            auto* nearby = seeds + cols * rows;
            const int scols_ex = geom->scols + 2 * geom->off_x;
            const int srows_ex = geom->srows + 2 * geom->off_y;
            const size_t ex_cells = static_cast<size_t>(scols_ex) * static_cast<size_t>(srows_ex);
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->sup_count, 0, ex_cells * sizeof(uint32_t), stream));
            // Fill sup_zmin_bits with +inf bit pattern (0x7f800000 -> byte-wise memset isn't uniform,
            // so fill with 0x7f which gives ~3.39e38, strictly greater than any valid finite depth!).
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->sup_zmin_bits, 0x7f, ex_cells * sizeof(uint32_t), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->edge_hits, 0, static_cast<size_t>(2 * geom->scols) * sizeof(uint32_t), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(geom->gain_hist, 0, 128u * sizeof(uint32_t), stream));
            // The landscape counts borrow the head of scratch: scols <= cols and srows <= rows, and patch_info
            // is first written by candidate_patches_and_gain_kernel, after the finite field read them.
            const int scells = geom->scols * geom->srows;
            float* landscape_hits = scratch;
            LFS_CUDA_CHECK(cudaMemsetAsync(landscape_hits, 0, static_cast<size_t>(scells) * sizeof(float), stream));
            if (count > 0 && points != nullptr) {
                project_support_field_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
                    camera, up, points, count, kSupportPatch * geom->sup_scale,
                    geom->scols, geom->srows, geom->off_x, geom->off_y, geom->max_finite_depth,
                    geom->sup_count, geom->sup_zmin_bits, geom->edge_hits, landscape_hits);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.project_field");
            }
            compute_finite_field_kernel<<<(scells + 255) / 256, 256, 0, stream>>>(
                camera, up, kSupportPatch * geom->sup_scale,
                geom->scols, geom->srows, geom->off_x, geom->off_y, geom->max_finite_depth,
                geom->sup_count, geom->sup_zmin_bits, geom->edge_hits, landscape_hits, geom->cell_flags,
                geom->cell_plane_z);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.finite_field");

            const SfmSkyPriorGrid prior_val = prior ? *prior : SfmSkyPriorGrid{};
            const bool has_sh = (sh_coeffs != nullptr && sh_degree >= 0 && sh_degree <= sky::kMaxDegree);
            const bool has_prior = (prior_val.p_sky != nullptr && prior_val.az_bins > 0 && prior_val.el_bins > 0);
            candidate_patches_and_gain_kernel<<<dim3(cols, rows), kSupportPatch * kSupportPatch, 0, stream>>>(
                camera, up, geom->cell_flags, geom->sup_scale, geom->scols, geom->srows,
                photo, valid, patch_info, geom->patch_dome, geom->gain_hist, sh_coeffs, sh_degree, prior_val);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.candidates");

            compute_photo_gain_kernel<<<1, 64, 0, stream>>>(geom->gain_hist, geom->photo_gain);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.photo_gain");

            const bool has_mv_thumbs = (geom->cell_plane_z != nullptr && geom->mv_thumbs.cams != nullptr &&
                                        geom->mv_thumbs.rgb != nullptr && geom->mv_thumbs.count >= 3);
            if (has_mv_thumbs) {
                LFS_ASSERT_MSG(geom->mv_thumbs.count <= kMaxSfmThumbCount,
                               "SfM multiview thumbnail bank exceeds kMaxSfmThumbCount");
                verify_finite_apertures_kernel<<<(scells + 255) / 256, 256, 0, stream>>>(
                    camera, kSupportPatch * geom->sup_scale, geom->sup_scale, cols, rows,
                    geom->scols, geom->srows,
                    patch_info, geom->cell_plane_z, geom->mv_thumbs, geom->cell_flags);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.verify_apertures");
            }

            mark_anchors_and_links_kernel<<<(cols * rows + 255) / 256, 256, 0, stream>>>(
                patch_info, geom->patch_dome, valid, geom->cell_flags, geom->photo_gain,
                cols, rows, geom->sup_scale, geom->scols, geom->srows, has_sh, has_prior,
                geom->flood_links, geom->flood_a, geom->flood_b);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.anchors");

            const int max_flood_iters = std::max(2, std::min(cols + rows, 512) & ~1);
            flood_open_sky_kernel<<<1, 1024, 0, stream>>>(
                geom->flood_links, patch_info, geom->flood_a, geom->flood_b, seeds,
                cols, rows, max_flood_iters);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.flood");

            extend_seeds<<<(cols * rows + 255) / 256, 256, 0, stream>>>(
                seeds, nearby, cols, rows, std::max(4, std::min(cols, rows) / 3));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.extend");

            label_rays<<<(w * h + 255) / 256, 256, 0, stream>>>(
                camera, up, nullptr, photo, seeds, nearby, cols, rows, raw, clear, refine,
                geom->cell_flags, geom->sup_scale, geom->scols, geom->srows, geom->photo_gain, valid);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.label");
        } else {
            auto* seeds = reinterpret_cast<float4*>(scratch);
            auto* nearby = seeds + cols * rows;
            auto* hits = scratch + 8 * cols * rows;
            LFS_CUDA_CHECK(cudaMemsetAsync(hits, 0, cols * rows * sizeof(float), stream));
            project_support<<<(count + 255) / 256, 256, 0, stream>>>(camera, points, count, cols, hits);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.project");
            const SfmSkyPriorGrid prior_val = prior ? *prior : SfmSkyPriorGrid{};
            infinity_seeds<<<dim3(cols, rows), kSupportPatch * kSupportPatch, 0, stream>>>(
                camera, up, hits, photo, valid, seeds, sh_coeffs, sh_degree, prior_val);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.seeds");
            consensus_seeds<<<(cols * rows + 255) / 256, 256, 0, stream>>>(seeds, nearby, cols, rows);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.consensus");
            std::swap(seeds, nearby);
            extend_seeds<<<(cols * rows + 255) / 256, 256, 0, stream>>>(
                seeds, nearby, cols, rows, std::max(4, std::min(cols, rows) / 3));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.extend");
            label_rays<<<(w * h + 255) / 256, 256, 0, stream>>>(
                camera, up, hits, photo, seeds, nearby, cols, rows, raw, clear, refine,
                nullptr, 1, 0, 0, nullptr, valid);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.label");
        }
        finalize_sfm_sky_masks_kernel<<<blocks_for(camera, kMaxForwardBlocks), kThreads, 0, stream>>>(
            raw, clear, valid, seal, blocked, labels, w, h, true);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels");
    }

    void launch_sfm_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                  float* alpha_grad, float* error, int pixels, float repeat, cudaStream_t stream,
                                  const float* support, float carve_weight) {
        route_ray_gradients<<<(pixels + 255) / 256, 256, 0, stream>>>(
            labels, alpha, rgb_grad, alpha_grad, error, pixels, repeat, support, carve_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_gradients");
    }

    void launch_build_sfm_sky_masks(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const SfmSkyPriorGrid& prior,
        const float* photo_chw,
        uint8_t* raw_scratch,
        uint8_t* clear_scratch,
        uint8_t* fg_seal_out,
        uint8_t* fg_bwd_out,
        float* seal_depth_out,
        cudaStream_t stream,
        const SkyResidualGrid* residual,
        const uint8_t* valid) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(prior.p_sky != nullptr && prior.rgb_sky != nullptr && prior.az_bins > 0 && prior.el_bins > 0,
                       "SfM sky prior grid must not be null or empty");
        LFS_ASSERT_MSG(photo_chw != nullptr && raw_scratch != nullptr && clear_scratch != nullptr &&
                           fg_seal_out != nullptr && fg_bwd_out != nullptr && seal_depth_out != nullptr,
                       "SfM sky mask buffers must not be null");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = blocks_for(camera, kMaxForwardBlocks);
        kClassifySfmKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            coeffs, camera, prior, res, photo_chw, valid, raw_scratch, clear_scratch);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_classify");
        const int col_blocks = (camera.width + kThreads - 1) / kThreads;
        seal_below_mountains_column_kernel<<<col_blocks, kThreads, 0, stream>>>(
            camera, prior, valid, raw_scratch, clear_scratch);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_seal_valley");
        finalize_sfm_sky_masks_kernel<<<blocks, kThreads, 0, stream>>>(
            raw_scratch, clear_scratch, valid, fg_seal_out, fg_bwd_out, seal_depth_out,
            camera.width, camera.height, false);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_finalize");
    }

    void launch_accumulate_sky_floater_votes(
        const float* means,
        const float* raw_opacities,
        const uint8_t* zone_flags,
        const int zone_flags_n,
        const bool* core_mask,
        const int core_mask_n,
        const size_t num_splats,
        const BackgroundShCamera& camera,
        const float* seal_depth,
        const uint8_t* fg_bwd,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center,
        const float cap_center[3],
        const float min_cap_radius,
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream) {
        if (num_splats == 0 || (camera.model != sky::kModelPinhole && !camera.calibrated) ||
            means == nullptr || raw_opacities == nullptr ||
            seal_depth == nullptr || fg_bwd == nullptr || cam_center == nullptr || vis_cnt == nullptr ||
            sky_cnt == nullptr || fg_cnt == nullptr)
            return;
        stream = resolve_stream(stream);
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        accumulate_sky_floater_votes_kernel<<<blocks, kThreads, 0, stream>>>(
            means, raw_opacities, zone_flags, zone_flags_n, core_mask, core_mask_n, num_splats, camera, seal_depth,
            fg_bwd, rendered_alpha, rendered_depth, cam_center,
            make_float3(cap_center[0], cap_center[1], cap_center[2]), min_cap_radius * min_cap_radius,
            make_float3(up_axis[0], up_axis[1], up_axis[2]), vis_cnt, sky_cnt, fg_cnt);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sky_floater_votes");
    }

    void launch_suppress_sky_floaters(
        const float* means,
        const float* sh0,
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        const size_t num_splats,
        const float* coeffs,
        const int degree,
        const SkyResidualGrid* residual,
        const float cap_center[3],
        const int min_vis,
        const float min_sky_ratio,
        const float far_uncond_radius,
        uint32_t* out_killed_count,
        cudaStream_t stream) {
        if (num_splats == 0 || means == nullptr || sh0 == nullptr || raw_opacities == nullptr ||
            vis_cnt == nullptr || sky_cnt == nullptr || fg_cnt == nullptr || coeffs == nullptr)
            return;
        LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        const float far_r2 = (far_uncond_radius > 0.0f) ? (far_uncond_radius * far_uncond_radius) : 0.0f;
        kSuppressSkyKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            means, sh0, raw_opacities, vis_cnt, sky_cnt, fg_cnt, num_splats, coeffs, res,
            make_float3(cap_center[0], cap_center[1], cap_center[2]), min_vis, min_sky_ratio, far_r2,
            out_killed_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.suppress_sky_floaters");
    }

    void launch_accumulate_sfm_sky_evidence(
        const float* means,
        const float* raw_opacities,
        const size_t num_splats,
        const BackgroundShCamera& camera,
        const float* coeffs,
        const int degree,
        const SkyResidualGrid* residual,
        const float* raw_render_chw,
        const float* corr_render_chw,
        const float* photo_chw,
        const float* seal_depth,
        const uint8_t* fg_bwd_mask,
        const float* valid_mask,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center,
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream) {
        if (num_splats == 0 || (camera.model != sky::kModelPinhole && !camera.calibrated) ||
            means == nullptr || raw_opacities == nullptr ||
            coeffs == nullptr || raw_render_chw == nullptr || corr_render_chw == nullptr || photo_chw == nullptr ||
            cam_center == nullptr || rendered_alpha == nullptr || rendered_depth == nullptr ||
            vis_cnt == nullptr || sky_cnt == nullptr || fg_cnt == nullptr)
            return;
        LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
        stream = resolve_stream(stream);
        const SkyResidualGrid res = residual ? *residual : SkyResidualGrid{};
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        kSfmEvidenceKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            means, raw_opacities, num_splats, camera, coeffs, res, raw_render_chw, corr_render_chw, photo_chw,
            seal_depth, fg_bwd_mask, valid_mask, rendered_alpha, rendered_depth, cam_center,
            make_float3(up_axis[0], up_axis[1], up_axis[2]), vis_cnt, sky_cnt, fg_cnt);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_evidence");
    }

    void launch_suppress_sfm_sky_redundant(
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        const size_t num_splats,
        const int min_vis,
        const int min_sky_hits,
        const int min_sky_to_fg_ratio,
        uint32_t* out_killed_count,
        cudaStream_t stream,
        const bool* frozen_mask,
        const size_t frozen_n) {
        if (num_splats == 0 || raw_opacities == nullptr || vis_cnt == nullptr || sky_cnt == nullptr ||
            fg_cnt == nullptr)
            return;
        stream = resolve_stream(stream);
        const int blocks = static_cast<int>((num_splats + kThreads - 1) / kThreads);
        suppress_sfm_sky_redundant_kernel<<<blocks, kThreads, 0, stream>>>(
            raw_opacities, vis_cnt, sky_cnt, fg_cnt, num_splats, min_vis, min_sky_hits, min_sky_to_fg_ratio,
            out_killed_count, frozen_mask, frozen_n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.suppress_sfm_sky_redundant");
    }

} // namespace lfs::training::kernels
