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

        // Unit world direction of the ray through pixel idx and the basis there.
        template <int Degree>
        __device__ __forceinline__ void pixel_dir_and_basis(
            const BackgroundShCamera& camera,
            const float* w2c,
            const size_t idx,
            float* out_dir,
            float* basis) {
            const size_t w = static_cast<size_t>(camera.width);
            const int x = static_cast<int>(idx % w);
            const int y = static_cast<int>(idx / w);
            float cam[3];
            sky::camera_ray<float>(camera.model, x, y, camera.width, camera.height,
                                   camera.fx, camera.fy, camera.cx, camera.cy, cam);
            float world[3];
            sky::world_direction<float>(w2c, cam, world);
            const float inv = rsqrtf(fmaxf(world[0] * world[0] + world[1] * world[1] + world[2] * world[2], 1e-20f));
            out_dir[0] = world[0] * inv;
            out_dir[1] = world[1] * inv;
            out_dir[2] = world[2] * inv;
            sky::eval_basis<Degree, float>(out_dir[0], out_dir[1], out_dir[2], basis);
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
                pixel_dir_and_basis<Degree>(camera, shared_w2c, idx, dir, basis);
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
                sky::camera_ray<float>(camera.model, x, y, W, H, camera.fx, camera.fy, camera.cx, camera.cy, cam);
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
                    const float dxr = 0.5f * (photo_chw[ir] - photo_chw[il]);
                    const float dxg = 0.5f * (photo_chw[n + ir] - photo_chw[n + il]);
                    const float dxb = 0.5f * (photo_chw[2 * n + ir] - photo_chw[2 * n + il]);
                    const size_t iu = static_cast<size_t>(ym) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const size_t id = static_cast<size_t>(yp) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const float dyr = 0.5f * (photo_chw[id] - photo_chw[iu]);
                    const float dyg = 0.5f * (photo_chw[n + id] - photo_chw[n + iu]);
                    const float dyb = 0.5f * (photo_chw[2 * n + id] - photo_chw[2 * n + iu]);
                    max_grad_sq = (dxr * dxr + dxg * dxg + dxb * dxb + dyr * dyr + dyg * dyg + dyb * dyb) / 3.0f;
                }
                if (x >= 2 && x + 2 < W && y >= 2 && y + 2 < H) {
                    const size_t il2 = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x - 2);
                    const size_t ir2 = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x + 2);
                    const float dr2 = 0.5f * (photo_chw[ir2] - photo_chw[il2]);
                    const float dg2 = 0.5f * (photo_chw[n + ir2] - photo_chw[n + il2]);
                    const float db2 = 0.5f * (photo_chw[2 * n + ir2] - photo_chw[2 * n + il2]);
                    const size_t iu2 = static_cast<size_t>(y - 2) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const size_t id2 = static_cast<size_t>(y + 2) * static_cast<size_t>(W) + static_cast<size_t>(x);
                    const float vr2 = 0.5f * (photo_chw[id2] - photo_chw[iu2]);
                    const float vg2 = 0.5f * (photo_chw[n + id2] - photo_chw[n + iu2]);
                    const float vb2 = 0.5f * (photo_chw[2 * n + id2] - photo_chw[2 * n + iu2]);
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

            auto ray_elev = [&](const int py) -> float {
                float cam[3];
                sky::camera_ray<float>(camera.model, x, py, W, H, camera.fx, camera.fy, camera.cx, camera.cy, cam);
                float w[3];
                sky::world_direction<float>(shared_w2c, cam, w);
                const float inv_n = rsqrtf(fmaxf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2], 1e-20f));
                return (w[0] * prior.u[0] + w[1] * prior.u[1] + w[2] * prior.u[2]) * inv_n;
            };

            const bool top_down = (ray_elev(0) >= ray_elev(H - 1));
            const int y_start = top_down ? 0 : (H - 1);
            const int y_step = top_down ? 1 : -1;

            int consec_fg = 0;
            bool below_thick_fg = false;
            for (int step = 0; step < H; ++step) {
                const int y = y_start + step * y_step;
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
                const uint8_t st = raw_state[idx];
                if (st == 255u) {
                    if (++consec_fg >= 16)
                        below_thick_fg = true;
                } else {
                    consec_fg = 0;
                    if (below_thick_fg && ray_elev(y) < 0.08f) {
                        raw_state[idx] = 255u;
                        clear_sky[idx] = 0u;
                    }
                }
            }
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
                                       const float* photo, float4* seeds,
                                       const float* sh_coeffs, int sh_degree, SfmSkyPriorGrid prior) {
            constexpr int side = kSupportPatch;
            const int bx = blockIdx.x, by = blockIdx.y, t = threadIdx.x;
            const int cell = by * gridDim.x + bx;
            const int x = bx * side + t % side, y = by * side + t / side;
            const int n = cam.width * cam.height, i = y * cam.width + x;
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
            if (x < cam.width && y < cam.height) {
                const float r = photo[i], g = photo[i + n], b = photo[i + 2 * n];
                a = make_float4(r, g, b, r * r + g * g + b * b);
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
                const int size = min(side, cam.width - bx * side) * min(side, cam.height - by * side);
                const float inv = 1.f / size;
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
        __device__ float crossing_alpha(const float* photo, int n, int i, int stride, float value, float background) {
            float lo = value, hi = value;
            int dark = 0, light = 0;
            static_assert(Radius <= 15);
            for (int j = -Radius; j <= Radius; ++j) {
                const int p = i + j * stride;
                const float v = photo[p] + photo[p + n] + photo[p + 2 * n];
                lo = fminf(lo, v);
                hi = fmaxf(hi, v);
                dark |= (v < 0.55f * background) << (j + Radius);
                light |= (v > 0.82f * background) << (j + Radius);
            }
            // At least two distinct dark runs separated by a light interval.
            if (!dark || !light || hi > 1.2f * background)
                return -1.f;
            const int first = __ffs(dark) - 1, last = 31 - __clz(dark);
            if (!(light & (((1 << last) - 1) & ~((1 << first) - 1))))
                return -1.f;
            return (hi - value) / (hi - lo);
        }

        // Local color propagation informs neutral uncertainty near boundaries.
        // Only directly observed, zero-support consensus patches may emit clear sky,
        // and gap carving is restricted to zero-support rays above the horizon.
        __global__ void label_rays(BackgroundShCamera cam, float3 up, const float* hits, const float* photo,
                                   const float4* seeds, const float4* nearby, int cols, int rows, uint8_t* raw,
                                   uint8_t* clear, bool refine) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            const int w = cam.width, h = cam.height, n = w * h;
            if (i >= n)
                return;
            const int x = i % w, y = i / w, bx = x / kSupportPatch, by = y / kSupportPatch;
            const int cell = by * cols + bx;
            const bool has_sfm_support = hits != nullptr && hits[cell] > 0.f;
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
            if (sky.w > 0.f && x >= 6 && y >= 6 && x + 6 < w && y + 6 < h) {
                const float background = sky.x + sky.y + sky.z;
                const float value = r + g + b;
                float coverage = crossing_alpha<6>(photo, n, i, 1, value, background);
                if (coverage < 0.f)
                    coverage = crossing_alpha<6>(photo, n, i, w, value, background);
                // Once initial visibility has been fitted, also check
                // intervals as wide as a support patch. Missing the second
                // transition at the fine scale is not evidence of a surface.
                if (refine && coverage < 0.f && distance(sky) < 0.04f &&
                    x >= 15 && y >= 15 && x + 15 < w && y + 15 < h) {
                    coverage = crossing_alpha<15>(photo, n, i, 1, value, background);
                    if (coverage < 0.f)
                        coverage = crossing_alpha<15>(photo, n, i, w, value, background);
                }
                if (coverage >= 0.f) {
                    // Only an above-horizon, zero-support near-background peak backed by local
                    // consensus seeds (never wide propagated nearby seeds alone) may request a gap.
                    // Pixels with local SfM support or below-horizon rays stay neutral (128).
                    const bool gap = !has_sfm_support && above_horizon && coverage < 0.2f && cost < 0.04f;
                    raw[i] = gap ? 64 : (coverage > 0.8f ? 192 : 128);
                    clear[i] = 0;
                    return;
                }
            }
            float contrast = 0.f;
            if (cost < 0.01f) {
                for (int c = 0; c < 3; ++c) {
                    const auto* channel = photo + c * n;
                    const float dx = channel[y * w + min(w - 1, x + 1)] - channel[y * w + max(0, x - 1)];
                    const float dy = channel[min(h - 1, y + 1) * w + x] - channel[max(0, y - 1) * w + x];
                    contrast += dx * dx + dy * dy;
                }
            }
            const bool low_contrast = contrast < 0.004f * (r * r + g * g + b * b);
            const bool low_contrast_match = cost < 0.01f && low_contrast;
            const bool direct_sky_seed = (seeds[cell].w > 0.f) && !has_sfm_support;
            const bool open = direct_sky_seed && above_horizon && direct_cost < 0.01f && low_contrast;
            // Propagated matches and supported patches never emit destructive open-sky labels.
            const bool uncertain = (!open && low_contrast_match) || cost < 0.0225f ||
                                   (refine && distance(sky) < 0.0225f);
            raw[i] = open ? 0 : (uncertain ? 128 : 255);
            clear[i] = open ? 2 : 0;
        }

        __global__ void route_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                            float* alpha_grad, float* error, int n, float repeat, const float* support) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float weight = support ? support[i] : 1.f;
            if (!(weight > 0))
                return;
            // Penalize coverage defects in optical depth. At a silhouette
            // use both the color and occupancy residual for adaptive sampling.
            const float a = alpha[i];
            const bool mixed = labels[i] == -1.25f || labels[i] == -0.25f;
            if (mixed) {
                const float gap = labels[i] == -0.25f ? 1.f : 0.f;
                const float defect = gap > 0.f ? a : 1.f - a;
                if (defect > 0.05f)
                    alpha_grad[i] += weight * (2.f * gap - 1.f) / (n * fmaxf(1.f - defect, 0.05f));
                // Preserve the photometric edge derivative on both sides.
                // A gap should not attract new finite samples.
                if (error)
                    error[i] = (1.f - gap * repeat) * (error[i] + weight * 4.f * defect);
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
            // The atmosphere and camera have already received their photometric
            // derivatives. Only optical thickness -log(1-A) belongs to the scene.
            rgb_grad[i] = rgb_grad[n + i] = rgb_grad[2 * n + i] = 0.f;
            alpha_grad[i] += weight / (n * fmaxf(1.f - alpha[i], 0.01f));
            if (error)
                error[i] = 0.f;
        }

        __global__ void __launch_bounds__(kThreads) finalize_sfm_sky_masks_kernel(
            const uint8_t* __restrict__ raw_state,
            const uint8_t* __restrict__ clear_sky,
            uint8_t* __restrict__ fg_seal_out,
            uint8_t* __restrict__ fg_bwd_out,
            float* __restrict__ seal_depth_out,
            const int W,
            const int H,
            const bool supervise_edges) {
            const size_t n = static_cast<size_t>(W) * static_cast<size_t>(H);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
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
                        const uint8_t v = raw_state[row + static_cast<size_t>(nx)];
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
                    for (int ny = max(0, y - 1); ny <= min(H - 1, y + 1); ++ny)
                        for (int nx = max(0, x - 1); nx <= min(W - 1, x + 1); ++nx)
                            interior &= raw_state[ny * W + nx] == 255u;
                }
                if (supervise_edges)
                    fg_bwd_out[idx] = 255u;
                if (interior) {
                    seal_depth_out[idx] = supervise_edges && !fg_eroded ? -1.25f : -1.f;
                } else if (!any_non_sky && (supervise_edges ? clear_sky[idx] == 2u : clear_sky[idx] != 0u)) {
                    const uint8_t min_clear = supervise_edges ? 2u : 1u;
                    bool clear_eroded = true;
                    const int cy0 = max(0, y - 3);
                    const int cy1 = min(H - 1, y + 3);
                    const int cx0 = max(0, x - 3);
                    const int cx1 = min(W - 1, x + 3);
                    for (int ny = cy0; ny <= cy1 && clear_eroded; ++ny) {
                        const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(W);
                        for (int nx = cx0; nx <= cx1; ++nx) {
                            if (clear_sky[row + static_cast<size_t>(nx)] < min_clear) {
                                clear_eroded = false;
                                break;
                            }
                        }
                    }
                    seal_depth_out[idx] = clear_eroded ? -2.0f : 0.0f;
                    if (supervise_edges && clear_eroded)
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
            if (!(cz_cam > 0.5f))
                return;

            const float inv_z = 1.0f / cz_cam;
            const int px = static_cast<int>(floorf(camera.fx * cx_cam * inv_z + camera.cx));
            const int py = static_cast<int>(floorf(camera.fy * cy_cam * inv_z + camera.cy));
            if (px < 2 || px >= camera.width - 2 || py < 2 || py >= camera.height - 2)
                return;

            const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(camera.width) + static_cast<size_t>(px);
            if (rendered_alpha != nullptr && rendered_depth != nullptr) {
                const float ra = rendered_alpha[pidx];
                if (ra > 0.50f) {
                    const float rd = rendered_depth[pidx] / ra;
                    if (isfinite(rd) && rd > 0.1f && cz_cam > 1.35f * rd + 0.5f)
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
            if (!(cz_cam > 0.5f))
                return;

            const float inv_z = 1.0f / cz_cam;
            const int px = static_cast<int>(floorf(camera.fx * cx_cam * inv_z + camera.cx));
            const int py = static_cast<int>(floorf(camera.fy * cy_cam * inv_z + camera.cy));
            if (px < 2 || px >= camera.width - 2 || py < 2 || py >= camera.height - 2)
                return;

            const size_t img_n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(camera.width) + static_cast<size_t>(px);
            if (valid_mask != nullptr && valid_mask[pidx] <= 0.0f)
                return; // masked-out / ignored pixel: abstain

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
                if (cz_cam > 1.25f * d + 0.5f)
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
            if (has_surface && fabsf(cz_cam - rd) <= 0.25f * rd + 0.5f) {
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
                                           const float*, uint8_t*, uint8_t*);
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
                               const float* sh_coeffs, int sh_degree, const SfmSkyPriorGrid* prior) {
        const int w = camera.width, h = camera.height;
        const int cols = (w + kSupportPatch - 1) / kSupportPatch, rows = (h + kSupportPatch - 1) / kSupportPatch;
        if (enclosed) {
            LFS_CUDA_CHECK(cudaMemsetAsync(raw, 255, w * h, stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(clear, 0, w * h, stream));
        } else {
            auto* seeds = reinterpret_cast<float4*>(scratch);
            auto* nearby = seeds + cols * rows;
            auto* hits = scratch + 8 * cols * rows;
            LFS_CUDA_CHECK(cudaMemsetAsync(hits, 0, cols * rows * sizeof(float), stream));
            project_support<<<(count + 255) / 256, 256, 0, stream>>>(camera, points, count, cols, hits);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.project");
            const SfmSkyPriorGrid prior_val = prior ? *prior : SfmSkyPriorGrid{};
            infinity_seeds<<<dim3(cols, rows), kSupportPatch * kSupportPatch, 0, stream>>>(
                camera, up, hits, photo, seeds, sh_coeffs, sh_degree, prior_val);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.seeds");
            consensus_seeds<<<(cols * rows + 255) / 256, 256, 0, stream>>>(seeds, nearby, cols, rows);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.consensus");
            std::swap(seeds, nearby);
            extend_seeds<<<(cols * rows + 255) / 256, 256, 0, stream>>>(
                seeds, nearby, cols, rows, std::max(4, std::min(cols, rows) / 3));
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.extend");
            label_rays<<<(w * h + 255) / 256, 256, 0, stream>>>(
                camera, up, hits, photo, seeds, nearby, cols, rows, raw, clear, refine);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels.label");
        }
        finalize_sfm_sky_masks_kernel<<<blocks_for(camera, kMaxForwardBlocks), kThreads, 0, stream>>>(
            raw, clear, seal, blocked, labels, w, h, true);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.sfm_ray_labels");
    }

    void launch_sfm_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                  float* alpha_grad, float* error, int pixels, float repeat, cudaStream_t stream, const float* support) {
        route_ray_gradients<<<(pixels + 255) / 256, 256, 0, stream>>>(
            labels, alpha, rgb_grad, alpha_grad, error, pixels, repeat, support);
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
        const SkyResidualGrid* residual) {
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
            coeffs, camera, prior, res, photo_chw, raw_scratch, clear_scratch);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_classify");
        const int col_blocks = (camera.width + kThreads - 1) / kThreads;
        seal_below_mountains_column_kernel<<<col_blocks, kThreads, 0, stream>>>(
            camera, prior, raw_scratch, clear_scratch);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.sfm_sky_seal_valley");
        finalize_sfm_sky_masks_kernel<<<blocks, kThreads, 0, stream>>>(
            raw_scratch, clear_scratch, fg_seal_out, fg_bwd_out, seal_depth_out, camera.width, camera.height, false);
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
        if (num_splats == 0 || camera.model != sky::kModelPinhole || means == nullptr || raw_opacities == nullptr ||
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
        if (num_splats == 0 || camera.model != sky::kModelPinhole || means == nullptr || raw_opacities == nullptr ||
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
