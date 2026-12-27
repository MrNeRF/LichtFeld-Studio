/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "cuda/klt_se2.cuh"

#include <algorithm>
#include <cmath>
#include <core/tensor/internal/memory_pool.hpp>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace lfs::slam::cuda {

    namespace {

        void checkCuda(cudaError_t err, const char* what) {
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("KLT CUDA error (") + what + "): " + cudaGetErrorString(err));
            }
        }

        void logCudaCleanup(cudaError_t err, const char* what) noexcept {
            if (err != cudaSuccess && err != cudaErrorCudartUnloading) {
                std::fprintf(stderr, "KLT CUDA cleanup warning (%s): %s\n", what, cudaGetErrorString(err));
            }
        }

        // 48-point 8-fold symmetric circular disk pattern (1 <= x^2 + y^2 <= 16, radius 4 px).
        // Exact multiple of 16 so every lane of a 16-thread half-warp executes 3 unrolled samples
        // with zero idle tail lanes and zero rotational bias.
        constexpr int kPatternSize = 48;
        constexpr int kSamplesPerLane = 3; // 48 / 16

        __constant__ float2 kPattern48[kPatternSize] = {
            // y = -4
            {0.0f, -4.0f},
            // y = -3
            {-2.0f, -3.0f},
            {-1.0f, -3.0f},
            {0.0f, -3.0f},
            {1.0f, -3.0f},
            {2.0f, -3.0f},
            // y = -2
            {-3.0f, -2.0f},
            {-2.0f, -2.0f},
            {-1.0f, -2.0f},
            {0.0f, -2.0f},
            {1.0f, -2.0f},
            {2.0f, -2.0f},
            {3.0f, -2.0f},
            // y = -1
            {-3.0f, -1.0f},
            {-2.0f, -1.0f},
            {-1.0f, -1.0f},
            {0.0f, -1.0f},
            {1.0f, -1.0f},
            {2.0f, -1.0f},
            {3.0f, -1.0f},
            // y = 0 (excluding center (0,0) which has zero rotational leverage)
            {-4.0f, 0.0f},
            {-3.0f, 0.0f},
            {-2.0f, 0.0f},
            {-1.0f, 0.0f},
            {1.0f, 0.0f},
            {2.0f, 0.0f},
            {3.0f, 0.0f},
            {4.0f, 0.0f},
            // y = +1
            {-3.0f, 1.0f},
            {-2.0f, 1.0f},
            {-1.0f, 1.0f},
            {0.0f, 1.0f},
            {1.0f, 1.0f},
            {2.0f, 1.0f},
            {3.0f, 1.0f},
            // y = +2
            {-3.0f, 2.0f},
            {-2.0f, 2.0f},
            {-1.0f, 2.0f},
            {0.0f, 2.0f},
            {1.0f, 2.0f},
            {2.0f, 2.0f},
            {3.0f, 2.0f},
            // y = +3
            {-2.0f, 3.0f},
            {-1.0f, 3.0f},
            {0.0f, 3.0f},
            {1.0f, 3.0f},
            {2.0f, 3.0f},
            // y = +4
            {0.0f, 4.0f},
        };

        struct PyrLevelView {
            const uint8_t* ptr = nullptr;
            int w = 0;
            int h = 0;
        };

        struct PyrView {
            PyrLevelView lvl[GrayPyramidU8::kLevels];
        };

        __global__ void rgbHwcToGrayU8Kernel(const uint8_t* __restrict__ rgb,
                                             uint8_t* __restrict__ gray,
                                             const int width,
                                             const int height) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x;
            const int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= width || y >= height)
                return;
            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            const size_t rgb_idx = idx * 3u;
            const int r = rgb[rgb_idx + 0u];
            const int g = rgb[rgb_idx + 1u];
            const int b = rgb[rgb_idx + 2u];
            gray[idx] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
        }

        // Anti-aliased 4x4 separable [1, 3, 3, 1]/8 downsample centered at (2x + 0.5, 2y + 0.5),
        // matching exact 2x2 center alignment p_{L+1} = 0.5 * (p_L - 0.5) while suppressing
        // high-frequency Moire aliasing in coarse pyramid levels.
        __global__ void downsample2x2U8Kernel(const uint8_t* __restrict__ src,
                                              uint8_t* __restrict__ dst,
                                              const int src_w,
                                              const int src_h,
                                              const int dst_w,
                                              const int dst_h) {
            const int x = blockIdx.x * blockDim.x + threadIdx.x;
            const int y = blockIdx.y * blockDim.y + threadIdx.y;
            if (x >= dst_w || y >= dst_h)
                return;
            const int sx0 = 2 * x;
            const int sy0 = 2 * y;
            const int xs[4] = {
                min(src_w - 1, max(0, sx0 - 1)),
                min(src_w - 1, max(0, sx0)),
                min(src_w - 1, max(0, sx0 + 1)),
                min(src_w - 1, max(0, sx0 + 2)),
            };
            const int ys[4] = {
                min(src_h - 1, max(0, sy0 - 1)),
                min(src_h - 1, max(0, sy0)),
                min(src_h - 1, max(0, sy0 + 1)),
                min(src_h - 1, max(0, sy0 + 2)),
            };
            constexpr int w4[4] = {1, 3, 3, 1};
            int sum = 0;
#pragma unroll
            for (int dy = 0; dy < 4; ++dy) {
                const uint8_t* row = src + ys[dy] * src_w;
                const int row_sum = int(row[xs[0]]) + 3 * int(row[xs[1]]) +
                                    3 * int(row[xs[2]]) + int(row[xs[3]]);
                sum += w4[dy] * row_sum;
            }
            dst[y * dst_w + x] = static_cast<uint8_t>((sum + 32) >> 6);
        }

        __device__ __forceinline__ float halfWarpSum(float v, const unsigned half_mask) {
            v += __shfl_xor_sync(half_mask, v, 8, 16);
            v += __shfl_xor_sync(half_mask, v, 4, 16);
            v += __shfl_xor_sync(half_mask, v, 2, 16);
            v += __shfl_xor_sync(half_mask, v, 1, 16);
            return v;
        }

        __device__ __forceinline__ int halfWarpAny(int pred, const unsigned half_mask) {
            int v = pred ? 1 : 0;
            v |= __shfl_xor_sync(half_mask, v, 8, 16);
            v |= __shfl_xor_sync(half_mask, v, 4, 16);
            v |= __shfl_xor_sync(half_mask, v, 2, 16);
            v |= __shfl_xor_sync(half_mask, v, 1, 16);
            return v;
        }

        __device__ __forceinline__ bool sampleBilinearGrad(const PyrLevelView& img,
                                                           const float x,
                                                           const float y,
                                                           float& val,
                                                           float& gx,
                                                           float& gy) {
            if (!(x >= 1.0f && y >= 1.0f && x <= float(img.w - 2) && y <= float(img.h - 2)))
                return false;
            const int ix = __float2int_rd(x);
            const int iy = __float2int_rd(y);
            const float fx = x - float(ix);
            const float fy = y - float(iy);
            const int row0 = iy * img.w + ix;
            const int row1 = row0 + img.w;
            const float v00 = float(img.ptr[row0]);
            const float v10 = float(img.ptr[row0 + 1]);
            const float v01 = float(img.ptr[row1]);
            const float v11 = float(img.ptr[row1 + 1]);
            const float omx = 1.0f - fx;
            const float omy = 1.0f - fy;
            val = omy * (omx * v00 + fx * v10) + fy * (omx * v01 + fx * v11);
            gx = omy * (v10 - v00) + fy * (v11 - v01);
            gy = omx * (v01 - v00) + fx * (v11 - v10);
            return true;
        }

        __device__ __forceinline__ bool sampleBilinear(const PyrLevelView& img,
                                                       const float x,
                                                       const float y,
                                                       float& val) {
            if (!(x >= 1.0f && y >= 1.0f && x <= float(img.w - 2) && y <= float(img.h - 2)))
                return false;
            const int ix = __float2int_rd(x);
            const int iy = __float2int_rd(y);
            const float fx = x - float(ix);
            const float fy = y - float(iy);
            const int row0 = iy * img.w + ix;
            const int row1 = row0 + img.w;
            const float v00 = float(img.ptr[row0]);
            const float v10 = float(img.ptr[row0 + 1]);
            const float v01 = float(img.ptr[row1]);
            const float v11 = float(img.ptr[row1 + 1]);
            const float omx = 1.0f - fx;
            const float omy = 1.0f - fy;
            val = omy * (omx * v00 + fx * v10) + fy * (omx * v01 + fx * v11);
            return true;
        }

        // Tracks a single SE(2) patch from src_pyr at (src_x0, src_y0) into dst_pyr initialized at
        // (dst_x, dst_y, theta) across all pyramid levels (coarse -> fine).
        // All 16 lanes in the half-warp execute synchronously.
        __device__ bool trackOneDirectionSe2(const PyrView& src_pyr,
                                             const PyrView& dst_pyr,
                                             const float src_x0,
                                             const float src_y0,
                                             float& dst_x,
                                             float& dst_y,
                                             float& theta,
                                             const int lane,
                                             const unsigned half_mask,
                                             const int max_iterations,
                                             const float exit_step_sq,
                                             const float min_grad_det,
                                             const int max_pyramid_level) {
            constexpr float kInvN = 1.0f / float(kPatternSize);
            constexpr float kScales[GrayPyramidU8::kLevels] = {1.0f, 0.5f, 0.25f, 0.125f};
            constexpr float kShifts[GrayPyramidU8::kLevels] = {0.0f, -0.25f, -0.375f, -0.4375f};

            int top_lvl = max_pyramid_level;
            if (top_lvl >= GrayPyramidU8::kLevels)
                top_lvl = GrayPyramidU8::kLevels - 1;
            if (top_lvl < 0)
                top_lvl = 0;
            while (top_lvl > 0 && (src_pyr.lvl[top_lvl].w < 24 || src_pyr.lvl[top_lvl].h < 24))
                --top_lvl;

            // Convert level-0 coordinates to top_lvl using exact 2x2 box center alignment:
            // p_{L+1} = 0.5 * (p_L - 0.5).
            float tx = dst_x * kScales[top_lvl] + kShifts[top_lvl];
            float ty = dst_y * kScales[top_lvl] + kShifts[top_lvl];
            float c = cosf(theta);
            float s = sinf(theta);

            for (int lvl = top_lvl; lvl >= 0; --lvl) {
                const float lvl_start_tx = tx;
                const float lvl_start_ty = ty;
                const float lvl_start_theta = theta;
                const PyrLevelView& src = src_pyr.lvl[lvl];
                const PyrLevelView& dst = dst_pyr.lvl[lvl];
                const float scale = kScales[lvl];
                const float shift = kShifts[lvl];
                const float sx = src_x0 * scale + shift;
                const float sy = src_y0 * scale + shift;

                float t_val[kSamplesPerLane];
                float j0[kSamplesPerLane];
                float j1[kSamplesPerLane];
                float j2[kSamplesPerLane];
                float px_reg[kSamplesPerLane];
                float py_reg[kSamplesPerLane];

                int oob = 0;
                float sum_t = 0.0f;
                float sum_j0 = 0.0f;
                float sum_j1 = 0.0f;
                float sum_j2 = 0.0f;

#pragma unroll
                for (int k = 0; k < kSamplesPerLane; ++k) {
                    const float2 u = kPattern48[lane + k * 16];
                    px_reg[k] = u.x;
                    py_reg[k] = u.y;
                    float v = 0.0f, gx = 0.0f, gy = 0.0f;
                    if (!sampleBilinearGrad(src, sx + u.x, sy + u.y, v, gx, gy)) {
                        oob = 1;
                    }
                    t_val[k] = v;
                    j0[k] = gx;
                    j1[k] = gy;
                    j2[k] = -gx * u.y + gy * u.x;
                    sum_t += v;
                    sum_j0 += j0[k];
                    sum_j1 += j1[k];
                    sum_j2 += j2[k];
                }

                bool template_ok = !halfWarpAny(oob, half_mask);
                const float mean_t = halfWarpSum(sum_t, half_mask) * kInvN;
                if (!(mean_t >= 4.0f))
                    template_ok = false;

                float hi00 = 0.0f, hi01 = 0.0f, hi02 = 0.0f;
                float hi11 = 0.0f, hi12 = 0.0f, hi22 = 0.0f;
                if (template_ok) {
                    const float inv_mean_t = 1.0f / mean_t;
                    const float mean_j0 = halfWarpSum(sum_j0, half_mask) * kInvN * inv_mean_t;
                    const float mean_j1 = halfWarpSum(sum_j1, half_mask) * kInvN * inv_mean_t;
                    const float mean_j2 = halfWarpSum(sum_j2, half_mask) * kInvN * inv_mean_t;

                    // Exact Jacobian of mean-normalized template T(u)/mean_T:
                    // d(T/mean_T) = (dT - (T/mean_T)*mean_dT) / mean_T.
                    float h00 = 0.0f, h01 = 0.0f, h02 = 0.0f;
                    float h11 = 0.0f, h12 = 0.0f, h22 = 0.0f;
#pragma unroll
                    for (int k = 0; k < kSamplesPerLane; ++k) {
                        const float tn = t_val[k] * inv_mean_t;
                        t_val[k] = tn;
                        const float g0 = j0[k] * inv_mean_t - tn * mean_j0;
                        const float g1 = j1[k] * inv_mean_t - tn * mean_j1;
                        const float g2 = j2[k] * inv_mean_t - tn * mean_j2;
                        j0[k] = g0;
                        j1[k] = g1;
                        j2[k] = g2;
                        h00 += g0 * g0;
                        h01 += g0 * g1;
                        h02 += g0 * g2;
                        h11 += g1 * g1;
                        h12 += g1 * g2;
                        h22 += g2 * g2;
                    }

                    h00 = halfWarpSum(h00, half_mask) + 1e-6f;
                    h01 = halfWarpSum(h01, half_mask);
                    h02 = halfWarpSum(h02, half_mask);
                    h11 = halfWarpSum(h11, half_mask) + 1e-6f;
                    h12 = halfWarpSum(h12, half_mask);
                    h22 = halfWarpSum(h22, half_mask) + 1e-5f;

                    const float c00 = h11 * h22 - h12 * h12;
                    const float c01 = -(h01 * h22 - h12 * h02);
                    const float c02 = h01 * h12 - h11 * h02;
                    const float c11 = h00 * h22 - h02 * h02;
                    const float c12 = -(h00 * h12 - h01 * h02);
                    const float c22 = h00 * h11 - h01 * h01;
                    const float det = h00 * c00 + h01 * c01 + h02 * c02;
                    const float tr_t = h00 + h11;
                    const float det_t = h00 * h11 - h01 * h01;
                    const float disc_t = fmaxf(0.0f, tr_t * tr_t - 4.0f * det_t);
                    const float min_eig_t = 0.5f * (tr_t - sqrtf(disc_t));
                    if (!(det > min_grad_det) || !(min_eig_t > 1e-4f) || !isfinite(det)) {
                        template_ok = false;
                    } else {
                        const float inv_det = 1.0f / det;
                        hi00 = c00 * inv_det;
                        hi01 = c01 * inv_det;
                        hi02 = c02 * inv_det;
                        hi11 = c11 * inv_det;
                        hi12 = c12 * inv_det;
                        hi22 = c22 * inv_det;
                    }
                }

                if (!template_ok) {
                    if (lvl == 0)
                        return false;
                    tx = 2.0f * lvl_start_tx + 0.5f;
                    ty = 2.0f * lvl_start_ty + 0.5f;
                    continue;
                }

                bool level_ok = true;
                float best_sse = 1e30f;
                float best_tx = lvl_start_tx;
                float best_ty = lvl_start_ty;
                float best_theta = lvl_start_theta;
                bool has_best = false;
                const int n_eval = (lvl > 0) ? (max_iterations + 1) : max_iterations;
                for (int it = 0; it < n_eval; ++it) {
                    float i_val[kSamplesPerLane];
                    int dst_oob = 0;
                    float sum_i = 0.0f;
#pragma unroll
                    for (int k = 0; k < kSamplesPerLane; ++k) {
                        const float wx = tx + c * px_reg[k] - s * py_reg[k];
                        const float wy = ty + s * px_reg[k] + c * py_reg[k];
                        float v = 0.0f;
                        if (!sampleBilinear(dst, wx, wy, v))
                            dst_oob = 1;
                        i_val[k] = v;
                        sum_i += v;
                    }
                    if (halfWarpAny(dst_oob, half_mask)) {
                        level_ok = false;
                        break;
                    }
                    const float mean_i = halfWarpSum(sum_i, half_mask) * kInvN;
                    if (!(mean_i >= 4.0f)) {
                        level_ok = false;
                        break;
                    }
                    const float inv_mean_i = 1.0f / mean_i;

                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
                    float sse = 0.0f;
#pragma unroll
                    for (int k = 0; k < kSamplesPerLane; ++k) {
                        const float r = i_val[k] * inv_mean_i - t_val[k];
                        b0 += j0[k] * r;
                        b1 += j1[k] * r;
                        b2 += j2[k] * r;
                        sse += r * r;
                    }
                    if (lvl > 0) {
                        sse = halfWarpSum(sse, half_mask);
                        if (sse <= best_sse) {
                            best_sse = sse;
                            best_tx = tx;
                            best_ty = ty;
                            best_theta = theta;
                            has_best = true;
                        } else {
                            // Coarse-level step increased photometric error (e.g. aliased texture):
                            // restore the best iterate and hand off cleanly to the finer level.
                            tx = best_tx;
                            ty = best_ty;
                            theta = best_theta;
                            c = cosf(theta);
                            s = sinf(theta);
                            break;
                        }
                        if (it == max_iterations)
                            break;
                    }
                    b0 = halfWarpSum(b0, half_mask);
                    b1 = halfWarpSum(b1, half_mask);
                    b2 = halfWarpSum(b2, half_mask);

                    const float dx = -(hi00 * b0 + hi01 * b1 + hi02 * b2);
                    const float dy = -(hi01 * b0 + hi11 * b1 + hi12 * b2);
                    const float dth = -(hi02 * b0 + hi12 * b1 + hi22 * b2);
                    if (!isfinite(dx) || !isfinite(dy) || !isfinite(dth)) {
                        level_ok = false;
                        break;
                    }
                    const float step_sq = dx * dx + dy * dy;
                    if (step_sq > 64.0f || fabsf(dth) > 0.5f) {
                        // Divergent Gauss-Newton jump.
                        level_ok = false;
                        break;
                    }
                    theta += dth;
                    c = cosf(theta);
                    s = sinf(theta);
                    tx += c * dx - s * dy;
                    ty += s * dx + c * dy;

                    if (step_sq < exit_step_sq && fabsf(dth) < 1e-3f)
                        break;
                }

                if (!level_ok) {
                    if (lvl == 0)
                        return false;
                    tx = has_best ? best_tx : lvl_start_tx;
                    ty = has_best ? best_ty : lvl_start_ty;
                    theta = has_best ? best_theta : lvl_start_theta;
                    c = cosf(theta);
                    s = sinf(theta);
                }

                if (lvl > 0) {
                    tx = 2.0f * tx + 0.5f;
                    ty = 2.0f * ty + 0.5f;
                }
            }

            dst_x = tx;
            dst_y = ty;
            return isfinite(dst_x) && isfinite(dst_y) &&
                   dst_x >= 5.0f && dst_y >= 5.0f &&
                   dst_x <= float(dst_pyr.lvl[0].w - 6) && dst_y <= float(dst_pyr.lvl[0].h - 6);
        }

        __global__ void kltTrackSe2ForwardBackwardKernel(const PyrView prev_pyr,
                                                         const PyrView curr_pyr,
                                                         const KltPointInput* __restrict__ inputs,
                                                         KltPointResult* __restrict__ outputs,
                                                         const int n_points,
                                                         const int max_iterations,
                                                         const float exit_step_sq,
                                                         const float max_fb_err_sq,
                                                         const float min_grad_det,
                                                         const int max_pyramid_level) {
            const int pt_raw = int(blockIdx.x) * 16 + int(threadIdx.x >> 4);
            const int lane = int(threadIdx.x & 15);
            const unsigned half_mask = (threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
            if (pt_raw >= n_points)
                return;
            const KltPointInput in = inputs[pt_raw];

            float fwd_x = in.init_x;
            float fwd_y = in.init_y;
            float fwd_theta = isfinite(in.init_theta) ? in.init_theta : 0.0f;
            bool ok = trackOneDirectionSe2(prev_pyr, curr_pyr, in.prev_x, in.prev_y, fwd_x, fwd_y, fwd_theta,
                                           lane, half_mask, max_iterations, exit_step_sq, min_grad_det,
                                           max_pyramid_level);

            float fb_err = 1e6f;
            if (ok) {
                // Backward check starts at fwd - d_pred (inverse of predicted displacement, or identity
                // when unseeded) and extracts the template/Hessian from curr_pyr at (fwd_x, fwd_y),
                // rejecting flat patches, occlusions, moving objects, and 1D aperture drift.
                float bwd_x = fwd_x - (in.init_x - in.prev_x);
                float bwd_y = fwd_y - (in.init_y - in.prev_y);
                float bwd_theta = -fwd_theta;
                ok = trackOneDirectionSe2(curr_pyr, prev_pyr, fwd_x, fwd_y, bwd_x, bwd_y, bwd_theta,
                                          lane, half_mask, max_iterations, exit_step_sq, min_grad_det,
                                          max_pyramid_level);
                if (ok) {
                    const float ex = bwd_x - in.prev_x;
                    const float ey = bwd_y - in.prev_y;
                    const float err_sq = ex * ex + ey * ey;
                    fb_err = sqrtf(err_sq);
                    ok = isfinite(err_sq) && (err_sq <= max_fb_err_sq);
                }
            }

            if (lane == 0) {
                KltPointResult res{};
                res.x = fwd_x;
                res.y = fwd_y;
                res.fb_err = fb_err;
                res.valid = ok ? 1u : 0u;
                outputs[pt_raw] = res;
            }
        }

    } // namespace

    struct KltSe2Workspace::Impl {
        cudaStream_t stream = nullptr;
        cudaEvent_t bridge_ev = nullptr;
        cudaEvent_t stage_ev = nullptr;
        KltPointInput* d_in = nullptr;
        KltPointResult* d_out = nullptr;
        KltPointInput* h_in = nullptr;
        KltPointResult* h_out = nullptr;
        size_t capacity = 0;
        uint8_t* h_img_stage = nullptr;
        uint8_t* d_img_stage = nullptr;
        size_t img_stage_bytes = 0;
        bool img_stage_busy = false;

        Impl() {
            checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
            checkCuda(cudaEventCreateWithFlags(&bridge_ev, cudaEventDisableTiming), "create bridge event");
            checkCuda(cudaEventCreateWithFlags(&stage_ev, cudaEventDisableTiming), "create stage event");
        }

        ~Impl() {
            if (stream) {
                logCudaCleanup(cudaStreamSynchronize(stream), "sync stream");
                try {
                    core::CudaMemoryPool::instance().release_stream(stream);
                } catch (...) {
                    // LFS-CENSUS-OK(empty-catch): Destructor cannot throw during stream teardown.
                }
                logCudaCleanup(cudaStreamDestroy(stream), "destroy stream");
            }
            if (stage_ev)
                logCudaCleanup(cudaEventDestroy(stage_ev), "destroy stage event");
            if (bridge_ev)
                logCudaCleanup(cudaEventDestroy(bridge_ev), "destroy bridge event");
            if (d_in)
                logCudaCleanup(cudaFree(d_in), "free d_in");
            if (d_out)
                logCudaCleanup(cudaFree(d_out), "free d_out");
            if (h_in)
                logCudaCleanup(cudaFreeHost(h_in), "freeHost h_in");
            if (h_out)
                logCudaCleanup(cudaFreeHost(h_out), "freeHost h_out");
            if (d_img_stage)
                logCudaCleanup(cudaFree(d_img_stage), "free d_img_stage");
            if (h_img_stage)
                logCudaCleanup(cudaFreeHost(h_img_stage), "freeHost h_img_stage");
        }

        void syncStream() {
            if (stream)
                checkCuda(cudaStreamSynchronize(stream), "sync klt workspace stream");
            img_stage_busy = false;
        }

        void ensureImageStage(const size_t bytes) {
            if (img_stage_busy) {
                checkCuda(cudaEventSynchronize(stage_ev), "sync image stage event");
                img_stage_busy = false;
            }
            if (bytes <= img_stage_bytes)
                return;
            const size_t next_bytes = std::max<size_t>(bytes, img_stage_bytes * 2u);
            img_stage_bytes = 0;
            if (d_img_stage) {
                checkCuda(cudaFree(d_img_stage), "free d_img_stage");
                d_img_stage = nullptr;
            }
            if (h_img_stage) {
                checkCuda(cudaFreeHost(h_img_stage), "freeHost h_img_stage");
                h_img_stage = nullptr;
            }
            checkCuda(cudaMalloc(&d_img_stage, next_bytes), "malloc d_img_stage");
            checkCuda(cudaMallocHost(&h_img_stage, next_bytes), "mallocHost h_img_stage");
            img_stage_bytes = next_bytes;
        }

        void ensureCapacity(const size_t n) {
            if (n <= capacity)
                return;
            const size_t next_cap = std::max<size_t>(512u, std::max(n, capacity * 2u));
            capacity = 0;
            if (d_in) {
                checkCuda(cudaFree(d_in), "free d_in");
                d_in = nullptr;
            }
            if (d_out) {
                checkCuda(cudaFree(d_out), "free d_out");
                d_out = nullptr;
            }
            if (h_in) {
                checkCuda(cudaFreeHost(h_in), "freeHost h_in");
                h_in = nullptr;
            }
            if (h_out) {
                checkCuda(cudaFreeHost(h_out), "freeHost h_out");
                h_out = nullptr;
            }
            checkCuda(cudaMalloc(&d_in, next_cap * sizeof(KltPointInput)), "malloc d_in");
            checkCuda(cudaMalloc(&d_out, next_cap * sizeof(KltPointResult)), "malloc d_out");
            checkCuda(cudaMallocHost(&h_in, next_cap * sizeof(KltPointInput)), "mallocHost h_in");
            checkCuda(cudaMallocHost(&h_out, next_cap * sizeof(KltPointResult)), "mallocHost h_out");
            capacity = next_cap;
        }
    };

    KltSe2Workspace::KltSe2Workspace() : impl_(std::make_unique<Impl>()) {}
    KltSe2Workspace::~KltSe2Workspace() = default;

    cudaStream_t KltSe2Workspace::stream() const noexcept {
        return impl_ ? impl_->stream : nullptr;
    }

    void KltSe2Workspace::synchronize() const {
        if (impl_)
            impl_->syncStream();
    }

    void KltSe2Workspace::ensureCapacity(const size_t max_points) {
        if (impl_)
            impl_->ensureCapacity(max_points);
    }

    void buildGrayPyramidU8(const core::Tensor& image, GrayPyramidU8& out, cudaStream_t stream,
                            const bool sync, KltSe2Workspace* workspace) {
        if (!image.is_valid() || image.dtype() != core::DataType::UInt8 ||
            (image.ndim() != 2 && !(image.ndim() == 3 && (image.shape()[2] == 3 || image.shape()[2] == 1)))) {
            throw std::invalid_argument("buildGrayPyramidU8 expects [H,W] or [H,W,3] UInt8 tensor");
        }
        const int h0 = static_cast<int>(image.shape()[0]);
        const int w0 = static_cast<int>(image.shape()[1]);
        if (w0 < 32 || h0 < 32)
            throw std::invalid_argument("buildGrayPyramidU8 requires image dimensions >= 32x32");
        if (workspace) {
            const cudaStream_t ws_stream = workspace->stream();
            if (stream != nullptr && stream != ws_stream)
                throw std::invalid_argument("buildGrayPyramidU8: stream must match KltSe2Workspace::stream()");
            stream = ws_stream;
        }

        auto bridge_stream_to_klt = [&](cudaStream_t src_stream) {
            if (src_stream == stream)
                return;
            if (workspace) {
                cudaEvent_t ev = workspace->impl().bridge_ev;
                checkCuda(cudaEventRecord(ev, src_stream), "record bridge event");
                checkCuda(cudaStreamWaitEvent(stream, ev, 0), "wait bridge event");
                return;
            }
            cudaEvent_t ready_ev = nullptr;
            checkCuda(cudaEventCreateWithFlags(&ready_ev, cudaEventDisableTiming), "create bridge event");
            const cudaError_t rec_err = cudaEventRecord(ready_ev, src_stream);
            const cudaError_t wait_err =
                (rec_err == cudaSuccess) ? cudaStreamWaitEvent(stream, ready_ev, 0) : rec_err;
            const cudaError_t destroy_err = cudaEventDestroy(ready_ev);
            checkCuda(wait_err != cudaSuccess ? wait_err : destroy_err, "bridge stream to KLT stream");
        };

        // Allocate pyramid tensors on the default stream so Tensor caching-allocator metadata
        // never retains a transient KltSe2Workspace stream handle past workspace destruction,
        // and explicitly bridge every newly allocated tensor's home stream before writing on `stream`.
        const auto ensure_level = [&](int lvl, int h, int w) {
            auto& t = out.levels[lvl];
            if (!t.is_valid() || t.device() != core::Device::CUDA || t.dtype() != core::DataType::UInt8 ||
                t.ndim() != 2 || static_cast<int>(t.shape()[0]) != h || static_cast<int>(t.shape()[1]) != w ||
                !t.is_contiguous()) {
                t = core::Tensor::empty({static_cast<size_t>(h), static_cast<size_t>(w)},
                                        core::Device::CUDA, core::DataType::UInt8);
                bridge_stream_to_klt(t.stream());
            }
            return t.ptr<uint8_t>();
        };

        const bool from_cpu = (image.device() != core::Device::CUDA);
        const bool is_gray_input = (image.ndim() == 2 || image.shape()[2] == 1);
        core::Tensor cpu_contig; // Kept alive through final cudaStreamSynchronize(stream) if unpooled.
        core::Tensor gpu_img;
        const uint8_t* gpu_src_ptr = nullptr;
        bool used_workspace_stage = false;
        // Exception-safety guard: if any CUDA call or allocation throws after async work reading
        // from staging/input tensors has been enqueued, drain `stream` before stack unwinding frees them.
        struct StreamSyncGuard {
            cudaStream_t s = nullptr;
            bool* stage_busy = nullptr;
            bool active = false;
            ~StreamSyncGuard() {
                if (active && s) {
                    (void)cudaStreamSynchronize(s);
                    if (stage_busy)
                        *stage_busy = false;
                }
            }
        } sync_guard{stream, workspace ? &workspace->impl().img_stage_busy : nullptr, false};

        if (from_cpu) {
            cpu_contig = image.is_contiguous() ? image : image.contiguous();
            const size_t nbytes = cpu_contig.numel();
            if (workspace) {
                auto& ws = workspace->impl();
                ws.ensureImageStage(nbytes);
                std::memcpy(ws.h_img_stage, cpu_contig.ptr<uint8_t>(), nbytes);
                checkCuda(cudaMemcpyAsync(ws.d_img_stage, ws.h_img_stage, nbytes,
                                          cudaMemcpyHostToDevice, stream),
                          "H2D pinned pyramid input");
                sync_guard.active = true;
                ws.img_stage_busy = true;
                gpu_src_ptr = ws.d_img_stage;
                used_workspace_stage = true;
            } else {
                gpu_img = core::Tensor::empty(cpu_contig.shape(), core::Device::CUDA, core::DataType::UInt8);
                bridge_stream_to_klt(gpu_img.stream());
                checkCuda(cudaMemcpyAsync(gpu_img.ptr<uint8_t>(), cpu_contig.ptr<uint8_t>(),
                                          nbytes, cudaMemcpyHostToDevice, stream),
                          "H2D pyramid input");
                sync_guard.active = true;
                gpu_src_ptr = gpu_img.ptr<uint8_t>();
            }
        } else {
            gpu_img = image.is_contiguous() ? image : image.contiguous();
            bridge_stream_to_klt(gpu_img.stream());
            gpu_img.record_stream(stream);
            gpu_src_ptr = gpu_img.ptr<uint8_t>();
        }

        uint8_t* dst0 = ensure_level(0, h0, w0);
        if (is_gray_input) {
            checkCuda(cudaMemcpyAsync(dst0, gpu_src_ptr,
                                      static_cast<size_t>(w0) * static_cast<size_t>(h0),
                                      cudaMemcpyDeviceToDevice, stream),
                      "copy gray L0");
        } else {
            const dim3 block(16, 16);
            const dim3 grid((w0 + 15) / 16, (h0 + 15) / 16);
            rgbHwcToGrayU8Kernel<<<grid, block, 0, stream>>>(gpu_src_ptr, dst0, w0, h0);
            checkCuda(cudaGetLastError(), "rgbHwcToGrayU8Kernel launch");
        }
        sync_guard.active = true;
        if (used_workspace_stage) {
            // Once L0 conversion/copy finishes, neither h_img_stage nor d_img_stage is read by L1..L3.
            checkCuda(cudaEventRecord(workspace->impl().stage_ev, stream), "record stage event");
        }

        int prev_w = w0;
        int prev_h = h0;
        const uint8_t* prev_ptr = dst0;
        for (int lvl = 1; lvl < GrayPyramidU8::kLevels; ++lvl) {
            const int cur_w = std::max(8, prev_w / 2);
            const int cur_h = std::max(8, prev_h / 2);
            uint8_t* cur_ptr = ensure_level(lvl, cur_h, cur_w);
            const dim3 block(16, 16);
            const dim3 grid((cur_w + 15) / 16, (cur_h + 15) / 16);
            downsample2x2U8Kernel<<<grid, block, 0, stream>>>(prev_ptr, cur_ptr, prev_w, prev_h, cur_w, cur_h);
            checkCuda(cudaGetLastError(), "downsample2x2U8Kernel launch");
            prev_w = cur_w;
            prev_h = cur_h;
            prev_ptr = cur_ptr;
        }
        // Synchronize when requested or when temporary unpooled staging tensors must stay alive
        // until all pyramid kernels finish reading from gpu_src_ptr.
        const bool must_sync = sync || (from_cpu && !used_workspace_stage) || (!from_cpu && !image.is_contiguous());
        if (must_sync) {
            checkCuda(cudaStreamSynchronize(stream), "sync pyramid build");
            if (used_workspace_stage)
                workspace->impl().img_stage_busy = false;
        }
        sync_guard.active = false;
        out.width = w0;
        out.height = h0;
    }

    void trackKltSe2ForwardBackward(const GrayPyramidU8& prev_pyr,
                                    const GrayPyramidU8& curr_pyr,
                                    const std::span<const KltPointInput> inputs,
                                    std::vector<KltPointResult>& outputs,
                                    const KltSe2Options& opts,
                                    KltSe2Workspace* workspace) {
        outputs.clear();
        if (inputs.empty())
            return;
        if (!prev_pyr.valid() || !curr_pyr.valid() ||
            prev_pyr.width != curr_pyr.width || prev_pyr.height != curr_pyr.height) {
            outputs.assign(inputs.size(), KltPointResult{});
            return;
        }

        std::unique_ptr<KltSe2Workspace> owned_ws;
        if (!workspace) {
            owned_ws = std::make_unique<KltSe2Workspace>();
            workspace = owned_ws.get();
        }
        auto& ws = workspace->impl();
        ws.ensureCapacity(inputs.size());

        PyrView prev_view{};
        PyrView curr_view{};
        for (int lvl = 0; lvl < GrayPyramidU8::kLevels; ++lvl) {
            prev_view.lvl[lvl] = {prev_pyr.levels[lvl].ptr<uint8_t>(),
                                  static_cast<int>(prev_pyr.levels[lvl].shape()[1]),
                                  static_cast<int>(prev_pyr.levels[lvl].shape()[0])};
            curr_view.lvl[lvl] = {curr_pyr.levels[lvl].ptr<uint8_t>(),
                                  static_cast<int>(curr_pyr.levels[lvl].shape()[1]),
                                  static_cast<int>(curr_pyr.levels[lvl].shape()[0])};
        }

        std::memcpy(ws.h_in, inputs.data(), inputs.size() * sizeof(KltPointInput));
        checkCuda(cudaMemcpyAsync(ws.d_in, ws.h_in, inputs.size() * sizeof(KltPointInput),
                                  cudaMemcpyHostToDevice, ws.stream),
                  "H2D klt inputs");

        const int n_points = static_cast<int>(inputs.size());
        const int blocks = (n_points + 15) / 16;
        const int max_iters = std::clamp(opts.max_iterations, 1, 15);
        const int max_lvl = std::clamp(opts.max_pyramid_level, 0, GrayPyramidU8::kLevels - 1);
        const float exit_sq = opts.exit_step_px * opts.exit_step_px;
        const float max_fb_sq = opts.max_fb_err_px * opts.max_fb_err_px;
        kltTrackSe2ForwardBackwardKernel<<<blocks, 256, 0, ws.stream>>>(
            prev_view, curr_view, ws.d_in, ws.d_out, n_points, max_iters, exit_sq, max_fb_sq,
            opts.min_grad_det, max_lvl);
        checkCuda(cudaGetLastError(), "kltTrackSe2ForwardBackwardKernel launch");

        checkCuda(cudaMemcpyAsync(ws.h_out, ws.d_out, inputs.size() * sizeof(KltPointResult),
                                  cudaMemcpyDeviceToHost, ws.stream),
                  "D2H klt outputs");
        checkCuda(cudaStreamSynchronize(ws.stream), "sync klt stream");
        ws.img_stage_busy = false;

        outputs.resize(inputs.size());
        std::memcpy(outputs.data(), ws.h_out, inputs.size() * sizeof(KltPointResult));
    }

} // namespace lfs::slam::cuda
