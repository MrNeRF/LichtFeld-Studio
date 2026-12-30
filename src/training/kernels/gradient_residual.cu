/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/stream_lifetime.hpp"
#include "gradient_residual.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "lfs/kernels/float_image_view.hpp"
#include "lfs/kernels/ssim.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace lfs::training::kernels {
    namespace {
        constexpr int BLOCK_SIZE = 256;
        constexpr int MAX_BLOCKS = 1024;
        constexpr int TILE_X = 32;
        constexpr int TILE_Y = 8;

        template <typename T>
        __device__ float mask_weight(const T* mask, const int i) {
            if (!mask)
                return 1.0f;
            if constexpr (std::is_same_v<T, uint8_t>)
                return mask[i] != 0 ? 1.0f : 0.0f;
            else
                return mask[i];
        }

        template <typename T>
        __device__ float residual_luminance(const FloatImageView image, const T* target, const int n, const int i) {
            const float scale = std::is_same_v<T, uint8_t> ? 1.0f / 255.0f : 1.0f;
            const size_t ns = static_cast<size_t>(n);
            const size_t is = static_cast<size_t>(i);
            return 0.2126f * (image.load(is) - scale * target[i]) +
                   0.7152f * (image.load(ns + is) - scale * target[n + i]) +
                   0.0722f * (image.load(2u * ns + is) - scale * target[2 * n + i]);
        }

        __device__ bool interior(const int x, const int y, const int height, const int width) {
            return x > 0 && x < width - 1 && y > 0 && y < height - 1;
        }

        __device__ __forceinline__ bool interior5(const int x, const int y, const int height, const int width) {
            return x >= 2 && x < width - 2 && y >= 2 && y < height - 2;
        }

        template <typename T>
        __device__ __forceinline__ float load_luma(const T* img, const int n, const int i) {
            const float s = std::is_same_v<T, uint8_t> ? (1.0f / 255.0f) : 1.0f;
            return s * (0.2126f * static_cast<float>(img[i]) +
                        0.7152f * static_cast<float>(img[n + i]) +
                        0.0722f * static_cast<float>(img[2 * n + i]));
        }

        __device__ __forceinline__ float load_luma(const FloatImageView img, const int n, const int i) {
            const size_t ns = static_cast<size_t>(n);
            const size_t is = static_cast<size_t>(i);
            return 0.2126f * img.load(is) +
                   0.7152f * img.load(ns + is) +
                   0.0722f * img.load(2u * ns + is);
        }

        constexpr float SIGMA_EPS = 0.005f;
        constexpr float HAAR_ENERGY_EPS = 0.002f;

        __device__ __forceinline__ float charbonnier_norm(const float x, const float eps_sq) {
            return sqrtf(__fmaf_rn(x, x, eps_sq));
        }

        template <typename T, typename M>
        __global__ __launch_bounds__(256, 4) void contrast_deficit_error_map_kernel(
            const FloatImageView image, const T* __restrict__ target, const M* __restrict__ mask,
            float* __restrict__ error_map, const int height, const int width, const float boost_weight) {
            constexpr int BX = 16;
            constexpr int BY = 16;
            constexpr int SW = BX + 4;
            constexpr int SH = BY + 4;
            __shared__ float s_lp[SH][SW];
            __shared__ float s_lt[SH][SW];
            __shared__ uint8_t s_ok[SH][SW];

            const int x0 = static_cast<int>(blockIdx.x) * BX;
            const int y0 = static_cast<int>(blockIdx.y) * BY;
            const int n = height * width;
            const int tid = static_cast<int>(threadIdx.y) * BX + static_cast<int>(threadIdx.x);
            for (int k = tid; k < SH * SW; k += BX * BY) {
                const int ly = k / SW;
                const int lx = k - ly * SW;
                const int gx = x0 + lx - 2;
                const int gy = y0 + ly - 2;
                if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
                    const int j = gy * width + gx;
                    const bool ok = (mask == nullptr) || (mask_weight(mask, j) > 0.0f);
                    s_ok[ly][lx] = ok ? uint8_t{1} : uint8_t{0};
                    if (ok) {
                        s_lp[ly][lx] = load_luma(image, n, j);
                        s_lt[ly][lx] = load_luma(target, n, j);
                    } else {
                        s_lp[ly][lx] = 0.0f;
                        s_lt[ly][lx] = 0.0f;
                    }
                } else {
                    s_ok[ly][lx] = 0u;
                    s_lp[ly][lx] = 0.0f;
                    s_lt[ly][lx] = 0.0f;
                }
            }
            __syncthreads();

            const int x = x0 + static_cast<int>(threadIdx.x);
            const int y = y0 + static_cast<int>(threadIdx.y);
            if (!interior5(x, y, height, width))
                return;
            const int cy = static_cast<int>(threadIdx.y) + 2;
            const int cx = static_cast<int>(threadIdx.x) + 2;
            float sp = 0.0f, sp2 = 0.0f, st = 0.0f, st2 = 0.0f;
            if (mask != nullptr) {
#pragma unroll
                for (int dy = -2; dy <= 2; ++dy) {
#pragma unroll
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (!s_ok[cy + dy][cx + dx])
                            return;
                    }
                }
            }
#pragma unroll
            for (int dy = -2; dy <= 2; ++dy) {
#pragma unroll
                for (int dx = -2; dx <= 2; ++dx) {
                    const float lp = s_lp[cy + dy][cx + dx];
                    const float lt = s_lt[cy + dy][cx + dx];
                    sp += lp;
                    sp2 = __fmaf_rn(lp, lp, sp2);
                    st += lt;
                    st2 = __fmaf_rn(lt, lt, st2);
                }
            }
            constexpr float kInv25 = 1.0f / 25.0f;
            const float mp = sp * kInv25;
            const float mt = st * kInv25;
            const float sig_p = sqrtf(fmaxf(0.0f, sp2 * kInv25 - mp * mp) + SIGMA_EPS * SIGMA_EPS);
            const float sig_t = sqrtf(fmaxf(0.0f, st2 * kInv25 - mt * mt) + SIGMA_EPS * SIGMA_EPS);
            const float deficit = fmaxf(0.0f, sig_t - sig_p);
            const int i = y * width + x;
            const float m = mask != nullptr ? mask_weight(mask, i) : 1.0f;
            error_map[i] += boost_weight * m * deficit;
        }

        __global__ void reduce_haar_loss_kernel(const float* partial, float* totals, float* loss,
                                                const int blocks, const float weight, const bool accumulate) {
            float loss_sum = 0.0f, weight_sum = 0.0f;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
                loss_sum += partial[i];
                weight_sum += partial[MAX_BLOCKS + i];
            }
            loss_sum = lfs::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            weight_sum = lfs::core::warp_ops::block_reduce_sum(weight_sum);
            if (threadIdx.x == 0) {
                totals[0] = weight_sum > 0.0f ? weight / (3.0f * weight_sum) : 0.0f;
                totals[1] = weight_sum;
                const float term = loss_sum * totals[0];
                if (accumulate)
                    loss[0] += term;
                else
                    loss[0] = term;
            }
        }

        template <typename T, typename M>
        __global__ void haar_2x2_from_rgb_kernel(
            const FloatImageView img, const T* __restrict__ tgt, const M* __restrict__ mask,
            const float* __restrict__ measure,
            float* __restrict__ hp, float* __restrict__ ht, float* __restrict__ hm,
            const int src_h, const int src_w, const int dst_h, const int dst_w) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= dst_w || y >= dst_h)
                return;
            const int sn = src_h * src_w;
            const int dn = dst_h * dst_w;
            const int i00 = (y << 1) * src_w + (x << 1);
            const int i01 = i00 + 1;
            const int i10 = i00 + src_w;
            const int i11 = i10 + 1;
            const int di = y * dst_w + x;
            if (hm != nullptr) {
                const auto w_at = [&](const int idx) {
                    const float mw = mask != nullptr ? mask_weight(mask, idx) : 1.0f;
                    const float dw = measure != nullptr ? fmaxf(0.0f, measure[idx]) : 1.0f;
                    return mw * dw;
                };
                const float m0 = w_at(i00);
                const float m1 = w_at(i01);
                const float m2 = w_at(i10);
                const float m3 = w_at(i11);
                const float hm_val = fminf(fminf(m0, m1), fminf(m2, m3));
                hm[di] = hm_val;
                if (!(hm_val > 0.0f)) {
                    hp[di] = 0.0f;
                    hp[dn + di] = 0.0f;
                    hp[2 * dn + di] = 0.0f;
                    hp[3 * dn + di] = 0.0f;
                    ht[di] = 0.0f;
                    ht[dn + di] = 0.0f;
                    ht[2 * dn + di] = 0.0f;
                    ht[3 * dn + di] = 0.0f;
                    return;
                }
            }
            const float pa = load_luma(img, sn, i00);
            const float pb = load_luma(img, sn, i01);
            const float pc = load_luma(img, sn, i10);
            const float pd = load_luma(img, sn, i11);
            const float ta = load_luma(tgt, sn, i00);
            const float tb = load_luma(tgt, sn, i01);
            const float tc = load_luma(tgt, sn, i10);
            const float td = load_luma(tgt, sn, i11);
            hp[di] = 0.25f * (pa + pb + pc + pd);
            hp[dn + di] = 0.25f * (pa - pb + pc - pd);
            hp[2 * dn + di] = 0.25f * (pa + pb - pc - pd);
            hp[3 * dn + di] = 0.25f * (pa - pb - pc + pd);
            ht[di] = 0.25f * (ta + tb + tc + td);
            ht[dn + di] = 0.25f * (ta - tb + tc - td);
            ht[2 * dn + di] = 0.25f * (ta + tb - tc - td);
            ht[3 * dn + di] = 0.25f * (ta - tb - tc + td);
        }

        __global__ void haar_2x2_from_ll_kernel(
            const float* __restrict__ src_p, const float* __restrict__ src_t, const float* __restrict__ src_m,
            float* __restrict__ hp, float* __restrict__ ht, float* __restrict__ hm,
            const int src_h, const int src_w, const int dst_h, const int dst_w) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= dst_w || y >= dst_h)
                return;
            const int dn = dst_h * dst_w;
            const int i00 = (y << 1) * src_w + (x << 1);
            const int i01 = i00 + 1;
            const int i10 = i00 + src_w;
            const int i11 = i10 + 1;
            const int di = y * dst_w + x;
            if (hm != nullptr) {
                const float m0 = src_m[i00], m1 = src_m[i01], m2 = src_m[i10], m3 = src_m[i11];
                const float hm_val = fminf(fminf(m0, m1), fminf(m2, m3));
                hm[di] = hm_val;
                if (!(hm_val > 0.0f)) {
                    hp[di] = 0.0f;
                    hp[dn + di] = 0.0f;
                    hp[2 * dn + di] = 0.0f;
                    hp[3 * dn + di] = 0.0f;
                    ht[di] = 0.0f;
                    ht[dn + di] = 0.0f;
                    ht[2 * dn + di] = 0.0f;
                    ht[3 * dn + di] = 0.0f;
                    return;
                }
            }
            const float pa = src_p[i00], pb = src_p[i01], pc = src_p[i10], pd = src_p[i11];
            const float ta = src_t[i00], tb = src_t[i01], tc = src_t[i10], td = src_t[i11];
            hp[di] = 0.25f * (pa + pb + pc + pd);
            hp[dn + di] = 0.25f * (pa - pb + pc - pd);
            hp[2 * dn + di] = 0.25f * (pa + pb - pc - pd);
            hp[3 * dn + di] = 0.25f * (pa - pb - pc + pd);
            ht[di] = 0.25f * (ta + tb + tc + td);
            ht[dn + di] = 0.25f * (ta - tb + tc - td);
            ht[2 * dn + di] = 0.25f * (ta + tb - tc - td);
            ht[3 * dn + di] = 0.25f * (ta - tb - tc + td);
        }

        __global__ __launch_bounds__(256, 4) void haar_energy3_forward(
            const float* __restrict__ hp, const float* __restrict__ ht, const float* __restrict__ hm,
            float* __restrict__ partial, const int height, const int width,
            const float epsilon, const float excess_ratio, const float signed_mix) {
            constexpr int SW = TILE_X + 2;
            constexpr int SH = TILE_Y + 2;
            __shared__ float s_p[SH][SW];
            __shared__ float s_t[SH][SW];
            __shared__ float s_m[SH][SW];

            const int n = height * width;
            const int tiles_x = (width + TILE_X - 1) / TILE_X;
            const int tiles_y = (height + TILE_Y - 1) / TILE_Y;
            const int total_tiles = tiles_x * tiles_y;
            const int tid = static_cast<int>(threadIdx.x);
            const int ltx = tid & 31;
            const int lty = tid >> 5;
            const float eps_sq = epsilon * epsilon;

            float loss_sum = 0.0f, weight_sum = 0.0f;
            for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles;
                 tile_id += static_cast<int>(gridDim.x)) {
                const int ty = tile_id / tiles_x;
                const int tx = tile_id - ty * tiles_x;
                const int x0 = tx * TILE_X;
                const int y0 = ty * TILE_Y;

                if (hm != nullptr) {
                    for (int k = tid; k < SH * SW; k += TILE_X * TILE_Y) {
                        const int ly = k / SW;
                        const int lx = k - ly * SW;
                        const int gx = x0 + lx - 1;
                        const int gy = y0 + ly - 1;
                        s_m[ly][lx] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                                          ? hm[gy * width + gx]
                                          : 0.0f;
                    }
                    __syncthreads();
                }

                const int x = x0 + ltx;
                const int y = y0 + lty;
                const int cy = lty + 1;
                const int cx = ltx + 1;
                bool valid = interior(x, y, height, width);
                float m = 1.0f;
                if (valid && hm != nullptr) {
                    m = s_m[cy][cx];
                    valid = m > 0.0f;
#pragma unroll
                    for (int dy = -1; dy <= 1 && valid; ++dy) {
#pragma unroll
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (s_m[cy + dy][cx + dx] <= 0.0f) {
                                valid = false;
                                break;
                            }
                        }
                    }
                }

                if (!__syncthreads_or(valid))
                    continue;

                float ploss = 0.0f;
                for (int b = 1; b <= 3; ++b) {
                    const int boff = b * n;
                    for (int k = tid; k < SH * SW; k += TILE_X * TILE_Y) {
                        const int ly = k / SW;
                        const int lx = k - ly * SW;
                        const int gx = x0 + lx - 1;
                        const int gy = y0 + ly - 1;
                        if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
                            const int j = gy * width + gx;
                            s_p[ly][lx] = hp[boff + j];
                            s_t[ly][lx] = ht[boff + j];
                        } else {
                            s_p[ly][lx] = 0.0f;
                            s_t[ly][lx] = 0.0f;
                        }
                    }
                    __syncthreads();
                    if (valid) {
                        float sp2 = 0.0f, st2 = 0.0f;
#pragma unroll
                        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
                            for (int dx = -1; dx <= 1; ++dx) {
                                const float pv = s_p[cy + dy][cx + dx];
                                const float tv = s_t[cy + dy][cx + dx];
                                sp2 += pv * pv;
                                st2 += tv * tv;
                            }
                        }
                        constexpr float kInv9 = 1.0f / 9.0f;
                        const float ep = sqrtf(sp2 * kInv9 + HAAR_ENERGY_EPS * HAAR_ENERGY_EPS);
                        const float et = sqrtf(st2 * kInv9 + HAAR_ENERGY_EPS * HAAR_ENERGY_EPS);
                        const float diff = ep - et;
                        const float dir_w = diff < 0.0f ? 1.0f : excess_ratio;
                        const float energy_term = dir_w * (charbonnier_norm(diff, eps_sq) - epsilon);
                        if (signed_mix > 0.0f) {
                            const float sdiff = s_p[cy][cx] - s_t[cy][cx];
                            const float signed_term = charbonnier_norm(sdiff, eps_sq) - epsilon;
                            ploss += (1.0f - signed_mix) * energy_term + signed_mix * signed_term;
                        } else {
                            ploss += energy_term;
                        }
                    }
                    __syncthreads();
                }
                if (valid) {
                    loss_sum += m * ploss;
                    weight_sum += m;
                }
            }
            loss_sum = lfs::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            weight_sum = lfs::core::warp_ops::block_reduce_sum(weight_sum);
            if (tid == 0) {
                partial[blockIdx.x] = loss_sum;
                partial[MAX_BLOCKS + blockIdx.x] = weight_sum;
            }
        }

        __global__ __launch_bounds__(256, 4) void haar_energy3_backward(
            const float* __restrict__ hp, const float* __restrict__ ht, const float* __restrict__ hm,
            const float* __restrict__ totals, const float* __restrict__ src_gll,
            float* __restrict__ dst_gll, float* __restrict__ dst_rgb_grad,
            const int height, const int width, const int fine_h, const int fine_w,
            const float epsilon, const float excess_ratio, const float signed_mix) {
            constexpr int HX = TILE_X + 4;
            constexpr int HY = TILE_Y + 4;
            constexpr int CX = TILE_X + 2;
            constexpr int CY = TILE_Y + 2;
            __shared__ float wp_s[HY][HX];
            __shared__ float wt_s[HY][HX];
            __shared__ float mask_s[HY][HX];
            __shared__ float coeff_s[CY][CX];
            __shared__ float valid_m_s[CY][CX];

            const int n = height * width;
            const int x0 = static_cast<int>(blockIdx.x) * TILE_X;
            const int y0 = static_cast<int>(blockIdx.y) * TILE_Y;
            const int thread = static_cast<int>(threadIdx.y) * TILE_X + static_cast<int>(threadIdx.x);
            const float scale = totals[0];

            for (int k = thread; k < HY * HX; k += TILE_X * TILE_Y) {
                const int ly = k / HX;
                const int lx = k - ly * HX;
                const int x = x0 + lx - 2;
                const int y = y0 + ly - 2;
                mask_s[ly][lx] = (x >= 0 && x < width && y >= 0 && y < height)
                                     ? (hm != nullptr ? hm[y * width + x] : 1.0f)
                                     : 0.0f;
            }
            __syncthreads();

            bool any_valid = false;
            for (int k = thread; k < CY * CX; k += TILE_X * TILE_Y) {
                const int ly = k / CX;
                const int lx = k - ly * CX;
                const int px = x0 + lx - 1;
                const int py = y0 + ly - 1;
                bool valid = interior(px, py, height, width);
                if (valid) {
#pragma unroll
                    for (int dy = -1; dy <= 1 && valid; ++dy) {
#pragma unroll
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (mask_s[ly + 1 + dy][lx + 1 + dx] <= 0.0f) {
                                valid = false;
                                break;
                            }
                        }
                    }
                }
                const float vm = valid ? mask_s[ly + 1][lx + 1] : 0.0f;
                valid_m_s[ly][lx] = vm;
                any_valid |= (vm > 0.0f);
            }
            const bool tile_has_valid = __syncthreads_or(any_valid);

            float gw[3] = {0.0f, 0.0f, 0.0f};
            if (tile_has_valid) {
                for (int b = 1; b <= 3; ++b) {
                    const int boff = b * n;
                    for (int k = thread; k < HY * HX; k += TILE_X * TILE_Y) {
                        const int ly = k / HX;
                        const int lx = k - ly * HX;
                        const int x = x0 + lx - 2;
                        const int y = y0 + ly - 2;
                        if (x >= 0 && x < width && y >= 0 && y < height) {
                            const int idx = y * width + x;
                            wp_s[ly][lx] = hp[boff + idx];
                            wt_s[ly][lx] = ht[boff + idx];
                        } else {
                            wp_s[ly][lx] = 0.0f;
                            wt_s[ly][lx] = 0.0f;
                        }
                    }
                    __syncthreads();

                    for (int k = thread; k < CY * CX; k += TILE_X * TILE_Y) {
                        const int ly = k / CX;
                        const int lx = k - ly * CX;
                        const float m = valid_m_s[ly][lx];
                        if (m > 0.0f) {
                            float sp2 = 0.0f, st2 = 0.0f;
#pragma unroll
                            for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const float pv = wp_s[ly + 1 + dy][lx + 1 + dx];
                                    const float tv = wt_s[ly + 1 + dy][lx + 1 + dx];
                                    sp2 += pv * pv;
                                    st2 += tv * tv;
                                }
                            }
                            constexpr float kInv9 = 1.0f / 9.0f;
                            const float ep = sqrtf(sp2 * kInv9 + HAAR_ENERGY_EPS * HAAR_ENERGY_EPS);
                            const float et = sqrtf(st2 * kInv9 + HAAR_ENERGY_EPS * HAAR_ENERGY_EPS);
                            const float diff = ep - et;
                            const float dir_w = diff < 0.0f ? 1.0f : excess_ratio;
                            const float d_ep = dir_w * (diff / charbonnier_norm(diff, epsilon * epsilon));
                            coeff_s[ly][lx] = (m * d_ep * kInv9) / ep;
                        } else {
                            coeff_s[ly][lx] = 0.0f;
                        }
                    }
                    __syncthreads();

                    const int x = x0 + static_cast<int>(threadIdx.x);
                    const int y = y0 + static_cast<int>(threadIdx.y);
                    if (x < width && y < height) {
                        const float wp_q = wp_s[threadIdx.y + 2][threadIdx.x + 2];
                        float sum_c = 0.0f;
#pragma unroll
                        for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
                            for (int dx = -1; dx <= 1; ++dx) {
                                sum_c += coeff_s[static_cast<int>(threadIdx.y) + 1 + dy][static_cast<int>(threadIdx.x) + 1 + dx];
                            }
                        }
                        float g_band = (1.0f - signed_mix) * (wp_q * sum_c);
                        if (signed_mix > 0.0f) {
                            const float m_self = valid_m_s[threadIdx.y + 1][threadIdx.x + 1];
                            if (m_self > 0.0f) {
                                const float wt_q = wt_s[threadIdx.y + 2][threadIdx.x + 2];
                                const float sdiff = wp_q - wt_q;
                                g_band += m_self * signed_mix * (sdiff / charbonnier_norm(sdiff, epsilon * epsilon));
                            }
                        }
                        gw[b - 1] = scale * g_band;
                    }
                    __syncthreads();
                }
            }

            const int x = x0 + static_cast<int>(threadIdx.x);
            const int y = y0 + static_cast<int>(threadIdx.y);
            if (x >= width || y >= height)
                return;
            const float g_ll = src_gll != nullptr ? src_gll[y * width + x] : 0.0f;
            if (!tile_has_valid && g_ll == 0.0f && dst_rgb_grad != nullptr)
                return;
            const float g_lh = gw[0], g_hl = gw[1], g_hh = gw[2];
            const float ga = 0.25f * (g_ll + g_lh + g_hl + g_hh);
            const float gb = 0.25f * (g_ll - g_lh + g_hl - g_hh);
            const float gc = 0.25f * (g_ll + g_lh - g_hl - g_hh);
            const float gd = 0.25f * (g_ll - g_lh - g_hl + g_hh);
            const int i00 = (y << 1) * fine_w + (x << 1);
            const int i01 = i00 + 1;
            const int i10 = i00 + fine_w;
            const int i11 = i10 + 1;
            if (dst_rgb_grad != nullptr) {
                const int fn = fine_h * fine_w;
                const int idxs[4] = {i00, i01, i10, i11};
                const float gs[4] = {ga, gb, gc, gd};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int idx = idxs[k];
                    const float gv = gs[k];
                    dst_rgb_grad[idx] += 0.2126f * gv;
                    dst_rgb_grad[fn + idx] += 0.7152f * gv;
                    dst_rgb_grad[2 * fn + idx] += 0.0722f * gv;
                }
            } else if (dst_gll != nullptr) {
                dst_gll[i00] = ga;
                dst_gll[i01] = gb;
                dst_gll[i10] = gc;
                dst_gll[i11] = gd;
            }
        }

        template <typename T, typename M>
        __global__ __launch_bounds__(256, 4) void gradient_residual_forward(
            const FloatImageView image, const T* __restrict__ target, const M* __restrict__ mask,
            float* __restrict__ partial, const int height, const int width,
            const float epsilon, const float* __restrict__ measure) {
            constexpr int SW = TILE_X + 2;
            constexpr int SH = TILE_Y + 2;
            __shared__ float s_res[SH][SW];
            __shared__ float s_w[SH][SW];

            const int n = height * width;
            const int tiles_x = (width + TILE_X - 1) / TILE_X;
            const int tiles_y = (height + TILE_Y - 1) / TILE_Y;
            const int total_tiles = tiles_x * tiles_y;
            const int tid = static_cast<int>(threadIdx.x);
            const int ltx = tid & 31;
            const int lty = tid >> 5;
            const float eps_sq = epsilon * epsilon;

            float loss_sum = 0.0f, weight_sum = 0.0f;
            for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles;
                 tile_id += static_cast<int>(gridDim.x)) {
                const int ty = tile_id / tiles_x;
                const int tx = tile_id - ty * tiles_x;
                const int x0 = tx * TILE_X;
                const int y0 = ty * TILE_Y;

                if (mask != nullptr) {
                    bool any_w = false;
                    for (int k = tid; k < SH * SW; k += TILE_X * TILE_Y) {
                        const int ly = k / SW;
                        const int lx = k - ly * SW;
                        const int gx = x0 + lx - 1;
                        const int gy = y0 + ly - 1;
                        const float w = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                                            ? mask_weight(mask, gy * width + gx)
                                            : 0.0f;
                        s_w[ly][lx] = w;
                        any_w |= (w > 0.0f);
                    }
                    if (!__syncthreads_or(any_w)) {
                        if (measure != nullptr && x0 + ltx < width && y0 + lty < height)
                            weight_sum += 1.0f;
                        continue;
                    }
                    for (int k = tid; k < SH * SW; k += TILE_X * TILE_Y) {
                        const int ly = k / SW;
                        const int lx = k - ly * SW;
                        const int gx = x0 + lx - 1;
                        const int gy = y0 + ly - 1;
                        s_res[ly][lx] = (gx >= 0 && gx < width && gy >= 0 && gy < height && s_w[ly][lx] > 0.0f)
                                            ? residual_luminance(image, target, n, gy * width + gx)
                                            : 0.0f;
                    }
                } else {
                    for (int k = tid; k < SH * SW; k += TILE_X * TILE_Y) {
                        const int ly = k / SW;
                        const int lx = k - ly * SW;
                        const int gx = x0 + lx - 1;
                        const int gy = y0 + ly - 1;
                        s_res[ly][lx] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                                            ? residual_luminance(image, target, n, gy * width + gx)
                                            : 0.0f;
                    }
                }
                __syncthreads();

                const int x = x0 + ltx;
                const int y = y0 + lty;
                if (x < width && y < height) {
                    bool valid = interior(x, y, height, width);
                    float gx = 0.0f, gy = 0.0f;
                    const int ly = lty;
                    const int lx = ltx;
                    if (valid) {
                        if (mask != nullptr) {
                            valid = (s_w[ly][lx] > 0.0f) && (s_w[ly][lx + 1] > 0.0f) && (s_w[ly][lx + 2] > 0.0f) &&
                                    (s_w[ly + 1][lx] > 0.0f) && (s_w[ly + 1][lx + 1] > 0.0f) && (s_w[ly + 1][lx + 2] > 0.0f) &&
                                    (s_w[ly + 2][lx] > 0.0f) && (s_w[ly + 2][lx + 1] > 0.0f) && (s_w[ly + 2][lx + 2] > 0.0f);
                        }
                        if (valid) {
                            const float r00 = s_res[ly][lx], r01 = s_res[ly][lx + 1], r02 = s_res[ly][lx + 2];
                            const float r10 = s_res[ly + 1][lx], r12 = s_res[ly + 1][lx + 2];
                            const float r20 = s_res[ly + 2][lx], r21 = s_res[ly + 2][lx + 1], r22 = s_res[ly + 2][lx + 2];
                            gx = 0.125f * ((r02 - r00) + 2.0f * (r12 - r10) + (r22 - r20));
                            gy = 0.125f * ((r20 - r00) + 2.0f * (r21 - r01) + (r22 - r02));
                        }
                    }
                    const float cw = mask != nullptr ? s_w[ly + 1][lx + 1] : 1.0f;
                    const float m = valid ? cw * (measure ? measure[y * width + x] : 1.0f) : 0.0f;
                    const float hx = charbonnier_norm(gx, eps_sq);
                    const float hy = charbonnier_norm(gy, eps_sq);
                    loss_sum += m * (hx + hy - 2.0f * epsilon);
                    weight_sum += measure ? 1.0f : m;
                }
                __syncthreads();
            }
            loss_sum = lfs::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            weight_sum = lfs::core::warp_ops::block_reduce_sum(weight_sum);
            if (tid == 0) {
                partial[blockIdx.x] = loss_sum;
                partial[MAX_BLOCKS + blockIdx.x] = weight_sum;
            }
        }

        __global__ void gradient_residual_reduce(const float* partial, float* totals, float* loss,
                                                 const int blocks, const float weight) {
            float loss_sum = 0.0f, weight_sum = 0.0f;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
                loss_sum += partial[i];
                weight_sum += partial[MAX_BLOCKS + i];
            }
            loss_sum = lfs::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            weight_sum = lfs::core::warp_ops::block_reduce_sum(weight_sum);
            if (threadIdx.x == 0) {
                totals[0] = weight_sum > 0.0f ? weight / (2.0f * weight_sum) : 0.0f;
                totals[1] = weight_sum;
                loss[0] = loss_sum * totals[0];
            }
        }

        // Recomputes the forward coefficients of the tile and its one-pixel ring from a two-pixel residual halo,
        // so no full-resolution coefficient map is stored between the passes.
        template <typename T, typename M>
        __global__ __launch_bounds__(256, 4) void gradient_residual_backward(
            const FloatImageView image, const T* __restrict__ target, const M* __restrict__ mask,
            const float* __restrict__ totals, float* __restrict__ gradient,
            const int height, const int width, const float epsilon,
            const float* __restrict__ measure, const float* __restrict__ extra_grad) {
            __shared__ float residual[TILE_Y + 4][TILE_X + 4];
            __shared__ float weight[TILE_Y + 4][TILE_X + 4];
            __shared__ float coefficient_x[TILE_Y + 2][TILE_X + 2];
            __shared__ float coefficient_y[TILE_Y + 2][TILE_X + 2];
            const int n = height * width;
            const int x0 = static_cast<int>(blockIdx.x) * TILE_X;
            const int y0 = static_cast<int>(blockIdx.y) * TILE_Y;
            const int thread = static_cast<int>(threadIdx.y) * TILE_X + static_cast<int>(threadIdx.x);
            const float eps_sq = epsilon * epsilon;

            if (mask != nullptr) {
                bool any_w = false;
                for (int k = thread; k < (TILE_Y + 4) * (TILE_X + 4); k += TILE_X * TILE_Y) {
                    const int ly = k / (TILE_X + 4);
                    const int lx = k - ly * (TILE_X + 4);
                    const int x = x0 + lx - 2, y = y0 + ly - 2;
                    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
                    const float w = inside ? mask_weight(mask, y * width + x) : 0.0f;
                    weight[ly][lx] = w;
                    any_w |= (w > 0.0f);
                }
                if (!__syncthreads_or(any_w)) {
                    if (extra_grad != nullptr) {
                        const int x = x0 + static_cast<int>(threadIdx.x);
                        const int y = y0 + static_cast<int>(threadIdx.y);
                        if (x < width && y < height) {
                            const int i = y * width + x;
                            gradient[i] += extra_grad[i];
                            gradient[n + i] += extra_grad[n + i];
                            gradient[2 * n + i] += extra_grad[2 * n + i];
                        }
                    }
                    return;
                }
                for (int k = thread; k < (TILE_Y + 4) * (TILE_X + 4); k += TILE_X * TILE_Y) {
                    const int ly = k / (TILE_X + 4);
                    const int lx = k - ly * (TILE_X + 4);
                    const int x = x0 + lx - 2, y = y0 + ly - 2;
                    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
                    residual[ly][lx] = (inside && weight[ly][lx] > 0.0f)
                                           ? residual_luminance(image, target, n, y * width + x)
                                           : 0.0f;
                }
            } else {
                for (int k = thread; k < (TILE_Y + 4) * (TILE_X + 4); k += TILE_X * TILE_Y) {
                    const int ly = k / (TILE_X + 4);
                    const int lx = k - ly * (TILE_X + 4);
                    const int x = x0 + lx - 2, y = y0 + ly - 2;
                    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
                    residual[ly][lx] = inside ? residual_luminance(image, target, n, y * width + x) : 0.0f;
                }
            }
            __syncthreads();
            for (int k = thread; k < (TILE_Y + 2) * (TILE_X + 2); k += TILE_X * TILE_Y) {
                const int ly = k / (TILE_X + 2);
                const int lx = k - ly * (TILE_X + 2);
                bool valid = interior(x0 + lx - 1, y0 + ly - 1, height, width);
                if (valid && mask != nullptr) {
                    valid = (weight[ly][lx] > 0.0f) && (weight[ly][lx + 1] > 0.0f) && (weight[ly][lx + 2] > 0.0f) &&
                            (weight[ly + 1][lx] > 0.0f) && (weight[ly + 1][lx + 1] > 0.0f) && (weight[ly + 1][lx + 2] > 0.0f) &&
                            (weight[ly + 2][lx] > 0.0f) && (weight[ly + 2][lx + 1] > 0.0f) && (weight[ly + 2][lx + 2] > 0.0f);
                }
                if (valid) {
                    const float r00 = residual[ly][lx], r01 = residual[ly][lx + 1], r02 = residual[ly][lx + 2];
                    const float r10 = residual[ly + 1][lx], r12 = residual[ly + 1][lx + 2];
                    const float r20 = residual[ly + 2][lx], r21 = residual[ly + 2][lx + 1], r22 = residual[ly + 2][lx + 2];
                    const float gx = 0.125f * ((r02 - r00) + 2.0f * (r12 - r10) + (r22 - r20));
                    const float gy = 0.125f * ((r20 - r00) + 2.0f * (r21 - r01) + (r22 - r02));
                    const float cw = mask != nullptr ? weight[ly + 1][lx + 1] : 1.0f;
                    const float m = cw * (measure ? measure[(y0 + ly - 1) * width + x0 + lx - 1] : 1.0f);
                    coefficient_x[ly][lx] = m * gx / charbonnier_norm(gx, eps_sq);
                    coefficient_y[ly][lx] = m * gy / charbonnier_norm(gy, eps_sq);
                } else {
                    coefficient_x[ly][lx] = 0.0f;
                    coefficient_y[ly][lx] = 0.0f;
                }
            }
            __syncthreads();
            const int x = x0 + static_cast<int>(threadIdx.x);
            const int y = y0 + static_cast<int>(threadIdx.y);
            if (x >= width || y >= height)
                return;
            const int tx = static_cast<int>(threadIdx.x);
            const int ty = static_cast<int>(threadIdx.y);
            // coefficient_x/y are already zero outside interior(x - dx, y - dy), so all 6 Sobel adjoint taps are branchless.
            const float vx = (coefficient_x[ty + 2][tx] - coefficient_x[ty + 2][tx + 2]) +
                             2.0f * (coefficient_x[ty + 1][tx] - coefficient_x[ty + 1][tx + 2]) +
                             (coefficient_x[ty][tx] - coefficient_x[ty][tx + 2]);
            const float vy = (coefficient_y[ty][tx] - coefficient_y[ty + 2][tx]) +
                             2.0f * (coefficient_y[ty][tx + 1] - coefficient_y[ty + 2][tx + 1]) +
                             (coefficient_y[ty][tx + 2] - coefficient_y[ty + 2][tx + 2]);
            const float value = 0.125f * (vx + vy) * totals[0];
            const int i = y * width + x;
            if (extra_grad != nullptr) {
                gradient[i] += extra_grad[i] + 0.2126f * value;
                gradient[n + i] += extra_grad[n + i] + 0.7152f * value;
                gradient[2 * n + i] += extra_grad[2 * n + i] + 0.0722f * value;
            } else {
                gradient[i] += 0.2126f * value;
                gradient[n + i] += 0.7152f * value;
                gradient[2 * n + i] += 0.0722f * value;
            }
        }
    } // namespace

    void GradientResidualWorkspace::ensure_allocated() {
        using namespace lfs::core;
        if (partial.is_valid())
            return;
        partial = Tensor::empty({2 * MAX_BLOCKS}, Device::CUDA);
        totals = Tensor::empty({2}, Device::CUDA);
        loss = Tensor::empty({1}, Device::CUDA);
        haar_loss = Tensor::empty({1}, Device::CUDA);
    }

    // The loss, and its gradient added to `gradient` when one is given.
    static lfs::core::Tensor run_gradient_residual(
        const lfs::core::Tensor& image, const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight, lfs::core::Tensor* gradient,
        const float weight, GradientResidualWorkspace& workspace, const core::Tensor& measure,
        const core::Tensor& extra_grad_to_add = {}) {
        using namespace lfs::core;
        if (weight == 0.0f) {
            if (gradient && extra_grad_to_add.is_valid()) {
                gradient->add_(extra_grad_to_add);
            }
            return {};
        }
        LFS_ASSERT(image.is_valid() && target.is_valid());
        (void)image.data_ptr();
        (void)target.data_ptr();
        LFS_ASSERT(image.device() == Device::CUDA &&
                   (image.dtype() == DataType::Float32 || image.dtype() == DataType::Float16));
        LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3 && image.is_contiguous());
        LFS_ASSERT(target.shape() == image.shape() && target.device() == Device::CUDA && target.is_contiguous());
        LFS_ASSERT(target.dtype() == DataType::Float32 || target.dtype() == DataType::UInt8);
        if (gradient) {
            LFS_ASSERT(gradient->is_valid());
            (void)gradient->data_ptr();
            LFS_ASSERT(gradient->shape() == image.shape() && gradient->device() == Device::CUDA);
            LFS_ASSERT(gradient->dtype() == DataType::Float32 && gradient->is_contiguous());
        }
        LFS_ASSERT(std::isfinite(weight) && weight > 0.0f && weight <= 8.0f);
        const int height = static_cast<int>(image.shape()[1]), width = static_cast<int>(image.shape()[2]);
        LFS_ASSERT(height > 0 && width > 0);
        if (pixel_weight.is_valid()) {
            (void)pixel_weight.data_ptr();
            LFS_ASSERT((pixel_weight.shape() == TensorShape{static_cast<size_t>(height), static_cast<size_t>(width)}));
            LFS_ASSERT(pixel_weight.device() == Device::CUDA && pixel_weight.is_contiguous());
            LFS_ASSERT(pixel_weight.dtype() == DataType::Float32 || pixel_weight.dtype() == DataType::UInt8 ||
                       pixel_weight.dtype() == DataType::Bool);
        }
        workspace.ensure_allocated();
        const cudaStream_t current = core::getCurrentCUDAStream();
        const cudaStream_t fallback = image.stream();
        const cudaStream_t stream =
            current ? current : (core::is_stream_retired(fallback) ? nullptr : fallback);
        image.sync_to_stream(stream);
        target.sync_to_stream(stream);
        if (pixel_weight.is_valid())
            pixel_weight.sync_to_stream(stream);
        if (measure.is_valid()) {
            (void)measure.data_ptr();
            LFS_ASSERT((measure.shape() == TensorShape{size_t(height), size_t(width)}));
            LFS_ASSERT(measure.device() == Device::CUDA && measure.is_contiguous() && measure.dtype() == DataType::Float32);
            measure.sync_to_stream(stream);
        }
        std::optional<cudaStream_t> extra_grad_producer_stream;
        const float* extra_grad_ptr = nullptr;
        if (gradient && extra_grad_to_add.is_valid()) {
            (void)extra_grad_to_add.data_ptr();
            LFS_ASSERT(extra_grad_to_add.shape() == image.shape() &&
                       extra_grad_to_add.device() == Device::CUDA &&
                       extra_grad_to_add.dtype() == DataType::Float32 &&
                       extra_grad_to_add.is_contiguous());
            extra_grad_producer_stream = extra_grad_to_add.stream();
            extra_grad_to_add.sync_to_stream(stream);
            extra_grad_ptr = extra_grad_to_add.ptr<float>();
        }
        for (auto* ws_buf : {&workspace.partial, &workspace.totals, &workspace.loss}) {
            ws_buf->sync_to_stream(stream);
            if (ws_buf->stream() != stream)
                ws_buf->set_stream(stream);
        }
        std::optional<cudaStream_t> gradient_producer_stream;
        if (gradient) {
            gradient_producer_stream = gradient->stream();
            gradient->sync_to_stream(stream);
            if (gradient->stream() != stream)
                gradient->set_stream(stream);
        }
        const dim3 tiles((width + TILE_X - 1) / TILE_X, (height + TILE_Y - 1) / TILE_Y);
        const dim3 tile_threads(TILE_X, TILE_Y);
        const int blocks = std::min(static_cast<int>(tiles.x * tiles.y), MAX_BLOCKS);
        auto launch = [&]<typename T, typename M>(const T* target_ptr, const M* mask) {
            const FloatImageView image_view(image);
            gradient_residual_forward<<<blocks, BLOCK_SIZE, 0, stream>>>(
                image_view, target_ptr, mask, workspace.partial.ptr<float>(), height, width, GRADIENT_LOSS_EPSILON,
                measure.is_valid() ? measure.ptr<float>() : nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.forward");
            gradient_residual_reduce<<<1, BLOCK_SIZE, 0, stream>>>(
                workspace.partial.ptr<float>(), workspace.totals.ptr<float>(), workspace.loss.ptr<float>(), blocks, weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.reduce");
            if (!gradient)
                return;
            gradient_residual_backward<<<tiles, tile_threads, 0, stream>>>(
                image_view, target_ptr, mask, workspace.totals.ptr<float>(), gradient->ptr<float>(),
                height, width, GRADIENT_LOSS_EPSILON, measure.is_valid() ? measure.ptr<float>() : nullptr,
                extra_grad_ptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.backward");
            record_borrowed_loss_view_use(*gradient, stream, gradient_producer_stream);
            if (extra_grad_ptr != nullptr)
                record_borrowed_loss_view_use(extra_grad_to_add, stream, extra_grad_producer_stream);
        };
        auto launch_masked = [&]<typename T>(const T* target_ptr) {
            if (pixel_weight.is_valid() && pixel_weight.dtype() != DataType::Float32)
                launch(target_ptr, pixel_weight.ptr<uint8_t>());
            else
                launch(target_ptr, pixel_weight.is_valid() ? pixel_weight.ptr<float>() : static_cast<const float*>(nullptr));
        };
        if (target.dtype() == DataType::UInt8)
            launch_masked(target.ptr<uint8_t>());
        else
            launch_masked(target.ptr<float>());
        return workspace.loss;
    }

    lfs::core::Tensor gradient_residual_loss_gradient(
        const lfs::core::Tensor& image, const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight, lfs::core::Tensor& gradient,
        const float weight, GradientResidualWorkspace& workspace, const core::Tensor& measure,
        const core::Tensor& extra_grad_to_add) {
        return run_gradient_residual(image, target, pixel_weight, &gradient, weight, workspace, measure, extra_grad_to_add);
    }

    lfs::core::Tensor gradient_residual_loss(
        const lfs::core::Tensor& image, const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight, const float weight, GradientResidualWorkspace& workspace) {
        return run_gradient_residual(image, target, pixel_weight, nullptr, weight, workspace, {});
    }

    lfs::core::Tensor haar_detail_loss_gradient(
        const lfs::core::Tensor& image, const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight, lfs::core::Tensor& gradient,
        const float weight, GradientResidualWorkspace& workspace, const lfs::core::Tensor& measure,
        const float signed_mix) {
        using namespace lfs::core;
        if (!(weight > 0.0f) || !image.is_valid() || !target.is_valid() || !gradient.is_valid())
            return {};
        const float mix = std::isfinite(signed_mix) ? std::clamp(signed_mix, 0.0f, 1.0f) : 0.0f;
        (void)image.data_ptr();
        (void)target.data_ptr();
        (void)gradient.data_ptr();
        LFS_ASSERT(image.device() == Device::CUDA &&
                   (image.dtype() == DataType::Float32 || image.dtype() == DataType::Float16));
        LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3 && image.is_contiguous());
        LFS_ASSERT(target.shape() == image.shape() && target.device() == Device::CUDA && target.is_contiguous());
        LFS_ASSERT(target.dtype() == DataType::Float32 || target.dtype() == DataType::UInt8);
        LFS_ASSERT(gradient.shape() == image.shape() && gradient.device() == Device::CUDA &&
                   gradient.dtype() == DataType::Float32 && gradient.is_contiguous());
        const int height = static_cast<int>(image.shape()[1]);
        const int width = static_cast<int>(image.shape()[2]);
        const int h0 = height >> 1;
        const int w0 = width >> 1;
        if (h0 < 4 || w0 < 4)
            return {};

        constexpr float kExcessRatio = 0.75f;
        constexpr float kOctW0 = 1.0f;
        constexpr float kOctW1 = 0.60f;
        constexpr float kOctW2Scale = 0.80f;
        const int h1 = h0 >> 1;
        const int w1 = w0 >> 1;
        const bool use_oct1 = (h1 >= 4 && w1 >= 4);
        const int h2 = h1 >> 1;
        const int w2 = w1 >> 1;
        const bool use_oct2 = use_oct1 && (mix > 0.0f) && (h2 >= 4 && w2 >= 4);
        const bool has_pixel_mask = pixel_weight.is_valid() &&
                                    pixel_weight.numel() == static_cast<size_t>(height) * static_cast<size_t>(width);
        const bool has_measure = measure.is_valid() &&
                                 measure.numel() == static_cast<size_t>(height) * static_cast<size_t>(width);
        const bool has_mask = has_pixel_mask || has_measure;
        if (has_pixel_mask) {
            (void)pixel_weight.data_ptr();
            LFS_ASSERT(pixel_weight.device() == Device::CUDA && pixel_weight.is_contiguous());
            LFS_ASSERT(pixel_weight.dtype() == DataType::Float32 || pixel_weight.dtype() == DataType::UInt8 ||
                       pixel_weight.dtype() == DataType::Bool);
        }
        if (has_measure) {
            (void)measure.data_ptr();
            LFS_ASSERT(measure.device() == Device::CUDA && measure.is_contiguous() &&
                       measure.dtype() == DataType::Float32);
        }

        workspace.ensure_allocated();
        const cudaStream_t current = core::getCurrentCUDAStream();
        const cudaStream_t fallback = image.stream();
        const cudaStream_t stream =
            current ? current : (core::is_stream_retired(fallback) ? nullptr : fallback);
        image.sync_to_stream(stream);
        target.sync_to_stream(stream);
        if (has_pixel_mask)
            pixel_weight.sync_to_stream(stream);
        if (has_measure)
            measure.sync_to_stream(stream);
        for (auto* ws_buf : {&workspace.partial, &workspace.totals, &workspace.haar_loss}) {
            ws_buf->sync_to_stream(stream);
            if (ws_buf->stream() != stream)
                ws_buf->set_stream(stream);
        }
        workspace.haar_loss.zero_();
        const auto gradient_producer_stream = gradient.stream();
        gradient.sync_to_stream(stream);
        if (gradient.stream() != stream)
            gradient.set_stream(stream);

        const int hs[3] = {h0, h1, h2};
        const int ws[3] = {w0, w1, w2};
        const int n_oct = use_oct2 ? 3 : (use_oct1 ? 2 : 1);
        for (int s = 0; s < n_oct; ++s) {
            const size_t sh = static_cast<size_t>(hs[s]);
            const size_t sw = static_cast<size_t>(ws[s]);
            if (!workspace.haar_p[s].is_valid() || workspace.haar_p[s].shape()[1] != sh || workspace.haar_p[s].shape()[2] != sw) {
                workspace.haar_p[s] = Tensor::empty({4, sh, sw}, Device::CUDA, DataType::Float32);
                workspace.haar_t[s] = Tensor::empty({4, sh, sw}, Device::CUDA, DataType::Float32);
            }
            workspace.haar_p[s].set_stream(stream);
            workspace.haar_t[s].set_stream(stream);
            if (has_mask) {
                if (!workspace.haar_m[s].is_valid() || workspace.haar_m[s].shape()[0] != sh || workspace.haar_m[s].shape()[1] != sw)
                    workspace.haar_m[s] = Tensor::empty({sh, sw}, Device::CUDA, DataType::Float32);
                workspace.haar_m[s].set_stream(stream);
            }
        }
        if (use_oct1) {
            const size_t sh0 = static_cast<size_t>(h0), sw0 = static_cast<size_t>(w0);
            if (!workspace.haar_gll[0].is_valid() || workspace.haar_gll[0].shape()[0] != sh0 || workspace.haar_gll[0].shape()[1] != sw0)
                workspace.haar_gll[0] = Tensor::empty({sh0, sw0}, Device::CUDA, DataType::Float32);
            workspace.haar_gll[0].set_stream(stream);
            workspace.haar_gll[0].zero_();
        }
        if (use_oct2) {
            const size_t sh1 = static_cast<size_t>(h1), sw1 = static_cast<size_t>(w1);
            if (!workspace.haar_gll[1].is_valid() || workspace.haar_gll[1].shape()[0] != sh1 || workspace.haar_gll[1].shape()[1] != sw1)
                workspace.haar_gll[1] = Tensor::empty({sh1, sw1}, Device::CUDA, DataType::Float32);
            workspace.haar_gll[1].set_stream(stream);
            workspace.haar_gll[1].zero_();
        }

        {
            const dim3 block(16, 16);
            const dim3 grid((w0 + 15) / 16, (h0 + 15) / 16);
            float* hm0 = has_mask ? workspace.haar_m[0].ptr<float>() : nullptr;
            const float* measure_ptr = has_measure ? measure.ptr<float>() : nullptr;
            auto launch_h0 = [&]<typename T, typename M>(const T* tp, const M* mp) {
                haar_2x2_from_rgb_kernel<<<grid, block, 0, stream>>>(
                    FloatImageView(image), tp, mp, measure_ptr,
                    workspace.haar_p[0].ptr<float>(), workspace.haar_t[0].ptr<float>(), hm0,
                    height, width, h0, w0);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.fwd0");
            };
            if (target.dtype() == DataType::UInt8) {
                if (has_pixel_mask && pixel_weight.dtype() != DataType::Float32)
                    launch_h0(target.ptr<uint8_t>(), pixel_weight.ptr<uint8_t>());
                else
                    launch_h0(target.ptr<uint8_t>(), has_pixel_mask ? pixel_weight.ptr<float>() : static_cast<const float*>(nullptr));
            } else {
                if (has_pixel_mask && pixel_weight.dtype() != DataType::Float32)
                    launch_h0(target.ptr<float>(), pixel_weight.ptr<uint8_t>());
                else
                    launch_h0(target.ptr<float>(), has_pixel_mask ? pixel_weight.ptr<float>() : static_cast<const float*>(nullptr));
            }
        }

        if (use_oct1) {
            const dim3 block(16, 16);
            const dim3 grid((w1 + 15) / 16, (h1 + 15) / 16);
            haar_2x2_from_ll_kernel<<<grid, block, 0, stream>>>(
                workspace.haar_p[0].ptr<float>(), workspace.haar_t[0].ptr<float>(),
                has_mask ? workspace.haar_m[0].ptr<float>() : nullptr,
                workspace.haar_p[1].ptr<float>(), workspace.haar_t[1].ptr<float>(),
                has_mask ? workspace.haar_m[1].ptr<float>() : nullptr,
                h0, w0, h1, w1);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.fwd1");
        }
        if (use_oct2) {
            const dim3 block(16, 16);
            const dim3 grid((w2 + 15) / 16, (h2 + 15) / 16);
            haar_2x2_from_ll_kernel<<<grid, block, 0, stream>>>(
                workspace.haar_p[1].ptr<float>(), workspace.haar_t[1].ptr<float>(),
                has_mask ? workspace.haar_m[1].ptr<float>() : nullptr,
                workspace.haar_p[2].ptr<float>(), workspace.haar_t[2].ptr<float>(),
                has_mask ? workspace.haar_m[2].ptr<float>() : nullptr,
                h1, w1, h2, w2);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.fwd2");
        }

        bool acc = false;
        if (use_oct2) {
            const dim3 tiles2((w2 + TILE_X - 1) / TILE_X, (h2 + TILE_Y - 1) / TILE_Y);
            const dim3 tile_threads(TILE_X, TILE_Y);
            const int blocks2 = std::min(static_cast<int>(tiles2.x * tiles2.y), MAX_BLOCKS);
            haar_energy3_forward<<<blocks2, BLOCK_SIZE, 0, stream>>>(
                workspace.haar_p[2].ptr<float>(), workspace.haar_t[2].ptr<float>(),
                has_mask ? workspace.haar_m[2].ptr<float>() : nullptr,
                workspace.partial.ptr<float>(), h2, w2, GRADIENT_LOSS_EPSILON, kExcessRatio, mix);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.energy_fwd2");
            reduce_haar_loss_kernel<<<1, BLOCK_SIZE, 0, stream>>>(
                workspace.partial.ptr<float>(), workspace.totals.ptr<float>(),
                workspace.haar_loss.ptr<float>(), blocks2, weight * kOctW2Scale * mix, acc);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.reduce2");
            acc = true;
            haar_energy3_backward<<<tiles2, tile_threads, 0, stream>>>(
                workspace.haar_p[2].ptr<float>(), workspace.haar_t[2].ptr<float>(),
                has_mask ? workspace.haar_m[2].ptr<float>() : nullptr,
                workspace.totals.ptr<float>(), nullptr, workspace.haar_gll[1].ptr<float>(), nullptr,
                h2, w2, h1, w1, GRADIENT_LOSS_EPSILON, kExcessRatio, mix);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.energy_bwd2");
        }

        if (use_oct1) {
            const dim3 tiles1((w1 + TILE_X - 1) / TILE_X, (h1 + TILE_Y - 1) / TILE_Y);
            const dim3 tile_threads(TILE_X, TILE_Y);
            const int blocks1 = std::min(static_cast<int>(tiles1.x * tiles1.y), MAX_BLOCKS);
            haar_energy3_forward<<<blocks1, BLOCK_SIZE, 0, stream>>>(
                workspace.haar_p[1].ptr<float>(), workspace.haar_t[1].ptr<float>(),
                has_mask ? workspace.haar_m[1].ptr<float>() : nullptr,
                workspace.partial.ptr<float>(), h1, w1, GRADIENT_LOSS_EPSILON, kExcessRatio, mix);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.energy_fwd1");
            reduce_haar_loss_kernel<<<1, BLOCK_SIZE, 0, stream>>>(
                workspace.partial.ptr<float>(), workspace.totals.ptr<float>(),
                workspace.haar_loss.ptr<float>(), blocks1, weight * kOctW1, acc);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.reduce1");
            acc = true;
            haar_energy3_backward<<<tiles1, tile_threads, 0, stream>>>(
                workspace.haar_p[1].ptr<float>(), workspace.haar_t[1].ptr<float>(),
                has_mask ? workspace.haar_m[1].ptr<float>() : nullptr,
                workspace.totals.ptr<float>(),
                use_oct2 ? workspace.haar_gll[1].ptr<float>() : nullptr,
                workspace.haar_gll[0].ptr<float>(), nullptr,
                h1, w1, h0, w0, GRADIENT_LOSS_EPSILON, kExcessRatio, mix);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.energy_bwd1");
        }

        {
            const dim3 tiles0((w0 + TILE_X - 1) / TILE_X, (h0 + TILE_Y - 1) / TILE_Y);
            const dim3 tile_threads(TILE_X, TILE_Y);
            const int blocks0 = std::min(static_cast<int>(tiles0.x * tiles0.y), MAX_BLOCKS);
            haar_energy3_forward<<<blocks0, BLOCK_SIZE, 0, stream>>>(
                workspace.haar_p[0].ptr<float>(), workspace.haar_t[0].ptr<float>(),
                has_mask ? workspace.haar_m[0].ptr<float>() : nullptr,
                workspace.partial.ptr<float>(), h0, w0, GRADIENT_LOSS_EPSILON, kExcessRatio, mix);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.energy_fwd0");
            reduce_haar_loss_kernel<<<1, BLOCK_SIZE, 0, stream>>>(
                workspace.partial.ptr<float>(), workspace.totals.ptr<float>(),
                workspace.haar_loss.ptr<float>(), blocks0, weight * kOctW0, acc);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.reduce0");
            haar_energy3_backward<<<tiles0, tile_threads, 0, stream>>>(
                workspace.haar_p[0].ptr<float>(), workspace.haar_t[0].ptr<float>(),
                has_mask ? workspace.haar_m[0].ptr<float>() : nullptr,
                workspace.totals.ptr<float>(),
                use_oct1 ? workspace.haar_gll[0].ptr<float>() : nullptr,
                nullptr, gradient.ptr<float>(),
                h0, w0, height, width, GRADIENT_LOSS_EPSILON, kExcessRatio, mix);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.haar.energy_bwd0");
        }
        record_borrowed_loss_view_use(gradient, stream, gradient_producer_stream);
        return workspace.haar_loss;
    }

    void add_contrast_deficit_error_map(
        const lfs::core::Tensor& image, const lfs::core::Tensor& target,
        const lfs::core::Tensor* valid_mask, lfs::core::Tensor& error_map, const float boost_weight) {
        if (!(boost_weight > 0.0f) || !image.is_valid() || !target.is_valid() || !error_map.is_valid())
            return;
        if (image.ndim() != 3 || image.shape()[0] != 3 || target.shape() != image.shape())
            return;
        const int height = static_cast<int>(image.shape()[1]);
        const int width = static_cast<int>(image.shape()[2]);
        if (height < 10 || width < 10 || error_map.numel() != static_cast<size_t>(height) * width)
            return;
        const cudaStream_t current = core::getCurrentCUDAStream();
        const cudaStream_t fallback = error_map.stream();
        const cudaStream_t stream =
            current ? current : (core::is_stream_retired(fallback) ? nullptr : fallback);
        LFS_ASSERT(image.device() == lfs::core::Device::CUDA &&
                   (image.dtype() == lfs::core::DataType::Float32 || image.dtype() == lfs::core::DataType::Float16));
        LFS_ASSERT(target.device() == lfs::core::Device::CUDA &&
                   (target.dtype() == lfs::core::DataType::Float32 || target.dtype() == lfs::core::DataType::UInt8));
        (void)error_map.data_ptr();
        LFS_ASSERT(error_map.device() == lfs::core::Device::CUDA &&
                   error_map.dtype() == lfs::core::DataType::Float32 && error_map.is_contiguous());
        const auto image_contig = image.contiguous();
        const auto target_contig = target.contiguous();
        const auto error_map_producer_stream = error_map.stream();
        image_contig.sync_to_stream(stream);
        target_contig.sync_to_stream(stream);
        error_map.sync_to_stream(stream);
        if (error_map.stream() != stream)
            error_map.set_stream(stream);
        const dim3 block(16, 16);
        const dim3 grid((width + 15) / 16, (height + 15) / 16);
        const bool has_m = valid_mask != nullptr && valid_mask->is_valid() &&
                           valid_mask->numel() == static_cast<size_t>(height) * width;
        lfs::core::Tensor mask_contig;
        if (has_m) {
            LFS_ASSERT(valid_mask->device() == lfs::core::Device::CUDA &&
                       (valid_mask->dtype() == lfs::core::DataType::Float32 ||
                        valid_mask->dtype() == lfs::core::DataType::UInt8 ||
                        valid_mask->dtype() == lfs::core::DataType::Bool));
            mask_contig = valid_mask->contiguous();
            mask_contig.sync_to_stream(stream);
        }
        auto launch = [&]<typename T, typename M>(const T* tp, const M* mp) {
            contrast_deficit_error_map_kernel<<<grid, block, 0, stream>>>(
                FloatImageView(image_contig), tp, mp, error_map.ptr<float>(), height, width, boost_weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.contrast_deficit_error_map");
        };
        if (target_contig.dtype() == lfs::core::DataType::UInt8) {
            if (has_m && mask_contig.dtype() != lfs::core::DataType::Float32)
                launch(target_contig.ptr<uint8_t>(), mask_contig.ptr<uint8_t>());
            else
                launch(target_contig.ptr<uint8_t>(), has_m ? mask_contig.ptr<float>() : static_cast<const float*>(nullptr));
        } else {
            if (has_m && mask_contig.dtype() != lfs::core::DataType::Float32)
                launch(target_contig.ptr<float>(), mask_contig.ptr<uint8_t>());
            else
                launch(target_contig.ptr<float>(), has_m ? mask_contig.ptr<float>() : static_cast<const float*>(nullptr));
        }
        record_borrowed_loss_view_use(error_map, stream, error_map_producer_stream);
    }
} // namespace lfs::training::kernels
