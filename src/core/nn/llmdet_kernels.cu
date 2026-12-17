/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "nn_device.cuh"
#include "nn_kernels.hpp"
#include "nn_nvtx.hpp"

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math_constants.h>

namespace lfs::core::nn::kernels {
    namespace {

        __device__ __forceinline__ int float_to_ordered_int(float f) {
            const uint32_t u = __float_as_uint(f);
            return static_cast<int>((u & 0x80000000u) ? (~u ^ 0x80000000u) : u);
        }

        __device__ __forceinline__ float ordered_int_to_float(int x) {
            const uint32_t u = static_cast<uint32_t>(x);
            return __uint_as_float((x < 0) ? (~u ^ 0x80000000u) : u);
        }

        __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, offset);
            return v;
        }

        __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
            return v;
        }

        __global__ void fusion_init_max_kernel(int* max_buf, int count) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < count)
                max_buf[i] = float_to_ordered_int(-FLT_MAX);
        }

        // Computes scores[h, s, t] = dot(qv[s, h, :], kt[t, h, :]) directly on [S, H*256] and [T, H*256],
        // simultaneously reducing global_max (max_buf[0]) and per-(h,t) col_max (max_buf[1 + h*T + t]).
        template <bool kHalf>
        __global__ void __launch_bounds__(256)
            fusion_scores_kernel(const void* __restrict__ qv, const void* __restrict__ kt,
                                 float* __restrict__ scores, int* __restrict__ max_buf,
                                 int spatial, int text_len, int heads) {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int s = static_cast<int>(blockIdx.x) * 8 + warp;
            const int h = static_cast<int>(blockIdx.y);
            const bool valid_s = s < spatial;

            float q_reg[8];
            if (valid_s) {
                const long long q_base = (static_cast<long long>(s) * heads + h) * 256;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    q_reg[j] = device::ld_strided(qv, q_base + lane + j * 32, kHalf);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    q_reg[j] = 0.0f;
            }

            __shared__ float smem_kt[256];
            __shared__ float smem_warp_scores[8];
            float block_gmax = -FLT_MAX;

            for (int t = 0; t < text_len; ++t) {
                const long long k_base = (static_cast<long long>(t) * heads + h) * 256;
                smem_kt[tid] = device::ld_strided(kt, k_base + tid, kHalf);
                __syncthreads();

                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(q_reg[j], smem_kt[lane + j * 32], dot);
                dot = warp_sum(dot);

                if (lane == 0) {
                    if (valid_s)
                        scores[(static_cast<long long>(h) * spatial + s) * text_len + t] = dot;
                    smem_warp_scores[warp] = valid_s ? dot : -FLT_MAX;
                }
                __syncthreads();

                if (tid == 0) {
                    float tmax = -FLT_MAX;
#pragma unroll
                    for (int w = 0; w < 8; ++w)
                        tmax = fmaxf(tmax, smem_warp_scores[w]);
                    if (tmax > -FLT_MAX) {
                        atomicMax(&max_buf[1 + h * text_len + t], float_to_ordered_int(tmax));
                        block_gmax = fmaxf(block_gmax, tmax);
                    }
                }
                __syncthreads();
            }

            if (tid == 0 && block_gmax > -FLT_MAX)
                atomicMax(&max_buf[0], float_to_ordered_int(block_gmax));
        }

        // Vision branch: softmax over text_len on stabilized scores and weighted sum of vt directly into [S, H*256].
        template <bool kHalf>
        __global__ void __launch_bounds__(256)
            fusion_vision_ctx_kernel(const float* __restrict__ scores, const void* __restrict__ vt,
                                     const int* __restrict__ max_buf, void* __restrict__ ctx_v,
                                     int spatial, int text_len, int heads) {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int s = static_cast<int>(blockIdx.x) * 8 + warp;
            const int h = static_cast<int>(blockIdx.y);
            const bool valid_s = s < spatial;
            const float gmax = ordered_int_to_float(max_buf[0]);

            float w_reg[8];
            if (valid_s) {
                const long long row_base = (static_cast<long long>(h) * spatial + s) * text_len;
                float lmax = -FLT_MAX;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int t = lane + k * 32;
                    if (t < text_len) {
                        const float stab = fminf(fmaxf(scores[row_base + t] - gmax, -50000.0f), 50000.0f);
                        w_reg[k] = stab;
                        lmax = fmaxf(lmax, stab);
                    } else {
                        w_reg[k] = -FLT_MAX;
                    }
                }
                const float rmax = warp_max(lmax);
                float lsum = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int t = lane + k * 32;
                    if (t < text_len) {
                        const float e = expf(w_reg[k] - rmax);
                        w_reg[k] = e;
                        lsum += e;
                    } else {
                        w_reg[k] = 0.0f;
                    }
                }
                const float rsum = warp_sum(lsum);
                const float inv_sum = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    w_reg[k] *= inv_sum;
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    w_reg[k] = 0.0f;
            }

            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            __shared__ float smem_vt[256];

            for (int t = 0; t < text_len; ++t) {
                const long long v_base = (static_cast<long long>(t) * heads + h) * 256;
                smem_vt[tid] = device::ld_strided(vt, v_base + tid, kHalf);
                __syncthreads();

                if (valid_s) {
                    const float wt = __shfl_sync(0xffffffffu, w_reg[t >> 5], t & 31);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc[j] = fmaf(wt, smem_vt[lane + j * 32], acc[j]);
                }
                __syncthreads();
            }

            if (valid_s) {
                const long long out_base = (static_cast<long long>(s) * heads + h) * 256;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    device::st_strided(ctx_v, out_base + lane + j * 32, acc[j], kHalf);
            }
        }

        // Text branch split-K over spatial tokens S, tiling 8 text tokens per block so vv[s, h, d] is read once.
        template <bool kHalf>
        __global__ void __launch_bounds__(256)
            fusion_text_splitk_kernel(const float* __restrict__ scores, const void* __restrict__ vv,
                                      const int* __restrict__ max_buf, float* __restrict__ partial_t,
                                      int spatial, int text_len, int heads, int k_splits) {
            const int d = static_cast<int>(threadIdx.x);
            const int split = static_cast<int>(blockIdx.x);
            const int h = static_cast<int>(blockIdx.y);
            const int t0 = static_cast<int>(blockIdx.z) * 8;
            const int t_cnt = min(8, text_len - t0);
            if (t_cnt <= 0)
                return;

            const float gmax = ordered_int_to_float(max_buf[0]);
            float stab_cmax[8];
            float acc[8];
            float sum_w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] = 0.0f;
                sum_w[k] = 0.0f;
                if (k < t_cnt) {
                    const float cm = ordered_int_to_float(max_buf[1 + h * text_len + t0 + k]);
                    stab_cmax[k] = fminf(fmaxf(cm - gmax, -50000.0f), 50000.0f);
                } else {
                    stab_cmax[k] = 0.0f;
                }
            }

            const int chunk = (spatial + k_splits - 1) / k_splits;
            const int s_start = split * chunk;
            const int s_end = min(spatial, s_start + chunk);
            const long long head_score_base = static_cast<long long>(h) * spatial * text_len;

            for (int s = s_start; s < s_end; ++s) {
                const float v_val = device::ld_strided(vv, (static_cast<long long>(s) * heads + h) * 256 + d, kHalf);
                const long long sc_row = head_score_base + static_cast<long long>(s) * text_len + t0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < t_cnt) {
                        const float stab = fminf(fmaxf(scores[sc_row + k] - gmax, -50000.0f), 50000.0f);
                        const float ts = fminf(fmaxf(stab - stab_cmax[k], -50000.0f), 50000.0f);
                        const float w = expf(ts);
                        acc[k] = fmaf(w, v_val, acc[k]);
                        sum_w[k] += w;
                    }
                }
            }

            for (int k = 0; k < t_cnt; ++k) {
                const long long p_base =
                    ((static_cast<long long>(split) * heads + h) * text_len + (t0 + k)) * 257;
                partial_t[p_base + d] = acc[k];
                if (d == 0)
                    partial_t[p_base + 256] = sum_w[k];
            }
        }

        template <bool kHalf>
        __global__ void __launch_bounds__(256)
            fusion_text_reduce_kernel(const float* __restrict__ partial_t, void* __restrict__ ctx_t,
                                      int text_len, int heads, int k_splits) {
            const int d = static_cast<int>(threadIdx.x);
            const int t = static_cast<int>(blockIdx.x);
            const int h = static_cast<int>(blockIdx.y);
            float acc = 0.0f;
            float total_w = 0.0f;
            const long long split_stride = static_cast<long long>(heads) * text_len * 257;
            const long long base = (static_cast<long long>(h) * text_len + t) * 257;
            for (int s = 0; s < k_splits; ++s) {
                const long long off = static_cast<long long>(s) * split_stride + base;
                acc += partial_t[off + d];
                total_w += partial_t[off + 256];
            }
            const float out_val = (total_w > 0.0f) ? (acc / total_w) : 0.0f;
            device::st_strided(ctx_t, (static_cast<long long>(t) * heads + h) * 256 + d, out_val, kHalf);
        }

        // Fused warp-uniform multi-scale deformable attention for LLMDet (8 heads, 32 channels/head, <=4 levels, 4 pts).
        // Performs inline softmax over 16 attention logits + exact FP32 location calculation + 32-lane coalesced bilinear gather.
        template <bool kHalf, bool kRef4D>
        __global__ void __launch_bounds__(256)
            deformable_attention_fused_kernel(const void* __restrict__ value,
                                              const void* __restrict__ offsets,
                                              const void* __restrict__ attn_logits,
                                              const float* __restrict__ reference,
                                              void* __restrict__ output,
                                              long long batch, long long spatial, long long queries,
                                              DeformableLevels levels) {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const long long qh_idx = static_cast<long long>(blockIdx.x) * 8 + warp;
            const long long total_qh = batch * queries * 8;
            if (qh_idx >= total_qh)
                return;

            const int h = static_cast<int>(qh_idx & 7);
            const long long bq = qh_idx >> 3;
            const long long b = bq / queries;
            const int p_tot = levels.count * 4;

            // Step 1: Lanes 0..p_tot-1 compute warp-uniform softmax weights & exact FP32 bilinear corner coords/weights.
            float logit = -FLT_MAX;
            if (lane < p_tot)
                logit = device::ld_strided(attn_logits, qh_idx * p_tot + lane, kHalf);
            const float lmax = warp_max(logit);
            const float e = (lane < p_tot) ? expf(logit - lmax) : 0.0f;
            const float esum = warp_sum(e);
            const float weight = (lane < p_tot && esum > 0.0f) ? (e / esum) : 0.0f;

            int sx0 = 0, sy0 = 0;
            float sw00 = 0.0f, sw01 = 0.0f, sw10 = 0.0f, sw11 = 0.0f;
            int in_bounds = 0;
            int is_nan = 0;
            if (lane < p_tot) {
                const int lvl = lane >> 2;
                const int H = levels.height[lvl];
                const int W = levels.width[lvl];
                const long long sample = qh_idx * p_tot + lane;
                const float ox = device::ld_strided(offsets, sample * 2, kHalf);
                const float oy = device::ld_strided(offsets, sample * 2 + 1, kHalf);
                float lx, ly;
                if constexpr (kRef4D) {
                    const float rx = reference[bq * 4 + 0];
                    const float ry = reference[bq * 4 + 1];
                    const float rw = reference[bq * 4 + 2];
                    const float rh = reference[bq * 4 + 3];
                    lx = rx + ox * rw * 0.125f;
                    ly = ry + oy * rh * 0.125f;
                } else {
                    const float rx = reference[bq * 2 + 0];
                    const float ry = reference[bq * 2 + 1];
                    lx = rx + ox / static_cast<float>(W);
                    ly = ry + oy / static_cast<float>(H);
                }
                const float x = lx * static_cast<float>(W) - 0.5f;
                const float y = ly * static_cast<float>(H) - 0.5f;
                if (!isfinite(x) || !isfinite(y)) {
                    is_nan = 1;
                } else if (x > -1.0f && x < static_cast<float>(W) && y > -1.0f && y < static_cast<float>(H)) {
                    in_bounds = 1;
                    sx0 = static_cast<int>(floorf(x));
                    sy0 = static_cast<int>(floorf(y));
                    const float dx = x - static_cast<float>(sx0);
                    const float dy = y - static_cast<float>(sy0);
                    const float omx = 1.0f - dx;
                    const float omy = 1.0f - dy;
                    sw00 = omx * omy * weight;
                    sw01 = dx * omy * weight;
                    sw10 = omx * dy * weight;
                    sw11 = dx * dy * weight;
                }
            }

            const bool any_nan = (__ballot_sync(0xffffffffu, is_nan != 0) != 0);
            float acc = 0.0f;
            if (!any_nan) {
                const long long batch_off = b * spatial;
                for (int k = 0; k < p_tot; ++k) {
                    const int kin = __shfl_sync(0xffffffffu, in_bounds, k);
                    if (!kin)
                        continue;
                    const int x0 = __shfl_sync(0xffffffffu, sx0, k);
                    const int y0 = __shfl_sync(0xffffffffu, sy0, k);
                    const float w00 = __shfl_sync(0xffffffffu, sw00, k);
                    const float w01 = __shfl_sync(0xffffffffu, sw01, k);
                    const float w10 = __shfl_sync(0xffffffffu, sw10, k);
                    const float w11 = __shfl_sync(0xffffffffu, sw11, k);
                    const int lvl = k >> 2;
                    const int H = levels.height[lvl];
                    const int W = levels.width[lvl];
                    const long long loff = batch_off + levels.offset[lvl];
                    const int x1 = x0 + 1;
                    const int y1 = y0 + 1;
                    const bool y0_ok = y0 >= 0 && y0 < H;
                    const bool y1_ok = y1 >= 0 && y1 < H;
                    const bool x0_ok = x0 >= 0 && x0 < W;
                    const bool x1_ok = x1 >= 0 && x1 < W;
                    if (y0_ok) {
                        const long long row0 = loff + static_cast<long long>(y0) * W;
                        if (x0_ok) {
                            const long long idx = ((row0 + x0) * 8 + h) * 32 + lane;
                            acc = fmaf(device::ld_strided(value, idx, kHalf), w00, acc);
                        }
                        if (x1_ok) {
                            const long long idx = ((row0 + x1) * 8 + h) * 32 + lane;
                            acc = fmaf(device::ld_strided(value, idx, kHalf), w01, acc);
                        }
                    }
                    if (y1_ok) {
                        const long long row1 = loff + static_cast<long long>(y1) * W;
                        if (x0_ok) {
                            const long long idx = ((row1 + x0) * 8 + h) * 32 + lane;
                            acc = fmaf(device::ld_strided(value, idx, kHalf), w10, acc);
                        }
                        if (x1_ok) {
                            const long long idx = ((row1 + x1) * 8 + h) * 32 + lane;
                            acc = fmaf(device::ld_strided(value, idx, kHalf), w11, acc);
                        }
                    }
                }
            } else {
                acc = CUDART_NAN_F;
            }
            device::st_strided(output, qh_idx * 32 + lane, acc, kHalf);
        }

        // Fused pad + cyclic roll(-shift) + 7x7 window partition (+ optional window reorder) for Swin-T.
        template <bool kHalf>
        __global__ void swin_shift_window_partition_kernel(const void* __restrict__ input,
                                                           void* __restrict__ output,
                                                           int h, int w, int hp, int wp, int c,
                                                           int shift,
                                                           const int* __restrict__ window_order) {
            const long long total = static_cast<long long>(hp) * wp * c;
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= total)
                return;
            const int ch = static_cast<int>(i % c);
            const int pix = static_cast<int>(i / c);
            const int in_win = pix % 49;
            const int out_win = pix / 49;
            const int win_idx = window_order ? window_order[out_win] : out_win;
            const int n_w = wp / 7;
            const int py = (win_idx / n_w) * 7 + (in_win / 7);
            const int px = (win_idx % n_w) * 7 + (in_win % 7);
            const int sy = (py + shift) % hp;
            const int sx = (px + shift) % wp;
            float val = 0.0f;
            if (sy < h && sx < w)
                val = device::ld_strided(input, (static_cast<long long>(sy) * w + sx) * c + ch, kHalf);
            device::st_strided(output, i, val, kHalf);
        }

        // Fused optional window restore + 7x7 window unpartition + cyclic roll(+shift) + crop(h, w) + residual add for Swin-T.
        template <bool kHalf>
        __global__ void swin_unwindow_shift_add_kernel(const void* __restrict__ windows,
                                                       const void* __restrict__ residual,
                                                       void* __restrict__ output,
                                                       int h, int w, int hp, int wp, int c,
                                                       int shift,
                                                       const int* __restrict__ window_restore) {
            const long long total = static_cast<long long>(h) * w * c;
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= total)
                return;
            const int ch = static_cast<int>(i % c);
            const int pix = static_cast<int>(i / c);
            const int y = pix / w;
            const int x = pix % w;
            const int uy = (y - shift + hp) % hp;
            const int ux = (x - shift + wp) % wp;
            const int n_w = wp / 7;
            const int orig_win = (uy / 7) * n_w + (ux / 7);
            const int win_idx = window_restore ? window_restore[orig_win] : orig_win;
            const int in_win = (uy % 7) * 7 + (ux % 7);
            const long long w_off = (static_cast<long long>(win_idx) * 49 + in_win) * c + ch;
            const float val = device::ld_strided(windows, w_off, kHalf) + device::ld_strided(residual, i, kHalf);
            device::st_strided(output, i, val, kHalf);
        }

        // Fused pad(2) + 2x2 patch merging [H, W, C] -> [(H+1)/2, (W+1)/2, 4*C] matching Swin-T order (00,10,01,11).
        template <bool kHalf>
        __global__ void swin_downsample_2x2_kernel(const void* __restrict__ input,
                                                   void* __restrict__ output,
                                                   int h, int w, int h2, int w2, int c) {
            const int c4 = c * 4;
            const long long total = static_cast<long long>(h2) * w2 * c4;
            const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= total)
                return;
            const int out_c = static_cast<int>(i % c4);
            const int q = out_c / c;
            const int ch = out_c % c;
            const int pix = static_cast<int>(i / c4);
            const int oy = pix / w2;
            const int ox = pix % w2;
            const int sy = oy * 2 + (q & 1);
            const int sx = ox * 2 + (q >> 1);
            float val = 0.0f;
            if (sy < h && sx < w)
                val = device::ld_strided(input, (static_cast<long long>(sy) * w + sx) * c + ch, kHalf);
            device::st_strided(output, i, val, kHalf);
        }

    } // namespace

    void llmdet_fusion_bi_attention(const void* qv, const void* vv, const void* kt, const void* vt,
                                    void* ctx_v, void* ctx_t, float* scores_buf, int* max_buf,
                                    float* partial_t_buf, int spatial, int text_len, int heads,
                                    int k_splits, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/llmdet_fusion_bi_attn");
        const int max_count = 1 + heads * text_len;
        fusion_init_max_kernel<<<(max_count + 255) / 256, 256, 0, stream>>>(max_buf, max_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_init_max");

        const dim3 grid_s((spatial + 7) / 8, heads);
        const dim3 grid_tk(k_splits, heads, (text_len + 7) / 8);
        const dim3 grid_tr(text_len, heads);
        if (dtype == DataType::Float16) {
            fusion_scores_kernel<true><<<grid_s, 256, 0, stream>>>(
                qv, kt, scores_buf, max_buf, spatial, text_len, heads);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_scores_fp16");
            fusion_vision_ctx_kernel<true><<<grid_s, 256, 0, stream>>>(
                scores_buf, vt, max_buf, ctx_v, spatial, text_len, heads);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_vision_ctx_fp16");
            fusion_text_splitk_kernel<true><<<grid_tk, 256, 0, stream>>>(
                scores_buf, vv, max_buf, partial_t_buf, spatial, text_len, heads, k_splits);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_text_splitk_fp16");
            fusion_text_reduce_kernel<true><<<grid_tr, 256, 0, stream>>>(
                partial_t_buf, ctx_t, text_len, heads, k_splits);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_text_reduce_fp16");
        } else {
            fusion_scores_kernel<false><<<grid_s, 256, 0, stream>>>(
                qv, kt, scores_buf, max_buf, spatial, text_len, heads);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_scores_fp32");
            fusion_vision_ctx_kernel<false><<<grid_s, 256, 0, stream>>>(
                scores_buf, vt, max_buf, ctx_v, spatial, text_len, heads);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_vision_ctx_fp32");
            fusion_text_splitk_kernel<false><<<grid_tk, 256, 0, stream>>>(
                scores_buf, vv, max_buf, partial_t_buf, spatial, text_len, heads, k_splits);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_text_splitk_fp32");
            fusion_text_reduce_kernel<false><<<grid_tr, 256, 0, stream>>>(
                partial_t_buf, ctx_t, text_len, heads, k_splits);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.fusion_text_reduce_fp32");
        }
    }

    void llmdet_deformable_attention_fused(const void* value, const void* offsets,
                                           const void* attn_logits, const float* reference,
                                           void* output, long long batch, long long spatial,
                                           long long queries, DeformableLevels levels,
                                           bool ref_is_4d, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/llmdet_deformable_fused");
        const long long total_qh = batch * queries * 8;
        if (total_qh <= 0)
            return;
        const int blocks = static_cast<int>((total_qh + 7) / 8);
        if (dtype == DataType::Float16) {
            if (ref_is_4d) {
                deformable_attention_fused_kernel<true, true><<<blocks, 256, 0, stream>>>(
                    value, offsets, attn_logits, reference, output, batch, spatial, queries, levels);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.deformable_fused_fp16_4d");
            } else {
                deformable_attention_fused_kernel<true, false><<<blocks, 256, 0, stream>>>(
                    value, offsets, attn_logits, reference, output, batch, spatial, queries, levels);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.deformable_fused_fp16_2d");
            }
        } else {
            if (ref_is_4d) {
                deformable_attention_fused_kernel<false, true><<<blocks, 256, 0, stream>>>(
                    value, offsets, attn_logits, reference, output, batch, spatial, queries, levels);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.deformable_fused_fp32_4d");
            } else {
                deformable_attention_fused_kernel<false, false><<<blocks, 256, 0, stream>>>(
                    value, offsets, attn_logits, reference, output, batch, spatial, queries, levels);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.llmdet.deformable_fused_fp32_2d");
            }
        }
    }

    void swin_shift_window_partition(const void* input, void* output, int h, int w, int hp, int wp,
                                     int c, int shift, const int* window_order, DataType dtype,
                                     cudaStream_t stream) {
        const long long total = static_cast<long long>(hp) * wp * c;
        const int blocks = static_cast<int>((total + 255) / 256);
        if (dtype == DataType::Float16) {
            swin_shift_window_partition_kernel<true><<<blocks, 256, 0, stream>>>(
                input, output, h, w, hp, wp, c, shift, window_order);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.swin.shift_window_partition_fp16");
        } else {
            swin_shift_window_partition_kernel<false><<<blocks, 256, 0, stream>>>(
                input, output, h, w, hp, wp, c, shift, window_order);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.swin.shift_window_partition_fp32");
        }
    }

    void swin_unwindow_shift_add(const void* windows, const void* residual, void* output, int h,
                                 int w, int hp, int wp, int c, int shift, const int* window_restore,
                                 DataType dtype, cudaStream_t stream) {
        const long long total = static_cast<long long>(h) * w * c;
        const int blocks = static_cast<int>((total + 255) / 256);
        if (dtype == DataType::Float16) {
            swin_unwindow_shift_add_kernel<true><<<blocks, 256, 0, stream>>>(
                windows, residual, output, h, w, hp, wp, c, shift, window_restore);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.swin.unwindow_shift_add_fp16");
        } else {
            swin_unwindow_shift_add_kernel<false><<<blocks, 256, 0, stream>>>(
                windows, residual, output, h, w, hp, wp, c, shift, window_restore);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.swin.unwindow_shift_add_fp32");
        }
    }

    void swin_downsample_2x2(const void* input, void* output, int h, int w, int c, DataType dtype,
                             cudaStream_t stream) {
        const int h2 = (h + 1) / 2;
        const int w2 = (w + 1) / 2;
        const long long total = static_cast<long long>(h2) * w2 * c * 4;
        const int blocks = static_cast<int>((total + 255) / 256);
        if (dtype == DataType::Float16) {
            swin_downsample_2x2_kernel<true><<<blocks, 256, 0, stream>>>(input, output, h, w, h2, w2, c);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.swin.downsample_2x2_fp16");
        } else {
            swin_downsample_2x2_kernel<false><<<blocks, 256, 0, stream>>>(input, output, h, w, h2, w2, c);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.swin.downsample_2x2_fp32");
        }
    }

} // namespace lfs::core::nn::kernels
