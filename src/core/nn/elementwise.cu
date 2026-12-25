/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "nn_device.cuh"
#include "nn_kernels.hpp"
#include "nn_nvtx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math_constants.h>
#include <mutex>
#include <vector>

namespace lfs::core::nn::kernels {
    namespace {

        __global__ void deformable_attention_kernel(
            const void* value, const void* locations, const void* weights, void* output,
            long long total, long long spatial, long long queries, long long heads,
            long long channels, long long points, DeformableLevels levels, bool half) {
            for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < total; i += static_cast<long long>(blockDim.x) * gridDim.x) {
                const auto channel = i % channels, head = i / channels % heads;
                const auto query = i / (channels * heads) % queries;
                const auto batch = i / (channels * heads * queries);
                float sum = 0;
                for (int level = 0; level < levels.count; ++level) {
                    const int height = levels.height[level], width = levels.width[level];
                    for (long long point = 0; point < points; ++point) {
                        const auto sample = ((((batch * queries + query) * heads + head) * levels.count + level) * points + point);
                        const float x = device::ld_strided(locations, sample * 2, half) * width - 0.5f;
                        const float y = device::ld_strided(locations, sample * 2 + 1, half) * height - 0.5f;
                        const float weight = device::ld_strided(weights, sample, half);
                        if (!isfinite(x) || !isfinite(y)) {
                            sum = CUDART_NAN_F;
                            continue;
                        }
                        // Reject before floor/cast: arbitrarily distant coordinates are valid zero padding.
                        if (x <= -1 || x >= width || y <= -1 || y >= height)
                            continue;
                        const int x0 = int(floorf(x)), y0 = int(floorf(y));
                        const float dx = x - x0, dy = y - y0;
                        float sampled = 0;
                        for (int iy = 0; iy < 2; ++iy)
                            for (int ix = 0; ix < 2; ++ix) {
                                const int sx = x0 + ix, sy = y0 + iy;
                                if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                                    const auto position = levels.offset[level] + static_cast<long long>(sy) * width + sx;
                                    const auto index = ((batch * spatial + position) * heads + head) * channels + channel;
                                    sampled += device::ld_strided(value, index, half) *
                                               (ix ? dx : 1 - dx) * (iy ? dy : 1 - dy);
                                }
                            }
                        sum += sampled * weight;
                    }
                }
                device::st_strided(output, i, sum, half);
            }
        }

        __global__ void resample_pil_axis_kernel(const float* input, float* output, const int* bounds,
                                                 const int* coefficients, int taps, int count,
                                                 int in_h, int in_w, int out_h, int out_w, bool horizontal) {
            const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (index >= count)
                return;
            const int x = index % out_w, y = index / out_w % out_h, plane = index / (out_h * out_w);
            const int target = horizontal ? x : y;
            const int first = bounds[2 * target], length = bounds[2 * target + 1];
            int sum = 1 << 21;
            for (int i = 0; i < length; ++i) {
                const int source = plane * in_h * in_w + (horizontal ? y * in_w + first + i : (first + i) * in_w + x);
                sum += __float2int_rn(input[source] * 255.0f) * coefficients[target * taps + i];
            }
            output[index] = float(max(0, min(255, sum >> 22))) / 255.0f;
        }

        __global__ void horizontal_distance_kernel(const float* input, float* distance, int count, int width, int radius) {
            const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count)
                return;
            const int x = i % width;
            int nearest = radius + 1;
            if (input[i] > 0.0f) {
                nearest = 0;
            } else {
                for (int d = 1; d <= radius; ++d) {
                    if ((x - d >= 0 && input[i - d] > 0.0f) || (x + d < width && input[i + d] > 0.0f)) {
                        nearest = d;
                        break;
                    }
                }
            }
            distance[i] = float(nearest * nearest);
        }

        __global__ void disk_distance_kernel(const float* distance, float* output, int count, int height, int width, int radius) {
            const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= count)
                return;
            const int y = i / width % height;
            const float r2 = float(radius * radius);
            bool inside = distance[i] <= r2;
            for (int d = 1; !inside && d <= radius; ++d) {
                const float d2 = float(d * d);
                if ((y - d >= 0 && distance[i - d * width] + d2 <= r2) ||
                    (y + d < height && distance[i + d * width] + d2 <= r2)) {
                    inside = true;
                    break;
                }
            }
            output[i] = inside ? 1.0f : 0.0f;
        }

        __global__ void round_bfloat16_kernel(const float* input, float* output, size_t count) {
            const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < count)
                output[i] = __bfloat162float(__float2bfloat16_rn(input[i]));
        }

        // Each pixel of the chosen side (background: score <= 0, foreground: score > 0) searches its own 8-connected
        // component and stops once it exceeds eight pixels; components are maximal, so every pixel of a small
        // component reaches the same verdict.
        template <bool kForeground>
        __global__ void replace_small_components_kernel(const float* input, float* output, int count, int height,
                                                        int width, float fill) {
            const int pixel = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (pixel >= count)
                return;
            const float value = input[pixel];
            output[pixel] = value;
            if ((value > 0.0f) != kForeground)
                return;
            constexpr int kMaxPixels = 8;
            const int plane = pixel - pixel % (height * width);
            int component[kMaxPixels];
            int size = 1;
            component[0] = pixel - plane;
            for (int cursor = 0; cursor < size; ++cursor) {
                const int x = component[cursor] % width, y = component[cursor] / width;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx, ny = y + dy;
                        if (nx < 0 || nx >= width || ny < 0 || ny >= height ||
                            (input[plane + ny * width + nx] > 0.0f) != kForeground)
                            continue;
                        const int neighbor = ny * width + nx;
                        bool known = false;
                        for (int i = 0; i < size && !known; ++i)
                            known = component[i] == neighbor;
                        if (known)
                            continue;
                        if (size == kMaxPixels)
                            return;
                        component[size++] = neighbor;
                    }
            }
            output[pixel] = fill;
        }

        template <bool kIsHalf>
        __global__ void rotary_embedding_2d_table_kernel(const void* __restrict__ input,
                                                         void* __restrict__ output,
                                                         const float2* __restrict__ cs_table,
                                                         int total_pairs, int tokens, int dim,
                                                         int height, int width, int excluded) {
            const int pair = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (pair >= total_pairs)
                return;
            const int half_dim = dim >> 1;
            const int quarter_dim = dim >> 2;
            const int pair_in_token = pair % half_dim;
            const int token = (pair / half_dim) % tokens;
            float real = 0.0f;
            float imaginary = 0.0f;
            if constexpr (kIsHalf) {
                const float2 f = __half22float2(reinterpret_cast<const __half2*>(input)[pair]);
                real = f.x;
                imaginary = f.y;
            } else {
                const float2 f = reinterpret_cast<const float2*>(input)[pair];
                real = f.x;
                imaginary = f.y;
            }
            float out_r = real;
            float out_i = imaginary;
            if (token < tokens - excluded) {
                const int spatial = token % (height * width);
                const bool is_x = pair_in_token < quarter_dim;
                const int axis = is_x ? (spatial % width) : (spatial / width);
                const int freq = is_x ? pair_in_token : (pair_in_token - quarter_dim);
                const float2 cs = __ldg(&cs_table[axis * quarter_dim + freq]);
                out_r = fmaf(real, cs.x, -imaginary * cs.y);
                out_i = fmaf(real, cs.y, imaginary * cs.x);
            }
            if constexpr (kIsHalf) {
                reinterpret_cast<__half2*>(output)[pair] = __float22half2_rn(make_float2(out_r, out_i));
            } else {
                reinterpret_cast<float2*>(output)[pair] = make_float2(out_r, out_i);
            }
        }

        const float2* get_or_build_rope2d_table(int max_extent, int dim) {
            const int quarter_dim = dim / 4;
            const int entries = max_extent * quarter_dim;
            if (max_extent <= 0 || quarter_dim <= 0 || entries > 65536) {
                return nullptr;
            }
            int device = 0;
            if (cudaGetDevice(&device) != cudaSuccess) {
                return nullptr;
            }
            struct RopeTableEntry {
                int device = 0;
                int max_extent = 0;
                int dim = 0;
                float2* table = nullptr;
            };
            static std::mutex mutex;
            static std::vector<RopeTableEntry> cache;
            std::lock_guard<std::mutex> lock(mutex);
            for (const auto& entry : cache) {
                if (entry.device == device && entry.dim == dim && entry.max_extent >= max_extent) {
                    return entry.table;
                }
            }
            if (cache.size() >= 8) {
                return nullptr;
            }
            std::vector<float2> host(static_cast<std::size_t>(entries));
            for (int freq = 0; freq < quarter_dim; ++freq) {
                const float inv_freq = 1.0f / std::pow(10000.0f, static_cast<float>(freq * 4) / static_cast<float>(dim));
                for (int pos = 0; pos < max_extent; ++pos) {
                    const float angle = static_cast<float>(pos) * inv_freq;
                    host[static_cast<std::size_t>(pos) * quarter_dim + freq] =
                        make_float2(std::cos(angle), std::sin(angle));
                }
            }
            float2* d_table = nullptr;
            const std::size_t bytes = host.size() * sizeof(float2);
            if (cudaMalloc(&d_table, bytes) != cudaSuccess) {
                return nullptr;
            }
            if (cudaMemcpy(d_table, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (cudaFree(d_table) != cudaSuccess) {
                    return nullptr;
                }
                return nullptr;
            }
            cache.push_back({device, max_extent, dim, d_table});
            return d_table;
        }

        __global__ void rotary_embedding_2d_kernel(const void* input, void* output, int count, int tokens,
                                                   int dim, int height, int width, int excluded, bool is_half) {
            const int pair = int(blockIdx.x * blockDim.x + threadIdx.x);
            if (pair >= count / 2)
                return;
            const int index = pair * 2, token = index / dim % tokens, channel = index % dim;
            const float real = device::ld_strided(input, index, is_half);
            const float imaginary = device::ld_strided(input, index + 1, is_half);
            float cosine = 1, sine = 0;
            if (token < tokens - excluded) {
                const int spatial = token % (height * width);
                const int axis = channel < dim / 2 ? spatial % width : spatial / width;
                const float frequency = 1.0f / powf(10000.0f, float((channel / 2) % (dim / 4) * 4) / dim);
                sincosf(axis * frequency, &sine, &cosine);
            }
            device::st_strided(output, index, real * cosine - imaginary * sine, is_half);
            device::st_strided(output, index + 1, real * sine + imaginary * cosine, is_half);
        }

        __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, offset);
            }
            return v;
        }

        // Single-pass vectorized LayerNorm for even cols <= 2048: loads input pairs once into registers,
        // reduces sum & sumsq in one shared-memory barrier, and writes normalized pairs coalesced.
        template <bool kIsHalf, int kThreads, int kMaxPairs>
        __global__ void __launch_bounds__(kThreads)
            layer_norm_vec2_kernel(const void* __restrict__ x, const void* __restrict__ weight,
                                   const void* __restrict__ bias, void* __restrict__ y,
                                   int rows, int cols, float eps) {
            const int row = static_cast<int>(blockIdx.x);
            if (row >= rows) {
                return;
            }
            const int tid = static_cast<int>(threadIdx.x);
            const int pairs = cols >> 1;
            const long long row_pair_base = static_cast<long long>(row) * pairs;

            float2 vals[kMaxPairs];
            float sum = 0.0f;
            float sumsq = 0.0f;
#pragma unroll
            for (int i = 0; i < kMaxPairs; ++i) {
                const int p = tid + i * kThreads;
                if (p < pairs) {
                    float2 v;
                    if constexpr (kIsHalf) {
                        v = __half22float2(__ldg(reinterpret_cast<const __half2*>(x) + row_pair_base + p));
                    } else {
                        v = __ldg(reinterpret_cast<const float2*>(x) + row_pair_base + p);
                    }
                    vals[i] = v;
                    sum += v.x + v.y;
                    sumsq = fmaf(v.x, v.x, fmaf(v.y, v.y, sumsq));
                }
            }

            constexpr int kWarps = kThreads / 32;
            __shared__ float red_sum[kWarps];
            __shared__ float red_sq[kWarps];
            float ws = warp_sum(sum);
            float wq = warp_sum(sumsq);
            if ((tid & 31) == 0) {
                red_sum[tid >> 5] = ws;
                red_sq[tid >> 5] = wq;
            }
            __syncthreads();
            if (tid < 32) {
                const float vs = (tid < kWarps) ? red_sum[tid] : 0.0f;
                const float vq = (tid < kWarps) ? red_sq[tid] : 0.0f;
                ws = warp_sum(vs);
                wq = warp_sum(vq);
                if (tid == 0) {
                    const float inv_cols = 1.0f / static_cast<float>(cols);
                    const float mean = ws * inv_cols;
                    const float var = fmaxf(0.0f, wq * inv_cols - mean * mean);
                    red_sum[0] = mean;
                    red_sq[0] = rsqrtf(var + eps);
                }
            }
            __syncthreads();
            const float mean = red_sum[0];
            const float inv = red_sq[0];

#pragma unroll
            for (int i = 0; i < kMaxPairs; ++i) {
                const int p = tid + i * kThreads;
                if (p < pairs) {
                    float2 g, b;
                    if constexpr (kIsHalf) {
                        g = __half22float2(__ldg(reinterpret_cast<const __half2*>(weight) + p));
                        b = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias) + p));
                    } else {
                        g = __ldg(reinterpret_cast<const float2*>(weight) + p);
                        b = __ldg(reinterpret_cast<const float2*>(bias) + p);
                    }
                    const float ox = fmaf((vals[i].x - mean) * inv, g.x, b.x);
                    const float oy = fmaf((vals[i].y - mean) * inv, g.y, b.y);
                    if constexpr (kIsHalf) {
                        reinterpret_cast<__half2*>(y)[row_pair_base + p] = __floats2half2_rn(ox, oy);
                    } else {
                        reinterpret_cast<float2*>(y)[row_pair_base + p] = make_float2(ox, oy);
                    }
                }
            }
        }

        // Coalesced NCHW LayerNorm2d: one thread per (n, y, x) pixel across C channels.
        // Single-pass in registers for C <= 32, two-pass for C > 32 (zero transposes, 100% active threads).
        template <bool kIsHalf, int kMaxC>
        __global__ void layer_norm_2d_reg_kernel(const void* __restrict__ x, const void* __restrict__ weight,
                                                 const void* __restrict__ bias, void* __restrict__ y,
                                                 int n, int c, long long spatial, float eps) {
            const long long total = static_cast<long long>(n) * spatial;
            const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total) {
                return;
            }
            const int ni = static_cast<int>(idx / spatial);
            const long long s = idx - static_cast<long long>(ni) * spatial;
            const long long n_base = static_cast<long long>(ni) * c * spatial + s;

            float vals[kMaxC];
            float sum = 0.0f;
            for (int ch = 0; ch < c; ++ch) {
                const long long off = n_base + static_cast<long long>(ch) * spatial;
                const float v = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(x) + off))
                                        : __ldg(static_cast<const float*>(x) + off);
                vals[ch] = v;
                sum += v;
            }
            const float inv_c = 1.0f / static_cast<float>(c);
            const float mean = sum * inv_c;
            float var_sum = 0.0f;
            for (int ch = 0; ch < c; ++ch) {
                const float d = vals[ch] - mean;
                var_sum = fmaf(d, d, var_sum);
            }
            const float inv = rsqrtf(var_sum * inv_c + eps);
            for (int ch = 0; ch < c; ++ch) {
                const float g = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(weight) + ch))
                                        : __ldg(static_cast<const float*>(weight) + ch);
                const float b = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(bias) + ch))
                                        : __ldg(static_cast<const float*>(bias) + ch);
                const float out = fmaf((vals[ch] - mean) * inv, g, b);
                const long long off = n_base + static_cast<long long>(ch) * spatial;
                if constexpr (kIsHalf) {
                    static_cast<__half*>(y)[off] = __float2half_rn(out);
                } else {
                    static_cast<float*>(y)[off] = out;
                }
            }
        }

        template <bool kIsHalf>
        __global__ void layer_norm_2d_2pass_kernel(const void* __restrict__ x, const void* __restrict__ weight,
                                                   const void* __restrict__ bias, void* __restrict__ y,
                                                   int n, int c, long long spatial, float eps) {
            const long long total = static_cast<long long>(n) * spatial;
            const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total) {
                return;
            }
            const int ni = static_cast<int>(idx / spatial);
            const long long s = idx - static_cast<long long>(ni) * spatial;
            const long long n_base = static_cast<long long>(ni) * c * spatial + s;

            float sum = 0.0f;
            float sumsq = 0.0f;
            for (int ch = 0; ch < c; ++ch) {
                const long long off = n_base + static_cast<long long>(ch) * spatial;
                const float v = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(x) + off))
                                        : __ldg(static_cast<const float*>(x) + off);
                sum += v;
                sumsq = fmaf(v, v, sumsq);
            }
            const float inv_c = 1.0f / static_cast<float>(c);
            const float mean = sum * inv_c;
            const float var = fmaxf(0.0f, sumsq * inv_c - mean * mean);
            const float inv = rsqrtf(var + eps);
            for (int ch = 0; ch < c; ++ch) {
                const long long off = n_base + static_cast<long long>(ch) * spatial;
                const float v = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(x) + off))
                                        : __ldg(static_cast<const float*>(x) + off);
                const float g = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(weight) + ch))
                                        : __ldg(static_cast<const float*>(weight) + ch);
                const float b = kIsHalf ? __half2float(__ldg(static_cast<const __half*>(bias) + ch))
                                        : __ldg(static_cast<const float*>(bias) + ch);
                const float out = fmaf((v - mean) * inv, g, b);
                if constexpr (kIsHalf) {
                    static_cast<__half*>(y)[off] = __float2half_rn(out);
                } else {
                    static_cast<float*>(y)[off] = out;
                }
            }
        }

        template <bool kIsHalf>
        __global__ void sam2_candidate_areas_kernel(const void* __restrict__ low_res,
                                                    float* __restrict__ areas_out,
                                                    int pixels) {
            const int cand = static_cast<int>(blockIdx.x);
            const int tid = static_cast<int>(threadIdx.x);
            const long long base = static_cast<long long>(cand) * pixels;
            int local_pos = 0;
            for (int i = tid; i < pixels; i += 256) {
                const float v = kIsHalf ? __half2float(static_cast<const __half*>(low_res)[base + i])
                                        : static_cast<const float*>(low_res)[base + i];
                local_pos += (v > 0.0f) ? 1 : 0;
            }
            float wf = warp_sum(static_cast<float>(local_pos));
            __shared__ float red[8];
            if ((tid & 31) == 0) {
                red[tid >> 5] = wf;
            }
            __syncthreads();
            if (tid < 32) {
                const float v = (tid < 8) ? red[tid] : 0.0f;
                wf = warp_sum(v);
                if (tid == 0) {
                    areas_out[cand] = wf / static_cast<float>(pixels);
                }
            }
        }

        template <bool kIsHalf>
        __global__ void sam2_choose_single_idx_kernel(const void* __restrict__ low_res,
                                                      const void* __restrict__ iou,
                                                      int* __restrict__ out_idx,
                                                      float* __restrict__ out_iou,
                                                      int pixels, float stability_delta,
                                                      float min_stability) {
            const int tid = static_cast<int>(threadIdx.x);
            int local_inter = 0;
            int local_union = 0;
            for (int i = tid; i < pixels; i += 256) {
                const float v = kIsHalf ? __half2float(static_cast<const __half*>(low_res)[i])
                                        : static_cast<const float*>(low_res)[i];
                local_inter += (v > stability_delta) ? 1 : 0;
                local_union += (v > -stability_delta) ? 1 : 0;
            }
            float wi = warp_sum(static_cast<float>(local_inter));
            float wu = warp_sum(static_cast<float>(local_union));
            __shared__ float red_i[8];
            __shared__ float red_u[8];
            if ((tid & 31) == 0) {
                red_i[tid >> 5] = wi;
                red_u[tid >> 5] = wu;
            }
            __syncthreads();
            if (tid < 32) {
                const float vi = (tid < 8) ? red_i[tid] : 0.0f;
                const float vu = (tid < 8) ? red_u[tid] : 0.0f;
                wi = warp_sum(vi);
                wu = warp_sum(vu);
                if (tid == 0) {
                    int chosen = 0;
                    if (wu > 0.0f && (wi / wu) < min_stability) {
                        chosen = 1;
                        float best = kIsHalf ? __half2float(static_cast<const __half*>(iou)[1])
                                             : static_cast<const float*>(iou)[1];
                        for (int c = 2; c < 4; ++c) {
                            const float s = kIsHalf ? __half2float(static_cast<const __half*>(iou)[c])
                                                    : static_cast<const float*>(iou)[c];
                            if (s > best) {
                                best = s;
                                chosen = c;
                            }
                        }
                    }
                    out_idx[0] = chosen;
                    out_iou[0] = kIsHalf ? __half2float(static_cast<const __half*>(iou)[chosen])
                                         : static_cast<const float*>(iou)[chosen];
                }
            }
        }

        template <bool kIsHalf>
        __global__ void sam2_copy_selected_mask_kernel(const void* __restrict__ low_res,
                                                       const int* __restrict__ chosen_idx,
                                                       float* __restrict__ out_mask_f32,
                                                       int pixels) {
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= pixels) {
                return;
            }
            const int idx = chosen_idx[0];
            const long long off = static_cast<long long>(idx) * pixels + i;
            out_mask_f32[i] = kIsHalf ? __half2float(static_cast<const __half*>(low_res)[off])
                                      : static_cast<const float*>(low_res)[off];
        }

        __global__ void select_better_mask_f32_kernel(const float* __restrict__ low_a,
                                                      const float* __restrict__ iou_a,
                                                      const float* __restrict__ low_b,
                                                      const float* __restrict__ iou_b,
                                                      float* __restrict__ out_low,
                                                      float* __restrict__ out_iou,
                                                      int pixels) {
            const bool take_b = iou_b[0] > iou_a[0];
            const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < pixels) {
                out_low[i] = take_b ? low_b[i] : low_a[i];
            }
            if (i == 0) {
                out_iou[0] = isnan(iou_b[0]) ? iou_b[0] : (take_b ? iou_b[0] : iou_a[0]);
            }
        }

        __global__ void bool_mask_to_u8_kernel(const bool* __restrict__ object,
                                               const bool* __restrict__ circle,
                                               std::uint8_t* __restrict__ out,
                                               std::size_t count,
                                               bool keep_subject) {
            for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < count; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
                const bool keep = (keep_subject ? object[i] : !object[i]) && circle[i];
                out[i] = keep ? static_cast<std::uint8_t>(255) : static_cast<std::uint8_t>(0);
            }
        }

        __global__ void layer_norm_kernel(const void* __restrict__ x, const void* __restrict__ weight,
                                          const void* __restrict__ bias, void* __restrict__ y,
                                          int rows, int cols, float eps, bool is_half) {
            const int row = static_cast<int>(blockIdx.x);
            if (row >= rows) {
                return;
            }
            const int tid = static_cast<int>(threadIdx.x);
            const int nthreads = static_cast<int>(blockDim.x);
            const long long base = static_cast<long long>(row) * cols;

            float sum = 0.0f;
            float sumsq = 0.0f;
            for (int c = tid; c < cols; c += nthreads) {
                const float v = device::ld_strided(x, base + c, is_half);
                sum += v;
                sumsq += v * v;
            }
            __shared__ float red[32];
            float w = warp_sum(sum);
            if ((tid & 31) == 0) {
                red[tid / 32] = w;
            }
            __syncthreads();
            if (tid < 32) {
                const float v = (tid < (nthreads + 31) / 32) ? red[tid] : 0.0f;
                w = warp_sum(v);
                if (tid == 0) {
                    red[0] = w;
                }
            }
            __syncthreads();
            const float mean = red[0] / static_cast<float>(cols);
            // Every warp must read the mean before the scratch space holds squared sums.
            __syncthreads();

            w = warp_sum(sumsq);
            if ((tid & 31) == 0) {
                red[tid / 32] = w;
            }
            __syncthreads();
            if (tid < 32) {
                const float v = (tid < (nthreads + 31) / 32) ? red[tid] : 0.0f;
                w = warp_sum(v);
                if (tid == 0) {
                    red[0] = w;
                }
            }
            __syncthreads();
            const float var = red[0] / static_cast<float>(cols) - mean * mean;
            const float inv = rsqrtf(var + eps);

            for (int c = tid; c < cols; c += nthreads) {
                const float v = device::ld_strided(x, base + c, is_half);
                const float g = device::ld_strided(weight, c, is_half);
                const float b = device::ld_strided(bias, c, is_half);
                device::st_strided(y, base + c, (v - mean) * inv * g + b, is_half);
            }
        }

        __global__ void rms_norm_kernel(const void* __restrict__ x, const void* __restrict__ weight,
                                        void* __restrict__ y, int rows, int cols, float eps,
                                        bool is_half) {
            const int row = static_cast<int>(blockIdx.x);
            if (row >= rows) {
                return;
            }
            const int tid = static_cast<int>(threadIdx.x);
            const int nthreads = static_cast<int>(blockDim.x);
            const long long base = static_cast<long long>(row) * cols;

            float sumsq = 0.0f;
            for (int c = tid; c < cols; c += nthreads) {
                const float v = device::ld_strided(x, base + c, is_half);
                sumsq += v * v;
            }
            __shared__ float red[32];
            float w = warp_sum(sumsq);
            if ((tid & 31) == 0) {
                red[tid / 32] = w;
            }
            __syncthreads();
            if (tid < 32) {
                const float v = (tid < (nthreads + 31) / 32) ? red[tid] : 0.0f;
                w = warp_sum(v);
                if (tid == 0) {
                    red[0] = w;
                }
            }
            __syncthreads();
            const float inv = rsqrtf(red[0] / static_cast<float>(cols) + eps);

            for (int c = tid; c < cols; c += nthreads) {
                const float v = device::ld_strided(x, base + c, is_half);
                const float g = device::ld_strided(weight, c, is_half);
                device::st_strided(y, base + c, v * inv * g, is_half);
            }
        }

        __global__ void unary_kernel(const void* __restrict__ x, void* __restrict__ y,
                                     std::size_t n, int kind, bool is_half) {
            for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < n; i += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
                const float v = device::ld_strided(x, static_cast<long long>(i), is_half);
                float o = v;
                switch (kind) {
                case 0:
                    o = device::gelu_erf(v);
                    break;
                case 1:
                    o = device::gelu_tanh(v);
                    break;
                case 2:
                    o = device::silu(v);
                    break;
                case 3:
                    o = fmaxf(v, 0.0f);
                    break;
                case 6:
                    o = 1.0f / (1.0f + expf(-v));
                    break;
                default:
                    break;
                }
                device::st_strided(y, static_cast<long long>(i), o, is_half);
            }
        }

        __device__ __forceinline__ float sample_nchw(const void* input, int n, int c, int h, int w,
                                                     int ni, int ch, float y, float x, int mode,
                                                     bool is_half) {
            if (mode == 0) {
                int iy = static_cast<int>(floorf(y));
                int ix = static_cast<int>(floorf(x));
                iy = iy < 0 ? 0 : (iy >= h ? h - 1 : iy);
                ix = ix < 0 ? 0 : (ix >= w ? w - 1 : ix);
                const long long idx =
                    (((static_cast<long long>(ni) * c + ch) * h + iy) * w + ix);
                return device::ld_strided(input, idx, is_half);
            }
            const int y0 = static_cast<int>(floorf(y));
            const int x0 = static_cast<int>(floorf(x));
            const int y1 = y0 + 1;
            const int x1 = x0 + 1;
            const float wy = y - static_cast<float>(y0);
            const float wx = x - static_cast<float>(x0);
            auto at = [&](int yy, int xx) {
                yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                xx = xx < 0 ? 0 : (xx >= w ? w - 1 : xx);
                const long long idx =
                    (((static_cast<long long>(ni) * c + ch) * h + yy) * w + xx);
                return device::ld_strided(input, idx, is_half);
            };
            if (mode == 2) {
                const int y_base = static_cast<int>(floorf(y));
                const int x_base = static_cast<int>(floorf(x));
                const float fy = y - static_cast<float>(y_base);
                const float fx = x - static_cast<float>(x_base);
                auto cubic = [](float t) {
                    const float a = -0.75f;
                    const float abs_t = fabsf(t);
                    if (abs_t <= 1.0f) {
                        return ((a + 2.0f) * abs_t - (a + 3.0f)) * abs_t * abs_t + 1.0f;
                    }
                    if (abs_t < 2.0f) {
                        return ((a * abs_t - 5.0f * a) * abs_t + 8.0f * a) * abs_t - 4.0f * a;
                    }
                    return 0.0f;
                };
                float wy[4];
                float wx[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wy[i] = cubic(fy - static_cast<float>(i - 1));
                    wx[i] = cubic(fx - static_cast<float>(i - 1));
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float row = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        row += at(y_base + i - 1, x_base + j - 1) * wx[j];
                    }
                    acc += row * wy[i];
                }
                return acc;
            }
            auto at_pair = [&](int yy, int xx0, int xx1, float& a, float& b) {
                yy = yy < 0 ? 0 : (yy >= h ? h - 1 : yy);
                xx0 = xx0 < 0 ? 0 : (xx0 >= w ? w - 1 : xx0);
                xx1 = xx1 < 0 ? 0 : (xx1 >= w ? w - 1 : xx1);
                const long long row =
                    ((static_cast<long long>(ni) * c + ch) * h + yy) * w;
                if (is_half && xx1 == xx0 + 1) {
                    const auto* ptr = static_cast<const __half*>(input) + row + xx0;
                    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0) {
                        const auto hv = *reinterpret_cast<const __half2*>(ptr);
                        a = __half2float(hv.x);
                        b = __half2float(hv.y);
                        return;
                    }
                }
                a = device::ld_strided(input, row + xx0, is_half);
                b = device::ld_strided(input, row + xx1, is_half);
            };
            float v00, v01, v10, v11;
            at_pair(y0, x0, x1, v00, v01);
            at_pair(y1, x0, x1, v10, v11);
            const float v0 = v00 * (1.0f - wx) + v01 * wx;
            const float v1 = v10 * (1.0f - wx) + v11 * wx;
            return v0 * (1.0f - wy) + v1 * wy;
        }

        __global__ void resize2d_kernel(const void* __restrict__ input, void* __restrict__ output,
                                        int n, int c, int in_h, int in_w, int out_h, int out_w,
                                        int mode, int coord, bool is_half) {
            const int total = n * c * out_h * out_w;
            for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
                 idx += static_cast<int>(blockDim.x * gridDim.x)) {
                const int ow = idx % out_w;
                const int oh = (idx / out_w) % out_h;
                const int ch = (idx / (out_w * out_h)) % c;
                const int ni = idx / (out_w * out_h * c);
                const float fy = mode == 0 ? static_cast<float>(device::nearest_source(oh, in_h, out_h, coord))
                                           : device::resize_coord(oh, in_h, out_h, coord);
                const float fx = mode == 0 ? static_cast<float>(device::nearest_source(ow, in_w, out_w, coord))
                                           : device::resize_coord(ow, in_w, out_w, coord);
                const float v = sample_nchw(input, n, c, in_h, in_w, ni, ch, fy, fx, mode, is_half);
                device::st_strided(output, idx, v, is_half);
            }
        }

        __global__ void resize_bilinear_antialiased_axis_kernel(
            const void* __restrict__ input, void* __restrict__ output, const int total,
            const int in_h, const int in_w, const int out_h, const int out_w,
            const bool horizontal, const bool is_half) {
            const int input_size = horizontal ? in_w : in_h;
            const int output_size = horizontal ? out_w : out_h;
            const float scale = static_cast<float>(input_size) / output_size;
            const float support = fmaxf(scale, 1.0f);
            for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
                 index += blockDim.x * gridDim.x) {
                const int x = index % out_w;
                const int y = (index / out_w) % out_h;
                const int plane = index / (out_w * out_h);
                const float center = ((horizontal ? x : y) + 0.5f) * scale;
                const int first = max(0, static_cast<int>(center - support + 0.5f));
                const int end = min(input_size, static_cast<int>(center + support + 0.5f));
                float sum = 0.0f;
                float weight_sum = 0.0f;
                for (int source = first; source < end; ++source) {
                    const float weight = fmaxf(0.0f, 1.0f - fabsf((source + 0.5f - center) / support));
                    const int offset = horizontal ? (plane * in_h + y) * in_w + source
                                                  : (plane * in_h + source) * in_w + x;
                    sum += weight * device::ld_strided(input, offset, is_half);
                    weight_sum += weight;
                }
                device::st_strided(output, index, sum / weight_sum, is_half);
            }
        }

        __global__ void add_channel_bias_half_kernel(__half* values, const __half* bias,
                                                     int channels, int pixels) {
            const int index = blockIdx.x * blockDim.x + threadIdx.x;
            if (index < channels * pixels)
                values[index] = __hadd(values[index], bias[index / pixels]);
        }

        __global__ void normalize_rgb_kernel(const float* __restrict__ input,
                                             const float* __restrict__ mean,
                                             const float* __restrict__ stddev, void* __restrict__ output,
                                             int pixels, long long total, bool is_half) {
            const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (index < total) {
                const int channel = static_cast<int>((index / pixels) % 3);
                const float normalized = __fdiv_rn(input[index] - mean[channel], stddev[channel]);
                device::st_strided(output, index, normalized, is_half);
            }
        }

        struct Moments {
            float mean = 0.0f;
            float m2 = 0.0f;
            float count = 0.0f;
        };

        __device__ Moments combine_moments(Moments right, Moments left) {
            const float count = left.count + right.count;
            if (count == 0.0f)
                return {};
            const float inverse = __frcp_rn(count);
            const float left_share = left.count * inverse;
            const float right_share = right.count * inverse;
            const float delta = right.mean - left.mean;
            return {left_share * left.mean + right_share * right.mean,
                    left.m2 + right.m2 + delta * delta * left.count * right_share, count};
        }

        template <bool kOutHalf>
        __global__ void layer_norm_welford_kernel(const float* __restrict__ x,
                                                  const float* __restrict__ weight,
                                                  const float* __restrict__ bias,
                                                  void* __restrict__ y, int cols,
                                                  float eps) {
            const int tid = threadIdx.x;
            const int lane = tid % 32;
            const int warp = tid / 32;
            const long long base = static_cast<long long>(blockIdx.x) * cols;
            Moments moments;
            for (int start = tid * 4; start < cols; start += 512) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float value = x[base + start + j];
                    const float delta = value - moments.mean;
                    moments.count += 1.0f;
                    moments.mean += delta * __frcp_rn(moments.count);
                    moments.m2 += delta * (value - moments.mean);
                }
            }
            for (int offset = 16; offset > 0; offset /= 2) {
                const Moments other{__shfl_down_sync(0xffffffffu, moments.mean, offset),
                                    __shfl_down_sync(0xffffffffu, moments.m2, offset),
                                    __shfl_down_sync(0xffffffffu, moments.count, offset)};
                moments = combine_moments(moments, other);
            }
            __shared__ Moments shared[4];
            if (lane == 0)
                shared[warp] = moments;
            __syncthreads();
            for (int offset = 2; offset > 0; offset /= 2) {
                if (lane == 0 && warp < offset) {
                    moments = combine_moments(moments, shared[warp + offset]);
                    shared[warp] = moments;
                }
                __syncthreads();
            }
            const float mean = shared[0].mean;
            const float inverse = rsqrtf(shared[0].m2 * __frcp_rn(static_cast<float>(cols)) + eps);
            for (int col = tid; col < cols; col += 128) {
                const float v = weight[col] * (inverse * (x[base + col] - mean)) + bias[col];
                if constexpr (kOutHalf) {
                    static_cast<__half*>(y)[base + col] = __float2half_rn(v);
                } else {
                    static_cast<float*>(y)[base + col] = v;
                }
            }
        }

        __global__ void residual_add_scaled_fp16_to_fp32_kernel(
            const float* __restrict__ x, const __half* __restrict__ res_f16,
            const float* __restrict__ gamma, float* __restrict__ y_f32,
            long long total, int cols) {
            const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < total) {
                const int col = static_cast<int>(idx % cols);
                y_f32[idx] = fmaf(__half2float(res_f16[idx]), gamma[col], x[idx]);
            }
        }

        template <bool kIsHalf>
        __global__ void concat_cls_add_pe_kernel(const void* __restrict__ cls,
                                                 const void* __restrict__ tokens,
                                                 const void* __restrict__ pe,
                                                 void* __restrict__ out,
                                                 int batch, int num_patches, int embed_dim) {
            const int seq = num_patches + 1;
            const long long total = static_cast<long long>(batch) * seq * embed_dim;
            const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            const int d = static_cast<int>(idx % embed_dim);
            const long long bt = idx / embed_dim;
            const int t = static_cast<int>(bt % seq);
            const int b = static_cast<int>(bt / seq);
            const long long pe_idx = static_cast<long long>(t) * embed_dim + d;
            float val = 0.0f;
            if (t == 0) {
                val = device::ld_strided(cls, d, kIsHalf);
            } else {
                const long long tok_idx =
                    (static_cast<long long>(b) * num_patches + (t - 1)) * embed_dim + d;
                val = device::ld_strided(tokens, tok_idx, kIsHalf);
            }
            val += device::ld_strided(pe, pe_idx, kIsHalf);
            device::st_strided(out, idx, val, kIsHalf);
        }

        __global__ void scale_batch_slices_f32_kernel(float* __restrict__ data,
                                                      const float* __restrict__ scales,
                                                      int batch, int slice_elems) {
            const long long total = static_cast<long long>(batch) * slice_elems;
            const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < total) {
                const int b = static_cast<int>(idx / slice_elems);
                data[idx] *= scales[b];
            }
        }

        __global__ void hwc_to_nchw_f32_kernel(const float* __restrict__ hwc,
                                               float* __restrict__ nchw,
                                               int batch, int height, int width) {
            const long long pixels = static_cast<long long>(height) * width;
            const long long total = static_cast<long long>(batch) * pixels;
            const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= total)
                return;
            const int b = static_cast<int>(idx / pixels);
            const long long p = idx - static_cast<long long>(b) * pixels;
            const long long src = idx * 3;
            const long long dst_base = static_cast<long long>(b) * 3 * pixels + p;
            nchw[dst_base] = hwc[src + 0];
            nchw[dst_base + pixels] = hwc[src + 1];
            nchw[dst_base + 2 * pixels] = hwc[src + 2];
        }

        __global__ void resize2d_scaled_kernel(const void* __restrict__ input,
                                               void* __restrict__ output, int n, int c,
                                               int in_h, int in_w, int out_h, int out_w,
                                               int mode, float inverse_scale_h,
                                               float inverse_scale_w, bool is_half) {
            const int total = n * c * out_h * out_w;
            for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
                 idx += static_cast<int>(blockDim.x * gridDim.x)) {
                const int ow = idx % out_w;
                const int oh = (idx / out_w) % out_h;
                const int ch = (idx / (out_w * out_h)) % c;
                const int ni = idx / (out_w * out_h * c);
                float fy = (static_cast<float>(oh) + 0.5f) * inverse_scale_h - 0.5f;
                float fx = (static_cast<float>(ow) + 0.5f) * inverse_scale_w - 0.5f;
                if (mode == 1) {
                    fy = fmaxf(0.0f, fy);
                    fx = fmaxf(0.0f, fx);
                }
                const float value =
                    sample_nchw(input, n, c, in_h, in_w, ni, ch, fy, fx, mode, is_half);
                device::st_strided(output, idx, value, is_half);
            }
        }

        int unary_grid(const std::size_t n) {
            const int block = 256;
            const int max_blocks = 2048;
            const int blocks = static_cast<int>((n + static_cast<std::size_t>(block) - 1) /
                                                static_cast<std::size_t>(block));
            return std::min(max_blocks, std::max(blocks, 1));
        }

    } // namespace

    void layer_norm(const void* x, const void* weight, const void* bias, void* y, int rows,
                    int cols, float eps, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/layer_norm");
        if (rows <= 0 || cols <= 0) {
            return;
        }
        const bool is_half = dtype == DataType::Float16;
        const std::uintptr_t align_mask = is_half ? 3u : 7u;
        const bool vec2_ok =
            (cols % 2 == 0) && cols <= 2048 &&
            ((reinterpret_cast<std::uintptr_t>(x) & align_mask) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(weight) & align_mask) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(bias) & align_mask) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(y) & align_mask) == 0);
        if (vec2_ok) {
            const int pairs = cols >> 1;
            if (pairs <= 128) {
                if (is_half) {
                    layer_norm_vec2_kernel<true, 128, 1><<<rows, 128, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                } else {
                    layer_norm_vec2_kernel<false, 128, 1><<<rows, 128, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                }
            } else if (pairs <= 256) {
                if (is_half) {
                    layer_norm_vec2_kernel<true, 128, 2><<<rows, 128, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                } else {
                    layer_norm_vec2_kernel<false, 128, 2><<<rows, 128, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                }
            } else if (pairs <= 512) {
                if (is_half) {
                    layer_norm_vec2_kernel<true, 256, 2><<<rows, 256, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                } else {
                    layer_norm_vec2_kernel<false, 256, 2><<<rows, 256, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                }
            } else {
                if (is_half) {
                    layer_norm_vec2_kernel<true, 256, 4><<<rows, 256, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                } else {
                    layer_norm_vec2_kernel<false, 256, 4><<<rows, 256, 0, stream>>>(x, weight, bias, y, rows, cols, eps);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_vec2");
                }
            }
            return;
        }
        const int threads = cols >= 256 ? 256 : 128;
        layer_norm_kernel<<<rows, threads, 0, stream>>>(
            x, weight, bias, y, rows, cols, eps, is_half);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer");
    }

    void layer_norm_2d(const void* x, const void* weight, const void* bias, void* y,
                       int n, int c, int h, int w, float eps, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/layer_norm_2d");
        const long long spatial = static_cast<long long>(h) * w;
        const long long total = static_cast<long long>(n) * spatial;
        if (total <= 0 || c <= 0) {
            return;
        }
        const int blocks = static_cast<int>((total + 255) / 256);
        const bool is_half = dtype == DataType::Float16;
        if (c <= 16) {
            if (is_half) {
                layer_norm_2d_reg_kernel<true, 16><<<blocks, 256, 0, stream>>>(x, weight, bias, y, n, c, spatial, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer2d");
            } else {
                layer_norm_2d_reg_kernel<false, 16><<<blocks, 256, 0, stream>>>(x, weight, bias, y, n, c, spatial, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer2d");
            }
        } else if (c <= 32) {
            if (is_half) {
                layer_norm_2d_reg_kernel<true, 32><<<blocks, 256, 0, stream>>>(x, weight, bias, y, n, c, spatial, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer2d");
            } else {
                layer_norm_2d_reg_kernel<false, 32><<<blocks, 256, 0, stream>>>(x, weight, bias, y, n, c, spatial, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer2d");
            }
        } else {
            if (is_half) {
                layer_norm_2d_2pass_kernel<true><<<blocks, 256, 0, stream>>>(x, weight, bias, y, n, c, spatial, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer2d");
            } else {
                layer_norm_2d_2pass_kernel<false><<<blocks, 256, 0, stream>>>(x, weight, bias, y, n, c, spatial, eps);
                LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer2d");
            }
        }
    }

    void sam2_candidate_areas(const void* low_res, float* areas_out, int num_candidates,
                              int pixels, DataType dtype, cudaStream_t stream) {
        if (num_candidates <= 0 || pixels <= 0) {
            return;
        }
        if (dtype == DataType::Float16) {
            sam2_candidate_areas_kernel<true><<<num_candidates, 256, 0, stream>>>(low_res, areas_out, pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.candidate_areas");
        } else {
            sam2_candidate_areas_kernel<false><<<num_candidates, 256, 0, stream>>>(low_res, areas_out, pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.candidate_areas");
        }
    }

    void sam2_select_single_mask(const void* low_res, const void* iou, float* out_mask_f32,
                                 float* out_iou_f32, int* scratch_idx, int pixels,
                                 float stability_delta, float min_stability, DataType dtype,
                                 cudaStream_t stream) {
        if (pixels <= 0) {
            return;
        }
        const int blocks = (pixels + 255) / 256;
        if (dtype == DataType::Float16) {
            sam2_choose_single_idx_kernel<true><<<1, 256, 0, stream>>>(
                low_res, iou, scratch_idx, out_iou_f32, pixels, stability_delta, min_stability);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.choose_single_idx");
            sam2_copy_selected_mask_kernel<true><<<blocks, 256, 0, stream>>>(
                low_res, scratch_idx, out_mask_f32, pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.copy_selected_mask");
        } else {
            sam2_choose_single_idx_kernel<false><<<1, 256, 0, stream>>>(
                low_res, iou, scratch_idx, out_iou_f32, pixels, stability_delta, min_stability);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.choose_single_idx");
            sam2_copy_selected_mask_kernel<false><<<blocks, 256, 0, stream>>>(
                low_res, scratch_idx, out_mask_f32, pixels);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.copy_selected_mask");
        }
    }

    void select_better_mask_f32(const float* low_a, const float* iou_a,
                                const float* low_b, const float* iou_b,
                                float* out_low, float* out_iou, int pixels,
                                cudaStream_t stream) {
        if (pixels <= 0) {
            return;
        }
        const int blocks = (pixels + 255) / 256;
        select_better_mask_f32_kernel<<<blocks, 256, 0, stream>>>(
            low_a, iou_a, low_b, iou_b, out_low, out_iou, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.sam2.select_better_mask");
    }

    void bool_mask_to_u8(const bool* object, const bool* circle, std::uint8_t* out,
                         std::size_t count, bool keep_subject, cudaStream_t stream) {
        if (count == 0) {
            return;
        }
        bool_mask_to_u8_kernel<<<unary_grid(count), 256, 0, stream>>>(
            object, circle, out, count, keep_subject);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.bool_mask_to_u8");
    }

    void add_channel_bias_half(void* values, const void* bias, int channels, int pixels,
                               cudaStream_t stream) {
        add_channel_bias_half_kernel<<<(channels * pixels + 255) / 256, 256, 0, stream>>>(
            static_cast<__half*>(values), static_cast<const __half*>(bias), channels, pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.add_channel_bias_half");
    }

    void normalize_rgb(const float* input, const float* mean, const float* stddev,
                       void* output, int pixels, DataType dtype, cudaStream_t stream,
                       int batch) {
        const long long total = static_cast<long long>(batch) * 3 * pixels;
        if (total <= 0)
            return;
        normalize_rgb_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
            input, mean, stddev, output, pixels, total, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.normalize_rgb");
    }

    void layer_norm_fp32_welford(const float* x, const float* weight, const float* bias,
                                 float* y, int rows, int cols, float eps, cudaStream_t stream) {
        layer_norm_welford_kernel<false><<<rows, 128, 0, stream>>>(x, weight, bias, y, cols, eps);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_welford");
    }

    void layer_norm_fp32_welford_to_fp16(const float* x, const float* weight, const float* bias,
                                         void* y_f16, int rows, int cols, float eps,
                                         cudaStream_t stream) {
        layer_norm_welford_kernel<true><<<rows, 128, 0, stream>>>(x, weight, bias, y_f16, cols, eps);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.layer_welford_fp16");
    }

    void residual_add_scaled_fp16_to_fp32(const float* x, const void* res_f16, const float* gamma,
                                          float* y_f32, int rows, int cols, cudaStream_t stream) {
        const long long total = static_cast<long long>(rows) * cols;
        if (total <= 0)
            return;
        residual_add_scaled_fp16_to_fp32_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
            x, static_cast<const __half*>(res_f16), gamma, y_f32, total, cols);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.residual_add_scaled_fp16_to_fp32");
    }

    void concat_cls_add_pe(const void* cls, const void* tokens, const void* pe, void* out,
                           int batch, int num_patches, int embed_dim, DataType dtype,
                           cudaStream_t stream) {
        const long long total = static_cast<long long>(batch) * (num_patches + 1) * embed_dim;
        if (total <= 0)
            return;
        const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
        if (dtype == DataType::Float16) {
            concat_cls_add_pe_kernel<true><<<blocks, 256, 0, stream>>>(
                cls, tokens, pe, out, batch, num_patches, embed_dim);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.concat_cls_add_pe");
        } else {
            concat_cls_add_pe_kernel<false><<<blocks, 256, 0, stream>>>(
                cls, tokens, pe, out, batch, num_patches, embed_dim);
            LFS_CUDA_LAUNCH_CHECK(stream, "nn.concat_cls_add_pe");
        }
    }

    void scale_batch_slices_f32(float* data, const float* scales, int batch, int slice_elems,
                                cudaStream_t stream) {
        const long long total = static_cast<long long>(batch) * slice_elems;
        if (total <= 0)
            return;
        scale_batch_slices_f32_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
            data, scales, batch, slice_elems);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.scale_batch_slices_f32");
    }

    void hwc_to_nchw_f32(const float* hwc, float* nchw, int batch, int height, int width,
                         cudaStream_t stream) {
        const long long total = static_cast<long long>(batch) * height * width;
        if (total <= 0)
            return;
        hwc_to_nchw_f32_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, stream>>>(
            hwc, nchw, batch, height, width);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.hwc_to_nchw_f32");
    }

    void rms_norm(const void* x, const void* weight, void* y, int rows, int cols, float eps,
                  DataType dtype, cudaStream_t stream) {
        if (rows <= 0 || cols <= 0) {
            return;
        }
        const int threads = cols >= 256 ? 256 : 128;
        rms_norm_kernel<<<rows, threads, 0, stream>>>(
            x, weight, y, rows, cols, eps, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.norm.rms");
    }

    void gelu(const void* x, void* y, std::size_t n, int approx, DataType dtype,
              cudaStream_t stream) {
        NvtxRange nvtx("nn.op/gelu");
        if (n == 0) {
            return;
        }
        unary_kernel<<<unary_grid(n), 256, 0, stream>>>(
            x, y, n, approx == 0 ? 0 : 1, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.act.gelu");
    }

    void silu(const void* x, void* y, std::size_t n, DataType dtype, cudaStream_t stream) {
        if (n == 0) {
            return;
        }
        unary_kernel<<<unary_grid(n), 256, 0, stream>>>(x, y, n, 2, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.act.silu");
    }

    void relu(const void* x, void* y, std::size_t n, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/relu");
        if (n == 0) {
            return;
        }
        unary_kernel<<<unary_grid(n), 256, 0, stream>>>(x, y, n, 3, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.act.relu");
    }

    __global__ void channel_bias_kernel(void* __restrict__ nchw, const void* __restrict__ bias,
                                        int n, int c, int spatial, bool is_half) {
        const int total = n * c * spatial;
        for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
             idx += static_cast<int>(blockDim.x * gridDim.x)) {
            const int ch = (idx / spatial) % c;
            const float v = device::ld_strided(nchw, idx, is_half) +
                            device::ld_strided(bias, ch, is_half);
            device::st_strided(nchw, idx, v, is_half);
        }
    }

    void channel_bias(void* nchw, const void* bias, int n, int c, int spatial, DataType dtype,
                      cudaStream_t stream) {
        NvtxRange nvtx("nn.op/channel_bias");
        const int total = n * c * spatial;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        channel_bias_kernel<<<grid, block, 0, stream>>>(nchw, bias, n, c, spatial,
                                                        dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.bias.channel");
    }

    void resample_pil_axis(const float* input, float* output, const int* bounds, const int* coefficients,
                           int taps, int planes, int in_h, int in_w, int out_h, int out_w,
                           bool horizontal, cudaStream_t stream) {
        const int count = planes * out_h * out_w;
        resample_pil_axis_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
            input, output, bounds, coefficients, taps, count, in_h, in_w, out_h, out_w, horizontal);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.resample_pil_axis");
    }

    void dilate_binary_disk(const float* input, float* horizontal_distance, float* output,
                            int planes, int height, int width, int radius, cudaStream_t stream) {
        const int count = planes * height * width;
        horizontal_distance_kernel<<<(count + 255) / 256, 256, 0, stream>>>(input, horizontal_distance, count, width, radius);
        disk_distance_kernel<<<(count + 255) / 256, 256, 0, stream>>>(horizontal_distance, output, count, height, width, radius);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.dilate_binary_disk");
    }

    void round_bfloat16(const float* input, float* output, size_t count, cudaStream_t stream) {
        round_bfloat16_kernel<<<(count + 255) / 256, 256, 0, stream>>>(input, output, count);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.round_bfloat16");
    }

    void fill_small_background(const float* input, float* output, int planes, int height, int width, float fill,
                               cudaStream_t stream) {
        const int count = planes * height * width;
        replace_small_components_kernel<false><<<(count + 255) / 256, 256, 0, stream>>>(
            input, output, count, height, width, fill);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.fill_small_background");
    }

    void remove_small_foreground(const float* input, float* output, int planes, int height, int width, float fill,
                                 cudaStream_t stream) {
        const int count = planes * height * width;
        replace_small_components_kernel<true><<<(count + 255) / 256, 256, 0, stream>>>(
            input, output, count, height, width, fill);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.remove_small_foreground");
    }

    void rotary_embedding_2d(const void* input, void* output, int sequences, int tokens, int dim,
                             int height, int width, int excluded_tokens, DataType dtype, cudaStream_t stream) {
        const int count = sequences * tokens * dim;
        const int total_pairs = count / 2;
        if (total_pairs <= 0) {
            return;
        }
        const bool is_half = dtype == DataType::Float16;
        const std::uintptr_t align_mask = is_half ? 3u : 7u;
        const bool aligned = ((reinterpret_cast<std::uintptr_t>(input) & align_mask) == 0) &&
                             ((reinterpret_cast<std::uintptr_t>(output) & align_mask) == 0);
        if (aligned) {
            if (const float2* table = get_or_build_rope2d_table(std::max(height, width), dim)) {
                const int blocks = (total_pairs + 255) / 256;
                if (is_half) {
                    rotary_embedding_2d_table_kernel<true><<<blocks, 256, 0, stream>>>(
                        input, output, table, total_pairs, tokens, dim, height, width, excluded_tokens);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.rotary_embedding_2d");
                } else {
                    rotary_embedding_2d_table_kernel<false><<<blocks, 256, 0, stream>>>(
                        input, output, table, total_pairs, tokens, dim, height, width, excluded_tokens);
                    LFS_CUDA_LAUNCH_CHECK(stream, "nn.rotary_embedding_2d");
                }
                return;
            }
        }
        rotary_embedding_2d_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
            input, output, count, tokens, dim, height, width, excluded_tokens, is_half);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.rotary_embedding_2d");
    }

    void resize_bilinear_antialiased_axis(const void* input, void* output, const int planes,
                                          const int in_h, const int in_w, const int out_h, const int out_w,
                                          const bool horizontal, const DataType dtype, const cudaStream_t stream) {
        const int total = planes * out_h * out_w;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        resize_bilinear_antialiased_axis_kernel<<<grid, block, 0, stream>>>(
            input, output, total, in_h, in_w, out_h, out_w, horizontal, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.resize_bilinear_antialiased_axis");
    }

    void resize2d(const void* input, void* output, int n, int c, int in_h, int in_w, int out_h,
                  int out_w, int mode, int coord, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/resize2d");
        const int total = n * c * out_h * out_w;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        resize2d_kernel<<<grid, block, 0, stream>>>(
            input, output, n, c, in_h, in_w, out_h, out_w, mode, coord,
            dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.resize2d");
    }

    void resize2d_scaled(const void* input, void* output, int n, int c, int in_h, int in_w,
                         int out_h, int out_w, int mode, float inverse_scale_h,
                         float inverse_scale_w, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/resize2d_scaled");
        const int total = n * c * out_h * out_w;
        if (total <= 0)
            return;
        LFS_ASSERT_MSG(std::isfinite(inverse_scale_h) && inverse_scale_h > 0.0f &&
                           std::isfinite(inverse_scale_w) && inverse_scale_w > 0.0f,
                       "resize2d_scaled requires finite positive scales");
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        resize2d_scaled_kernel<<<grid, block, 0, stream>>>(
            input, output, n, c, in_h, in_w, out_h, out_w, mode, inverse_scale_h,
            inverse_scale_w, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.resize2d_scaled");
    }

    void resize_bilinear_aa(const float* input, float* output, float* workspace, int n, int c,
                            int in_h, int in_w, int out_h, int out_w, cudaStream_t stream) {
        NvtxRange nvtx("nn/resize_bilinear_aa");
        const int planes = n * c;
        if (planes <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0)
            return;
        resize_bilinear_antialiased_axis(input, workspace, planes, in_h, in_w, in_h, out_w,
                                         /*horizontal=*/true, DataType::Float32, stream);
        resize_bilinear_antialiased_axis(workspace, output, planes, in_h, out_w, out_h, out_w,
                                         /*horizontal=*/false, DataType::Float32, stream);
    }

    __global__ void split_qkv_kernel(const void* __restrict__ qkv, void* __restrict__ q,
                                     void* __restrict__ k, void* __restrict__ v, int batch,
                                     int seq, int heads, int d, bool is_half) {
        const int total = batch * seq * heads * d;
        for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
             idx += static_cast<int>(blockDim.x * gridDim.x)) {
            const int dd = idx % d;
            const int h = (idx / d) % heads;
            const int s = (idx / (d * heads)) % seq;
            const int b = idx / (d * heads * seq);
            const long long src_q =
                (((((static_cast<long long>(b) * seq + s) * 3 + 0) * heads + h) * d) + dd);
            const long long src_k =
                (((((static_cast<long long>(b) * seq + s) * 3 + 1) * heads + h) * d) + dd);
            const long long src_v =
                (((((static_cast<long long>(b) * seq + s) * 3 + 2) * heads + h) * d) + dd);
            const long long dst =
                ((((static_cast<long long>(b) * heads + h) * seq + s) * d) + dd);
            device::st_strided(q, dst, device::ld_strided(qkv, src_q, is_half), is_half);
            device::st_strided(k, dst, device::ld_strided(qkv, src_k, is_half), is_half);
            device::st_strided(v, dst, device::ld_strided(qkv, src_v, is_half), is_half);
        }
    }

    __global__ void merge_heads_kernel(const void* __restrict__ context, void* __restrict__ packed,
                                       int batch, int heads, int seq, int d, bool is_half) {
        const int total = batch * seq * heads * d;
        for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
             idx += static_cast<int>(blockDim.x * gridDim.x)) {
            const int dd = idx % d;
            const int h = (idx / d) % heads;
            const int s = (idx / (d * heads)) % seq;
            const int b = idx / (d * heads * seq);
            const long long src =
                ((((static_cast<long long>(b) * heads + h) * seq + s) * d) + dd);
            const long long dst =
                ((((static_cast<long long>(b) * seq + s) * heads + h) * d) + dd);
            device::st_strided(packed, dst, device::ld_strided(context, src, is_half), is_half);
        }
    }

    __global__ void uv_grid_kernel(void* __restrict__ output, int height, int width, float u0,
                                   float u1, float v0, float v1, bool is_half) {
        const int total = height * width;
        for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
             idx += static_cast<int>(blockDim.x * gridDim.x)) {
            const int x = idx % width;
            const int y = idx / width;
            const float uu = (width == 1)
                                 ? u0
                                 : u0 + (u1 - u0) * static_cast<float>(x) /
                                            static_cast<float>(width - 1);
            const float vv = (height == 1)
                                 ? v0
                                 : v0 + (v1 - v0) * static_cast<float>(y) /
                                            static_cast<float>(height - 1);
            device::st_strided(output, idx, uu, is_half);
            device::st_strided(output, static_cast<long long>(total) + idx, vv, is_half);
        }
    }

    __global__ void residual_scale_kernel(const void* __restrict__ x, const void* __restrict__ hidden,
                                          const void* __restrict__ gamma, void* __restrict__ y,
                                          int rows, int cols, bool is_half) {
        const int total = rows * cols;
        for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
             idx += static_cast<int>(blockDim.x * gridDim.x)) {
            const int c = idx % cols;
            const float xv = device::ld_strided(x, idx, is_half);
            const float hv = device::ld_strided(hidden, idx, is_half);
            const float g = device::ld_strided(gamma, c, is_half);
            device::st_strided(y, idx, xv + hv * g, is_half);
        }
    }

    void split_qkv(const void* qkv, void* q, void* k, void* v, int batch, int seq, int heads,
                   int d, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/split_qkv");
        const int total = batch * seq * heads * d;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        split_qkv_kernel<<<grid, block, 0, stream>>>(qkv, q, k, v, batch, seq, heads, d,
                                                     dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.split_qkv");
    }

    void merge_heads(const void* context, void* packed, int batch, int heads, int seq, int d,
                     DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/merge_heads");
        const int total = batch * seq * heads * d;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        merge_heads_kernel<<<grid, block, 0, stream>>>(context, packed, batch, heads, seq, d,
                                                       dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.merge_heads");
    }

    static int layout_grid(long long n) {
        const int block = 256;
        const int max_blocks = 2048;
        if (n <= 0) {
            return 1;
        }
        const long long blocks = (n + block - 1) / block;
        return static_cast<int>(std::min(static_cast<long long>(max_blocks), std::max(blocks, 1LL)));
    }

    __device__ __forceinline__ void copy_half8(void* dst, const void* src) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }

    __device__ __forceinline__ void zero_half8(void* dst) {
        *reinterpret_cast<uint4*>(dst) = uint4{0, 0, 0, 0};
    }

    __global__ void split_qkv_window_2d_kernel(const void* __restrict__ qkv, void* __restrict__ q,
                                               void* __restrict__ k, void* __restrict__ v,
                                               const void* __restrict__ bias, int batch, int height,
                                               int width, int heads, int d, int window, int n_h,
                                               int n_w, int vec, bool is_half) {
        const int nwin = n_h * n_w;
        const int seq = window * window;
        const int packed = 3 * heads * d;
        const int d_step = vec ? 8 : 1;
        const long long total =
            static_cast<long long>(batch) * nwin * heads * seq * (d / d_step);
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            long long t = idx;
            const int dd0 = static_cast<int>(t % (d / d_step)) * d_step;
            t /= (d / d_step);
            const int s = static_cast<int>(t % seq);
            t /= seq;
            const int h = static_cast<int>(t % heads);
            t /= heads;
            const int win = static_cast<int>(t % nwin);
            t /= nwin;
            const int b = static_cast<int>(t);
            const int nh = win / n_w;
            const int nw = win % n_w;
            const int wy = s / window;
            const int wx = s % window;
            const int y = nh * window + wy;
            const int x = nw * window + wx;
            const int bw = b * nwin + win;
            const long long dst =
                ((((static_cast<long long>(bw) * heads + h) * seq + s) * d) + dd0);
            if (y >= height || x >= width) {
                if (bias != nullptr) {
                    const long long bq = static_cast<long long>((0 * heads + h) * d + dd0);
                    const long long bk = static_cast<long long>((1 * heads + h) * d + dd0);
                    const long long bv = static_cast<long long>((2 * heads + h) * d + dd0);
                    if (vec) {
                        const auto* bp = static_cast<const __half*>(bias);
                        copy_half8(static_cast<__half*>(q) + dst, bp + bq);
                        copy_half8(static_cast<__half*>(k) + dst, bp + bk);
                        copy_half8(static_cast<__half*>(v) + dst, bp + bv);
                    } else {
                        device::st_strided(q, dst, device::ld_strided(bias, bq, is_half), is_half);
                        device::st_strided(k, dst, device::ld_strided(bias, bk, is_half), is_half);
                        device::st_strided(v, dst, device::ld_strided(bias, bv, is_half), is_half);
                    }
                } else if (vec) {
                    zero_half8(static_cast<__half*>(q) + dst);
                    zero_half8(static_cast<__half*>(k) + dst);
                    zero_half8(static_cast<__half*>(v) + dst);
                } else {
                    device::st_strided(q, dst, 0.0f, is_half);
                    device::st_strided(k, dst, 0.0f, is_half);
                    device::st_strided(v, dst, 0.0f, is_half);
                }
                continue;
            }
            const long long pix =
                ((static_cast<long long>(b) * height + y) * width + x) * packed;
            const long long src_q = pix + static_cast<long long>((0 * heads + h) * d + dd0);
            const long long src_k = pix + static_cast<long long>((1 * heads + h) * d + dd0);
            const long long src_v = pix + static_cast<long long>((2 * heads + h) * d + dd0);
            if (vec) {
                const auto* in = static_cast<const __half*>(qkv);
                copy_half8(static_cast<__half*>(q) + dst, in + src_q);
                copy_half8(static_cast<__half*>(k) + dst, in + src_k);
                copy_half8(static_cast<__half*>(v) + dst, in + src_v);
            } else {
                device::st_strided(q, dst, device::ld_strided(qkv, src_q, is_half), is_half);
                device::st_strided(k, dst, device::ld_strided(qkv, src_k, is_half), is_half);
                device::st_strided(v, dst, device::ld_strided(qkv, src_v, is_half), is_half);
            }
        }
    }

    void split_qkv_window_2d(const void* qkv, void* q, void* k, void* v, int batch, int height,
                             int width, int heads, int d, int window, int n_h, int n_w,
                             const void* bias, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/split_qkv_window_2d");
        const bool is_half = dtype == DataType::Float16;
        const bool vec = is_half && d > 0 && (d % 8) == 0;
        const int d_step = vec ? 8 : 1;
        const long long total = static_cast<long long>(batch) * n_h * n_w * heads * window *
                                window * (d / d_step);
        if (total <= 0) {
            return;
        }
        split_qkv_window_2d_kernel<<<layout_grid(total), 256, 0, stream>>>(
            qkv, q, k, v, bias, batch, height, width, heads, d, window, n_h, n_w, vec ? 1 : 0,
            is_half);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.split_qkv_window_2d");
    }

    __global__ void merge_heads_unwindow_2d_kernel(const void* __restrict__ context,
                                                   void* __restrict__ packed, int batch, int orig_h,
                                                   int orig_w, int heads, int d, int window,
                                                   int n_h, int n_w, int vec, bool is_half) {
        const int nwin = n_h * n_w;
        const int seq = window * window;
        const int c_out = heads * d;
        const int d_step = vec ? 8 : 1;
        const long long total =
            static_cast<long long>(batch) * orig_h * orig_w * (c_out / d_step);
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            long long t = idx;
            const int c0 = static_cast<int>(t % (c_out / d_step)) * d_step;
            t /= (c_out / d_step);
            const int x = static_cast<int>(t % orig_w);
            t /= orig_w;
            const int y = static_cast<int>(t % orig_h);
            t /= orig_h;
            const int b = static_cast<int>(t);
            const int h = c0 / d;
            const int dd0 = c0 % d;
            const int nh = y / window;
            const int wy = y % window;
            const int nw = x / window;
            const int wx = x % window;
            const int win = nh * n_w + nw;
            const int s = wy * window + wx;
            const int bw = b * nwin + win;
            const long long src =
                ((((static_cast<long long>(bw) * heads + h) * seq + s) * d) + dd0);
            const long long dst =
                (((static_cast<long long>(b) * orig_h + y) * orig_w + x) * c_out) + c0;
            if (vec) {
                copy_half8(static_cast<__half*>(packed) + dst,
                           static_cast<const __half*>(context) + src);
            } else {
                device::st_strided(packed, dst, device::ld_strided(context, src, is_half),
                                   is_half);
            }
        }
    }

    void merge_heads_unwindow_2d(const void* context, void* packed, int batch, int orig_h,
                                 int orig_w, int heads, int d, int window, int n_h, int n_w,
                                 DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/merge_heads_unwindow_2d");
        const bool is_half = dtype == DataType::Float16;
        const bool vec = is_half && d > 0 && (d % 8) == 0;
        const int d_step = vec ? 8 : 1;
        const long long total =
            static_cast<long long>(batch) * orig_h * orig_w * heads * (d / d_step);
        if (total <= 0) {
            return;
        }
        merge_heads_unwindow_2d_kernel<<<layout_grid(total), 256, 0, stream>>>(
            context, packed, batch, orig_h, orig_w, heads, d, window, n_h, n_w, vec ? 1 : 0,
            is_half);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.merge_heads_unwindow_2d");
    }

    __global__ void max_pool_heads_2d_kernel(const void* __restrict__ input, void* __restrict__ output,
                                             int batch, int heads, int height, int width, int d,
                                             int vec, bool is_half) {
        const int out_h = height / 2;
        const int out_w = width / 2;
        const int out_s = out_h * out_w;
        const int in_s = height * width;
        const int d_step = vec ? 8 : 1;
        const long long total =
            static_cast<long long>(batch) * heads * out_s * (d / d_step);
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            long long t = idx;
            const int dd0 = static_cast<int>(t % (d / d_step)) * d_step;
            t /= (d / d_step);
            const int os = static_cast<int>(t % out_s);
            t /= out_s;
            const int h = static_cast<int>(t % heads);
            t /= heads;
            const int b = static_cast<int>(t);
            const int oy = os / out_w;
            const int ox = os % out_w;
            const int y0 = oy * 2;
            const int x0 = ox * 2;
            const long long bh = (static_cast<long long>(b) * heads + h);
            const long long dst = ((bh * out_s + os) * d) + dd0;
            if (vec) {
                uint4 packed = uint4{0, 0, 0, 0};
                auto* out_h8 = reinterpret_cast<__half*>(&packed);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float best = -FLT_MAX;
#pragma unroll
                    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
                        for (int dx = 0; dx < 2; ++dx) {
                            const int s = (y0 + dy) * width + (x0 + dx);
                            const long long src = ((bh * in_s + s) * d) + dd0 + c;
                            best = fmaxf(best, __half2float(static_cast<const __half*>(input)[src]));
                        }
                    }
                    out_h8[c] = __float2half_rn(best);
                }
                *reinterpret_cast<uint4*>(static_cast<__half*>(output) + dst) = packed;
            } else {
#pragma unroll
                for (int c = 0; c < d_step; ++c) {
                    float best = -FLT_MAX;
#pragma unroll
                    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
                        for (int dx = 0; dx < 2; ++dx) {
                            const int s = (y0 + dy) * width + (x0 + dx);
                            const long long src = ((bh * in_s + s) * d) + dd0 + c;
                            best = fmaxf(best, device::ld_strided(input, src, is_half));
                        }
                    }
                    device::st_strided(output, dst + c, best, is_half);
                }
            }
        }
    }

    void max_pool_heads_2d(const void* input, void* output, int batch, int heads, int height,
                           int width, int d, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/max_pool_heads_2d");
        const bool is_half = dtype == DataType::Float16;
        const bool vec = is_half && d > 0 && (d % 8) == 0;
        const int d_step = vec ? 8 : 1;
        const long long total = static_cast<long long>(batch) * heads * (height / 2) * (width / 2) *
                                (d / d_step);
        if (total <= 0) {
            return;
        }
        max_pool_heads_2d_kernel<<<layout_grid(total), 256, 0, stream>>>(
            input, output, batch, heads, height, width, d, vec ? 1 : 0, is_half);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.max_pool_heads_2d");
    }

    __global__ void max_pool2d_bhwc_kernel(const void* __restrict__ input, void* __restrict__ output,
                                           int batch, int height, int width, int channels, int vec,
                                           bool is_half) {
        const int out_h = height / 2;
        const int out_w = width / 2;
        const int d_step = vec ? 8 : 1;
        const long long total =
            static_cast<long long>(batch) * out_h * out_w * (channels / d_step);
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            long long t = idx;
            const int c0 = static_cast<int>(t % (channels / d_step)) * d_step;
            t /= (channels / d_step);
            const int ox = static_cast<int>(t % out_w);
            t /= out_w;
            const int oy = static_cast<int>(t % out_h);
            t /= out_h;
            const int b = static_cast<int>(t);
            const int y0 = oy * 2;
            const int x0 = ox * 2;
            const long long dst =
                (((static_cast<long long>(b) * out_h + oy) * out_w + ox) * channels) + c0;
            if (vec) {
                uint4 packed = uint4{0, 0, 0, 0};
                auto* out_h8 = reinterpret_cast<__half*>(&packed);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float best = -FLT_MAX;
#pragma unroll
                    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
                        for (int dx = 0; dx < 2; ++dx) {
                            const long long src =
                                (((static_cast<long long>(b) * height + (y0 + dy)) * width +
                                  (x0 + dx)) *
                                 channels) +
                                c0 + c;
                            best = fmaxf(best, __half2float(static_cast<const __half*>(input)[src]));
                        }
                    }
                    out_h8[c] = __float2half_rn(best);
                }
                *reinterpret_cast<uint4*>(static_cast<__half*>(output) + dst) = packed;
            } else {
#pragma unroll
                for (int c = 0; c < d_step; ++c) {
                    float best = -FLT_MAX;
#pragma unroll
                    for (int dy = 0; dy < 2; ++dy) {
#pragma unroll
                        for (int dx = 0; dx < 2; ++dx) {
                            const long long src =
                                (((static_cast<long long>(b) * height + (y0 + dy)) * width +
                                  (x0 + dx)) *
                                 channels) +
                                c0 + c;
                            best = fmaxf(best, device::ld_strided(input, src, is_half));
                        }
                    }
                    device::st_strided(output, dst + c, best, is_half);
                }
            }
        }
    }

    void max_pool2d_bhwc(const void* input, void* output, int batch, int height, int width,
                         int channels, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/max_pool2d_bhwc");
        const bool is_half = dtype == DataType::Float16;
        const bool vec = is_half && channels > 0 && (channels % 8) == 0;
        const int d_step = vec ? 8 : 1;
        const long long total =
            static_cast<long long>(batch) * (height / 2) * (width / 2) * (channels / d_step);
        if (total <= 0) {
            return;
        }
        max_pool2d_bhwc_kernel<<<layout_grid(total), 256, 0, stream>>>(
            input, output, batch, height, width, channels, vec ? 1 : 0, is_half);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.max_pool2d_bhwc");
    }

    void uv_grid(void* output, int height, int width, float u0, float u1, float v0, float v1,
                 DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/uv_grid");
        const int total = height * width;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        uv_grid_kernel<<<grid, block, 0, stream>>>(output, height, width, u0, u1, v0, v1,
                                                   dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.uv_grid");
    }

    void residual_scale(const void* x, const void* hidden, const void* gamma, void* y, int rows,
                        int cols, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/residual_scale");
        const int total = rows * cols;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, (total + block - 1) / block);
        residual_scale_kernel<<<grid, block, 0, stream>>>(x, hidden, gamma, y, rows, cols,
                                                          dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.residual_scale");
    }

    void sigmoid(const void* x, void* y, std::size_t n, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/sigmoid");
        if (n == 0) {
            return;
        }
        unary_kernel<<<unary_grid(n), 256, 0, stream>>>(x, y, n, 6, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.act.sigmoid");
    }

    __global__ void window_partition_2d_kernel(const void* __restrict__ input, void* __restrict__ output,
                                               int batch, int height, int width, int channels,
                                               int window, int n_h, int n_w, bool is_half) {
        const int nwin = n_h * n_w;
        const long long total = static_cast<long long>(batch) * nwin * window * window * channels;
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            long long t = idx;
            const int c = static_cast<int>(t % channels);
            t /= channels;
            const int wx = static_cast<int>(t % window);
            t /= window;
            const int wy = static_cast<int>(t % window);
            t /= window;
            const int win = static_cast<int>(t % nwin);
            t /= nwin;
            const int b = static_cast<int>(t);
            const int nh = win / n_w;
            const int nw = win % n_w;
            const int y = nh * window + wy;
            const int x = nw * window + wx;
            float v = 0.0f;
            if (y < height && x < width) {
                const long long si =
                    (((static_cast<long long>(b) * height + y) * width + x) * channels) + c;
                v = device::ld_strided(input, si, is_half);
            }
            device::st_strided(output, idx, v, is_half);
        }
    }

    void window_partition_2d(const void* input, void* output, int batch, int height, int width,
                             int channels, int window, int n_h, int n_w, DataType dtype,
                             cudaStream_t stream) {
        NvtxRange nvtx("nn.op/window_partition_2d");
        const long long total =
            static_cast<long long>(batch) * n_h * n_w * window * window * channels;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, static_cast<int>((total + block - 1) / block));
        window_partition_2d_kernel<<<grid, block, 0, stream>>>(
            input, output, batch, height, width, channels, window, n_h, n_w,
            dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.window_partition_2d");
    }

    __global__ void window_unpartition_2d_kernel(const void* __restrict__ windows,
                                                 void* __restrict__ output, int batch, int height,
                                                 int width, int channels, int window, int n_h,
                                                 int n_w, bool is_half) {
        const int nwin = n_h * n_w;
        const long long total =
            static_cast<long long>(batch) * height * width * channels;
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            long long t = idx;
            const int c = static_cast<int>(t % channels);
            t /= channels;
            const int x = static_cast<int>(t % width);
            t /= width;
            const int y = static_cast<int>(t % height);
            t /= height;
            const int b = static_cast<int>(t);
            const int nh = y / window;
            const int wy = y % window;
            const int nw = x / window;
            const int wx = x % window;
            const int win = nh * n_w + nw;
            const int bw = b * nwin + win;
            const long long si =
                (((((static_cast<long long>(bw) * window + wy) * window) + wx) * channels) + c);
            device::st_strided(output, idx, device::ld_strided(windows, si, is_half), is_half);
        }
    }

    void window_unpartition_2d(const void* windows, void* output, int batch, int height, int width,
                               int channels, int window, int n_h, int n_w, DataType dtype,
                               cudaStream_t stream) {
        NvtxRange nvtx("nn.op/window_unpartition_2d");
        const long long total = static_cast<long long>(batch) * height * width * channels;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, static_cast<int>((total + block - 1) / block));
        window_unpartition_2d_kernel<<<grid, block, 0, stream>>>(
            windows, output, batch, height, width, channels, window, n_h, n_w,
            dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.window_unpartition_2d");
    }

    __global__ void fourier_pe_coords_kernel(const void* __restrict__ coords,
                                             const void* __restrict__ gaussian,
                                             void* __restrict__ output, int count, int feats,
                                             bool is_half) {
        const long long total = static_cast<long long>(count) * (feats * 2);
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            const int two_c = static_cast<int>(idx % (feats * 2));
            const int n = static_cast<int>(idx / (feats * 2));
            const int f = two_c % feats;
            const float x =
                2.0f * device::ld_strided(coords, static_cast<long long>(n) * 2 + 0, is_half) - 1.0f;
            const float y =
                2.0f * device::ld_strided(coords, static_cast<long long>(n) * 2 + 1, is_half) - 1.0f;
            const float g0 = device::ld_strided(gaussian, f, is_half);
            const float g1 = device::ld_strided(gaussian, static_cast<long long>(feats) + f, is_half);
            const float ang = 6.283185307179586f * (x * g0 + y * g1);
            const float o = two_c < feats ? sinf(ang) : cosf(ang);
            device::st_strided(output, idx, o, is_half);
        }
    }

    void fourier_pe_coords(const void* coords, const void* gaussian, void* output, int count,
                           int feats, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/fourier_pe");
        const long long total = static_cast<long long>(count) * feats * 2;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, static_cast<int>((total + block - 1) / block));
        fourier_pe_coords_kernel<<<grid, block, 0, stream>>>(coords, gaussian, output, count, feats,
                                                             dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.fourier_pe");
    }

    __global__ void fourier_pe_grid_kernel(const void* __restrict__ gaussian,
                                           void* __restrict__ output, int height, int width,
                                           int feats, bool is_half) {
        const int channels = feats * 2;
        const long long spatial = static_cast<long long>(height) * width;
        const long long total = spatial * channels;
        for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
             idx < total; idx += static_cast<long long>(blockDim.x) * gridDim.x) {
            const int x = static_cast<int>(idx % width);
            const int y = static_cast<int>((idx / width) % height);
            const int ch = static_cast<int>(idx / spatial);
            const int f = ch % feats;
            const float xn = 2.0f * ((static_cast<float>(x) + 0.5f) / static_cast<float>(width)) - 1.0f;
            const float yn = 2.0f * ((static_cast<float>(y) + 0.5f) / static_cast<float>(height)) - 1.0f;
            const float g0 = device::ld_strided(gaussian, f, is_half);
            const float g1 = device::ld_strided(gaussian, static_cast<long long>(feats) + f, is_half);
            const float ang = 6.283185307179586f * (xn * g0 + yn * g1);
            const float o = ch < feats ? sinf(ang) : cosf(ang);
            device::st_strided(output, static_cast<long long>(ch) * spatial + static_cast<long long>(y) * width + x,
                               o, is_half);
        }
    }

    void fourier_pe_grid(const void* gaussian, void* output, int height, int width, int feats,
                         DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/fourier_pe_grid");
        const long long total = static_cast<long long>(height) * width * feats * 2;
        if (total <= 0) {
            return;
        }
        const int block = 256;
        const int grid = std::min(2048, static_cast<int>((total + block - 1) / block));
        fourier_pe_grid_kernel<<<grid, block, 0, stream>>>(gaussian, output, height, width, feats,
                                                           dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.fourier_pe_grid");
    }

    void deformable_attention(const void* value, const void* locations, const void* weights,
                              void* output, long long batch, long long spatial, long long queries,
                              long long heads, long long channels, long long points,
                              DeformableLevels levels, DataType dtype, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/deformable_attention");
        const auto total = batch * queries * heads * channels;
        const int grid = static_cast<int>(std::min(2048LL, (total + 255) / 256));
        deformable_attention_kernel<<<grid, 256, 0, stream>>>(
            value, locations, weights, output, total, spatial, queries, heads, channels,
            points, levels, dtype == DataType::Float16);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.deformable_attention");
    }

    namespace {

        __device__ __forceinline__ bool depth_valid_at(const float* __restrict__ depth,
                                                       const float* __restrict__ mask,
                                                       const int idx, float& z_out) {
            const float z = depth[idx];
            if (!isfinite(z) || !(z > 0.0f))
                return false;
            if (mask != nullptr) {
                const float m = mask[idx];
                if (!isfinite(m) || m < 0.5f)
                    return false;
            }
            z_out = z;
            return true;
        }

        __device__ __forceinline__ float3 unproject_pixel(const int x, const int y, const float z,
                                                          const float inv_fx, const float inv_fy,
                                                          const float cx, const float cy) {
            return make_float3((static_cast<float>(x) + 0.5f - cx) * inv_fx * z,
                               (static_cast<float>(y) + 0.5f - cy) * inv_fy * z, z);
        }

        __global__ void depth_to_normal_kernel(const float* __restrict__ depth,
                                               const float* __restrict__ mask,
                                               float* __restrict__ normal,
                                               const int height, const int width,
                                               const float inv_fx, const float inv_fy,
                                               const float cx, const float cy,
                                               const float edge_rel_thresh) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            const int b = static_cast<int>(blockIdx.z);
            if (x >= width || y >= height)
                return;

            const long long plane_offset = static_cast<long long>(b) * height * width;
            depth += plane_offset;
            if (mask != nullptr)
                mask += plane_offset;
            normal += plane_offset * 3;
            const int idx = y * width + x;
            float* out = normal + static_cast<long long>(idx) * 3;
            float zc = 0.0f;
            if (!depth_valid_at(depth, mask, idx, zc)) {
                out[0] = 0.0f;
                out[1] = 0.0f;
                out[2] = 0.0f;
                return;
            }

            const float3 pc = unproject_pixel(x, y, zc, inv_fx, inv_fy, cx, cy);
            const float max_edge = fmaxf(edge_rel_thresh, 1e-4f) * zc;
            const float fallback_edge = 0.25f * zc;

            // Edge-aware horizontal tangent.
            float zl = 0.0f, zr = 0.0f;
            const bool vl = (x > 0) && depth_valid_at(depth, mask, idx - 1, zl);
            const bool vr = (x + 1 < width) && depth_valid_at(depth, mask, idx + 1, zr);
            const float dl = vl ? fabsf(zl - zc) : FLT_MAX;
            const float dr = vr ? fabsf(zr - zc) : FLT_MAX;
            bool ok_x = false;
            float3 tx = make_float3(0.0f, 0.0f, 0.0f);
            if (vl && vr && dl <= max_edge && dr <= max_edge) {
                const float3 pl = unproject_pixel(x - 1, y, zl, inv_fx, inv_fy, cx, cy);
                const float3 pr = unproject_pixel(x + 1, y, zr, inv_fx, inv_fy, cx, cy);
                tx = make_float3(pr.x - pl.x, pr.y - pl.y, pr.z - pl.z);
                ok_x = true;
            } else if (vl && dl <= dr && dl <= fallback_edge) {
                const float3 pl = unproject_pixel(x - 1, y, zl, inv_fx, inv_fy, cx, cy);
                tx = make_float3(pc.x - pl.x, pc.y - pl.y, pc.z - pl.z);
                ok_x = true;
            } else if (vr && dr <= fallback_edge) {
                const float3 pr = unproject_pixel(x + 1, y, zr, inv_fx, inv_fy, cx, cy);
                tx = make_float3(pr.x - pc.x, pr.y - pc.y, pr.z - pc.z);
                ok_x = true;
            }

            // Edge-aware vertical tangent.
            float zu = 0.0f, zd = 0.0f;
            const bool vu = (y > 0) && depth_valid_at(depth, mask, idx - width, zu);
            const bool vd = (y + 1 < height) && depth_valid_at(depth, mask, idx + width, zd);
            const float du = vu ? fabsf(zu - zc) : FLT_MAX;
            const float dd = vd ? fabsf(zd - zc) : FLT_MAX;
            bool ok_y = false;
            float3 ty = make_float3(0.0f, 0.0f, 0.0f);
            if (vu && vd && du <= max_edge && dd <= max_edge) {
                const float3 pu = unproject_pixel(x, y - 1, zu, inv_fx, inv_fy, cx, cy);
                const float3 pd = unproject_pixel(x, y + 1, zd, inv_fx, inv_fy, cx, cy);
                ty = make_float3(pd.x - pu.x, pd.y - pu.y, pd.z - pu.z);
                ok_y = true;
            } else if (vu && du <= dd && du <= fallback_edge) {
                const float3 pu = unproject_pixel(x, y - 1, zu, inv_fx, inv_fy, cx, cy);
                ty = make_float3(pc.x - pu.x, pc.y - pu.y, pc.z - pu.z);
                ok_y = true;
            } else if (vd && dd <= fallback_edge) {
                const float3 pd = unproject_pixel(x, y + 1, zd, inv_fx, inv_fy, cx, cy);
                ty = make_float3(pd.x - pc.x, pd.y - pc.y, pd.z - pc.z);
                ok_y = true;
            }

            if (!ok_x || !ok_y) {
                out[0] = 0.0f;
                out[1] = 0.0f;
                out[2] = 0.0f;
                return;
            }

            // OpenCV camera frame (+X right, +Y down, +Z forward): cross(ty, tx) points toward -Z.
            float nx = ty.y * tx.z - ty.z * tx.y;
            float ny = ty.z * tx.x - ty.x * tx.z;
            float nz = ty.x * tx.y - ty.y * tx.x;
            const float len2 = nx * nx + ny * ny + nz * nz;
            if (!isfinite(len2) || len2 < 1e-24f) {
                out[0] = 0.0f;
                out[1] = 0.0f;
                out[2] = 0.0f;
                return;
            }
            const float inv_len = rsqrtf(len2);
            nx *= inv_len;
            ny *= inv_len;
            nz *= inv_len;
            // Enforce camera-facing orientation: dot(n, pc) < 0.
            if (nx * pc.x + ny * pc.y + nz * pc.z > 0.0f) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }
            out[0] = nx;
            out[1] = ny;
            out[2] = nz;
        }

        __global__ void suppress_depth_edges_kernel(const float* __restrict__ depth,
                                                    const float* __restrict__ mask_in,
                                                    float* __restrict__ mask_out,
                                                    const int height, const int width,
                                                    const float rel_lo, const float rel_hi) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            const int b = static_cast<int>(blockIdx.z);
            if (x >= width || y >= height)
                return;
            const long long plane_offset = static_cast<long long>(b) * height * width;
            depth += plane_offset;
            mask_in += plane_offset;
            mask_out += plane_offset;
            const int idx = y * width + x;
            const float m = mask_in[idx];
            const float zc = depth[idx];
            if (!isfinite(m) || m <= 0.0f || !isfinite(zc) || !(zc > 0.0f)) {
                mask_out[idx] = 0.0f;
                return;
            }
            float max_rel = 0.0f;
            auto check_nbr = [&](int nidx) {
                const float zn = depth[nidx];
                if (isfinite(zn) && zn > 0.0f) {
                    const float denom = fmaxf(fminf(zc, zn), 1e-6f);
                    max_rel = fmaxf(max_rel, fabsf(zn - zc) / denom);
                }
            };
            if (x > 0)
                check_nbr(idx - 1);
            if (x + 1 < width)
                check_nbr(idx + 1);
            if (y > 0)
                check_nbr(idx - width);
            if (y + 1 < height)
                check_nbr(idx + width);

            float atten = 1.0f;
            if (max_rel > rel_lo) {
                const float span = fmaxf(rel_hi - rel_lo, 1e-6f);
                atten = fmaxf(0.0f, (rel_hi - max_rel) / span);
            }
            mask_out[idx] = m * atten;
        }

        __global__ void convex_upsample_expmap_kernel(const float* __restrict__ tangent_low,
                                                      const float* __restrict__ weight_logits,
                                                      float* __restrict__ rays_out,
                                                      float* __restrict__ tangent_out,
                                                      const int lh, const int lw,
                                                      const int up_factor) {
            const int out_w = lw * up_factor;
            const int out_h = lh * up_factor;
            const int ox = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int oy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (ox >= out_w || oy >= out_h)
                return;

            const int lx = ox / up_factor;
            const int ly = oy / up_factor;
            const int dx = ox - lx * up_factor;
            const int dy = oy - ly * up_factor;
            const int up2 = up_factor * up_factor;
            const int sub = dy * up_factor + dx;
            const long long low_plane = static_cast<long long>(lh) * lw;
            const long long low_idx = static_cast<long long>(ly) * lw + lx;

            float logits[9];
            float max_l = -FLT_MAX;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const long long ch = static_cast<long long>(k) * up2 + sub;
                const float v = weight_logits[ch * low_plane + low_idx];
                logits[k] = v;
                max_l = fmaxf(max_l, v);
            }
            float sum_exp = 0.0f;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                logits[k] = expf(logits[k] - max_l);
                sum_exp += logits[k];
            }
            const float inv_sum = 1.0f / fmaxf(sum_exp, 1e-20f);

            float t0 = 0.0f;
            float t1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const int ky = k / 3;
                const int kx = k - ky * 3;
                const int sy = ly + ky - 1;
                const int sx = lx + kx - 1;
                if (sy >= 0 && sy < lh && sx >= 0 && sx < lw) {
                    const float w = logits[k] * inv_sum;
                    const long long sidx = static_cast<long long>(sy) * lw + sx;
                    t0 += w * tangent_low[sidx];
                    t1 += w * tangent_low[low_plane + sidx];
                }
            }

            const long long out_idx = static_cast<long long>(oy) * out_w + ox;
            if (tangent_out != nullptr) {
                tangent_out[out_idx * 2 + 0] = t0;
                tangent_out[out_idx * 2 + 1] = t1;
            }
            const float theta = hypotf(t0, t1);
            float rx = t0;
            float ry = t1;
            float rz = 1.0f;
            if (theta > 1.1920929e-7f) {
                const float s = sinf(theta) / theta;
                rx = s * t0;
                ry = s * t1;
                rz = cosf(theta);
            }
            rays_out[out_idx * 3 + 0] = rx;
            rays_out[out_idx * 3 + 1] = ry;
            rays_out[out_idx * 3 + 2] = rz;
        }

    } // namespace

    void depth_to_normal(const float* depth, const float* mask, float* normal,
                         int height, int width, float fx, float fy, float cx, float cy,
                         float edge_rel_thresh, cudaStream_t stream, int batch) {
        NvtxRange nvtx("nn.op/depth_to_normal");
        if (height <= 0 || width <= 0 || batch <= 0)
            return;
        const dim3 block(16, 16);
        const dim3 grid((width + 15) / 16, (height + 15) / 16, batch);
        depth_to_normal_kernel<<<grid, block, 0, stream>>>(
            depth, mask, normal, height, width, 1.0f / fx, 1.0f / fy, cx, cy, edge_rel_thresh);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.depth_to_normal");
    }

    void suppress_depth_edges(const float* depth, const float* mask_in, float* mask_out,
                              int height, int width, float rel_lo, float rel_hi,
                              cudaStream_t stream, int batch) {
        NvtxRange nvtx("nn.op/suppress_depth_edges");
        if (height <= 0 || width <= 0 || batch <= 0)
            return;
        const dim3 block(16, 16);
        const dim3 grid((width + 15) / 16, (height + 15) / 16, batch);
        suppress_depth_edges_kernel<<<grid, block, 0, stream>>>(
            depth, mask_in, mask_out, height, width, rel_lo, rel_hi);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.suppress_depth_edges");
    }

    void convex_upsample_expmap(const float* tangent_low, const float* weight_logits,
                                float* rays_out, float* tangent_out,
                                int lh, int lw, int up_factor, cudaStream_t stream) {
        NvtxRange nvtx("nn.op/convex_upsample_expmap");
        if (lh <= 0 || lw <= 0 || up_factor <= 0)
            return;
        const int out_w = lw * up_factor;
        const int out_h = lh * up_factor;
        const dim3 block(16, 16);
        const dim3 grid((out_w + 15) / 16, (out_h + 15) / 16);
        convex_upsample_expmap_kernel<<<grid, block, 0, stream>>>(
            tangent_low, weight_logits, rays_out, tangent_out, lh, lw, up_factor);
        LFS_CUDA_LAUNCH_CHECK(stream, "nn.convex_upsample_expmap");
    }

} // namespace lfs::core::nn::kernels
