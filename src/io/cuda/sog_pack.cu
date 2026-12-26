/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "sog_pack.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <vector>

namespace lfs::io {

    namespace {

        constexpr int kHistBins = 16384;
        constexpr int kCodebookSize = 256;
        constexpr int kBlockSize = 256;

        __device__ __forceinline__ double log_transform_dev_f64(float v) {
            const double dv = static_cast<double>(v);
            return copysign(log1p(fabs(dv)), dv);
        }

        // Order-preserving double->uint64 mapping for atomicMin/atomicMax.
        __device__ __forceinline__ unsigned long long double_to_ordered_u64(double d) {
            const unsigned long long u = static_cast<unsigned long long>(__double_as_longlong(d));
            return (u & 0x8000000000000000ULL) ? ~u : (u ^ 0x8000000000000000ULL);
        }

        __host__ __forceinline__ double ordered_u64_to_double(unsigned long long u) {
            const uint64_t bits = (u & 0x8000000000000000ULL) ? (u ^ 0x8000000000000000ULL) : ~u;
            double d = 0.0;
            static_assert(sizeof(double) == sizeof(uint64_t));
            std::memcpy(&d, &bits, sizeof(double));
            return d;
        }

        // Order-preserving float->uint32 mapping for atomicMin/atomicMax.
        __device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
            const uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        }

        __host__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
            const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
            float f = 0.0f;
            static_assert(sizeof(float) == sizeof(uint32_t));
            std::memcpy(&f, &bits, sizeof(float));
            return f;
        }

        // Reduces per-axis double log1p(means) [min, max], global scales [min, max], and global sh0 [min, max].
        // d_means_minmax layout (6 uint64s): [0..2]: means min x,y,z; [3..5]: means max x,y,z.
        // d_attr_minmax layout (4 uint32s):  [0]: scales min, [1]: scales max, [2]: sh0 min, [3]: sh0 max.
        __global__ void reduce_minmax_kernel(
            const float* __restrict__ means,
            const float* __restrict__ scales,
            const float* __restrict__ sh0,
            const int64_t n,
            unsigned long long* __restrict__ d_means_minmax,
            uint32_t* __restrict__ d_attr_minmax) {
            __shared__ unsigned long long s_mmin[3][kBlockSize];
            __shared__ unsigned long long s_mmax[3][kBlockSize];
            __shared__ uint32_t s_amin[2][kBlockSize];
            __shared__ uint32_t s_amax[2][kBlockSize];

            const int tid = threadIdx.x;
            unsigned long long lmmin[3] = {
                0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
            unsigned long long lmmax[3] = {0ULL, 0ULL, 0ULL};
            uint32_t lamin[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
            uint32_t lamax[2] = {0u, 0u};

            const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
                for (int axis = 0; axis < 3; ++axis) {
                    const float mv = means[i * 3 + axis];
                    if (isfinite(mv)) {
                        const double lv = log_transform_dev_f64(mv);
                        if (isfinite(lv)) {
                            const unsigned long long ul = double_to_ordered_u64(lv);
                            lmmin[axis] = min(lmmin[axis], ul);
                            lmmax[axis] = max(lmmax[axis], ul);
                        }
                    }
                }

                for (int c = 0; c < 3; ++c) {
                    const float sv = scales[i * 3 + c];
                    if (isfinite(sv)) {
                        const uint32_t us = float_to_ordered_u32(sv);
                        lamin[0] = min(lamin[0], us);
                        lamax[0] = max(lamax[0], us);
                    }
                    const float cv = sh0[i * 3 + c];
                    if (isfinite(cv)) {
                        const uint32_t uc = float_to_ordered_u32(cv);
                        lamin[1] = min(lamin[1], uc);
                        lamax[1] = max(lamax[1], uc);
                    }
                }
            }

            for (int a = 0; a < 3; ++a) {
                s_mmin[a][tid] = lmmin[a];
                s_mmax[a][tid] = lmmax[a];
            }
            for (int k = 0; k < 2; ++k) {
                s_amin[k][tid] = lamin[k];
                s_amax[k][tid] = lamax[k];
            }
            __syncthreads();

            for (int offset = kBlockSize / 2; offset > 0; offset >>= 1) {
                if (tid < offset) {
                    for (int a = 0; a < 3; ++a) {
                        s_mmin[a][tid] = min(s_mmin[a][tid], s_mmin[a][tid + offset]);
                        s_mmax[a][tid] = max(s_mmax[a][tid], s_mmax[a][tid + offset]);
                    }
                    for (int k = 0; k < 2; ++k) {
                        s_amin[k][tid] = min(s_amin[k][tid], s_amin[k][tid + offset]);
                        s_amax[k][tid] = max(s_amax[k][tid], s_amax[k][tid + offset]);
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                atomicMin(&d_means_minmax[0], s_mmin[0][0]);
                atomicMin(&d_means_minmax[1], s_mmin[1][0]);
                atomicMin(&d_means_minmax[2], s_mmin[2][0]);
                atomicMax(&d_means_minmax[3], s_mmax[0][0]);
                atomicMax(&d_means_minmax[4], s_mmax[1][0]);
                atomicMax(&d_means_minmax[5], s_mmax[2][0]);
                atomicMin(&d_attr_minmax[0], s_amin[0][0]);
                atomicMax(&d_attr_minmax[1], s_amax[0][0]);
                atomicMin(&d_attr_minmax[2], s_amin[1][0]);
                atomicMax(&d_attr_minmax[3], s_amax[1][0]);
            }
        }

        // Builds 16,384-bin weighted histograms for scales (with exp(0.25 * log_scale) importance
        // weighting when importance_scale > 0) and sh0 (uniform weight) in a single GPU pass.
        __global__ void build_histograms_kernel(
            const float* __restrict__ scales,
            const float* __restrict__ sh0,
            const int64_t total_floats,
            const float scale_min,
            const float scale_max,
            const float scale_importance,
            const float sh0_min,
            const float sh0_max,
            double* __restrict__ d_scale_w,
            double* __restrict__ d_scale_wv,
            double* __restrict__ d_sh0_w,
            double* __restrict__ d_sh0_wv) {
            const float scale_span = scale_max - scale_min;
            const float scale_inv = (scale_span > 1e-12f) ? (static_cast<float>(kHistBins - 1) / scale_span) : 0.0f;
            const float sh0_span = sh0_max - sh0_min;
            const float sh0_inv = (sh0_span > 1e-12f) ? (static_cast<float>(kHistBins - 1) / sh0_span) : 0.0f;

            const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < total_floats; i += stride) {
                const float sv = scales[i];
                if (isfinite(sv)) {
                    int sb = static_cast<int>((sv - scale_min) * scale_inv + 0.5f);
                    sb = max(0, min(kHistBins - 1, sb));
                    double sw = 1.0;
                    if (scale_importance > 0.0f) {
                        // Shift by scale_max so weights stay in (0, 1] without overflow/underflow.
                        const float exponent = fmaxf(-20.0f, fminf(0.0f, scale_importance * (sv - scale_max)));
                        sw = static_cast<double>(expf(exponent));
                    }
                    atomicAdd(&d_scale_w[sb], sw);
                    atomicAdd(&d_scale_wv[sb], sw * static_cast<double>(sv));
                }

                const float cv = sh0[i];
                if (isfinite(cv)) {
                    int cb = static_cast<int>((cv - sh0_min) * sh0_inv + 0.5f);
                    cb = max(0, min(kHistBins - 1, cb));
                    atomicAdd(&d_sh0_w[cb], 1.0);
                    atomicAdd(&d_sh0_wv[cb], static_cast<double>(cv));
                }
            }
        }

        // Exact nearest-centroid search on a sorted 256-entry codebook (8 branchless bisection steps).
        __device__ __forceinline__ uint8_t nearest_codebook_u8(
            const float* __restrict__ cb,
            const float v) {
            int lo = 0;
            int hi = kCodebookSize - 1;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int mid = (lo + hi) >> 1;
                if (cb[mid] < v) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            int best = lo;
            if (best > 0) {
                const float d_curr = fabsf(v - cb[best]);
                const float d_prev = fabsf(v - cb[best - 1]);
                if (d_prev < d_curr)
                    best -= 1;
            }
            return static_cast<uint8_t>(best);
        }

        __device__ __forceinline__ uchar4 pack_quat_expmap_dev(float w, float x, float y, float z) {
            constexpr double kInvHalfPi = 0.63661977236758134308;
            if (!isfinite(w) || !isfinite(x) || !isfinite(y) || !isfinite(z)) {
                return make_uchar4(128, 128, 128, 255);
            }
            double qw = static_cast<double>(w);
            double qx = static_cast<double>(x);
            double qy = static_cast<double>(y);
            double qz = static_cast<double>(z);
            const double max_abs = fmax(fmax(fabs(qw), fabs(qx)), fmax(fabs(qy), fabs(qz)));
            if (!(max_abs > 0.0)) {
                return make_uchar4(128, 128, 128, 255);
            }
            qw /= max_abs;
            qx /= max_abs;
            qy /= max_abs;
            qz /= max_abs;
            const double inv_len = ((qw < 0.0) ? -1.0 : 1.0) / sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
            qw *= inv_len;
            qx *= inv_len;
            qy *= inv_len;
            qz *= inv_len;
            const double vlen = sqrt(qx * qx + qy * qy + qz * qz);
            const double scale = (vlen > 1e-12) ? (kInvHalfPi * atan2(vlen, qw) / vlen) : kInvHalfPi;
            const int r = max(0, min(255, static_cast<int>(floor((qx * scale) * 127.0 + 128.5))));
            const int g = max(0, min(255, static_cast<int>(floor((qy * scale) * 127.0 + 128.5))));
            const int b = max(0, min(255, static_cast<int>(floor((qz * scale) * 127.0 + 128.5))));
            return make_uchar4(static_cast<uint8_t>(r), static_cast<uint8_t>(g),
                               static_cast<uint8_t>(b), 255);
        }

        __device__ __forceinline__ uchar4 pack_quat_v2_dev(float w, float x, float y, float z) {
            if (!isfinite(w) || !isfinite(x) || !isfinite(y) || !isfinite(z)) {
                return make_uchar4(128, 128, 128, 252);
            }
            double q[4] = {static_cast<double>(w), static_cast<double>(x),
                           static_cast<double>(y), static_cast<double>(z)};
            const double max_abs = fmax(fmax(fabs(q[0]), fabs(q[1])), fmax(fabs(q[2]), fabs(q[3])));
            if (!(max_abs > 0.0)) {
                return make_uchar4(128, 128, 128, 252);
            }
            q[0] /= max_abs;
            q[1] /= max_abs;
            q[2] /= max_abs;
            q[3] /= max_abs;
            const double inv = 1.0 / sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            q[0] *= inv;
            q[1] *= inv;
            q[2] *= inv;
            q[3] *= inv;
            int max_comp = 0;
            if (fabs(q[1]) > fabs(q[max_comp]))
                max_comp = 1;
            if (fabs(q[2]) > fabs(q[max_comp]))
                max_comp = 2;
            if (fabs(q[3]) > fabs(q[max_comp]))
                max_comp = 3;
            if (q[max_comp] < 0.0) {
                q[0] = -q[0];
                q[1] = -q[1];
                q[2] = -q[2];
                q[3] = -q[3];
            }
            constexpr double kSqrt2 = 1.41421356237309504880;
            double a = 0.0, b = 0.0, c = 0.0;
            if (max_comp == 0) {
                a = q[1] * kSqrt2;
                b = q[2] * kSqrt2;
                c = q[3] * kSqrt2;
            } else if (max_comp == 1) {
                a = q[0] * kSqrt2;
                b = q[2] * kSqrt2;
                c = q[3] * kSqrt2;
            } else if (max_comp == 2) {
                a = q[0] * kSqrt2;
                b = q[1] * kSqrt2;
                c = q[3] * kSqrt2;
            } else {
                a = q[0] * kSqrt2;
                b = q[1] * kSqrt2;
                c = q[2] * kSqrt2;
            }
            const int qa = max(0, min(255, static_cast<int>(floor((a * 0.5 + 0.5) * 255.0 + 0.5))));
            const int qb = max(0, min(255, static_cast<int>(floor((b * 0.5 + 0.5) * 255.0 + 0.5))));
            const int qc = max(0, min(255, static_cast<int>(floor((c * 0.5 + 0.5) * 255.0 + 0.5))));
            return make_uchar4(static_cast<uint8_t>(qa), static_cast<uint8_t>(qb),
                               static_cast<uint8_t>(qc), static_cast<uint8_t>(252 + max_comp));
        }

        // Fused RGBA8 packer for all 5 base SOG textures.
        // Writes opaque padding pixels (A=255) for means_l/means_u/scales/quats when i >= num_rows.
        __global__ void pack_base_textures_kernel(
            const float* __restrict__ means,
            const float* __restrict__ rotations,
            const float* __restrict__ scales,
            const float* __restrict__ sh0,
            const float* __restrict__ opacity,
            const float* __restrict__ opacity_linear,
            const int32_t* __restrict__ indices,
            const int64_t num_rows,
            const int64_t total_pixels,
            const double min_x, const double inv_span_x,
            const double min_y, const double inv_span_y,
            const double min_z, const double inv_span_z,
            const float* __restrict__ scales_cb,
            const float* __restrict__ sh0_cb,
            const int version,
            uchar4* __restrict__ out_means_l,
            uchar4* __restrict__ out_means_u,
            uchar4* __restrict__ out_quats,
            uchar4* __restrict__ out_scales,
            uchar4* __restrict__ out_sh0,
            uint32_t* __restrict__ d_max_opacity_byte) {
            __shared__ float s_scales_cb[kCodebookSize];
            __shared__ float s_sh0_cb[kCodebookSize];
            if (threadIdx.x < kCodebookSize) {
                s_scales_cb[threadIdx.x] = scales_cb[threadIdx.x];
                s_sh0_cb[threadIdx.x] = sh0_cb[threadIdx.x];
            }
            __syncthreads();

            uint32_t local_max_op = 0;
            const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < total_pixels; i += stride) {
                if (i >= num_rows) {
                    out_means_l[i] = make_uchar4(0, 0, 0, 255);
                    out_means_u[i] = make_uchar4(0, 0, 0, 255);
                    out_scales[i] = make_uchar4(0, 0, 0, 255);
                    out_quats[i] = (version >= 3)
                                       ? make_uchar4(128, 128, 128, 255)
                                       : make_uchar4(128, 128, 128, 252);
                    out_sh0[i] = make_uchar4(0, 0, 0, 0);
                    continue;
                }

                const int64_t idx = indices ? static_cast<int64_t>(indices[i]) : i;

                // 1. Means (16-bit log-space, JS Math.round = floor(x + 0.5) in double)
                const auto encode_pos16 = [](float v, double lo, double inv_span) -> uint32_t {
                    if (!isfinite(v))
                        return 0u;
                    const double lv = log_transform_dev_f64(v);
                    const double q = floor((lv - lo) * inv_span + 0.5);
                    return static_cast<uint32_t>(max(0, min(65535, static_cast<int>(q))));
                };
                const uint32_t x16 = encode_pos16(means[idx * 3 + 0], min_x, inv_span_x);
                const uint32_t y16 = encode_pos16(means[idx * 3 + 1], min_y, inv_span_y);
                const uint32_t z16 = encode_pos16(means[idx * 3 + 2], min_z, inv_span_z);
                out_means_l[i] = make_uchar4(
                    static_cast<uint8_t>(x16 & 0xFFu),
                    static_cast<uint8_t>(y16 & 0xFFu),
                    static_cast<uint8_t>(z16 & 0xFFu),
                    255);
                out_means_u[i] = make_uchar4(
                    static_cast<uint8_t>((x16 >> 8) & 0xFFu),
                    static_cast<uint8_t>((y16 >> 8) & 0xFFu),
                    static_cast<uint8_t>((z16 >> 8) & 0xFFu),
                    255);

                // 2. Quaternions
                const float rw = rotations[idx * 4 + 0];
                const float rx = rotations[idx * 4 + 1];
                const float ry = rotations[idx * 4 + 2];
                const float rz = rotations[idx * 4 + 3];
                out_quats[i] = (version >= 3)
                                   ? pack_quat_expmap_dev(rw, rx, ry, rz)
                                   : pack_quat_v2_dev(rw, rx, ry, rz);

                // 3. Scales (sanitize non-finite values to codebook[0])
                const float sc0 = scales[idx * 3 + 0];
                const float sc1 = scales[idx * 3 + 1];
                const float sc2 = scales[idx * 3 + 2];
                out_scales[i] = make_uchar4(
                    isfinite(sc0) ? nearest_codebook_u8(s_scales_cb, sc0) : 0u,
                    isfinite(sc1) ? nearest_codebook_u8(s_scales_cb, sc1) : 0u,
                    isfinite(sc2) ? nearest_codebook_u8(s_scales_cb, sc2) : 0u,
                    255);

                // 4. SH0 + Opacity (use preserved true linear opacity when present)
                double alpha = 0.0;
                if (opacity_linear) {
                    const float lin = opacity_linear[idx];
                    alpha = (isfinite(lin) && lin > 0.0f) ? static_cast<double>(lin) : 0.0;
                } else {
                    const float logit = opacity[idx];
                    if (isfinite(logit)) {
                        alpha = (logit >= 0.0f)
                                    ? (1.0 / (1.0 + exp(-static_cast<double>(logit))))
                                    : (exp(static_cast<double>(logit)) / (1.0 + exp(static_cast<double>(logit))));
                    } else if (isinf(logit) && logit > 0.0f) {
                        alpha = 1.0;
                    }
                }
                uint32_t op_byte = 0;
                if (version >= 3) {
                    op_byte = (alpha > 0.0 && isfinite(alpha))
                                  ? static_cast<uint32_t>(max(0, min(255, static_cast<int>(floor(sqrt(alpha) * 204.0 + 0.5)))))
                                  : 0u;
                } else {
                    const double clamped = fmax(0.0, fmin(1.0, alpha));
                    op_byte = static_cast<uint32_t>(max(0, min(255, static_cast<int>(floor(clamped * 255.0 + 0.5)))));
                }
                local_max_op = max(local_max_op, op_byte);
                const float dc0 = sh0[idx * 3 + 0];
                const float dc1 = sh0[idx * 3 + 1];
                const float dc2 = sh0[idx * 3 + 2];
                out_sh0[i] = make_uchar4(
                    isfinite(dc0) ? nearest_codebook_u8(s_sh0_cb, dc0) : 0u,
                    isfinite(dc1) ? nearest_codebook_u8(s_sh0_cb, dc1) : 0u,
                    isfinite(dc2) ? nearest_codebook_u8(s_sh0_cb, dc2) : 0u,
                    static_cast<uint8_t>(op_byte));
            }

            __shared__ uint32_t s_max_op[kBlockSize];
            s_max_op[threadIdx.x] = local_max_op;
            __syncthreads();
            for (int off = kBlockSize / 2; off > 0; off >>= 1) {
                if (threadIdx.x < off) {
                    s_max_op[threadIdx.x] = max(s_max_op[threadIdx.x], s_max_op[threadIdx.x + off]);
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                atomicMax(d_max_opacity_byte, s_max_op[0]);
            }
        }

        __global__ void pack_sh_labels_kernel(
            const int32_t* __restrict__ sh_labels,
            const int32_t* __restrict__ indices,
            const int64_t num_rows,
            const int64_t total_pixels,
            const int version,
            uchar4* __restrict__ out_labels) {
            const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
            for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 i < total_pixels; i += stride) {
                if (i >= num_rows) {
                    out_labels[i] = make_uchar4(0, 0, 0, 255);
                    continue;
                }
                const int64_t idx = indices ? static_cast<int64_t>(indices[i]) : i;
                const uint32_t label = static_cast<uint32_t>(max(0, sh_labels[idx]));
                out_labels[i] = make_uchar4(
                    static_cast<uint8_t>(label & 0xFFu),
                    static_cast<uint8_t>((label >> 8) & 0xFFu),
                    static_cast<uint8_t>(version >= 3 ? ((label >> 16) & 0xFFu) : 0u),
                    255);
            }
        }

        // Fast O(B + K) weighted 1D Lloyd k-means on 16,384 sorted histogram bins.
        std::vector<float> solve_weighted_lloyd_from_histogram(
            const std::vector<double>& bin_w,
            const std::vector<double>& bin_wv,
            const float min_val,
            const float max_val,
            const int iterations) {
            std::vector<double> vals;
            std::vector<double> weights;
            vals.reserve(kHistBins);
            weights.reserve(kHistBins);
            double total_weight = 0.0;
            for (int b = 0; b < kHistBins; ++b) {
                if (bin_w[b] > 0.0) {
                    vals.push_back(bin_wv[b] / bin_w[b]);
                    weights.push_back(bin_w[b]);
                    total_weight += bin_w[b];
                }
            }

            std::vector<float> centroids(kCodebookSize, min_val);
            if (vals.empty() || !(max_val > min_val)) {
                const float step = (max_val - min_val) / static_cast<float>(kCodebookSize - 1);
                for (int k = 0; k < kCodebookSize; ++k)
                    centroids[k] = min_val + static_cast<float>(k) * step;
                return centroids;
            }

            // Initialize 256 centroids via equal-weight quantiles across the histogram (monotonic!).
            std::array<double, kCodebookSize> c{};
            {
                double cum = 0.0;
                size_t bi = 0;
                for (int k = 0; k < kCodebookSize; ++k) {
                    const double target = total_weight * (static_cast<double>(k) + 0.5) / static_cast<double>(kCodebookSize);
                    while (bi + 1 < vals.size() && cum + weights[bi] < target) {
                        cum += weights[bi];
                        ++bi;
                    }
                    c[k] = vals[bi];
                }
            }

            const int iters = std::max(1, iterations);
            std::array<double, kCodebookSize> sum_w{};
            std::array<double, kCodebookSize> sum_wv{};

            for (int iter = 0; iter < iters; ++iter) {
                sum_w.fill(0.0);
                sum_wv.fill(0.0);

                // Monotonic two-pointer assignment: both vals[] and c[] are sorted ascending.
                int cur = 0;
                for (size_t i = 0; i < vals.size(); ++i) {
                    const double v = vals[i];
                    while (cur + 1 < kCodebookSize &&
                           std::abs(v - c[cur + 1]) <= std::abs(v - c[cur])) {
                        ++cur;
                    }
                    const double w = weights[i];
                    sum_w[cur] += w;
                    sum_wv[cur] += w * v;
                }

                for (int k = 0; k < kCodebookSize; ++k) {
                    if (sum_w[k] > 0.0) {
                        c[k] = sum_wv[k] / sum_w[k];
                    }
                }
                std::sort(c.begin(), c.end());
            }

            for (int k = 0; k < kCodebookSize; ++k)
                centroids[k] = static_cast<float>(c[k]);
            return centroids;
        }

        struct DeviceBufferGuard {
            void* ptr = nullptr;
            ~DeviceBufferGuard() {
                if (ptr)
                    (void)cudaFree(ptr);
            }
            bool alloc(const size_t bytes) {
                return cudaMalloc(&ptr, bytes) == cudaSuccess;
            }
        };

    } // namespace

    bool pack_sog_base_textures_cuda(
        const SogGpuBasePackInput& input,
        SogGpuBasePackOutput& output) {
        if (input.num_rows <= 0 || input.width <= 0 || input.height <= 0 ||
            !input.d_means || !input.d_rotations || !input.d_scales || !input.d_sh0 || !input.d_opacity) {
            return false;
        }

        const cudaStream_t stream = input.stream;
        const int64_t n = input.num_rows;
        const int64_t total_pixels = static_cast<int64_t>(input.width) * static_cast<int64_t>(input.height);
        const size_t tex_bytes = static_cast<size_t>(total_pixels) * 4u;

        // 1. Reduce min/max for means (double log1p space), scales, and sh0.
        DeviceBufferGuard d_minmax_buf;
        if (!d_minmax_buf.alloc(6 * sizeof(unsigned long long) + 4 * sizeof(uint32_t)))
            return false;
        auto* d_means_minmax = static_cast<unsigned long long*>(d_minmax_buf.ptr);
        auto* d_attr_minmax = reinterpret_cast<uint32_t*>(d_means_minmax + 6);
        const unsigned long long init_means_minmax[6] = {
            0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL,
            0ULL, 0ULL, 0ULL};
        const uint32_t init_attr_minmax[4] = {
            0xFFFFFFFFu, 0u,
            0xFFFFFFFFu, 0u};
        if (cudaMemcpyAsync(d_means_minmax, init_means_minmax, sizeof(init_means_minmax),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(d_attr_minmax, init_attr_minmax, sizeof(init_attr_minmax),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }

        const int grid_n = static_cast<int>(std::min<int64_t>(1024, (n + kBlockSize - 1) / kBlockSize));
        reduce_minmax_kernel<<<grid_n, kBlockSize, 0, stream>>>(
            input.d_means, input.d_scales, input.d_sh0, n, d_means_minmax, d_attr_minmax);
        if (cudaGetLastError() != cudaSuccess)
            return false;

        unsigned long long h_means_minmax[6]{};
        uint32_t h_attr_minmax[4]{};
        if (cudaMemcpyAsync(h_means_minmax, d_means_minmax, sizeof(h_means_minmax),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(h_attr_minmax, d_attr_minmax, sizeof(h_attr_minmax),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }

        for (int axis = 0; axis < 3; ++axis) {
            if (h_means_minmax[axis] > h_means_minmax[axis + 3]) {
                output.means_min_max[axis][0] = 0.0;
                output.means_min_max[axis][1] = 0.0;
            } else {
                output.means_min_max[axis][0] = ordered_u64_to_double(h_means_minmax[axis]);
                output.means_min_max[axis][1] = ordered_u64_to_double(h_means_minmax[axis + 3]);
            }
        }
        const float scale_min = (h_attr_minmax[0] <= h_attr_minmax[1]) ? ordered_u32_to_float(h_attr_minmax[0]) : 0.0f;
        const float scale_max = (h_attr_minmax[0] <= h_attr_minmax[1]) ? ordered_u32_to_float(h_attr_minmax[1]) : 0.0f;
        const float sh0_min = (h_attr_minmax[2] <= h_attr_minmax[3]) ? ordered_u32_to_float(h_attr_minmax[2]) : 0.0f;
        const float sh0_max = (h_attr_minmax[2] <= h_attr_minmax[3]) ? ordered_u32_to_float(h_attr_minmax[3]) : 0.0f;

        // 2. Build 16,384-bin histograms on GPU (scales with exp(0.25 * log_scale) weighting + sh0 uniform).
        DeviceBufferGuard d_hist_buf;
        if (!d_hist_buf.alloc(4 * kHistBins * sizeof(double)))
            return false;
        if (cudaMemsetAsync(d_hist_buf.ptr, 0, 4 * kHistBins * sizeof(double), stream) != cudaSuccess)
            return false;

        auto* d_scale_w = static_cast<double*>(d_hist_buf.ptr);
        auto* d_scale_wv = d_scale_w + kHistBins;
        auto* d_sh0_w = d_scale_wv + kHistBins;
        auto* d_sh0_wv = d_sh0_w + kHistBins;

        const int64_t total_floats = n * 3;
        const int grid_3n = static_cast<int>(std::min<int64_t>(1024, (total_floats + kBlockSize - 1) / kBlockSize));
        const float scale_importance = (input.version >= 3) ? 0.25f : 0.0f;
        build_histograms_kernel<<<grid_3n, kBlockSize, 0, stream>>>(
            input.d_scales, input.d_sh0, total_floats,
            scale_min, scale_max, scale_importance,
            sh0_min, sh0_max,
            d_scale_w, d_scale_wv, d_sh0_w, d_sh0_wv);
        if (cudaGetLastError() != cudaSuccess)
            return false;

        std::vector<double> h_hist(4 * kHistBins);
        if (cudaMemcpyAsync(h_hist.data(), d_hist_buf.ptr, h_hist.size() * sizeof(double),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }

        std::vector<double> scale_w(h_hist.begin(), h_hist.begin() + kHistBins);
        std::vector<double> scale_wv(h_hist.begin() + kHistBins, h_hist.begin() + 2 * kHistBins);
        std::vector<double> sh0_w(h_hist.begin() + 2 * kHistBins, h_hist.begin() + 3 * kHistBins);
        std::vector<double> sh0_wv(h_hist.begin() + 3 * kHistBins, h_hist.end());

        output.scales_codebook = solve_weighted_lloyd_from_histogram(
            scale_w, scale_wv, scale_min, scale_max, input.kmeans_iterations);
        output.sh0_codebook = solve_weighted_lloyd_from_histogram(
            sh0_w, sh0_wv, sh0_min, sh0_max, input.kmeans_iterations);

        // 3. Upload codebooks and run fused RGBA8 packing kernel for all 5 base textures.
        DeviceBufferGuard d_cb_buf;
        if (!d_cb_buf.alloc((2 * kCodebookSize) * sizeof(float) + sizeof(uint32_t)))
            return false;
        auto* d_scales_cb = static_cast<float*>(d_cb_buf.ptr);
        auto* d_sh0_cb = d_scales_cb + kCodebookSize;
        auto* d_max_op = reinterpret_cast<uint32_t*>(d_sh0_cb + kCodebookSize);

        if (cudaMemcpyAsync(d_scales_cb, output.scales_codebook.data(),
                            kCodebookSize * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(d_sh0_cb, output.sh0_codebook.data(),
                            kCodebookSize * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemsetAsync(d_max_op, 0, sizeof(uint32_t), stream) != cudaSuccess) {
            return false;
        }

        DeviceBufferGuard d_tex_buf;
        if (!d_tex_buf.alloc(tex_bytes * 5u))
            return false;
        auto* d_base = static_cast<uint8_t*>(d_tex_buf.ptr);
        auto* d_means_l = reinterpret_cast<uchar4*>(d_base);
        auto* d_means_u = reinterpret_cast<uchar4*>(d_base + tex_bytes * 1u);
        auto* d_quats = reinterpret_cast<uchar4*>(d_base + tex_bytes * 2u);
        auto* d_scales = reinterpret_cast<uchar4*>(d_base + tex_bytes * 3u);
        auto* d_sh0 = reinterpret_cast<uchar4*>(d_base + tex_bytes * 4u);

        const auto safe_inv_span = [](double lo, double hi) -> double {
            const double span = hi - lo;
            return (span > 1e-12) ? (65535.0 / span) : 0.0;
        };
        const int grid_px = static_cast<int>(std::min<int64_t>(2048, (total_pixels + kBlockSize - 1) / kBlockSize));
        pack_base_textures_kernel<<<grid_px, kBlockSize, 0, stream>>>(
            input.d_means, input.d_rotations, input.d_scales, input.d_sh0, input.d_opacity,
            input.d_opacity_linear, input.d_indices, n, total_pixels,
            output.means_min_max[0][0], safe_inv_span(output.means_min_max[0][0], output.means_min_max[0][1]),
            output.means_min_max[1][0], safe_inv_span(output.means_min_max[1][0], output.means_min_max[1][1]),
            output.means_min_max[2][0], safe_inv_span(output.means_min_max[2][0], output.means_min_max[2][1]),
            d_scales_cb, d_sh0_cb, input.version,
            d_means_l, d_means_u, d_quats, d_scales, d_sh0, d_max_op);
        if (cudaGetLastError() != cudaSuccess)
            return false;

        output.means_l.resize(tex_bytes);
        output.means_u.resize(tex_bytes);
        output.quats.resize(tex_bytes);
        output.scales.resize(tex_bytes);
        output.sh0.resize(tex_bytes);

        uint32_t h_max_op = 0;
        if (cudaMemcpyAsync(output.means_l.data(), d_means_l, tex_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(output.means_u.data(), d_means_u, tex_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(output.quats.data(), d_quats, tex_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(output.scales.data(), d_scales, tex_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(output.sh0.data(), d_sh0, tex_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(&h_max_op, d_max_op, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        output.max_opacity_byte = static_cast<uint8_t>(std::min<uint32_t>(h_max_op, 255u));
        return true;
    }

    bool pack_sog_sh_labels_cuda(
        const int32_t* d_sh_labels,
        const int32_t* d_indices,
        const int64_t num_rows,
        const int width,
        const int height,
        const int version,
        std::vector<uint8_t>& out_rgba,
        const cudaStream_t stream) {
        if (!d_sh_labels || num_rows <= 0 || width <= 0 || height <= 0)
            return false;

        const int64_t total_pixels = static_cast<int64_t>(width) * static_cast<int64_t>(height);
        const size_t tex_bytes = static_cast<size_t>(total_pixels) * 4u;

        DeviceBufferGuard d_out;
        if (!d_out.alloc(tex_bytes))
            return false;

        const int grid_px = static_cast<int>(std::min<int64_t>(2048, (total_pixels + kBlockSize - 1) / kBlockSize));
        pack_sh_labels_kernel<<<grid_px, kBlockSize, 0, stream>>>(
            d_sh_labels, d_indices, num_rows, total_pixels, version,
            static_cast<uchar4*>(d_out.ptr));
        if (cudaGetLastError() != cudaSuccess)
            return false;

        out_rgba.resize(tex_bytes);
        if (cudaMemcpyAsync(out_rgba.data(), d_out.ptr, tex_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        return true;
    }

} // namespace lfs::io
