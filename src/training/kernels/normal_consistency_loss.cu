/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "normal_consistency_loss.hpp"
#include "normal_loss.hpp"

#include <algorithm>

#include "kernel_stream.hpp"

namespace lfs::training::kernels {
    namespace {
        namespace slots = normal_consistency_slots;

        constexpr int kThreadsPerBlock = 256;
        constexpr size_t kMaxBlocks = 1024;

        constexpr int kStatCount = 4;

        constexpr float kMinExpectedDepth = 1.0e-6f;
        constexpr float kMinCrossNormSq = 1.0e-36f;
        constexpr float kMinCrossSinSq = 1.0e-6f;

        [[nodiscard]] size_t consistency_block_count(const size_t num_pixels) {
            return std::min((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks);
        }

        template <bool Weighted>
        __device__ __forceinline__ float effective_alpha(
            const float alpha,
            const float* __restrict__ pixel_weight,
            const size_t idx) {
            if constexpr (Weighted) {
                const float w = pixel_weight[idx];
                return isfinite(w) && w > 0.0f ? alpha * w : 0.0f;
            }
            return alpha;
        }

        struct Intrinsics {
            float fx;
            float fy;
            float cx;
            float cy;
            const float* rays;
            int width;
            bool wrap;
            int stride = 1;
            bool robust_surface = false;
            float depth_ref = 0.0f;
        };

        __device__ __forceinline__ float3 pixel_ray(const Intrinsics k, const int x, const int y) {
            if (k.rays) {
                const int px = k.wrap ? (x + k.width) % k.width : x;
                const float* r = k.rays + 3 * (y * k.width + px);
                return make_float3(r[0], r[1], r[2]);
            }
            return make_float3(
                (static_cast<float>(x) + 0.5f - k.cx) / k.fx,
                (static_cast<float>(y) + 0.5f - k.cy) / k.fy,
                1.0f);
        }

        __device__ __forceinline__ bool expected_depth_at(
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const size_t idx,
            float& e_out,
            float& alpha_out) {
            const float a = alpha_map[idx];
            const float d = depth_accum[idx];
            if (!isfinite(a) || !isfinite(d) || a < kNormalConsistencyMinAlpha) {
                return false;
            }
            const float e = fmaxf(d, 0.0f) / a;
            if (e < kMinExpectedDepth) {
                return false;
            }
            e_out = e;
            alpha_out = a;
            return true;
        }

        // Neighbor order: +x, -x, +y, -y.
        struct DepthNormalSample {
            bool active;
            float alpha;
            float raw_alpha;
            float sign;
            float nraw_norm;
            float3 nd;
            float3 tx;
            float3 ty;
            float neighbor_e[4];
            float neighbor_alpha[4];
        };

        template <bool Weighted>
        __device__ __forceinline__ bool weight_active_at(
            const float* __restrict__ pixel_weight,
            const size_t idx) {
            if constexpr (Weighted) {
                const float w = pixel_weight[idx];
                return isfinite(w) && w > 0.0f;
            }
            return true;
        }

        template <bool Weighted>
        __device__ DepthNormalSample load_depth_normal_sample(
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const float* __restrict__ pixel_weight,
            const Intrinsics k,
            const int x,
            const int y,
            const int width,
            const int height,
            const size_t num_pixels) {
            DepthNormalSample s = {};
            const int h = k.stride > 1 ? k.stride : 1;

            if ((!k.wrap && (x < h || x >= width - h)) || y < h || y >= height - h) {
                return s;
            }
            const size_t idx = static_cast<size_t>(y) * width + x;
            if (!weight_active_at<Weighted>(pixel_weight, idx)) {
                return s;
            }

            float e_c, a_c;
            if (!expected_depth_at(depth_accum, alpha_map, idx, e_c, a_c)) {
                return s;
            }

            const int xp = k.wrap ? (x + h) % width : (x + h);
            const int xm = k.wrap ? (x + width - h) % width : (x - h);
            const size_t neighbor_idx[4] = {
                static_cast<size_t>(y) * width + static_cast<size_t>(xp),
                static_cast<size_t>(y) * width + static_cast<size_t>(xm),
                static_cast<size_t>(y + h) * width + static_cast<size_t>(x),
                static_cast<size_t>(y - h) * width + static_cast<size_t>(x)};
            const float rel_jump =
                h > 1 ? fminf(0.25f, kNormalConsistencyMaxRelDepthJump * static_cast<float>(h))
                      : kNormalConsistencyMaxRelDepthJump;
            const float jump_limit = rel_jump * e_c;
            for (int i = 0; i < 4; ++i) {
                if (!weight_active_at<Weighted>(pixel_weight, neighbor_idx[i])) {
                    return s;
                }
                if (!expected_depth_at(depth_accum, alpha_map, neighbor_idx[i],
                                       s.neighbor_e[i], s.neighbor_alpha[i])) {
                    return s;
                }
                if (fabsf(s.neighbor_e[i] - e_c) > jump_limit) {
                    return s;
                }
            }

            const float3 ray_xp = pixel_ray(k, xp, y);
            const float3 ray_xm = pixel_ray(k, xm, y);
            const float3 ray_yp = pixel_ray(k, x, y + h);
            const float3 ray_ym = pixel_ray(k, x, y - h);
            const float3 tx = make_float3(
                s.neighbor_e[0] * ray_xp.x - s.neighbor_e[1] * ray_xm.x,
                s.neighbor_e[0] * ray_xp.y - s.neighbor_e[1] * ray_xm.y,
                s.neighbor_e[0] * ray_xp.z - s.neighbor_e[1] * ray_xm.z);
            const float3 ty = make_float3(
                s.neighbor_e[2] * ray_yp.x - s.neighbor_e[3] * ray_ym.x,
                s.neighbor_e[2] * ray_yp.y - s.neighbor_e[3] * ray_ym.y,
                s.neighbor_e[2] * ray_yp.z - s.neighbor_e[3] * ray_ym.z);

            const float3 n_raw = make_float3(
                tx.y * ty.z - tx.z * ty.y,
                tx.z * ty.x - tx.x * ty.z,
                tx.x * ty.y - tx.y * ty.x);
            const float nraw_norm_sq = n_raw.x * n_raw.x + n_raw.y * n_raw.y + n_raw.z * n_raw.z;
            const float tx_norm_sq = tx.x * tx.x + tx.y * tx.y + tx.z * tx.z;
            const float ty_norm_sq = ty.x * ty.x + ty.y * ty.y + ty.z * ty.z;
            if (!isfinite(nraw_norm_sq) || nraw_norm_sq < kMinCrossNormSq ||
                nraw_norm_sq < kMinCrossSinSq * tx_norm_sq * ty_norm_sq) {
                return s;
            }

            // Camera-facing orientation, detached like the rasterizer's own flip.
            const float3 ray_c = pixel_ray(k, x, y);
            if (!isfinite(ray_c.x) || !isfinite(ray_c.y) || !isfinite(ray_c.z)) {
                return s;
            }
            const float ray_len_sq = ray_c.x * ray_c.x + ray_c.y * ray_c.y + ray_c.z * ray_c.z;
            float depth_w = 1.0f;
            if (k.robust_surface && k.depth_ref > 0.0f) {
                // Compact C^1-smooth Euclidean-range horizon evaluated over the full 5-point
                // stencil so far un-triangulated horizon pixels emit exact zero gradient (preventing
                // Adam scale-invariance from amplifying tiny non-zero weights into giant billboards)
                // with zero neighbor-crossing discontinuity.
                const auto ray_len = [](const float3 r) {
                    return sqrtf(r.x * r.x + r.y * r.y + r.z * r.z);
                };
                float r_max = e_c * sqrtf(ray_len_sq);
                r_max = fmaxf(r_max, s.neighbor_e[0] * ray_len(ray_xp));
                r_max = fmaxf(r_max, s.neighbor_e[1] * ray_len(ray_xm));
                r_max = fmaxf(r_max, s.neighbor_e[2] * ray_len(ray_yp));
                r_max = fmaxf(r_max, s.neighbor_e[3] * ray_len(ray_ym));
                if (!isfinite(r_max)) {
                    return s;
                }
                const float u = fminf(r_max / k.depth_ref, 1.0f);
                const float one_minus = 1.0f - u * u;
                depth_w = one_minus * one_minus;
            }
            const float facing = n_raw.x * ray_c.x + n_raw.y * ray_c.y + n_raw.z * ray_c.z;
            const float sign = facing > 0.0f ? -1.0f : 1.0f;

            const float nraw_norm = sqrtf(nraw_norm_sq);
            const float nd_rcp = sign / nraw_norm;
            s.nd = make_float3(n_raw.x * nd_rcp, n_raw.y * nd_rcp, n_raw.z * nd_rcp);
            s.sign = sign;
            s.nraw_norm = nraw_norm;
            s.tx = tx;
            s.ty = ty;
            float geom_w = 1.0f;
            if (k.robust_surface) {
                // Exact unsigned 3D point-to-plane residual (identically 0 on any flat plane at
                // any tilt, non-canceling on saddles/corners) combined with Fisher incidence-angle
                // weight |n_d . ray_hat|^2 so depth discontinuities and extreme grazing views never
                // corrupt clean surface normals.
                const float3 p_c = make_float3(e_c * ray_c.x, e_c * ray_c.y, e_c * ray_c.z);
                const float d_xp = fabsf((s.neighbor_e[0] * ray_xp.x - p_c.x) * s.nd.x +
                                         (s.neighbor_e[0] * ray_xp.y - p_c.y) * s.nd.y +
                                         (s.neighbor_e[0] * ray_xp.z - p_c.z) * s.nd.z);
                const float d_xm = fabsf((s.neighbor_e[1] * ray_xm.x - p_c.x) * s.nd.x +
                                         (s.neighbor_e[1] * ray_xm.y - p_c.y) * s.nd.y +
                                         (s.neighbor_e[1] * ray_xm.z - p_c.z) * s.nd.z);
                const float d_yp = fabsf((s.neighbor_e[2] * ray_yp.x - p_c.x) * s.nd.x +
                                         (s.neighbor_e[2] * ray_yp.y - p_c.y) * s.nd.y +
                                         (s.neighbor_e[2] * ray_yp.z - p_c.z) * s.nd.z);
                const float d_ym = fabsf((s.neighbor_e[3] * ray_ym.x - p_c.x) * s.nd.x +
                                         (s.neighbor_e[3] * ray_ym.y - p_c.y) * s.nd.y +
                                         (s.neighbor_e[3] * ray_ym.z - p_c.z) * s.nd.z);
                const float plane_err = 0.25f * (d_xp + d_xm + d_yp + d_ym);
                const float patch_span = sqrtf(sqrtf(fmaxf(tx_norm_sq * ty_norm_sq, 0.0f)));
                float planarity_w = 0.0f;
                if (patch_span > 0.0f) {
                    const float rel_curv = plane_err / (0.15f * patch_span);
                    planarity_w = isfinite(rel_curv) ? (1.0f / (1.0f + rel_curv * rel_curv)) : 0.0f;
                }
                const float inc_cos_sq = (ray_len_sq > 0.0f && nraw_norm_sq > 0.0f)
                                             ? ((facing * facing) / (nraw_norm_sq * ray_len_sq))
                                             : 0.0f;
                geom_w = planarity_w * fminf(fmaxf(inc_cos_sq, 0.0f), 1.0f) * depth_w;
            }
            s.raw_alpha = a_c;
            s.alpha = a_c * geom_w;
            s.active = true;
            return s;
        }

        struct ConsistencySample {
            bool active;
            float alpha;
            float raw_alpha;
            float cos;
            float sign;
            float nraw_norm;
            float nr_norm;
            float3 nd;
            float3 nr_hat;
            float3 tx;
            float3 ty;
            float neighbor_e[4];
            float neighbor_alpha[4];
        };

        template <bool Weighted>
        __device__ ConsistencySample load_sample(
            const float* __restrict__ rendered_normal,
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const float* __restrict__ pixel_weight,
            const Intrinsics k,
            const int x,
            const int y,
            const int width,
            const int height,
            const size_t num_pixels) {
            ConsistencySample s = {};
            const DepthNormalSample d = load_depth_normal_sample<Weighted>(
                depth_accum, alpha_map, pixel_weight, k, x, y, width, height, num_pixels);
            if (!d.active) {
                return s;
            }
            const size_t idx = static_cast<size_t>(y) * width + x;
            const float nx = rendered_normal[idx];
            const float ny = rendered_normal[num_pixels + idx];
            const float nz = rendered_normal[2 * num_pixels + idx];
            if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
                return s;
            }
            const float nr_norm = sqrtf(nx * nx + ny * ny + nz * nz);
            if (nr_norm < kNormalLossMinRenderNorm) {
                return s;
            }

            const float nr_rcp = 1.0f / nr_norm;
            s.nr_hat = make_float3(nx * nr_rcp, ny * nr_rcp, nz * nr_rcp);
            s.cos = d.nd.x * s.nr_hat.x + d.nd.y * s.nr_hat.y + d.nd.z * s.nr_hat.z;
            s.active = true;
            s.alpha = d.alpha;
            s.raw_alpha = d.raw_alpha;
            s.sign = d.sign;
            s.nraw_norm = d.nraw_norm;
            s.nr_norm = nr_norm;
            s.nd = d.nd;
            s.tx = d.tx;
            s.ty = d.ty;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s.neighbor_e[i] = d.neighbor_e[i];
                s.neighbor_alpha[i] = d.neighbor_alpha[i];
            }
            return s;
        }

        template <typename Sample>
        __device__ __forceinline__ void depth_normal_tangent_grads(
            const Sample& s,
            const float3 target_hat,
            const float cos,
            const float g_w,
            float3& g_tx,
            float3& g_ty) {
            // d(1 - cos)/dn_raw = -sign * (target_hat - cos * n_d) / |n_raw|
            const float nraw_scale = -g_w * s.sign / s.nraw_norm;
            const float3 g_raw = make_float3(
                nraw_scale * (target_hat.x - cos * s.nd.x),
                nraw_scale * (target_hat.y - cos * s.nd.y),
                nraw_scale * (target_hat.z - cos * s.nd.z));

            // n_raw = tx x ty: grad_tx = ty x g_raw, grad_ty = g_raw x tx
            g_tx = make_float3(
                s.ty.y * g_raw.z - s.ty.z * g_raw.y,
                s.ty.z * g_raw.x - s.ty.x * g_raw.z,
                s.ty.x * g_raw.y - s.ty.y * g_raw.x);
            g_ty = make_float3(
                g_raw.y * s.tx.z - g_raw.z * s.tx.y,
                g_raw.z * s.tx.x - g_raw.x * s.tx.z,
                g_raw.x * s.tx.y - g_raw.y * s.tx.x);
        }

        // Sequential block reductions share warp_reduce's static shared buffer;
        // the leading __syncthreads keeps consecutive reductions from racing.
        template <int N>
        __device__ void reduce_and_store(
            double (&vals)[N],
            double* __restrict__ out,
            const int num_blocks) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                __syncthreads();
                const double reduced = lfs::core::warp_ops::block_reduce_sum(vals[i]);
                if (threadIdx.x == 0) {
                    out[i * num_blocks + blockIdx.x] = reduced;
                }
            }
        }

        template <int N>
        __device__ void reduce_block_partials(
            const double* __restrict__ block_partials,
            double (&sums)[N],
            const int num_blocks) {
            for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
#pragma unroll
                for (int k = 0; k < N; ++k) {
                    sums[k] += block_partials[k * num_blocks + i];
                }
            }
#pragma unroll
            for (int k = 0; k < N; ++k) {
                __syncthreads();
                sums[k] = lfs::core::warp_ops::block_reduce_sum(sums[k]);
            }
        }

        template <bool Weighted>
        __global__ void consistency_stats_kernel(
            const float* __restrict__ rendered_normal,
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const float* __restrict__ pixel_weight,
            double* __restrict__ block_partials,
            const Intrinsics k,
            const int width,
            const int height,
            const int num_blocks) {

            const size_t num_pixels = static_cast<size_t>(width) * height;
            double sums[kStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const ConsistencySample s = load_sample<Weighted>(
                    rendered_normal, depth_accum, alpha_map, pixel_weight, k, x, y, width, height, num_pixels);
                if (!s.active) {
                    continue;
                }
                const float aw = effective_alpha<Weighted>(s.alpha, pixel_weight, idx);
                const float raw_aw = effective_alpha<Weighted>(s.raw_alpha, pixel_weight, idx);
                if (raw_aw == 0.0f) {
                    continue;
                }
                sums[0] += aw;
                sums[1] += 1.0;
                sums[2] += static_cast<double>(aw) * s.cos;
                sums[3] += raw_aw;
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void consistency_finalize_stats_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float weight,
            const bool use_raw_norm) {

            double sums[kStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const double sum_alpha = sums[0];
            const double count = sums[1];
            const double norm_alpha = use_raw_norm ? sums[3] : sum_alpha;
            const bool valid = count >= kNormalConsistencyMinValidCount &&
                               norm_alpha >= kNormalConsistencyMinValidWeight;
            const float inv_norm = valid ? static_cast<float>(weight / fmax(norm_alpha, 1.0)) : 0.0f;

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kSumAlpha] = static_cast<float>(sum_alpha);
            finals[slots::kCount] = static_cast<float>(count);
            finals[slots::kMeanCos] = sum_alpha > 0.0 ? static_cast<float>(sums[2] / sum_alpha) : 0.0f;
            finals[slots::kInvNorm] = inv_norm;
            if (loss_out != nullptr) {
                loss_out[0] = valid ? inv_norm * static_cast<float>(sum_alpha - sums[2]) : 0.0f;
            }
        }

        // Zero-atomic 2D tile gather: each pixel receives g_tx from (x-1,y)/(x+1,y) and
        // g_ty from (x,y-1)/(x,y+1) via shared memory, then dots once with ray(x,y).
        template <bool Weighted>
        __global__ void consistency_grad_tile_kernel(
            const float* __restrict__ rendered_normal,
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const float* __restrict__ pixel_weight,
            float* __restrict__ grad_normal,
            float* __restrict__ grad_depth_accum,
            float* __restrict__ grad_alpha,
            const float* __restrict__ finals,
            const Intrinsics k,
            const int width,
            const int height,
            const float depth_grad_scale) {

            const float inv_norm = finals[slots::kInvNorm];
            if (inv_norm == 0.0f) {
                return;
            }
            const size_t num_pixels = static_cast<size_t>(width) * height;
            __shared__ float3 s_gtx[18][18];
            __shared__ float3 s_gty[18][18];

            const int tx = static_cast<int>(threadIdx.x);
            const int ty = static_cast<int>(threadIdx.y);
            const int bx = static_cast<int>(blockIdx.x) * 16;
            const int by = static_cast<int>(blockIdx.y) * 16;

            const bool need_depth_grad =
                (depth_grad_scale > 0.0f) && (grad_depth_accum != nullptr || grad_alpha != nullptr);
            const int h = k.stride > 1 ? k.stride : 1;
            const auto eval_cell = [&](const int cx_raw, const int cy, const bool write_render_grad,
                                       float3& out_gtx, float3& out_gty) {
                out_gtx = make_float3(0.0f, 0.0f, 0.0f);
                out_gty = make_float3(0.0f, 0.0f, 0.0f);
                if (cy < h || cy >= height - h)
                    return;
                int cx = cx_raw;
                if (k.wrap) {
                    if (cx < 0 || cx >= width)
                        cx = ((cx % width) + width) % width;
                } else if (cx < h || cx >= width - h) {
                    return;
                }
                const ConsistencySample s = load_sample<Weighted>(
                    rendered_normal, depth_accum, alpha_map, pixel_weight, k, cx, cy, width, height, num_pixels);
                if (!s.active)
                    return;
                const size_t idx = static_cast<size_t>(cy) * width + cx;
                const float aw = effective_alpha<Weighted>(s.alpha, pixel_weight, idx);
                if (aw == 0.0f)
                    return;
                const float g_w = inv_norm * aw;
                if (write_render_grad && grad_normal != nullptr) {
                    const float nr_scale = -g_w / s.nr_norm;
                    grad_normal[idx] += nr_scale * (s.nd.x - s.cos * s.nr_hat.x);
                    grad_normal[num_pixels + idx] += nr_scale * (s.nd.y - s.cos * s.nr_hat.y);
                    grad_normal[2 * num_pixels + idx] += nr_scale * (s.nd.z - s.cos * s.nr_hat.z);
                }
                if (need_depth_grad) {
                    depth_normal_tangent_grads(s, s.nr_hat, s.cos, g_w * depth_grad_scale, out_gtx, out_gty);
                    if (h > 1 && write_render_grad) {
                        const int xp = k.wrap ? (cx + h) % width : (cx + h);
                        const int xm = k.wrap ? (cx + width - h) % width : (cx - h);
                        const size_t n_idx[4] = {
                            static_cast<size_t>(cy) * width + static_cast<size_t>(xp),
                            static_cast<size_t>(cy) * width + static_cast<size_t>(xm),
                            static_cast<size_t>(cy + h) * width + static_cast<size_t>(cx),
                            static_cast<size_t>(cy - h) * width + static_cast<size_t>(cx)};
                        const float3 n_ray[4] = {
                            pixel_ray(k, xp, cy),
                            pixel_ray(k, xm, cy),
                            pixel_ray(k, cx, cy + h),
                            pixel_ray(k, cx, cy - h)};
                        const float3 n_gt[4] = {out_gtx, out_gtx, out_gty, out_gty};
                        const float n_sign[4] = {1.0f, -1.0f, 1.0f, -1.0f};
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float g_e = n_sign[i] * (n_gt[i].x * n_ray[i].x +
                                                           n_gt[i].y * n_ray[i].y +
                                                           n_gt[i].z * n_ray[i].z);
                            if (g_e == 0.0f)
                                continue;
                            const float inv_a = 1.0f / s.neighbor_alpha[i];
                            if (grad_depth_accum != nullptr) {
                                atomicAdd(grad_depth_accum + n_idx[i], g_e * inv_a);
                            }
                            if (grad_alpha != nullptr) {
                                atomicAdd(grad_alpha + n_idx[i], -g_e * s.neighbor_e[i] * inv_a);
                            }
                        }
                    }
                }
            };

            const int px = bx + tx;
            const int py = by + ty;
            const bool inside = (px < width && py < height);
            if (inside || (need_depth_grad && h == 1 && k.wrap && px == width && py < height)) {
                eval_cell(px, py, inside, s_gtx[ty + 1][tx + 1], s_gty[ty + 1][tx + 1]);
            } else if (need_depth_grad && h == 1) {
                s_gtx[ty + 1][tx + 1] = make_float3(0.0f, 0.0f, 0.0f);
                s_gty[ty + 1][tx + 1] = make_float3(0.0f, 0.0f, 0.0f);
            }
            if (!need_depth_grad || h > 1) {
                return;
            }

            const int tid = ty * 16 + tx;
            if (tid < 64) {
                int sx = 0, sy = 0, cx = 0, cy = 0;
                if (tid < 16) {
                    sx = tid + 1;
                    sy = 0;
                    cx = bx + tid;
                    cy = by - 1;
                } else if (tid < 32) {
                    const int i = tid - 16;
                    sx = i + 1;
                    sy = 17;
                    cx = bx + i;
                    cy = by + 16;
                } else if (tid < 48) {
                    const int i = tid - 32;
                    sx = 0;
                    sy = i + 1;
                    cx = bx - 1;
                    cy = by + i;
                } else {
                    const int i = tid - 48;
                    sx = 17;
                    sy = i + 1;
                    cx = bx + 16;
                    cy = by + i;
                }
                eval_cell(cx, cy, false, s_gtx[sy][sx], s_gty[sy][sx]);
            }
            __syncthreads();

            if (!inside)
                return;
            const int sx = tx + 1;
            const int sy = ty + 1;
            const float3 g_vec = make_float3(
                s_gtx[sy][sx - 1].x - s_gtx[sy][sx + 1].x + s_gty[sy - 1][sx].x - s_gty[sy + 1][sx].x,
                s_gtx[sy][sx - 1].y - s_gtx[sy][sx + 1].y + s_gty[sy - 1][sx].y - s_gty[sy + 1][sx].y,
                s_gtx[sy][sx - 1].z - s_gtx[sy][sx + 1].z + s_gty[sy - 1][sx].z - s_gty[sy + 1][sx].z);
            if (g_vec.x == 0.0f && g_vec.y == 0.0f && g_vec.z == 0.0f)
                return;

            const size_t idx = static_cast<size_t>(py) * width + px;
            float e_c, a_c;
            if (!expected_depth_at(depth_accum, alpha_map, idx, e_c, a_c))
                return;
            const float3 ray_c = pixel_ray(k, px, py);
            const float g_e = g_vec.x * ray_c.x + g_vec.y * ray_c.y + g_vec.z * ray_c.z;
            const float inv_a = 1.0f / a_c;
            if (grad_depth_accum != nullptr) {
                grad_depth_accum[idx] += g_e * inv_a;
            }
            if (grad_alpha != nullptr) {
                grad_alpha[idx] += -g_e * e_c * inv_a;
            }
        }

        __device__ __forceinline__ bool prior_normal_at(
            const float* __restrict__ prior_normal,
            const size_t idx,
            const size_t num_pixels,
            float3& prior_hat) {
            const float nx = prior_normal[idx];
            const float ny = prior_normal[num_pixels + idx];
            const float nz = prior_normal[2 * num_pixels + idx];
            if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
                return false;
            }
            const float norm = sqrtf(nx * nx + ny * ny + nz * nz);
            if (norm < kNormalLossMinPriorNorm) {
                return false;
            }
            const float inv_norm = 1.0f / norm;
            prior_hat = make_float3(nx * inv_norm, ny * inv_norm, nz * inv_norm);
            return true;
        }

        template <bool Weighted, bool HasConfidence>
        __global__ void prior_depth_stats_kernel(
            const float* __restrict__ prior_normal,
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            double* __restrict__ block_partials,
            const Intrinsics k,
            const int width,
            const int height,
            const int num_blocks) {

            const size_t num_pixels = static_cast<size_t>(width) * height;
            double sums[kStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const DepthNormalSample s = load_depth_normal_sample<Weighted>(
                    depth_accum, alpha_map, pixel_weight, k, x, y, width, height, num_pixels);
                float3 prior_hat;
                if (!s.active || !prior_normal_at(prior_normal, idx, num_pixels, prior_hat)) {
                    continue;
                }
                const float aw = effective_alpha<Weighted>(s.alpha, pixel_weight, idx);
                if (aw == 0.0f) {
                    continue;
                }
                float conf = 1.0f;
                if constexpr (HasConfidence) {
                    const float c = confidence[idx];
                    if (!isfinite(c) || c <= 0.0f) {
                        continue;
                    }
                    conf = c;
                }
                const float wa = aw * conf;
                const float conf2_a = aw * conf * conf;
                const float cos = s.nd.x * prior_hat.x + s.nd.y * prior_hat.y + s.nd.z * prior_hat.z;
                sums[0] += wa;
                sums[1] += 1.0;
                sums[2] += static_cast<double>(wa) * cos;
                sums[3] += conf2_a;
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void prior_depth_finalize_stats_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float weight) {

            double sums[kStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const double sum_alpha = sums[0];
            const double count = sums[1];
            const double c_eff = (sum_alpha > 0.0) ? fmin(sums[3] / sum_alpha, 1.0) : 0.0;
            const double n_eff = (c_eff > 1.0e-12) ? (sum_alpha / c_eff) : 0.0;
            const bool valid = count >= kNormalConsistencyMinValidCount &&
                               n_eff >= kNormalConsistencyMinValidWeight &&
                               sum_alpha > 0.0;
            const float inv_norm = valid ? static_cast<float>(weight / fmax(n_eff, 1.0)) : 0.0f;

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kSumAlpha] = static_cast<float>(sum_alpha);
            finals[slots::kCount] = static_cast<float>(count);
            finals[slots::kMeanCos] = sum_alpha > 0.0 ? static_cast<float>(sums[2] / sum_alpha) : 0.0f;
            finals[slots::kInvNorm] = inv_norm;
            if (loss_out != nullptr) {
                loss_out[0] = valid ? inv_norm * static_cast<float>(sum_alpha - sums[2]) : 0.0f;
            }
        }

        template <bool Weighted, bool HasConfidence>
        __global__ void prior_depth_grad_tile_kernel(
            const float* __restrict__ prior_normal,
            const float* __restrict__ depth_accum,
            const float* __restrict__ alpha_map,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ confidence,
            float* __restrict__ grad_depth_accum,
            float* __restrict__ grad_alpha,
            const float* __restrict__ finals,
            const Intrinsics k,
            const int width,
            const int height) {

            const float inv_norm = finals[slots::kInvNorm];
            if (inv_norm == 0.0f) {
                return;
            }
            const size_t num_pixels = static_cast<size_t>(width) * height;
            __shared__ float3 s_gtx[18][18];
            __shared__ float3 s_gty[18][18];

            const int tx = static_cast<int>(threadIdx.x);
            const int ty = static_cast<int>(threadIdx.y);
            const int bx = static_cast<int>(blockIdx.x) * 16;
            const int by = static_cast<int>(blockIdx.y) * 16;

            const auto eval_cell = [&](const int cx_raw, const int cy,
                                       float3& out_gtx, float3& out_gty) {
                out_gtx = make_float3(0.0f, 0.0f, 0.0f);
                out_gty = make_float3(0.0f, 0.0f, 0.0f);
                if (cy <= 0 || cy >= height - 1)
                    return;
                int cx = cx_raw;
                if (k.wrap) {
                    if (cx < 0 || cx >= width)
                        cx = ((cx % width) + width) % width;
                } else if (cx <= 0 || cx >= width - 1) {
                    return;
                }
                const DepthNormalSample s = load_depth_normal_sample<Weighted>(
                    depth_accum, alpha_map, pixel_weight, k, cx, cy, width, height, num_pixels);
                float3 prior_hat;
                const size_t idx = static_cast<size_t>(cy) * width + cx;
                if (!s.active || !prior_normal_at(prior_normal, idx, num_pixels, prior_hat))
                    return;
                const float aw = effective_alpha<Weighted>(s.alpha, pixel_weight, idx);
                if (aw == 0.0f)
                    return;
                float conf = 1.0f;
                if constexpr (HasConfidence) {
                    const float c = confidence[idx];
                    if (!isfinite(c) || c <= 0.0f)
                        return;
                    conf = c;
                }
                const float cos = s.nd.x * prior_hat.x + s.nd.y * prior_hat.y + s.nd.z * prior_hat.z;
                const float g_w = inv_norm * (aw * conf);
                depth_normal_tangent_grads(s, prior_hat, cos, g_w, out_gtx, out_gty);
            };

            const int px = bx + tx;
            const int py = by + ty;
            const bool inside = (px < width && py < height);
            if (inside || (k.wrap && px == width && py < height)) {
                eval_cell(px, py, s_gtx[ty + 1][tx + 1], s_gty[ty + 1][tx + 1]);
            } else {
                s_gtx[ty + 1][tx + 1] = make_float3(0.0f, 0.0f, 0.0f);
                s_gty[ty + 1][tx + 1] = make_float3(0.0f, 0.0f, 0.0f);
            }

            const int tid = ty * 16 + tx;
            if (tid < 64) {
                int sx = 0, sy = 0, cx = 0, cy = 0;
                if (tid < 16) {
                    sx = tid + 1;
                    sy = 0;
                    cx = bx + tid;
                    cy = by - 1;
                } else if (tid < 32) {
                    const int i = tid - 16;
                    sx = i + 1;
                    sy = 17;
                    cx = bx + i;
                    cy = by + 16;
                } else if (tid < 48) {
                    const int i = tid - 32;
                    sx = 0;
                    sy = i + 1;
                    cx = bx - 1;
                    cy = by + i;
                } else {
                    const int i = tid - 48;
                    sx = 17;
                    sy = i + 1;
                    cx = bx + 16;
                    cy = by + i;
                }
                eval_cell(cx, cy, s_gtx[sy][sx], s_gty[sy][sx]);
            }
            __syncthreads();

            if (!inside)
                return;
            const int sx = tx + 1;
            const int sy = ty + 1;
            const float3 g_vec = make_float3(
                s_gtx[sy][sx - 1].x - s_gtx[sy][sx + 1].x + s_gty[sy - 1][sx].x - s_gty[sy + 1][sx].x,
                s_gtx[sy][sx - 1].y - s_gtx[sy][sx + 1].y + s_gty[sy - 1][sx].y - s_gty[sy + 1][sx].y,
                s_gtx[sy][sx - 1].z - s_gtx[sy][sx + 1].z + s_gty[sy - 1][sx].z - s_gty[sy + 1][sx].z);
            if (g_vec.x == 0.0f && g_vec.y == 0.0f && g_vec.z == 0.0f)
                return;

            const size_t idx = static_cast<size_t>(py) * width + px;
            float e_c, a_c;
            if (!expected_depth_at(depth_accum, alpha_map, idx, e_c, a_c))
                return;
            const float3 ray_c = pixel_ray(k, px, py);
            const float g_e = g_vec.x * ray_c.x + g_vec.y * ray_c.y + g_vec.z * ray_c.z;
            const float inv_a = 1.0f / a_c;
            grad_depth_accum[idx] += g_e * inv_a;
            if (grad_alpha != nullptr) {
                grad_alpha[idx] += -g_e * e_c * inv_a;
            }
        }
    } // namespace

    size_t normal_consistency_partial_count(const size_t num_pixels) {
        const size_t num_blocks = consistency_block_count(num_pixels);
        return static_cast<size_t>(slots::kSlotCount) +
               2 * static_cast<size_t>(kStatCount) * num_blocks;
    }

    namespace {
        template <bool Weighted>
        void launch_normal_consistency_loss_impl(
            const float* rendered_normal,
            const float* rendered_depth_accum,
            const float* rendered_alpha,
            float* grad_normal,
            float* grad_depth_accum,
            float* grad_alpha,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const float weight,
            const float* pixel_weight,
            const cudaStream_t stream,
            const float* camera_rays, bool wrap_horizontal,
            const int finite_diff_stride,
            const bool robust_surface_weighting,
            const float depth_grad_scale,
            const float depth_ref) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const int num_blocks = static_cast<int>(consistency_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);
            const int max_stride = std::max(1, (std::min(width, height) - 1) / 2);
            const int clamped_stride = std::clamp(finite_diff_stride, 1, max_stride);
            const float clamped_depth_ref = (std::isfinite(depth_ref) && depth_ref > 0.0f) ? depth_ref : 0.0f;
            const Intrinsics k{fx, fy, cx, cy, camera_rays, width, wrap_horizontal,
                               clamped_stride, robust_surface_weighting, clamped_depth_ref};

            consistency_stats_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_normal,
                rendered_depth_accum,
                rendered_alpha,
                pixel_weight,
                block_partials,
                k,
                width,
                height,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_consistency.stats");
            consistency_finalize_stats_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks,
                weight,
                robust_surface_weighting);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_consistency.finalize_stats");
            const dim3 tile_block(16, 16);
            const dim3 tile_grid((width + 15) / 16, (height + 15) / 16);
            consistency_grad_tile_kernel<Weighted><<<tile_grid, tile_block, 0, stream>>>(
                rendered_normal,
                rendered_depth_accum,
                rendered_alpha,
                pixel_weight,
                grad_normal,
                grad_depth_accum,
                grad_alpha,
                finals,
                k,
                width,
                height,
                depth_grad_scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_consistency.grad");
        }

        template <bool Weighted, bool HasConfidence>
        void launch_normal_prior_depth_loss_impl(
            const float* prior_normal,
            const float* rendered_depth_accum,
            const float* rendered_alpha,
            float* grad_depth_accum,
            float* grad_alpha,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const float weight,
            const float* pixel_weight,
            const float* confidence,
            const cudaStream_t stream,
            const float* camera_rays, bool wrap_horizontal) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const int num_blocks = static_cast<int>(consistency_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);
            const Intrinsics k{fx, fy, cx, cy, camera_rays, width, wrap_horizontal};

            prior_depth_stats_kernel<Weighted, HasConfidence><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                prior_normal,
                rendered_depth_accum,
                rendered_alpha,
                pixel_weight,
                confidence,
                block_partials,
                k,
                width,
                height,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_prior_depth.stats");
            prior_depth_finalize_stats_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks,
                weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_prior_depth.finalize_stats");
            const dim3 tile_block(16, 16);
            const dim3 tile_grid((width + 15) / 16, (height + 15) / 16);
            prior_depth_grad_tile_kernel<Weighted, HasConfidence><<<tile_grid, tile_block, 0, stream>>>(
                prior_normal,
                rendered_depth_accum,
                rendered_alpha,
                pixel_weight,
                confidence,
                grad_depth_accum,
                grad_alpha,
                finals,
                k,
                width,
                height);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_prior_depth.grad");
        }
    } // namespace

    void launch_normal_consistency_loss(
        const float* rendered_normal,
        const float* rendered_depth_accum,
        const float* rendered_alpha,
        float* grad_normal,
        float* grad_depth_accum,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float weight,
        cudaStream_t stream,
        const float* pixel_weight,
        const float* camera_rays, bool wrap_horizontal,
        const int finite_diff_stride,
        const bool robust_surface_weighting,
        const float depth_grad_scale,
        const float depth_ref) {
        stream = resolve_stream(stream);
        if (pixel_weight) {
            launch_normal_consistency_loss_impl<true>(
                rendered_normal, rendered_depth_accum, rendered_alpha,
                grad_normal, grad_depth_accum, grad_alpha, loss_out, partial_sums,
                width, height, fx, fy, cx, cy, weight, pixel_weight, stream, camera_rays, wrap_horizontal,
                finite_diff_stride, robust_surface_weighting, depth_grad_scale, depth_ref);
        } else {
            launch_normal_consistency_loss_impl<false>(
                rendered_normal, rendered_depth_accum, rendered_alpha,
                grad_normal, grad_depth_accum, grad_alpha, loss_out, partial_sums,
                width, height, fx, fy, cx, cy, weight, nullptr, stream, camera_rays, wrap_horizontal,
                finite_diff_stride, robust_surface_weighting, depth_grad_scale, depth_ref);
        }
    }

    void launch_normal_prior_depth_loss(
        const float* prior_normal,
        const float* rendered_depth_accum,
        const float* rendered_alpha,
        float* grad_depth_accum,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float weight,
        cudaStream_t stream,
        const float* pixel_weight,
        const float* camera_rays, bool wrap_horizontal,
        const float* confidence) {
        stream = resolve_stream(stream);
        if (pixel_weight && confidence) {
            launch_normal_prior_depth_loss_impl<true, true>(
                prior_normal, rendered_depth_accum, rendered_alpha,
                grad_depth_accum, grad_alpha, loss_out, partial_sums,
                width, height, fx, fy, cx, cy, weight, pixel_weight, confidence, stream, camera_rays, wrap_horizontal);
        } else if (pixel_weight) {
            launch_normal_prior_depth_loss_impl<true, false>(
                prior_normal, rendered_depth_accum, rendered_alpha,
                grad_depth_accum, grad_alpha, loss_out, partial_sums,
                width, height, fx, fy, cx, cy, weight, pixel_weight, nullptr, stream, camera_rays, wrap_horizontal);
        } else if (confidence) {
            launch_normal_prior_depth_loss_impl<false, true>(
                prior_normal, rendered_depth_accum, rendered_alpha,
                grad_depth_accum, grad_alpha, loss_out, partial_sums,
                width, height, fx, fy, cx, cy, weight, nullptr, confidence, stream, camera_rays, wrap_horizontal);
        } else {
            launch_normal_prior_depth_loss_impl<false, false>(
                prior_normal, rendered_depth_accum, rendered_alpha,
                grad_depth_accum, grad_alpha, loss_out, partial_sums,
                width, height, fx, fy, cx, cy, weight, nullptr, nullptr, stream, camera_rays, wrap_horizontal);
        }
    }

} // namespace lfs::training::kernels
