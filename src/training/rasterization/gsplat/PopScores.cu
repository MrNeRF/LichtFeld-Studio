/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../../kernels/kernel_stream.hpp"
#include "FromWorldRay.cuh"
#include "GeometryFeatures.h"
#include "PopScores.h"
#include "Utils.cuh"

namespace gsplat_lfs {
    namespace {
        constexpr uint32_t kPopBlockSide = 16u;
        constexpr uint32_t kPopThreads = kPopBlockSide * kPopBlockSide;
        constexpr uint32_t kPopWarps = kPopThreads / 32u;
        constexpr uint32_t kPopBatch = 64u;

        struct StagedPopGauss {
            float m00, m01, m02;
            float m10, m11, m12;
            float m20, m21, m22;
            float gro_x, gro_y, gro_z;
            float opacity;
            float max_gray_dist; // >= 0: normal-range fast path; -1: invalid; -2: extreme-scale fallback
            float c_r, c_g, c_b;
            int32_t g;
        };

        inline __device__ void stage_pop_gauss(
            const PopScoreInputs& p,
            const int32_t g,
            const vec3& ray_o,
            StagedPopGauss& out) {
            out.g = g;
            const vec3 xyz = reinterpret_cast<const vec3*>(p.means)[g];
            vec3 scale = activated_scale(reinterpret_cast<const vec3*>(p.scales)[g]);
            if (p.dilations != nullptr) {
                scale = dilated_scale(scale, p.dilations[g]);
            }
            const float opacity =
                activated_opacity(p.opacities[g]) * (p.compensations ? p.compensations[g] : 1.f);
            if (!(scale.x > 0.f) || !(scale.y > 0.f) || !(scale.z > 0.f) ||
                !(opacity >= 1.f / 255.f) || !isfinite(opacity)) {
                out.max_gray_dist = -1.f;
                return;
            }
            const float4 q4 = __ldg(reinterpret_cast<const float4*>(p.quats) + g);
            const mat3 R = quat_to_rotmat(vec4(q4.x, q4.y, q4.z, q4.w));
            const mat3 iscl_rot = inverse_scale_rotation(R, scale);
            const vec3 gro = iscl_rot * (ray_o - xyz);

            out.m00 = iscl_rot[0][0];
            out.m01 = iscl_rot[0][1];
            out.m02 = iscl_rot[0][2];
            out.m10 = iscl_rot[1][0];
            out.m11 = iscl_rot[1][1];
            out.m12 = iscl_rot[1][2];
            out.m20 = iscl_rot[2][0];
            out.m21 = iscl_rot[2][1];
            out.m22 = iscl_rot[2][2];
            out.gro_x = gro.x;
            out.gro_y = gro.y;
            out.gro_z = gro.z;
            out.opacity = opacity;

            constexpr float kNormalMinScale = 1e-7f;
            constexpr float kNormalMaxScale = 1e7f;
            const float max_abs_gro = fmaxf(fabsf(gro.x), fmaxf(fabsf(gro.y), fabsf(gro.z)));
            const bool normal_range =
                scale.x >= kNormalMinScale && scale.x <= kNormalMaxScale &&
                scale.y >= kNormalMinScale && scale.y <= kNormalMaxScale &&
                scale.z >= kNormalMinScale && scale.z <= kNormalMaxScale &&
                isfinite(max_abs_gro) && max_abs_gro <= kNormalMaxScale;
            out.max_gray_dist =
                normal_range ? (2.0f * __logf(opacity * 255.0f) + 1e-4f) : -2.0f;

            const float* const col = p.colors + static_cast<size_t>(g) * p.channels;
            out.c_r = col[0];
            out.c_g = col[1];
            out.c_b = col[2];
        }

        inline __device__ float eval_staged_pop_alpha(
            const StagedPopGauss& s,
            const vec3& ray_d) {
            if (s.max_gray_dist == -1.0f) {
                return 0.0f;
            }
            const vec3 grd_raw(
                s.m00 * ray_d.x + s.m10 * ray_d.y + s.m20 * ray_d.z,
                s.m01 * ray_d.x + s.m11 * ray_d.y + s.m21 * ray_d.z,
                s.m02 * ray_d.x + s.m12 * ray_d.y + s.m22 * ray_d.z);
            const vec3 gro(s.gro_x, s.gro_y, s.gro_z);

            float grayDist;
            if (s.max_gray_dist >= 0.0f) {
                if (!(glm::dot(grd_raw, gro) < 0.0f)) {
                    return 0.0f;
                }
                const float grd_sq = glm::dot(grd_raw, grd_raw);
                const vec3 c = glm::cross(grd_raw, gro);
                const float c_sq = glm::dot(c, c);
                if (!(c_sq <= s.max_gray_dist * grd_sq) || !(grd_sq > 0.0f)) {
                    return 0.0f;
                }
                grayDist = c_sq / grd_sq;
            } else {
                const vec3 grd = safe_normalize(grd_raw);
                if (!(glm::dot(grd, gro) < 0.0f)) {
                    return 0.0f;
                }
                const vec3 c = glm::cross(grd, gro);
                grayDist = glm::dot(c, c);
            }

            if (!(grayDist >= 0.0f) || !isfinite(grayDist)) {
                return 0.0f;
            }
            const float raw_alpha = s.opacity * __expf(-0.5f * grayDist);
            if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
                return 0.0f;
            }
            return fminf(0.999f, raw_alpha);
        }

        inline __device__ double warp_reduce_sum_f64(double v) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
            }
            return v;
        }

        // Tile-aligned 16x16 CTA kernel: stages each Gaussian once per 256 pixels in shared
        // memory, uses unnormalized 0-MUFU early-reject, and aggregates FP64 scores across the
        // CTA before issuing a single global atomicAdd per Gaussian per tile.
        template <bool kPerfect, bool kFullBlock>
        __global__ __launch_bounds__(kPopThreads, 4) void pop_scores_tiled_kernel(
            const PopScoreInputs p,
            double* __restrict__ scores,
            const float4* __restrict__ ray_d_band,
            const uint32_t y_begin,
            const uint32_t y_end) {
            const uint32_t tx = threadIdx.x;
            const uint32_t ty = threadIdx.y;
            const uint32_t tid = ty * blockDim.x + tx;
            const uint32_t n_threads = blockDim.x * blockDim.y;

            const uint32_t x0 = blockIdx.x * blockDim.x;
            const uint32_t y0 = y_begin + blockIdx.y * blockDim.y;
            const uint32_t tile_width = (p.width + p.tile_size - 1u) / p.tile_size;
            const uint32_t tile = (y0 / p.tile_size) * tile_width + (x0 / p.tile_size);
            if (p.tiles.end != UINT32_MAX && (tile < p.tiles.begin || tile >= p.tiles.end)) {
                return;
            }

            const int begin = p.offsets[tile];
            const int end = p.offsets[tile + 1u];
            if (begin >= end) {
                return;
            }

            __shared__ GlobalShutterPose s_pose;
            __shared__ StagedPopGauss s_batch[kPopBatch];
            __shared__ double s_warp_score[kPopWarps][kPopBatch];
            __shared__ int s_max_stop;

            if (tid == 0u) {
                init_global_shutter_pose(s_pose, p.viewmat, p.K);
                s_max_stop = begin;
            }
            __syncthreads();

            const uint32_t x = x0 + tx;
            const uint32_t y = y0 + ty;
            const size_t pixels = static_cast<size_t>(p.width) * p.height;
            const size_t pix = static_cast<size_t>(y) * p.width + x;
            bool valid_pix = (x < p.width && y < y_end);

            const vec3 ray_o = s_pose.origin();
            vec3 ray_d(0.f, 0.f, 1.f);
            if (valid_pix) {
                if constexpr (kPerfect) {
                    const CameraRay camera_ray =
                        perfect_pinhole_camera_ray(s_pose, float(x) + 0.5f, float(y) + 0.5f);
                    valid_pix = camera_ray.valid_flag;
                    if (valid_pix) {
                        ray_d = s_pose.to_world(camera_ray.ray_dir);
                    }
                } else if (p.camera_rays_oct != nullptr) {
                    const CameraRay camera_ray = decode_camera_ray_oct(p.camera_rays_oct[pix]);
                    valid_pix = camera_ray.valid_flag;
                    if (valid_pix) {
                        ray_d = s_pose.to_world(camera_ray.ray_dir);
                    }
                } else {
                    const size_t band_idx = static_cast<size_t>(y - y_begin) * p.width + x;
                    const float4 d = ray_d_band[band_idx];
                    valid_pix = (d.w != 0.f);
                    if (valid_pix) {
                        ray_d = vec3(d.x, d.y, d.z);
                    }
                }
            }

            // Forward pass: replay exact exclusive cutoff T_next <= 1e-4f.
            float T = 1.f;
            int stop = valid_pix ? end : begin;
            bool active = valid_pix;

            for (int batch_start = begin; batch_start < end; batch_start += static_cast<int>(kPopBatch)) {
                if (!__syncthreads_or(active)) {
                    break;
                }
                const int batch_len = min(static_cast<int>(kPopBatch), end - batch_start);
                for (int t = static_cast<int>(tid); t < batch_len; t += static_cast<int>(n_threads)) {
                    stage_pop_gauss(p, p.ids[batch_start + t], ray_o, s_batch[t]);
                }
                __syncthreads();

                if (active) {
                    for (int j = 0; j < batch_len; ++j) {
                        const float a = eval_staged_pop_alpha(s_batch[j], ray_d);
                        if (a < 1.f / 255.f) {
                            continue;
                        }
                        const float next = T * (1.f - a);
                        if (next <= 1.e-4f) {
                            stop = batch_start + j;
                            active = false;
                            break;
                        }
                        T = next;
                    }
                }
                __syncthreads();
            }

            // Track maximum stop across the CTA so the backward pass skips trailing batches.
            if (valid_pix && stop > begin) {
                atomicMax(&s_max_stop, stop);
            }
            __syncthreads();
            const int max_stop = s_max_stop;
            if (max_stop <= begin) {
                return;
            }

            double behind0 = 0.0, behind1 = 0.0, behind2 = 0.0;
            if (valid_pix) {
                if (p.background_image != nullptr) {
                    behind0 = p.background_image[pix];
                    behind1 = p.background_image[pixels + pix];
                    behind2 = p.background_image[2u * pixels + pix];
                } else if (p.background != nullptr) {
                    behind0 = p.background[0];
                    behind1 = p.background[1];
                    behind2 = p.background[2];
                }
            }
            double transmittance = static_cast<double>(T);

            const uint32_t lane = tid & 31u;
            const uint32_t warp_id = tid >> 5u;

            // Backward pass: walk from the last active batch back to begin.
            const int num_active_batches =
                (max_stop - begin + static_cast<int>(kPopBatch) - 1) / static_cast<int>(kPopBatch);
            for (int b = num_active_batches - 1; b >= 0; --b) {
                const int batch_start = begin + b * static_cast<int>(kPopBatch);
                const int batch_len = min(static_cast<int>(kPopBatch), max_stop - batch_start);
                for (int t = static_cast<int>(tid); t < batch_len; t += static_cast<int>(n_threads)) {
                    stage_pop_gauss(p, p.ids[batch_start + t], ray_o, s_batch[t]);
                }
                __syncthreads();

                for (int j = batch_len - 1; j >= 0; --j) {
                    double score_lane = 0.0;
                    const int idx = batch_start + j;
                    if (valid_pix && idx < stop) {
                        const StagedPopGauss& sg = s_batch[j];
                        const float a = eval_staged_pop_alpha(sg, ray_d);
                        if (a >= 1.f / 255.f) {
                            const double a_d = static_cast<double>(a);
                            const double one_m_a = static_cast<double>(1.f - a);
                            transmittance /= one_m_a;
                            const double ta = transmittance * a_d;
                            const double c0 = static_cast<double>(sg.c_r);
                            const double c1 = static_cast<double>(sg.c_g);
                            const double c2 = static_cast<double>(sg.c_b);
                            const double d0 = ta * (c0 - behind0);
                            const double d1 = ta * (c1 - behind1);
                            const double d2 = ta * (c2 - behind2);
                            score_lane = d0 * d0 + d1 * d1 + d2 * d2;
                            behind0 = a_d * c0 + one_m_a * behind0;
                            behind1 = a_d * c1 + one_m_a * behind1;
                            behind2 = a_d * c2 + one_m_a * behind2;
                        }
                    }

                    if constexpr (kFullBlock) {
                        const double w_sum = warp_reduce_sum_f64(score_lane);
                        if (lane == 0u) {
                            s_warp_score[warp_id][j] = w_sum;
                        }
                    } else if (score_lane != 0.0) {
                        atomicAdd(scores + s_batch[j].g, score_lane);
                    }
                }

                if constexpr (kFullBlock) {
                    __syncthreads();
                    if (tid < static_cast<uint32_t>(batch_len)) {
                        double total = 0.0;
#pragma unroll
                        for (uint32_t w = 0u; w < kPopWarps; ++w) {
                            total += s_warp_score[w][tid];
                        }
                        if (total != 0.0) {
                            atomicAdd(scores + s_batch[tid].g, total);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } // namespace

    void launch_pop_scores(Workspace& saved, const PopScoreInputs& p, double* scores, cudaStream_t stream) {
        stream = lfs::resolve_stream(stream);
        const uint64_t pixels = static_cast<uint64_t>(p.width) * p.height;
        if (pixels == 0 || p.tile_size == 0u)
            return;

        const bool perfect_pinhole =
            is_perfect_pinhole_launch(p.camera_model, p.radial, p.tangential, p.thin_prism);
        const bool full_block = (p.tile_size >= kPopBlockSide && (p.tile_size % kPopBlockSide) == 0u);
        const uint32_t block_side = full_block ? kPopBlockSide : p.tile_size;
        const dim3 threads(block_side, block_side);

        auto launch_band = [&](const float4* ray_d_band, const uint32_t y_begin, const uint32_t y_end) {
            const dim3 grid(
                (p.width + block_side - 1u) / block_side,
                (y_end - y_begin + block_side - 1u) / block_side);
            if (perfect_pinhole) {
                if (full_block) {
                    pop_scores_tiled_kernel<true, true><<<grid, threads, 0, stream>>>(
                        p, scores, ray_d_band, y_begin, y_end);
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pop_scores");
                } else {
                    pop_scores_tiled_kernel<true, false><<<grid, threads, 0, stream>>>(
                        p, scores, ray_d_band, y_begin, y_end);
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pop_scores");
                }
            } else {
                if (full_block) {
                    pop_scores_tiled_kernel<false, true><<<grid, threads, 0, stream>>>(
                        p, scores, ray_d_band, y_begin, y_end);
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pop_scores");
                } else {
                    pop_scores_tiled_kernel<false, false><<<grid, threads, 0, stream>>>(
                        p, scores, ray_d_band, y_begin, y_end);
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.pop_scores");
                }
            }
        };

        if (perfect_pinhole || p.camera_rays_oct != nullptr) {
            launch_band(nullptr, 0u, p.height);
            return;
        }

        const uint32_t tile_width = (p.width + p.tile_size - 1u) / p.tile_size;
        const RayBandPlan plan = plan_ray_bands(p.width, p.height, block_side, false);
        auto* const ray_d = static_cast<float4*>(ensure_gsplat_ray_workspace(saved, plan.bytes, stream));
        for (uint32_t y_begin = 0; y_begin < p.height; y_begin += plan.rows) {
            const uint32_t y_end = min(y_begin + plan.rows, static_cast<uint32_t>(p.height));
            if (!tile_range_touches_rows(p.tiles, tile_width, p.tile_size, y_begin, y_end))
                continue;
            launch_precompute_world_rays_band(p.viewmat, nullptr, p.K, p.camera_model, ShutterType::GLOBAL,
                                              p.radial, p.tangential, p.thin_prism, p.width, p.height,
                                              p.tile_size, y_begin, y_end, nullptr, ray_d, nullptr,
                                              stream, p.tiles);
            launch_band(ray_d, y_begin, y_end);
        }
    }
} // namespace gsplat_lfs
