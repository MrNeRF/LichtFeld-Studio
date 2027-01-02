/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda/radix_sort.cuh"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "lfs/training/signed_evidence.cuh"
#include "mrnf_kernels.hpp"
#include <algorithm>
#include <cfloat>
#include <cuda_runtime.h>

namespace lfs::training::mrnf_strategy {

    namespace {

        // Exponent applied to each view's per-splat error sum before it enters the window, so a large
        // footprint cannot outweigh a high error per pixel.
        constexpr float REFINE_ERROR_COMPRESS_VIEW_POWER = 0.2f;

        struct NeedReduceStats {
            double active_sum;
            uint32_t active_count;
            uint32_t pos_count;
        };

        __device__ __forceinline__ float fold_need_eval_row(
            const float e,
            const float error_scale,
            const float error_max,
            const float power,
            const size_t i,
            const SubsurfaceBurialGrowthArgs& burial) {
            if (!(e > 0.0f))
                return 0.0f;
            const float x = fminf(e / error_scale, error_max);
            float w = powf(x, power);
            const bool have_means = burial.means != nullptr;
            const bool have_scales = burial.log_scales != nullptr;
            const float largest = have_scales
                                      ? fmaxf(fmaxf(burial.log_scales[i * 3u + 0u], burial.log_scales[i * 3u + 1u]),
                                              burial.log_scales[i * 3u + 2u])
                                      : -1e30f;
            const bool is_giant = have_scales && isfinite(burial.giant_log_size_floor) &&
                                  (largest >= burial.giant_log_size_floor);
            float clearance_pen = 0.0f;
            if (burial.camera_clearance.spheres != nullptr && burial.camera_clearance.num_spheres > 0 && have_means) {
                clearance_pen = eval_camera_clearance_penetration(
                    burial.camera_clearance,
                    burial.means[i * 3u + 0u], burial.means[i * 3u + 1u], burial.means[i * 3u + 2u],
                    have_scales ? burial.log_scales + 3 * i : nullptr,
                    burial.rotations ? burial.rotations + 4 * i : nullptr);
            }
            bool positive_support = false;
            bool coherent_positive_support = false;
            if (burial.signed_evidence != nullptr) {
                const auto ev = signed_evidence::evaluate(
                    burial.signed_evidence + i * static_cast<size_t>(signed_evidence::kStateStride));
                positive_support = signed_evidence::has_strong_positive_consensus(ev) ||
                                   (ev.signed_ratio > 0.10f && ev.n_eff >= 1.5f);
                coherent_positive_support = signed_evidence::has_strong_positive_consensus(ev) ||
                                            (ev.pos_observers >= 2 && ev.n_eff >= 1.5f &&
                                             ev.signed_ratio > 0.55f && ev.coherence > 0.40f);
                if (clearance_pen > 0.0f && ((burial.rotations && clearance_pen > 0.15f) ||
                                             !signed_evidence::has_strong_positive_consensus(ev))) {
                    if (clearance_pen > 0.35f) {
                        return 0.0f;
                    }
                    const float keep = 1.0f - clearance_pen;
                    w *= keep * keep;
                }
                // SERV-inspired moderation (Juan Rafael Salas Molina, https://juanrafaelsalas.github.io/serv/):
                // prevent splats with conflicting or negative multi-view opacity gradients from hijacking
                // cubic NEED growth budget anywhere in the scene.
                if (signed_evidence::is_multiview_carved(ev) || signed_evidence::is_multiview_conflicted(ev)) {
                    w = fminf(w, x);
                }
            } else if (clearance_pen > 0.0f) {
                if (clearance_pen > 0.35f)
                    return 0.0f;
                const float keep = 1.0f - clearance_pen;
                w *= keep * keep;
            }
            // Prevent actively occluded oversized volumetric clouds from hijacking NEED growth,
            // using the exact same mip-safe, window-visible, positive-support-aware predicate as decay.
            if (is_oversized_occluded_cloud(
                    i, burial.cloud_filter, burial.means, burial.log_scales, burial.raw_opacities,
                    burial.giant_log_size_floor, coherent_positive_support)) {
                return 0.0f;
            }
            if (!positive_support && burial.env.grid != nullptr && have_means && have_scales &&
                burial.raw_opacities != nullptr && is_giant) {
                const float mx = burial.means[i * 3u + 0u];
                const float my = burial.means[i * 3u + 1u];
                const float mz = burial.means[i * 3u + 2u];
                if (isfinite(mx) && isfinite(my) && isfinite(mz)) {
                    const SupportEnvelopeParams& env = burial.env;
                    bool buried = is_buried_below_support_envelope(env, mx, my, mz) ||
                                  is_multi_observer_buried_below_support_envelope_dev(env, mx, my, mz);
                    if (!buried && burial.ray_depth_state != nullptr) {
                        const float* row = burial.ray_depth_state + i * 6u;
                        if (row[5] >= 0.0f && isfinite(row[0]) && isfinite(row[1]) && isfinite(row[2])) {
                            const float u_a = row[0] * env.e1_x + row[1] * env.e1_y + row[2] * env.e1_z;
                            const float v_a = row[0] * env.e2_x + row[1] * env.e2_y + row[2] * env.e2_z;
                            const float h_a = row[0] * env.n_x + row[1] * env.n_y + row[2] * env.n_z;
                            const float u_m = mx * env.e1_x + my * env.e1_y + mz * env.e1_z;
                            const float v_m = mx * env.e2_x + my * env.e2_y + mz * env.e2_z;
                            const float h_m = mx * env.n_x + my * env.n_y + mz * env.n_z;
                            buried =
                                eval_local_burial_dev(env, u_m, v_m, h_m, h_a, 0.0f) ||
                                eval_observer_ray_crossing_dda_dev(
                                    env, u_a, v_a, h_a, u_m, v_m, h_m,
                                    burial.ray_min_depth, burial.ray_min_plunge_tan);
                        }
                    }
                    if (buried) {
                        // Verified buried giants must not reproduce into subterranean cloud layers.
                        return 0.0f;
                    }
                }
            }
            return w;
        }

        __global__ void fold_need_reduce_stats_kernel(
            const float* __restrict__ error,
            const bool* __restrict__ free_mask,
            const size_t N,
            NeedReduceStats* __restrict__ stats) {
            double local_sum = 0.0;
            uint32_t local_active = 0u;
            uint32_t local_pos = 0u;
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
                const float e = error[i];
                const bool active = (free_mask == nullptr) || !free_mask[i];
                if (active) {
                    local_sum += static_cast<double>(e);
                    ++local_active;
                }
                if (e > 0.0f) {
                    ++local_pos;
                }
            }

            // Warp reduction
            for (int offset = 16; offset > 0; offset >>= 1) {
                local_sum += __shfl_down_sync(0xffffffffu, local_sum, offset);
                local_active += __shfl_down_sync(0xffffffffu, local_active, offset);
                local_pos += __shfl_down_sync(0xffffffffu, local_pos, offset);
            }

            __shared__ double sm_sum[8];
            __shared__ uint32_t sm_active[8];
            __shared__ uint32_t sm_pos[8];
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
            if (lane == 0) {
                sm_sum[warp] = local_sum;
                sm_active[warp] = local_active;
                sm_pos[warp] = local_pos;
            }
            __syncthreads();

            if (warp == 0) {
                double s = (lane < 8) ? sm_sum[lane] : 0.0;
                uint32_t a = (lane < 8) ? sm_active[lane] : 0u;
                uint32_t p = (lane < 8) ? sm_pos[lane] : 0u;
                for (int offset = 4; offset > 0; offset >>= 1) {
                    s += __shfl_down_sync(0xffffffffu, s, offset);
                    a += __shfl_down_sync(0xffffffffu, a, offset);
                    p += __shfl_down_sync(0xffffffffu, p, offset);
                }
                if (lane == 0) {
                    if (s != 0.0)
                        atomicAdd(&stats->active_sum, s);
                    if (a != 0u)
                        atomicAdd(&stats->active_count, a);
                    if (p != 0u)
                        atomicAdd(&stats->pos_count, p);
                }
            }
        }

        __global__ void fold_need_from_stats_kernel(
            float* __restrict__ error,
            const NeedReduceStats* __restrict__ stats,
            const float error_max,
            const float power,
            const size_t N,
            const SubsurfaceBurialGrowthArgs burial) {
            if (stats->pos_count == 0u)
                return;
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= N)
                return;
            const uint32_t denom = stats->active_count > 0u ? stats->active_count : 1u;
            const float error_scale =
                fmaxf(static_cast<float>(stats->active_sum / static_cast<double>(denom)), FLT_MIN);
            error[i] = fold_need_eval_row(error[i], error_scale, error_max, power, i, burial);
        }

    } // namespace

    // Bound the old sample count on observation only. An absent window
    // carries the estimate intact. A correct visible prediction votes zero.
    __global__ void update_opportunities(float* error, float* mass, float* views,
                                         float* window_error, const float* window_mass,
                                         const float* window_views, float history, size_t n) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        if (window_views[i] > 0.0f) {
            const float keep = history / fmaxf(history, views[i]);
            error[i] = keep * error[i] + window_error[i];
            mass[i] = keep * mass[i] + window_mass[i];
            views[i] = keep * views[i] + window_views[i];
        }
        window_error[i] = error[i] / fmaxf(1.0f, views[i]);
    }

    void launch_update_opportunities(float* error, float* mass, float* views,
                                     float* window_error, const float* window_mass,
                                     const float* window_views, float history, size_t n) {
        if (!n)
            return;
        const auto stream = lfs::core::getCurrentCUDAStream();
        update_opportunities<<<(n + 255) / 256, 256, 0, stream>>>(
            error, mass, views, window_error, window_mass, window_views, history, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.mrnf.update_opportunities");
    }

    __global__ void fold_need_kernel(float* __restrict__ error, const float error_scale, const float error_max,
                                     const float power, const size_t N, const SubsurfaceBurialGrowthArgs burial) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        error[i] = fold_need_eval_row(error[i], error_scale, error_max, power, i, burial);
    }

    void launch_fold_need(float* error_inout, const float error_scale, const float error_max, const float power,
                          const size_t N, void* stream, const SubsurfaceBurialGrowthArgs* burial) {
        if (N == 0)
            return;
        LFS_ASSERT_MSG(error_scale > 0.0f, "need error scale must be positive");
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        const SubsurfaceBurialGrowthArgs bg = burial ? *burial : SubsurfaceBurialGrowthArgs{};
        fold_need_kernel<<<blocks, threads, 0, s>>>(error_inout, error_scale, error_max, power, N, bg);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_need");
    }

    void launch_fold_need_gpu_stats(
        float* error_inout,
        const bool* free_mask,
        const float error_max,
        const float power,
        const size_t N,
        void* stream,
        const SubsurfaceBurialGrowthArgs* burial) {
        if (N == 0 || error_inout == nullptr)
            return;
        cudaStream_t s = resolve_stream(stream);
        NeedReduceStats* d_stats = nullptr;
        LFS_CUDA_CHECK(cudaMallocAsync(&d_stats, sizeof(NeedReduceStats), s));
        LFS_CUDA_CHECK(cudaMemsetAsync(d_stats, 0, sizeof(NeedReduceStats), s));

        constexpr int threads = 256;
        const int full_blocks = static_cast<int>((N + threads - 1) / threads);
        const int reduce_blocks = std::min(full_blocks, 1024);
        fold_need_reduce_stats_kernel<<<reduce_blocks, threads, 0, s>>>(
            error_inout, free_mask, N, d_stats);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_need_reduce_stats");

        const SubsurfaceBurialGrowthArgs bg = burial ? *burial : SubsurfaceBurialGrowthArgs{};
        fold_need_from_stats_kernel<<<full_blocks, threads, 0, s>>>(
            error_inout, d_stats, error_max, power, N, bg);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_need_from_stats");
        LFS_CUDA_CHECK(cudaFreeAsync(d_stats, s));
    }

    __global__ void __launch_bounds__(256, 6) fold_step_stats_sparse_kernel(
        const uint32_t* __restrict__ visible_indices,
        const size_t n_visible,
        float* __restrict__ refine_weight,
        float* __restrict__ densification_info,
        float* __restrict__ coverage_views,
        const bool* __restrict__ frozen_mask,
        const size_t frozen_n,
        float* __restrict__ step_peak,
        float* __restrict__ peak,
        float* __restrict__ renders,
        const float inv_peak_scale,
        const size_t N) {
        const size_t k = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (k >= n_visible)
            return;
        const uint32_t prim = visible_indices[k];
        if (prim >= N)
            return;

        const bool frozen = (frozen_mask != nullptr && prim < frozen_n && frozen_mask[prim]);
        if (densification_info != nullptr && refine_weight != nullptr) {
            const float coverage = densification_info[prim];
            const float error = densification_info[N + prim];
            if (coverage != 0.0f)
                densification_info[prim] = 0.0f;
            if (error != 0.0f)
                densification_info[N + prim] = 0.0f;
            if (coverage_views != nullptr && coverage > 0.0f)
                coverage_views[prim] += 1.0f;
            if (error > 0.0f) {
                const float s = powf(error, REFINE_ERROR_COMPRESS_VIEW_POWER);
                if (!frozen)
                    refine_weight[prim] += s;
                if (s > 0.0f)
                    densification_info[3 * N + prim] += 1.0f;
            }
            if (frozen) {
                refine_weight[prim] = 0.0f;
                densification_info[2 * N + prim] = 0.0f;
            } else if (coverage != 0.0f) {
                densification_info[2 * N + prim] += coverage;
            }
        }
        if (step_peak != nullptr && peak != nullptr && renders != nullptr) {
            const float step = step_peak[prim];
            if (step != 0.0f) {
                step_peak[prim] = 0.0f;
                if (step > 0.0f) {
                    renders[prim] += 1.0f;
                    const float scaled_step = step * inv_peak_scale;
                    if (scaled_step > peak[prim])
                        peak[prim] = scaled_step;
                }
            }
        }
    }

    void launch_fold_step_stats_sparse(
        const uint32_t* visible_indices,
        const size_t n_visible,
        float* refine_weight,
        float* densification_info,
        float* coverage_views,
        const bool* frozen_mask,
        const size_t frozen_n,
        float* step_peak,
        float* peak,
        float* renders,
        const float inv_peak_scale,
        const size_t N,
        void* stream) {
        if (N == 0 || n_visible == 0 || visible_indices == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((n_visible + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fold_step_stats_sparse_kernel<<<blocks, threads, 0, s>>>(
            visible_indices, n_visible, refine_weight, densification_info, coverage_views,
            frozen_mask, frozen_n, step_peak, peak, renders, inv_peak_scale, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_step_stats_sparse");
    }

    __global__ void __launch_bounds__(256, 6) fold_step_stats_dense_kernel(
        float* __restrict__ refine_weight,
        float* __restrict__ densification_info,
        float* __restrict__ coverage_views,
        const bool* __restrict__ frozen_mask,
        const size_t frozen_n,
        float* __restrict__ step_peak,
        float* __restrict__ peak,
        float* __restrict__ renders,
        const float inv_peak_scale,
        const size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        const bool frozen = (frozen_mask != nullptr && idx < frozen_n && frozen_mask[idx]);
        if (densification_info != nullptr && refine_weight != nullptr) {
            const float coverage = densification_info[idx];
            const float error = densification_info[N + idx];
            if (coverage != 0.0f) {
                densification_info[idx] = 0.0f;
                if (coverage_views != nullptr && coverage > 0.0f)
                    coverage_views[idx] += 1.0f;
            }
            if (error != 0.0f) {
                densification_info[N + idx] = 0.0f;
                if (error > 0.0f) {
                    const float s = powf(error, REFINE_ERROR_COMPRESS_VIEW_POWER);
                    if (!frozen)
                        refine_weight[idx] += s;
                    if (s > 0.0f)
                        densification_info[3 * N + idx] += 1.0f;
                }
            }
            if (frozen) {
                if (refine_weight[idx] != 0.0f)
                    refine_weight[idx] = 0.0f;
                if (densification_info[2 * N + idx] != 0.0f)
                    densification_info[2 * N + idx] = 0.0f;
            } else if (coverage != 0.0f) {
                densification_info[2 * N + idx] += coverage;
            }
        }
        if (step_peak != nullptr && peak != nullptr && renders != nullptr) {
            const float step = step_peak[idx];
            if (step != 0.0f) {
                step_peak[idx] = 0.0f;
                if (step > 0.0f) {
                    renders[idx] += 1.0f;
                    const float scaled_step = step * inv_peak_scale;
                    if (scaled_step > peak[idx])
                        peak[idx] = scaled_step;
                }
            }
        }
    }

    void launch_fold_step_stats_dense(
        float* refine_weight,
        float* densification_info,
        float* coverage_views,
        const bool* frozen_mask,
        const size_t frozen_n,
        float* step_peak,
        float* peak,
        float* renders,
        const float inv_peak_scale,
        const size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fold_step_stats_dense_kernel<<<blocks, threads, 0, s>>>(
            refine_weight, densification_info, coverage_views,
            frozen_mask, frozen_n, step_peak, peak, renders, inv_peak_scale, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_step_stats_dense");
    }

    __global__ void __launch_bounds__(256, 6) normalize_accumulate_and_zero_edge_scores_kernel(
        float* __restrict__ edge_view_scores,
        float* __restrict__ edge_score_sum,
        const bool* __restrict__ frozen_mask,
        const size_t frozen_n,
        const float denom,
        const size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float v = edge_view_scores[idx];
        if (v == 0.0f)
            return;
        edge_view_scores[idx] = 0.0f;
        if (denom > 0.0f && !isnan(v) &&
            !(frozen_mask != nullptr && idx < frozen_n && frozen_mask[idx])) {
            edge_score_sum[idx] += v / denom;
        }
    }

    void launch_normalize_accumulate_and_zero_edge_scores(
        float* edge_view_scores,
        float* edge_score_sum,
        const bool* frozen_mask,
        const size_t frozen_n,
        const float denom,
        const size_t N,
        void* stream) {
        if (N == 0 || edge_view_scores == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        normalize_accumulate_and_zero_edge_scores_kernel<<<blocks, threads, 0, s>>>(
            edge_view_scores, edge_score_sum, frozen_mask, frozen_n, denom, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.normalize_accumulate_and_zero_edge_scores");
    }

    __global__ void refine_error_view_mean_kernel(
        float* __restrict__ refine_weight,
        const float* __restrict__ densification_info,
        size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        refine_weight[idx] /= fmaxf(densification_info[3 * N + idx], 1.0f);
    }

    void launch_refine_error_view_mean(
        float* refine_weight,
        const float* densification_info,
        size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        refine_error_view_mean_kernel<<<blocks, threads, 0, s>>>(refine_weight, densification_info, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.error_view_mean");
    }

    size_t sort_int64_temp_bytes(const size_t count, const int end_bit) {
        if (count <= 1)
            return 0;
        const int clamped_end = std::clamp(end_bit, 1, 64);
        size_t temp_bytes = 0;
        LFS_CUDA_CHECK_MSG(
            lfs::core::cuda::DeviceRadixSort::SortKeys(
                nullptr, temp_bytes, static_cast<const int64_t*>(nullptr),
                static_cast<int64_t*>(nullptr), count, 0, clamped_end),
            "training.mrnf.sort_int64 temp query");
        return temp_bytes;
    }

    void launch_sort_int64(
        const int64_t* in,
        int64_t* out,
        const size_t count,
        void* temp_storage,
        size_t temp_bytes,
        void* stream,
        const int end_bit) {
        if (count == 0)
            return;
        cudaStream_t s = resolve_stream(stream);
        if (count == 1) {
            if (in != out) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemcpyAsync(out, in, sizeof(int64_t), cudaMemcpyDeviceToDevice, s),
                    "training.mrnf.sort_int64 single copy");
            }
            return;
        }
        const int clamped_end = std::clamp(end_bit, 1, 64);
        LFS_CUDA_CHECK_MSG(
            lfs::core::cuda::DeviceRadixSort::SortKeys(
                temp_storage, temp_bytes, in, out, count, 0, clamped_end, s),
            "training.mrnf.sort_int64");
    }

    __global__ void peak_salience_rank_kernel(
        float* __restrict__ ranked,
        const float* __restrict__ blend_peak,
        const float cov_alpha,
        const float peak_beta,
        const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float cov = fmaxf(ranked[i], 0.0f);
        float score = (cov_alpha == 1.0f) ? cov
                                          : (cov_alpha == 0.5f ? sqrtf(cov) : powf(cov + 1e-12f, cov_alpha));
        if (blend_peak != nullptr && peak_beta > 0.0f) {
            const float peak = fmaxf(blend_peak[i], 1e-6f);
            score *= (peak_beta == 1.0f ? peak : powf(peak, peak_beta));
        }
        ranked[i] = score;
    }

    void launch_peak_salience_rank(
        float* ranked_inout,
        const float* blend_peak,
        const float cov_alpha,
        const float peak_beta,
        const size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        peak_salience_rank_kernel<<<blocks, threads, 0, s>>>(
            ranked_inout, blend_peak, cov_alpha, peak_beta, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.peak_salience_rank");
    }

} // namespace lfs::training::mrnf_strategy
