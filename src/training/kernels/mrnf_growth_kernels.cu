/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda/radix_sort.cuh"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "mrnf_kernels.hpp"
#include <cuda_runtime.h>

namespace lfs::training::mrnf_strategy {

    namespace {

        // Exponent applied to each view's per-splat error sum before it enters the window, so a large
        // footprint cannot outweigh a high error per pixel.
        constexpr float REFINE_ERROR_COMPRESS_VIEW_POWER = 0.2f;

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
        const float e = error[i];
        if (!(e > 0.0f)) {
            error[i] = 0.0f;
            return;
        }
        const float x = fminf(e / error_scale, error_max);
        float w = powf(x, power);
        if (burial.env.grid != nullptr && burial.means != nullptr && burial.log_scales != nullptr &&
            burial.raw_opacities != nullptr && burial.ray_depth_state != nullptr) {
            const float largest = fmaxf(
                fmaxf(burial.log_scales[i * 3u + 0u], burial.log_scales[i * 3u + 1u]),
                burial.log_scales[i * 3u + 2u]);
            if (largest >= burial.giant_log_size_floor) {
                const float* row = burial.ray_depth_state + i * 6u;
                if (row[5] >= 0.0f && isfinite(row[0]) && isfinite(row[1]) && isfinite(row[2])) {
                    const float mx = burial.means[i * 3u + 0u];
                    const float my = burial.means[i * 3u + 1u];
                    const float mz = burial.means[i * 3u + 2u];
                    if (isfinite(mx) && isfinite(my) && isfinite(mz)) {
                        const SupportEnvelopeParams& env = burial.env;
                        const float u_a = row[0] * env.e1_x + row[1] * env.e1_y + row[2] * env.e1_z;
                        const float v_a = row[0] * env.e2_x + row[1] * env.e2_y + row[2] * env.e2_z;
                        const float h_a = row[0] * env.n_x + row[1] * env.n_y + row[2] * env.n_z;
                        const float u_m = mx * env.e1_x + my * env.e1_y + mz * env.e1_z;
                        const float v_m = mx * env.e2_x + my * env.e2_y + mz * env.e2_z;
                        const float h_m = mx * env.n_x + my * env.n_y + mz * env.n_z;
                        const bool buried =
                            eval_local_burial_dev(env, u_m, v_m, h_m, h_a, 0.0f) ||
                            eval_observer_ray_crossing_dda_dev(
                                env, u_a, v_a, h_a, u_m, v_m, h_m,
                                burial.ray_min_depth, burial.ray_min_plunge_tan);
                        if (buried) {
                            const float op = 1.0f / (1.0f + expf(-burial.raw_opacities[i]));
                            w = (op < burial.faint_opacity_cutoff) ? 0.0f : fminf(w, x);
                        }
                    }
                }
            }
        }
        error[i] = w;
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

    __global__ void fold_densification_error_view_sum_and_zero_kernel(
        float* __restrict__ refine_weight,
        float* __restrict__ densification_info,
        size_t N,
        float* __restrict__ coverage_views) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        const float coverage = densification_info[idx];
        if (coverage_views != nullptr && coverage > 0.0f)
            coverage_views[idx] += 1.0f;
        const float error = densification_info[N + idx];
        const float s = error > 0.0f ? powf(error, REFINE_ERROR_COMPRESS_VIEW_POWER) : 0.0f;
        refine_weight[idx] += s;
        if (s > 0.0f)
            densification_info[3 * N + idx] += 1.0f;
        densification_info[2 * N + idx] += coverage;
        densification_info[idx] = 0.0f;
        densification_info[N + idx] = 0.0f;
    }

    void launch_fold_densification_error_view_sum_and_zero(
        float* refine_weight,
        float* densification_info,
        size_t N,
        float* coverage_views,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fold_densification_error_view_sum_and_zero_kernel<<<blocks, threads, 0, s>>>(
            refine_weight, densification_info, N, coverage_views);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_densification_error_view_sum_and_zero");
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

    size_t sort_int64_temp_bytes(const size_t count) {
        if (count <= 1)
            return 0;
        size_t temp_bytes = 0;
        LFS_CUDA_CHECK_MSG(
            lfs::core::cuda::DeviceRadixSort::SortKeys(
                nullptr, temp_bytes, static_cast<const int64_t*>(nullptr),
                static_cast<int64_t*>(nullptr), count),
            "training.mrnf.sort_int64 temp query");
        return temp_bytes;
    }

    void launch_sort_int64(
        const int64_t* in,
        int64_t* out,
        const size_t count,
        void* temp_storage,
        size_t temp_bytes,
        void* stream) {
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
        LFS_CUDA_CHECK_MSG(
            lfs::core::cuda::DeviceRadixSort::SortKeys(temp_storage, temp_bytes, in, out, count, 0, 64, s),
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
