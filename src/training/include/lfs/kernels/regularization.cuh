/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    /**
     * @brief Compute the non-planar s_min / s_mid wafer thickness floor.
     *
     * - Disabled (0.0) when max_elongation_ratio <= 1 or when a global (non-planarity-gated)
     *   max_flatness_ratio upper cap is active (which would conflict with a lower floor).
     * - Planarity-gated LiDAR runs pin the floor to clamp(max_flatness_ratio, 0, 0.5) (0.08),
     *   decoupled from max_elongation_ratio.
     * - Un-gated SfM runs use the gentle non-degenerate floor 1 / (2.5 * max_elongation_ratio)
     *   (0.016 at the SfM default R = 25.0).
     */
    [[nodiscard]] inline float nonplanar_min_thickness_ratio(
        const float max_elongation_ratio,
        const float max_flatness_ratio,
        const bool planarity_gated_flatness) {
        if (!std::isfinite(max_elongation_ratio) || !(max_elongation_ratio > 1.0f)) {
            return 0.0f;
        }
        if (!planarity_gated_flatness &&
            std::isfinite(max_flatness_ratio) && max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f) {
            return 0.0f;
        }
        if (planarity_gated_flatness &&
            std::isfinite(max_flatness_ratio) && max_flatness_ratio > 0.0f && max_flatness_ratio < 1.0f) {
            return std::clamp(max_flatness_ratio, 0.0f, 0.5f);
        }
        constexpr float kWaferRatioMultiplier = 2.5f;
        return std::clamp(1.0f / (kWaferRatioMultiplier * max_elongation_ratio), 0.0f, 0.5f);
    }

    /**
     * @brief Fused scale regularization: loss = weight * mean(exp(scaling_raw))
     *
     * Computes loss and gradients in a single pass using warp-level reductions.
     *
     * @param params Input parameters (scaling_raw) [N*3]
     * @param param_grads Output gradients (accumulated) [N*3]
     * @param loss_out Device buffer for scalar loss (1 element)
     * @param temp_buffer Temporary buffer for partial sums (min(1024, (n+255)/256) elements)
     * @param n Number of elements
     * @param weight Regularization weight
     * @param stream CUDA stream
     */
    void launch_fused_scale_regularization(
        const float* params,
        float* param_grads,
        float* loss_out,
        float* temp_buffer,
        size_t n,
        float weight,
        cudaStream_t stream = nullptr);

    /**
     * @brief Fused opacity regularization: loss = weight * mean(sigmoid(opacity_raw))
     *
     * Computes loss and gradients in a single pass using warp-level reductions.
     *
     * @param params Input parameters (opacity_raw) [N]
     * @param param_grads Output gradients (accumulated) [N]
     * @param loss_out Device buffer for scalar loss (1 element)
     * @param temp_buffer Temporary buffer for partial sums (min(1024, (n+255)/256) elements)
     * @param n Number of elements
     * @param weight Regularization weight
     * @param stream CUDA stream
     */
    void launch_fused_opacity_regularization(
        const float* params,
        float* param_grads,
        float* loss_out,
        float* temp_buffer,
        size_t n,
        float weight,
        cudaStream_t stream = nullptr);

    /**
     * @brief Enforce upper cap on s_max / s_mid elongation ratio and optional lower floor
     *        on s_min / s_mid thickness ratio for non-planar splats on log-scales.
     *
     * - Elongation cap (active when max_elongation_ratio > 1.0): shrinks ONLY the longest
     *   log-scale axis s_max <= s_mid + log(max_elongation_ratio) without inflating s_mid
     *   or s_min, and clamps outward Adam first moment (m[max_ax] = max(m[max_ax], 0)).
     * - Non-planar thickness floor (active when min_thickness_ratio in (0, 1)): raises ONLY
     *   the shortest log-scale axis s_min >= s_mid + log(min_thickness_ratio) for rows NOT
     *   marked in flat_skip_mask (skipping planar LiDAR surfels), and clamps outward Adam
     *   first moment (m[min_ax] = min(m[min_ax], 0)).
     *
     * No-op if neither bound is active or n == 0.
     */
    void launch_enforce_elongation_scales(
        float* scaling_raw,
        const bool* frozen_mask,
        size_t frozen_size,
        const bool* deleted_mask,
        size_t deleted_size,
        size_t n,
        float max_elongation_ratio,
        uint8_t* adam_scaling_packed = nullptr,
        float* adam_scaling_bounds = nullptr,
        float* adam_scaling_exp_avg_fp32 = nullptr,
        cudaStream_t stream = nullptr,
        const bool* skip_mask = nullptr,
        size_t skip_size = 0,
        float min_thickness_ratio = 0.0f,
        const bool* flat_skip_mask = nullptr,
        size_t flat_skip_size = 0);

} // namespace lfs::training::kernels
