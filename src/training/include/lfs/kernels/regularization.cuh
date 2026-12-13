/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include <cuda_runtime.h>

namespace lfs::training::kernels {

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
     * @brief Enforce upper cap on s_max / s_mid elongation ratio on log-scales.
     *
     * Shrinks ONLY the longest log-scale axis s_max <= s_mid + log(max_elongation_ratio)
     * without ever inflating s_mid or s_min. When a row is clamped, also clamps outward
     * Adam first moment (m[max_ax] = max(m[max_ax], 0)) in either 16-bit joint packed
     * moments or legacy FP32 exp_avg so momentum stops pushing into the cap.
     *
     * No-op if max_elongation_ratio <= 1.0 or non-finite or n == 0.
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
        size_t skip_size = 0);

} // namespace lfs::training::kernels
