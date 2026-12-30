/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"

namespace lfs::training::kernels {

    inline constexpr int GRADIENT_LOSS_START_STEP = 2000;
    inline constexpr float GRADIENT_LOSS_EPSILON = 0.001f;

    struct LFS_CUDA_API GradientResidualWorkspace {
        lfs::core::Tensor partial;
        lfs::core::Tensor totals;
        lfs::core::Tensor loss;
        lfs::core::Tensor haar_loss;
        lfs::core::Tensor haar_p[3];
        lfs::core::Tensor haar_t[3];
        lfs::core::Tensor haar_m[3];
        lfs::core::Tensor haar_gll[2];
        void ensure_allocated();
    };

    LFS_CUDA_API lfs::core::Tensor gradient_residual_loss_gradient(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight,
        lfs::core::Tensor& gradient,
        float weight,
        GradientResidualWorkspace& workspace,
        const lfs::core::Tensor& measure = {},
        const lfs::core::Tensor& extra_grad_to_add = {});

    // Forward-only: the weighted residual loss without its gradient, for reporting it over
    // part of the image such as the crop box region.
    LFS_CUDA_API lfs::core::Tensor gradient_residual_loss(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight,
        float weight,
        GradientResidualWorkspace& workspace);

    // Pure-math multi-octave orthogonal 2D Haar (LH/HL/HH) luminance detail loss.
    // When signed_mix == 0, evaluates the 2-octave unsigned 3x3 RMS energy loss (exact zero gradient
    // on constant regions). When signed_mix in (0, 1], blends (1 - signed_mix) * RMS energy with
    // signed_mix * signed Charbonnier Haar coefficient matching across up to 3 octaves (1-8 px)
    // so flat blurry surfaces receive direct phase-locked edge gradients while preserving DC invariance.
    LFS_CUDA_API lfs::core::Tensor haar_detail_loss_gradient(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight,
        lfs::core::Tensor& gradient,
        float weight,
        GradientResidualWorkspace& workspace,
        const lfs::core::Tensor& measure = {},
        float signed_mix = 0.0f);

    // Pure-math 5x5 local luminance contrast-deficit boost for MRNF densification error map.
    LFS_CUDA_API void add_contrast_deficit_error_map(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor* valid_mask,
        lfs::core::Tensor& error_map,
        float boost_weight);

} // namespace lfs::training::kernels
