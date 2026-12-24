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
        lfs::core::Tensor haar_p[2];
        lfs::core::Tensor haar_t[2];
        lfs::core::Tensor haar_m[2];
        lfs::core::Tensor haar_gll;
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

    // Pure-math 2-octave orthogonal 2D Haar (LH/HL/HH) 3x3 RMS detail-energy loss on luminance.
    // Exact zero gradient on constant regions (e.g. saturated white sky); preserves thin edges/wires.
    LFS_CUDA_API lfs::core::Tensor haar_detail_loss_gradient(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor& pixel_weight,
        lfs::core::Tensor& gradient,
        float weight,
        GradientResidualWorkspace& workspace,
        const lfs::core::Tensor& measure = {});

    // Pure-math 5x5 local luminance contrast-deficit boost for MRNF densification error map.
    LFS_CUDA_API void add_contrast_deficit_error_map(
        const lfs::core::Tensor& image,
        const lfs::core::Tensor& target,
        const lfs::core::Tensor* valid_mask,
        lfs::core::Tensor& error_map,
        float boost_weight);

} // namespace lfs::training::kernels
