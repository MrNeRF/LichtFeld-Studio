/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "lfs/training/ops/structure.hpp"
namespace lfs::training {
    const gpu_ops::StructureOps& cuda_structure_ops();
}
namespace lfs::training::kernels {
    void cuda_ridge_structure_map(const core::Tensor&, core::Tensor&, RidgeWorkspace&, const core::Tensor&, lfs::gpu_ops::MaskPhotoMode);
    // measure is an optional solid angle per pixel, as in StructureOps.
    void cuda_structure_photometric_weight(const core::Tensor& structure, const core::Tensor& base_weight,
                                           const core::Tensor& measure, core::Tensor& output, float gain,
                                           bool valid_padding);
    void cuda_structure_densification_weight(core::Tensor&, const core::Tensor&, float);
    // measure and extra_gradient are optional; a null gradient computes the loss only.
    core::Tensor cuda_gradient_residual(const core::Tensor& image, const core::Tensor& target,
                                        const core::Tensor& pixel_weight, const core::Tensor& measure,
                                        const core::Tensor& extra_gradient, core::Tensor* gradient, float weight,
                                        GradientResidualWorkspace& workspace);
    core::Tensor cuda_haar_detail_loss_gradient(const core::Tensor& image, const core::Tensor& target,
                                                const core::Tensor& pixel_weight, const core::Tensor& measure,
                                                core::Tensor& gradient, float weight,
                                                GradientResidualWorkspace& workspace);
    void cuda_add_contrast_deficit_error_map(const core::Tensor& image, const core::Tensor& target,
                                             const core::Tensor& valid_mask, core::Tensor& error_map, float boost_weight);
} // namespace lfs::training::kernels
