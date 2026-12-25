/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/structure_cuda.hpp"

namespace lfs::training {
    namespace {
        using namespace lfs::gpu_ops;
        using kernels::GradientResidualWorkspace;

        void photometric_weight(In structure, In base_weight, Out weight, const float gain, const bool valid_padding) {
            kernels::cuda_structure_photometric_weight(structure, base_weight, {}, weight, gain, valid_padding);
        }

        void measured_photometric_weight(In structure, In base_weight, In measure, Out weight, const float gain,
                                         const bool valid_padding) {
            kernels::cuda_structure_photometric_weight(structure, base_weight, measure, weight, gain, valid_padding);
        }

        Tensor gradient_residual(In image, In target, In pixel_weight, Out gradient, const float weight,
                                 GradientResidualWorkspace& workspace) {
            return kernels::cuda_gradient_residual(image, target, pixel_weight, {}, {}, &gradient, weight, workspace);
        }

        Tensor measured_gradient_residual(In image, In target, In pixel_weight, In measure, In extra_gradient,
                                          Out gradient, const float weight, GradientResidualWorkspace& workspace) {
            return kernels::cuda_gradient_residual(image, target, pixel_weight, measure, extra_gradient, &gradient,
                                                   weight, workspace);
        }

        Tensor gradient_residual_value(In image, In target, In pixel_weight, const float weight,
                                       GradientResidualWorkspace& workspace) {
            return kernels::cuda_gradient_residual(image, target, pixel_weight, {}, {}, nullptr, weight, workspace);
        }

        const StructureOps kCudaStructureOps{
            .ridge = kernels::cuda_ridge_structure_map,
            .photometric_weight = photometric_weight,
            .densification_weight = kernels::cuda_structure_densification_weight,
            .gradient_residual = gradient_residual,
            .measured_photometric_weight = measured_photometric_weight,
            .measured_gradient_residual = measured_gradient_residual,
            .gradient_residual_value = gradient_residual_value,
            .haar_detail = kernels::cuda_haar_detail_loss_gradient,
            .contrast_deficit = kernels::cuda_add_contrast_deficit_error_map,
        };
    } // namespace

    const gpu_ops::StructureOps& cuda_structure_ops() { return kCudaStructureOps; }
} // namespace lfs::training
