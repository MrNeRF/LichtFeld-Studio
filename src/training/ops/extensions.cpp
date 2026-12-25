/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/extensions.hpp"

#include <array>

namespace lfs::training {

    const TrainingOpExtensions& training_op_extensions(const core::GpuBackend backend) {
        static const std::array none{TrainingOpExtensions{.backend = core::GpuBackend::CUDA},
                                     TrainingOpExtensions{
                                         .backend = core::GpuBackend::Vulkan,
#if defined(LFS_TENSOR_VULKAN)
                                         .splat_shape = &vulkan_splat_shape_ops(),
#endif
                                     },
                                     TrainingOpExtensions{.backend = core::GpuBackend::Metal},
                                     TrainingOpExtensions{.backend = core::GpuBackend::HIP}};
        if (const auto* const cuda = cuda_training_op_extensions(); cuda && cuda->backend == backend)
            return *cuda;
        const auto index = static_cast<size_t>(backend);
        return index < none.size() ? none[index] : none[static_cast<size_t>(core::GpuBackend::Vulkan)];
    }

} // namespace lfs::training
