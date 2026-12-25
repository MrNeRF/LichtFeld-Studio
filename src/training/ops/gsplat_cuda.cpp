/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/gsplat_cuda.hpp"
#include "rasterization/gsplat_rasterizer_cuda.hpp"
#include "rasterization/pop_scores_cuda.hpp"

namespace lfs::training {
    const lfs::gpu_ops::GsplatRasterOps& cuda_gsplat_ops() {
        static const lfs::gpu_ops::GsplatRasterOps ops{
            .create = gsplat_create,
            .forward = gsplat_forward,
            .backward = gsplat_backward,
            .release = gsplat_release,
            .record_vram = gsplat_record_vram,
            .release_caches = gsplat_release_caches,
            .pop_scores = gsplat_pop_scores,
            .surface_depth = true,
            .value_only_geometry_grad = true,
            .sh_color_gradient = true,
            .begin_loss_phase = gsplat_begin_loss_phase,
            .loss_phase_available_bytes = gsplat_loss_phase_available_bytes,
        };
        return ops;
    }
} // namespace lfs::training
