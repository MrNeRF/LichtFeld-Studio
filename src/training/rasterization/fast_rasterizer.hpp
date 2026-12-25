/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "lens_domain.hpp"
#include "lfs/training/ops/raster.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <functional>

namespace lfs::training {

    // The loss terms and per-splat rows one training step binds to FastRasterOps::backward. A field is only set where
    // the backend has the FastRasterOps flag of the BackwardAdam field it goes to.
    struct FastGSFusedExtraGradients {
        float scale_reg_weight = 0.0f;
        bool scale_reg_log = false;
        float scale_reg_normalizer = 1.0f;
        float erank_reg_weight = 0.0f;
        float dc_reg_weight = 0.0f;
        float sh_rest_reg_weight = 0.0f;
        bool sh_rest_band_weighted = false;
        float vis_opacity_entropy_reg_weight = 0.0f;
        float flatten_reg_weight = 0.0f;
        float opacity_reg_weight = 0.0f;
        // Fades out splats in front of open sky the background already shows. The tile offset, and the alpha of the
        // render, are the caller's.
        lfs::gpu_ops::SkyNullspace sky;
        // Depth, LiDAR and sky opacity terms along each pixel's ray.
        lfs::gpu_ops::DepthCoherence coherence;
        lfs::core::Tensor splat_zones;
        lfs::core::Tensor rendered_count;
        // Optional [N] peak blend weight row.
        lfs::core::Tensor blend_peak;
        bool reg_rendered_only = false;
        // Route depth & normal gradients through primitive values only (fog-safe: zero alpha/opacity/conic haze).
        bool value_only_geometry_grad = false;
        // Optional persistent device scalars (caller zeros each step). Accumulated in
        // preprocess_backward so loss-only reg kernels can be skipped on the FastGS path.
        lfs::core::Tensor scale_reg_loss;
        lfs::core::Tensor opacity_reg_loss;
        lfs::core::Tensor erank_reg_loss;
        lfs::core::Tensor sh_rest_reg_loss;
        lfs::core::Tensor dc_reg_loss;
        // Optional edge guidance folded into the main blend backward. The map
        // is a median-normalized row-major float32 [H,W], and the destination
        // is a zeroed float32 [N] per-view scratch vector.
        lfs::core::Tensor edge_weight_map;
        lfs::core::Tensor edge_scores;
        // Optional camera gradient, set together (zeroed by the backward): dL/d(w2c) float32 [4*4], rows 0-2, and
        // dL/d(camera position) float32 [3], the two taken as independent inputs.
        lfs::core::Tensor grad_w2c;
        lfs::core::Tensor grad_cam_position;
        std::function<void(const lfs::core::Tensor& rows, bool fused_mrnf_applied)> on_visible_rows;
        // Optional MRNF step-stat fold and mean noise fused into the sparse backward.
        lfs::gpu_ops::MrnfFold fold;
        lfs::gpu_ops::MrnfNoise noise;
        // Optional post-Adam elongation/thickness/scale clamp fused after scaling updates.
        lfs::gpu_ops::ShapeClamp clamp;
    };

    // MRNF per-step work the strategy hands to the sparse FastGS backward. Prepared
    // before the backward without touching strategy state; committed only when the
    // backward took the sparse path that consumed it.
    struct FastGSFusedMrnfHooks {
        lfs::gpu_ops::MrnfFold fold;
        lfs::gpu_ops::MrnfNoise noise;
        double next_blend_peak_scale = 1.0;
        bool fold_prepared = false;
        bool noise_prepared = false;
    };

    // SteadySplats color variance against each pixel's expected splat color, which the
    // backward derives from the context's forward image: that image must still hold the
    // raw render, so callers must not clamp or correct it in place before the backward.
    struct FastGSColorVarianceLoss {
        lfs::core::Tensor loss; // Optional caller-zeroed GPU float32 scalar.
        float weight = 0.0f;
        // Optional GPU Float32 [H, W] pixel weights, such as the crop box ROI. The loss
        // then takes their weighted mean over the pixels, like the photometric loss.
        lfs::core::Tensor pixel_weight;
    };

    // The backward's bindings: the optimizer's groups and scalars with this step's loss terms.
    // BackwardAdam refers to the tensors of `extra`, which must outlive it.
    [[nodiscard]] lfs::gpu_ops::BackwardAdam fast_backward_adam(const lfs::gpu_ops::BackwardAdam& prepared,
                                                                FastGSFusedExtraGradients& extra,
                                                                const FastGSColorVarianceLoss& color_variance = {});

} // namespace lfs::training
