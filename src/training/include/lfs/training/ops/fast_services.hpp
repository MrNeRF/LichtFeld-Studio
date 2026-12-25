/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "lfs/training/ops/raster.hpp"
#include "optimizer/render_output.hpp"
#include "rasterization/lens_domain.hpp"

#include <optional>

namespace lfs::training {
    class AdamOptimizer;
    struct FastGSColorVarianceLoss;
    struct FastGSFusedExtraGradients;
    struct GsplatTemporalSample;
    struct TemporalRasterTensors;

    // The far plane of every FastGS render, world units.
    inline constexpr float kFastFarPlane = 1e10f;

    // What fast_render drew, for the terms that need its rays or its rows again.
    struct FastRenderFrame {
        core::NativeLens lens;
        RenderTile tile;
        lfs::gpu_ops::Intrinsics intrinsics; // of the whole image at its rendered size
        // The rows the render drew instead of the model's; empty without a temporal sample.
        core::Tensor posed_means, posed_rotations, posed_logits;
        const GsplatTemporalSample* temporal = nullptr; // the caller's
    };

    // Only options the backend has the FastRasterOps flag for may be set.
    struct FastRenderOptions {
        // Depth of the splat surface along each pixel's ray instead of the splat center.
        bool surface_depth = false;
        // Above 0, both: renders at this size with proportional intrinsics.
        int render_width = 0;
        int render_height = 0;
        // The backward of this render will run sky-nullspace regularization or edge scoring, so its helpers are
        // reserved here, where running out of memory can still be retried.
        bool reserve_sky_nullspace = false;
        bool reserve_edge_scores = false;
        // Draws the model's rows moved to the sample's time.
        const GsplatTemporalSample* temporal = nullptr;
        FastRenderFrame* frame = nullptr;
    };

    [[nodiscard]] lfs::Error fast_raster_error(const lfs::gpu_ops::RasterResult& result);

    // Packs the camera and model the trainer already holds and calls FastRasterOps::forward. Throws an lfs::Exception
    // that names the camera when its lens cannot be projected.
    lfs::gpu_ops::RasterResult fast_render(
        const lfs::gpu_ops::FastRasterOps& ops,
        lfs::gpu_ops::FastSaved& saved,
        lfs::core::Camera& camera,
        lfs::core::SplatData& model,
        lfs::core::Tensor& bg_color,
        int tile_x,
        int tile_y,
        int tile_width,
        int tile_height,
        bool mip_filter,
        const lfs::core::Tensor& bg_image,
        bool render_normal,
        bool render_depth,
        RenderOutput& output,
        float dilation_scale = 1.0f,
        bool update_screen_share = true,
        const FastRenderOptions& options = {});

    // The backward of one training render: the optimizer's fused step, or with defer_optimizer_step and for temporal
    // renders the raw gradients in get_grad(). Returns whether the groups take a fused step; the caller commits it with
    // commit_fastgs_fused_adam once the frame's instance count is resolved. temporal_gradient_scratch collects the
    // gradients of the posed rows over several views; without it they are chained back to the motion right away.
    [[nodiscard]] bool fast_train_backward(
        const lfs::gpu_ops::FastRasterOps& ops,
        lfs::gpu_ops::FastSaved& saved,
        const FastRenderFrame& frame,
        lfs::core::Camera& camera,
        const lfs::gpu_ops::RenderGradients& gradients,
        lfs::core::SplatData& model,
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& error_map,
        DensificationType densification_type,
        int iteration,
        FastGSFusedExtraGradients& extra,
        const FastGSColorVarianceLoss& color_variance,
        bool defer_optimizer_step = false,
        TemporalRasterTensors* temporal_gradient_scratch = nullptr);

    // Applies the closed-form lazy Adam updates that rows still owe as of the last committed step.
    // No-op when every row is settled.
    void fast_settle_lazy_adam(lfs::core::SplatData& model, AdamOptimizer& optimizer, float dc_reg_weight = 0.0f,
                               float sh_rest_reg_weight = 0.0f, bool sh_rest_band_weighted = false);

    void fast_camera_backward(const lfs::gpu_ops::FastRasterOps& ops, lfs::gpu_ops::FastSaved& frame,
                              const core::Tensor& image_gradient, const core::Tensor& normal_gradient,
                              core::Tensor& grad_w2c, core::Tensor& grad_position);

    // Forward, then release the frame. The returned image aliases the saved cache.
    RenderOutput fast_infer(
        const lfs::gpu_ops::FastRasterOps& ops,
        lfs::gpu_ops::FastSaved& saved,
        lfs::core::Camera& camera,
        lfs::core::SplatData& model,
        lfs::core::Tensor& bg_color,
        bool mip_filter,
        const lfs::core::Tensor& bg_image = {},
        bool render_normal = false,
        float dilation_scale = 1.0f,
        const FastRenderOptions& options = {});

} // namespace lfs::training
