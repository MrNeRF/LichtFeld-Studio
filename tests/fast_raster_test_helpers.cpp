/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "fast_raster_test_helpers.hpp"

#include "core/tensor.hpp"

#include <stdexcept>
#include <utility>

namespace lfs::training {
    namespace {

        void publish_frame(FastRasterizeContext& ctx) {
            ctx.forward_ctx = cuda_fast_frame_view(ctx.saved);
            ctx.completion_stream = ctx.forward_ctx.completion_stream;
        }

    } // namespace

    std::expected<std::pair<RenderOutput, FastRasterizeContext>, lfs::Error> fast_rasterize_forward(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        const int tile_x_offset,
        const int tile_y_offset,
        const int tile_width,
        const int tile_height,
        const bool mip_filter,
        const lfs::core::Tensor& bg_image,
        const bool render_normal,
        const bool render_depth,
        const float dilation_scale,
        const FastRenderOptions& options) {
        const auto& ops = cuda_fast_ops();
        FastRasterizeContext ctx;
        ctx.saved.backend = ops.create();
        ctx.camera = &viewpoint_camera;
        auto with_frame = options;
        with_frame.frame = &ctx.frame;
        RenderOutput output;
        const auto result = fast_render(
            ops, ctx.saved, viewpoint_camera, gaussian_model, bg_color, tile_x_offset, tile_y_offset,
            tile_width, tile_height, mip_filter, bg_image, render_normal, render_depth, output, dilation_scale,
            /*update_screen_share=*/true, with_frame);
        if (result.code != lfs::gpu_ops::RasterResult::Code::Success) {
            return std::unexpected(fast_raster_error(result));
        }
        publish_frame(ctx);
        return std::pair{std::move(output), std::move(ctx)};
    }

    void fast_rasterize_backward(
        FastRasterizeContext& ctx,
        const lfs::core::Tensor& grad_image,
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& grad_alpha_extra,
        const lfs::core::Tensor& pixel_error_map,
        const DensificationType densification_type,
        const int iteration,
        const FastGSFusedExtraGradients& terms,
        const lfs::core::Tensor& grad_depth,
        const lfs::core::Tensor& grad_normal,
        const bool defer_optimizer_step,
        const FastGSColorVarianceLoss& color_variance,
        TemporalRasterTensors* const temporal_gradient_scratch) {
        auto extra = terms;
        try {
            const bool fused = fast_train_backward(
                cuda_fast_ops(), ctx.saved, ctx.frame, *ctx.camera,
                {.image = grad_image, .alpha = grad_alpha_extra, .depth = grad_depth, .normal = grad_normal},
                gaussian_model, optimizer, pixel_error_map, densification_type, iteration, extra, color_variance,
                defer_optimizer_step, temporal_gradient_scratch);
            if (fused) {
                optimizer.commit_fastgs_fused_adam(iteration);
            }
            publish_frame(ctx);
        } catch (...) {
            publish_frame(ctx);
            throw;
        }
    }

} // namespace lfs::training
