/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "lfs/training/ops/fast_cuda.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/render_output.hpp"
#include "training/components/temporal_motion_state.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/rasterization/fast_rasterizer_cuda.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <expected>
#include <utility>

namespace lfs::training {

    // Camera-facing test context. The saved state is owned here, and forward_ctx
    // copies the scalar fields tests read off the CUDA frame. The camera must outlive the backward.
    struct FastRasterizeContext {
        lfs::gpu_ops::FastSaved saved;
        FastRenderFrame frame;
        lfs::core::Camera* camera = nullptr;
        CudaFastFrameView forward_ctx;
        cudaStream_t completion_stream = nullptr;
        void release_forward_context() noexcept {
            if (saved.backend) {
                cuda_fast_ops().release(saved);
            }
            forward_ctx = {};
            completion_stream = nullptr;
        }
    };

    [[nodiscard]] std::expected<std::pair<RenderOutput, FastRasterizeContext>, lfs::Error> fast_rasterize_forward(
        lfs::core::Camera& viewpoint_camera,
        lfs::core::SplatData& gaussian_model,
        lfs::core::Tensor& bg_color,
        int tile_x_offset = 0,
        int tile_y_offset = 0,
        int tile_width = 0,
        int tile_height = 0,
        bool mip_filter = false,
        const lfs::core::Tensor& bg_image = {},
        bool render_normal = false,
        bool render_depth = true,
        float dilation_scale = 1.0f,
        const FastRenderOptions& options = {});

    void fast_rasterize_backward(
        FastRasterizeContext& ctx,
        const lfs::core::Tensor& grad_image,
        lfs::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const lfs::core::Tensor& grad_alpha_extra = {},
        const lfs::core::Tensor& pixel_error_map = {},
        DensificationType densification_type = DensificationType::None,
        int iteration = 0,
        const FastGSFusedExtraGradients& terms = {},
        const lfs::core::Tensor& grad_depth = {},
        const lfs::core::Tensor& grad_normal = {},
        bool defer_optimizer_step = false,
        const FastGSColorVarianceLoss& color_variance = {},
        TemporalRasterTensors* temporal_gradient_scratch = nullptr);

    inline RenderOutput fast_rasterize(
        lfs::core::Camera& camera, lfs::core::SplatData& model, lfs::core::Tensor& bg_color,
        const bool mip_filter = false, const lfs::core::Tensor& bg_image = {}, const bool render_normal = false,
        const float dilation_scale = 1.0f, const FastRenderOptions& options = {}) {
        const auto& ops = cuda_fast_ops();
        lfs::gpu_ops::FastSaved saved{.backend = ops.create()};
        return fast_infer(ops, saved, camera, model, bg_color, mip_filter, bg_image, render_normal, dilation_scale, options);
    }

} // namespace lfs::training
