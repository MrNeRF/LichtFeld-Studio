/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "lfs/training/ops/gsplat.hpp"
#include "optimizer/render_output.hpp"

#include <optional>

namespace lfs::training {
    class AdamOptimizer;
    struct GsplatTemporalSample;
    struct TemporalRasterTensors;

    // The gsplat rasterizer's far plane, world units. It bounds the ray-depth step of its renders.
    inline constexpr float kGsplatFarPlane = 10000.0f;

    // Gradients accumulate in the optimizer's get_grad() tensors.
    lfs::gpu_ops::GsplatGradients gsplat_gradients(AdamOptimizer&, const core::Tensor& depth = {}, const core::Tensor& normal = {}, float flatten_weight = 0.f);

    using GsplatRenderMode = lfs::gpu_ops::GsplatRenderMode;
    [[nodiscard]] lfs::Error gsplat_raster_error(const lfs::gpu_ops::RasterResult&);

    // Only options the backend has the GsplatRasterOps flag for may be set.
    struct GsplatRenderOptions {
        // Depth of the splat surface along each pixel's ray instead of the splat center.
        bool surface_depth = false;
        // Above 0, both: renders at this size with proportional intrinsics.
        int render_width = 0;
        int render_height = 0;
        // Draws the model's rows moved to the sample's time. Its backward needs the same sample.
        const GsplatTemporalSample* temporal = nullptr;
    };

    lfs::gpu_ops::RasterResult gsplat_render(
        const lfs::gpu_ops::GsplatRasterOps&, lfs::gpu_ops::GsplatSaved&,
        const core::Camera&, core::SplatData&, const core::Tensor& bg_color,
        int tile_x, int tile_y, int tile_w, int tile_h,
        float scaling_modifier, bool antialiased, GsplatRenderMode,
        const core::Tensor& bg_image, RenderOutput&,
        bool lens_camera_rays = false, const GsplatRenderOptions& options = {});

    struct GsplatTrainBackward {
        core::Tensor error_map;
        core::Tensor edge_weight_map, edge_scores; // both or neither
        float flatten_weight = 0.f;
        // The sample gsplat_render drew, and with it optionally the tensors that collect the gradients of the posed
        // rows over several views; without them they are chained back to the motion right away.
        const GsplatTemporalSample* temporal = nullptr;
        TemporalRasterTensors* temporal_gradient_scratch = nullptr;
        // Depth and normal gradients move only the mean depth and the rotation.
        bool value_only_geometry_grad = false;
        // No optimizer step follows, so the SH-rest gradient is neither allocated nor written.
        bool discard_sh_rest = false;
    };

    // The backward of one training render, accumulated in the optimizer's gradients.
    // After AdamOptimizer::arm_fused_shN_step it writes no SH-rest gradient if the optimizer can step from the color
    // gradients, and returns those instead. The caller must hand them to AdamOptimizer::step_shN_from_color_grad
    // before the optimizer's step of the iteration, the next gsplat backward of this frame's owner, and anything
    // that moves, adds or removes splats, changes the active SH degree or changes the camera.
    [[nodiscard]] std::optional<lfs::gpu_ops::ShColorGradient> gsplat_train_backward(
        const lfs::gpu_ops::GsplatRasterOps&, lfs::gpu_ops::GsplatSaved&, core::Camera&, GsplatRenderMode,
        const lfs::gpu_ops::RenderGradients&, core::SplatData&, AdamOptimizer&, const GsplatTrainBackward&);

    RenderOutput gsplat_infer(
        const lfs::gpu_ops::GsplatRasterOps&, lfs::gpu_ops::GsplatSaved&,
        const core::Camera&, core::SplatData&, const core::Tensor& bg_color,
        float scaling_modifier = 1.f, bool antialiased = false,
        GsplatRenderMode = GsplatRenderMode::RGB, const core::Tensor& bg_image = {},
        const GsplatRenderOptions& options = {});
} // namespace lfs::training
