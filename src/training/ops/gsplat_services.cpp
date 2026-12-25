/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/gsplat_services.hpp"

#include "components/temporal_motion_state.hpp"
#include "core/assert.hpp"
#include "optimizer/adam_optimizer.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace lfs::training {

    lfs::gpu_ops::GsplatGradients gsplat_gradients(AdamOptimizer& optimizer, const core::Tensor& depth, const core::Tensor& normal, const float flatten_weight) {
        return {&optimizer, [](void* owner, lfs::gpu_ops::AdamSlot slot) -> core::Tensor& {
                    auto& optimizer = *static_cast<AdamOptimizer*>(owner);
                    switch (slot) {
                    case lfs::gpu_ops::AdamSlot::Means: return optimizer.get_grad(ParamType::Means);
                    case lfs::gpu_ops::AdamSlot::Scaling: return optimizer.get_grad(ParamType::Scaling);
                    case lfs::gpu_ops::AdamSlot::Rotation: return optimizer.get_grad(ParamType::Rotation);
                    case lfs::gpu_ops::AdamSlot::Opacity: return optimizer.get_grad(ParamType::Opacity);
                    case lfs::gpu_ops::AdamSlot::Sh0: return optimizer.get_grad(ParamType::Sh0);
                    case lfs::gpu_ops::AdamSlot::ShN: return optimizer.get_grad(ParamType::ShN);
                    }
                    throw std::logic_error("Invalid gsplat gradient slot");
                },
                depth, normal, flatten_weight};
    }

    namespace {
        // Means, rotation and opacity gradients of the posed rows go to their own tensors.
        struct PosedGradients {
            AdamOptimizer& optimizer;
            TemporalRasterTensors& posed;
        };

        core::Tensor& posed_gradient(void* const owner, const lfs::gpu_ops::AdamSlot slot) {
            auto& gradients = *static_cast<PosedGradients*>(owner);
            switch (slot) {
            case lfs::gpu_ops::AdamSlot::Means: return gradients.posed.means;
            case lfs::gpu_ops::AdamSlot::Rotation: return gradients.posed.rotations;
            case lfs::gpu_ops::AdamSlot::Opacity: return gradients.posed.logits;
            case lfs::gpu_ops::AdamSlot::Scaling: return gradients.optimizer.get_grad(ParamType::Scaling);
            case lfs::gpu_ops::AdamSlot::Sh0: return gradients.optimizer.get_grad(ParamType::Sh0);
            case lfs::gpu_ops::AdamSlot::ShN: return gradients.optimizer.get_grad(ParamType::ShN);
            }
            throw std::logic_error("Invalid gsplat gradient slot");
        }
    } // namespace

    lfs::Error gsplat_raster_error(const lfs::gpu_ops::RasterResult& result) {
        const bool exhausted = result.code == lfs::gpu_ops::RasterResult::Code::ResourceExhausted;
        return lfs::make_error(lfs::ErrorInit{
            .code = exhausted ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::Rendering,
            .user_message = exhausted ? "Ran out of GPU memory while rendering during training." : "Gsplat forward rasterization failed.",
            .detail = std::string(result.message),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        });
    }

    lfs::gpu_ops::RasterResult gsplat_render(
        const lfs::gpu_ops::GsplatRasterOps& ops, lfs::gpu_ops::GsplatSaved& saved,
        const core::Camera& camera, core::SplatData& model, const core::Tensor& bg_color,
        int tile_x, int tile_y, int tile_w, int tile_h,
        float scaling_modifier, bool antialiased, GsplatRenderMode mode,
        const core::Tensor& bg_image, RenderOutput& output,
        const bool lens_camera_rays, const GsplatRenderOptions& options) {
        // No backend scales the splats, so a render with another value would be wrong without a sign of it.
        if (scaling_modifier != 1.0f)
            return {.code = lfs::gpu_ops::RasterResult::Code::Failed,
                    .message = "gsplat rasterization supports only scaling_modifier == 1"};
        if (options.render_width < 0 || options.render_height < 0 ||
            (options.render_width > 0) != (options.render_height > 0))
            return {.code = lfs::gpu_ops::RasterResult::Code::Failed,
                    .message = "gsplat render_width and render_height must both be zero or both be positive"};
        const int full_width = options.render_width > 0 ? options.render_width : camera.image_width();
        const int full_height = options.render_height > 0 ? options.render_height : camera.image_height();
        auto [fx, fy, cx, cy] = camera.get_intrinsics();
        if (full_width != camera.image_width() || full_height != camera.image_height()) {
            const float sx = static_cast<float>(full_width) / static_cast<float>(camera.image_width());
            const float sy = static_cast<float>(full_height) / static_cast<float>(camera.image_height());
            fx *= sx;
            cx *= sx;
            fy *= sy;
            cy *= sy;
        }
        const auto degree = model.get_active_sh_degree();
        const auto max_degree = model.get_max_sh_degree();
        const bool q16 = model.shN_value_quantized();
        const bool undistorted = camera.is_undistort_prepared();
        const core::Tensor empty;
        const core::Tensor& radial = undistorted ? empty : camera.radial_distortion();
        const core::Tensor& tangential = undistorted ? empty : camera.tangential_distortion();
        const auto camera_model = undistorted ? core::CameraModelType::PINHOLE : camera.camera_model_type();
        const bool lens = camera_model != core::CameraModelType::PINHOLE ||
                          (radial.is_valid() && radial.numel() > 0) || (tangential.is_valid() && tangential.numel() > 0);
        const lfs::gpu_ops::GsplatParams params{
            .full_image = {full_height, full_width},
            .intrinsics = {fx, fy, cx, cy},
            .tile_x = tile_x,
            .tile_y = tile_y,
            .tile_w = tile_w,
            .tile_h = tile_h,
            .sh = {.storage = q16 ? lfs::gpu_ops::ShStorage::Q16 : model.shN_ieee_f16() ? lfs::gpu_ops::ShStorage::IeeeFloat16
                                                                                        : lfs::gpu_ops::ShStorage::Float32,
                   .active_bases = static_cast<uint32_t>((degree + 1) * (degree + 1)),
                   .layout_bases = static_cast<uint32_t>((max_degree + 1) * (max_degree + 1))},
            .camera_model = camera_model,
            .render_mode = mode,
            .scaling_modifier = scaling_modifier,
            .antialiased = antialiased,
            .camera_rays = lens_camera_rays && lens,
            .surface_depth = options.surface_depth,
        };
        // The backward of the frame keeps the posed rows alive, not this function.
        TemporalRasterTensors posed;
        if (options.temporal)
            posed = temporal_forward_pose(model.means(), model.rotation_raw(), model.opacity_raw(), *options.temporal);
        const lfs::gpu_ops::SplatInputs splats{
            options.temporal ? posed.means : model.means(), model.scaling_raw(),
            options.temporal ? posed.rotations : model.rotation_raw(),
            options.temporal ? posed.logits : model.opacity_raw(),
            model.sh0(), model.shN(), q16 ? model.shN_value_bounds() : empty};
        saved.equirectangular = params.camera_model == core::CameraModelType::EQUIRECTANGULAR;
        const auto result = ops.forward(saved, splats, camera.world_view_transform(),
                                        radial, tangential, bg_color, bg_image, params,
                                        {output.image, output.alpha, output.depth, output.normal});
        output.width = tile_w > 0 ? tile_w : full_width;
        output.height = tile_h > 0 ? tile_h : full_height;
        return result;
    }

    std::optional<lfs::gpu_ops::ShColorGradient> gsplat_train_backward(
        const lfs::gpu_ops::GsplatRasterOps& ops, lfs::gpu_ops::GsplatSaved& saved, core::Camera& camera,
        const GsplatRenderMode mode, const lfs::gpu_ops::RenderGradients& gradients, core::SplatData& model,
        AdamOptimizer& optimizer, const GsplatTrainBackward& options) {
        const auto* const temporal = options.temporal;
        if (temporal && !temporal->gradient.is_valid())
            throw std::invalid_argument("Temporal backward requires a motion gradient buffer");

        auto sink = gsplat_gradients(optimizer, gradients.depth, gradients.normal, options.flatten_weight);
        sink.value_only_geometry_grad = options.value_only_geometry_grad;
        LFS_ASSERT_MSG(!sink.value_only_geometry_grad || ops.value_only_geometry_grad,
                       "The gsplat backend has no value-only geometry gradients");

        TemporalRasterTensors local_gradient;
        auto& posed = options.temporal_gradient_scratch ? *options.temporal_gradient_scratch : local_gradient;
        PosedGradients posed_sink{optimizer, posed};
        if (temporal) {
            const auto matches = [](const core::Tensor& gradient, const core::Tensor& parameter) {
                return gradient.is_valid() && gradient.shape() == parameter.shape();
            };
            if (!matches(posed.means, model.means()) || !matches(posed.rotations, model.rotation_raw()) ||
                !matches(posed.logits, model.opacity_raw())) {
                posed = {core::Tensor::zeros_like(model.means()), core::Tensor::zeros_like(model.rotation_raw()),
                         core::Tensor::zeros_like(model.opacity_raw())};
            }
            sink.owner = &posed_sink;
            sink.get = posed_gradient;
        }

        // Depth-only renders have no color gradients to step from.
        const bool renders_color = mode != GsplatRenderMode::D && mode != GsplatRenderMode::ED;
        std::optional<lfs::gpu_ops::ShColorGradient> color_gradient;
        const bool can_discard = ops.sh_color_gradient && options.discard_sh_rest;
        if (ops.sh_color_gradient && !options.discard_sh_rest &&
            optimizer.begin_fused_shN_step(model, model.get_active_sh_degree()) && renders_color && !temporal) {
            sink.sh_color_gradient = &color_gradient.emplace();
        }
        sink.discard_sh_rest = can_discard;

        if (!temporal)
            optimizer.set_ray_depth_view(camera.cam_position(), kGsplatFarPlane);
        core::Tensor edge_scores = options.edge_scores;
        core::Tensor no_shares;
        ops.backward(saved, gradients.image, gradients.alpha, sink, model._densification_info, options.error_map,
                     options.edge_weight_map, edge_scores,
                     optimizer.collect_projected_screen_share() ? model._max_screen_share : no_shares);

        if (temporal && !options.temporal_gradient_scratch) {
            accumulate_temporal_gradients({model.means(), model.rotation_raw(), model.opacity_raw()}, *temporal, posed,
                                          optimizer.get_grad(ParamType::Means), optimizer.get_grad(ParamType::Rotation),
                                          optimizer.get_grad(ParamType::Opacity));
        }
        return color_gradient;
    }

    RenderOutput gsplat_infer(
        const lfs::gpu_ops::GsplatRasterOps& ops, lfs::gpu_ops::GsplatSaved& saved,
        const core::Camera& camera, core::SplatData& model, const core::Tensor& bg_color,
        float scaling_modifier, bool antialiased, GsplatRenderMode mode, const core::Tensor& bg_image,
        const GsplatRenderOptions& options) {
        RenderOutput output;
        const auto result = gsplat_render(ops, saved, camera, model, bg_color,
                                          0, 0, 0, 0, scaling_modifier, antialiased, mode, bg_image, output,
                                          /*lens_camera_rays=*/false, options);
        if (result.code != lfs::gpu_ops::RasterResult::Code::Success)
            throw lfs::Exception(gsplat_raster_error(result));
        ops.release(saved);
        return output;
    }

} // namespace lfs::training
