/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/fast_services.hpp"

#include "components/temporal_motion_state.hpp"
#include "core/assert.hpp"
#include "core/logger.hpp"
#include "core/tensor_execution.hpp"
#include "lfs/training/ops/extensions.hpp"
#include "lfs/training/ops/registry.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "rasterization/fast_rasterizer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace lfs::training {
    namespace {

        lfs::gpu_ops::ShStorage fast_sh_storage(const core::SplatData& model) {
            if (model.shN_value_quantized()) {
                return lfs::gpu_ops::ShStorage::Q16;
            }
            if (model.shN_ieee_f16()) {
                return lfs::gpu_ops::ShStorage::IeeeFloat16;
            }
            return lfs::gpu_ops::ShStorage::Float32;
        }

        lfs::gpu_ops::ShParams fast_sh_params(const core::SplatData& model) {
            const int sh_degree = model.get_active_sh_degree();
            const int max_sh_degree = model.get_max_sh_degree();
            return {
                .storage = fast_sh_storage(model),
                .active_bases = static_cast<uint32_t>((sh_degree + 1) * (sh_degree + 1)),
                .layout_bases = static_cast<uint32_t>((max_sh_degree + 1) * (max_sh_degree + 1)),
            };
        }

        float fastgs_dilation_ablation() {
            static const float scale = [] {
                const char* value = std::getenv("LFS_FASTGS_DILATION_SCALE");
                if (value == nullptr || *value == '\0')
                    return 1.0f;
                char* end = nullptr;
                const float parsed = std::strtof(value, &end);
                if (end == value || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0f) {
                    LOG_WARN("Ignoring LFS_FASTGS_DILATION_SCALE={}: expected a finite value >= 0", value);
                    return 1.0f;
                }
                LOG_INFO("FastGS screen-space dilation scaled by {} (LFS_FASTGS_DILATION_SCALE)", parsed);
                return parsed;
            }();
            return scale;
        }

        // The blend reads the background with the strides of the rendered
        // region, so any other size reads the wrong pixels.
        constexpr std::string_view kBackgroundSizeMismatch =
            "background image does not match the size of the rendered region";
    } // namespace

    lfs::Error fast_raster_error(const lfs::gpu_ops::RasterResult& result) {
        using Code = lfs::gpu_ops::RasterResult::Code;
        const std::string detail{result.message};
        if (detail.find("n_primitives is 0") != std::string::npos) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "FastGS cannot render an empty Gaussian model.",
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (detail == kBackgroundSizeMismatch) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "The background image does not match the size of the rendered image.",
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (result.code == Code::InstanceOverflow) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::CUDA,
                .user_message =
                    "Pathological splat extents produced more tile instances "
                    "than the 32-bit FastGS path can represent; skipping step.",
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        if (result.code == Code::CapacityOverflow || result.code == Code::Pending) {
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::CUDA,
                .user_message = "FastGS instance capacity validation was not resolved before commit.",
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
        const bool exhausted = result.code == Code::ResourceExhausted;
        return lfs::make_error(lfs::ErrorInit{
            .code = exhausted ? lfs::ErrorCode::ResourceExhausted : lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::CUDA,
            .user_message = exhausted ? "Ran out of GPU memory while rendering during training."
                                      : "FastGS forward rasterization failed.",
            .detail = detail,
            .detection = LFS_SOURCE_SITE_CURRENT(),
        });
    }

    lfs::gpu_ops::RasterResult fast_render(
        const lfs::gpu_ops::FastRasterOps& ops,
        lfs::gpu_ops::FastSaved& saved,
        core::Camera& camera,
        core::SplatData& model,
        core::Tensor& bg_color,
        const int tile_x,
        const int tile_y,
        const int tile_width,
        const int tile_height,
        const bool mip_filter,
        const core::Tensor& bg_image,
        const bool render_normal,
        const bool render_depth,
        RenderOutput& output,
        const float dilation_scale,
        const bool update_screen_share,
        const FastRenderOptions& options) {
        if (options.render_width < 0 || options.render_height < 0 ||
            (options.render_width > 0) != (options.render_height > 0)) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "FastGS render_width and render_height must both be zero or both be positive.",
                .detail = "render_width=" + std::to_string(options.render_width) +
                          ", render_height=" + std::to_string(options.render_height),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        const int camera_width = camera.image_width();
        const int camera_height = camera.image_height();
        const int full_width = options.render_width > 0 ? options.render_width : camera_width;
        const int full_height = options.render_height > 0 ? options.render_height : camera_height;
        const int width = tile_width > 0 ? tile_width : full_width;
        const int height = tile_height > 0 ? tile_height : full_height;
        auto [fx, fy, cx, cy] = camera.get_intrinsics();
        if (full_width != camera_width || full_height != camera_height) {
            const float sx = static_cast<float>(full_width) / static_cast<float>(camera_width);
            const float sy = static_cast<float>(full_height) / static_cast<float>(camera_height);
            fx *= sx;
            cx *= sx;
            fy *= sy;
            cy *= sy;
        }

        FastRenderFrame frame{
            .tile = {full_width, full_height, tile_x, tile_y, width, height},
            .intrinsics = {fx, fy, cx, cy},
            .temporal = options.temporal,
        };
        if (ops.native_lens) {
            const auto lens = resolve_fastgs_lens(camera);
            if (!lens)
                throw lfs::Exception(lens.error());
            frame.lens = tighten_distorted_perspective_render_domain(camera, *lens);
        }
        const bool calibrated = frame.lens.kind != core::ProjectionKind::Pinhole;
        if (options.temporal) {
            auto posed = temporal_forward_pose(model.means(), model.rotation_raw(), model.opacity_raw(), *options.temporal);
            frame.posed_means = std::move(posed.means);
            frame.posed_rotations = std::move(posed.rotations);
            frame.posed_logits = std::move(posed.logits);
        }

        core::Tensor no_bounds;
        const bool q16 = model.shN_value_quantized();
        const lfs::gpu_ops::FastParams params{
            .full_image = {full_height, full_width},
            .intrinsics = frame.intrinsics,
            .tile_x = tile_x,
            .tile_y = tile_y,
            .tile_w = tile_width,
            .tile_h = tile_height,
            .sh = fast_sh_params(model),
            .mip_filter = mip_filter,
            .render_normal = render_normal,
            .render_depth = render_depth,
            .dilation_scale = dilation_scale * fastgs_dilation_ablation(),
            .lens = calibrated ? std::optional(fast_native_lens(frame.lens)) : std::nullopt,
            .surface_depth = options.surface_depth,
            .radial_sort = ops.radial_sort &&
                           (frame.lens.kind == core::ProjectionKind::Fisheye ||
                            (camera.is_undistort_prepared() && core::is_view(camera.undistort_params()))),
            .reserve_sky_nullspace = options.reserve_sky_nullspace,
            .reserve_edge_scores = options.reserve_edge_scores,
        };
        const lfs::gpu_ops::SplatInputs splats{
            .means = options.temporal ? frame.posed_means : model.means(),
            .raw_scales = model.scaling_raw(),
            .raw_rotations = options.temporal ? frame.posed_rotations : model.rotation_raw(),
            .raw_opacities = options.temporal ? frame.posed_logits : model.opacity_raw(),
            .sh0 = model.sh0(),
            .shN = model.shN(),
            .sh_value_bounds = q16 ? model.shN_value_bounds() : no_bounds,
        };
        const lfs::gpu_ops::RenderOutputs rendered{
            .image = output.image,
            .alpha = output.alpha,
            .depth = output.depth,
            .normal = output.normal,
        };
        if (bg_image.is_valid() && !bg_image.is_empty()) {
            if (bg_image.ndim() != 3 || bg_image.shape()[0] != 3 ||
                bg_image.shape()[1] != static_cast<size_t>(height) ||
                bg_image.shape()[2] != static_cast<size_t>(width)) {
                return {.code = lfs::gpu_ops::RasterResult::Code::Failed, .message = kBackgroundSizeMismatch};
            }
        }
        const auto result = ops.forward(
            saved, splats, camera.world_view_transform(), camera.cam_position(),
            bg_color, bg_image, params, rendered, update_screen_share ? model._max_screen_share : no_bounds);
        if (result.code == lfs::gpu_ops::RasterResult::Code::Success) {
            output.width = width;
            output.height = height;
        }
        if (options.frame)
            *options.frame = std::move(frame);
        return result;
    }

    lfs::gpu_ops::BackwardAdam fast_backward_adam(const lfs::gpu_ops::BackwardAdam& prepared,
                                                  FastGSFusedExtraGradients& extra,
                                                  const FastGSColorVarianceLoss& color_variance) {
        return {
            .groups = prepared.groups,
            .scale_reg_loss = extra.scale_reg_loss,
            .opacity_reg_loss = extra.opacity_reg_loss,

            .beta1 = prepared.beta1,
            .beta2 = prepared.beta2,
            .eps = prepared.eps,
            .scale_reg_weight = extra.scale_reg_weight,
            .flatten_reg_weight = extra.flatten_reg_weight,
            .opacity_reg_weight = extra.opacity_reg_weight,
            .per_splat_mean_step = prepared.per_splat_mean_step,
            .mean_step_median_extent = prepared.mean_step_median_extent,
            .mean_step_far_mask = prepared.mean_step_far_mask,
            .scale_reg_log = extra.scale_reg_log,
            .scale_reg_normalizer = extra.scale_reg_normalizer,
            .erank_reg_weight = extra.erank_reg_weight,
            .dc_reg_weight = extra.dc_reg_weight,
            .sh_rest_reg_weight = extra.sh_rest_reg_weight,
            .rendered_count = extra.rendered_count,
            .erank_reg_loss = extra.erank_reg_loss,
            .dc_reg_loss = extra.dc_reg_loss,
            .sh_rest_reg_loss = extra.sh_rest_reg_loss,
            .blend_peak = extra.blend_peak,
            .reg_rendered_only = extra.reg_rendered_only,
            .color_variance_weight = color_variance.weight,
            .color_variance_loss = color_variance.loss,
            .color_variance_pixel_weight = color_variance.pixel_weight,
            .grad_w2c = extra.grad_w2c,
            .grad_cam_position = extra.grad_cam_position,
            .ray_depth_state = prepared.ray_depth_state,
            .ray_depth_lr = prepared.ray_depth_lr,
            .ray_depth_mean_lr = prepared.ray_depth_mean_lr,

            .step_seed = prepared.step_seed,
            .lazy_geometry = prepared.lazy_geometry,
            .lazy_sh_rest = prepared.lazy_sh_rest,
            .sh_rest_band_weighted = extra.sh_rest_band_weighted,
            .value_only_geometry_grad = extra.value_only_geometry_grad,
            .opacity_entropy_weight = extra.vis_opacity_entropy_reg_weight,
            .splat_zones = extra.splat_zones,
            .fold = extra.fold,
            .noise = extra.noise,
            .clamp = extra.clamp,
            .sky = extra.sky,
            .coherence = extra.coherence,
            .on_visible_rows = extra.on_visible_rows,
        };
    }

    void fast_settle_lazy_adam(core::SplatData& model, AdamOptimizer& optimizer, const float dc_reg_weight,
                               const float sh_rest_reg_weight, const bool sh_rest_band_weighted) {
        if (model.size() == 0 || !optimizer.has_unsettled_rows())
            return;
        if (optimizer.has_standalone_lazy_adam()) {
            optimizer.flush_lazy_adam();
            return;
        }

        const auto prepared = optimizer.prepare_fastgs_fused_adam(optimizer.fused_step_iteration(),
                                                                  core::TensorExecutionTarget::current());
        if (!fastgs_adam_enabled(prepared))
            return;
        // Only backends that settle hand out lazy rows.
        const auto* const ops = training_ops(core::default_gpu_backend()).fast;
        LFS_ASSERT_MSG(ops != nullptr && ops->settle_lazy != nullptr, "FastGS lazy Adam rows need settle_lazy");

        FastGSFusedExtraGradients extra;
        extra.dc_reg_weight = dc_reg_weight;
        extra.sh_rest_reg_weight = sh_rest_reg_weight;
        extra.sh_rest_band_weighted = ops->sh_rest_band_weights && sh_rest_band_weighted;
        ops->settle_lazy(fast_backward_adam(prepared, extra), fast_sh_params(model));
        optimizer.mark_rows_settled();
    }

    bool fast_train_backward(
        const lfs::gpu_ops::FastRasterOps& ops,
        lfs::gpu_ops::FastSaved& saved,
        const FastRenderFrame& frame,
        core::Camera& camera,
        const lfs::gpu_ops::RenderGradients& gradients,
        core::SplatData& model,
        AdamOptimizer& optimizer,
        const core::Tensor& error_map,
        const DensificationType densification_type,
        const int iteration,
        FastGSFusedExtraGradients& extra,
        const FastGSColorVarianceLoss& color_variance,
        const bool defer_optimizer_step,
        TemporalRasterTensors* const temporal_gradient_scratch) {
        const auto* const temporal = frame.temporal;
        if (temporal && !temporal->gradient.is_valid())
            throw std::invalid_argument("FastGS temporal backward requires a motion gradient");
        const bool deferred = defer_optimizer_step || temporal != nullptr;
        if (deferred && optimizer.geom_last_step_mutable().is_valid()) {
            // The deferred dense step updates every row; settle lazy rotation/sh0
            // coast first and restart tracking from the next fused step.
            fast_settle_lazy_adam(model, optimizer, extra.dc_reg_weight, extra.sh_rest_reg_weight,
                                  extra.sh_rest_band_weighted);
            optimizer.geom_last_step_mutable() = {};
        }

        TemporalRasterTensors posed;
        TemporalRasterTensors local_gradient;
        auto& posed_gradient = temporal && temporal_gradient_scratch ? *temporal_gradient_scratch : local_gradient;
        if (temporal) {
            posed = {frame.posed_means, frame.posed_rotations, frame.posed_logits};
            const bool shape_matches =
                posed_gradient.means.is_valid() &&
                posed_gradient.means.shape() == posed.means.shape() &&
                posed_gradient.rotations.shape() == posed.rotations.shape() &&
                posed_gradient.logits.shape() == posed.logits.shape();
            if (!temporal_gradient_scratch || !shape_matches) {
                // Standalone callers get fresh per-call staging buffers; synchronized
                // batch callers accumulate posed gradients across all views/tiles and
                // apply the FP64 temporal chain rule once at batch commit.
                posed_gradient = {core::Tensor::zeros_like(posed.means),
                                  core::Tensor::zeros_like(posed.rotations),
                                  core::Tensor::zeros_like(posed.logits)};
            }
        }

        const auto target = core::TensorExecutionTarget::current();
        const auto prepared = temporal   ? optimizer.prepare_fastgs_gradient_capture(target, &posed, &posed_gradient)
                              : deferred ? optimizer.prepare_fastgs_gradient_capture(target)
                                         : optimizer.prepare_fastgs_fused_adam(iteration, target);
        if (!deferred && !fastgs_adam_enabled(prepared))
            throw std::runtime_error("FastGS fused Adam state is not available");
        if (deferred && !temporal)
            optimizer.set_ray_depth_view(camera.cam_position(), kFastFarPlane);

        extra.sky.mask_x = frame.tile.x;
        extra.sky.mask_y = frame.tile.y;
        auto adam = fast_backward_adam(prepared, extra, color_variance);
        if (ops.ray_depth_far_limit)
            adam.ray_depth_far_limit = kFastFarPlane;
        // MRNF accumulates coverage over the synchronized views, but its entropy
        // gradient must see only the footprint of the view being differentiated.
        if (temporal && densification_type != DensificationType::None && extra.vis_opacity_entropy_reg_weight > 0.0f)
            adam.visibility_weight = core::Tensor::zeros({static_cast<size_t>(model.size())}, core::Device::GPU);

        ops.backward(saved, gradients, model._densification_info, error_map, extra.edge_weight_map, extra.edge_scores,
                     adam, densification_type);

        if (const auto phase_memory = training_op_extensions(core::default_gpu_backend()).fast_phase_memory)
            optimizer.phase_memory.record(phase_memory(saved));
        if (temporal && !temporal_gradient_scratch) {
            auto& means_gradient = optimizer.get_grad(ParamType::Means);
            auto& rotation_gradient = optimizer.get_grad(ParamType::Rotation);
            auto& opacity_gradient = optimizer.get_grad(ParamType::Opacity);
            accumulate_temporal_gradients({model.means(), model.rotation_raw(), model.opacity_raw()}, *temporal,
                                          posed_gradient, means_gradient, rotation_gradient, opacity_gradient);
        }
        return !deferred;
    }

    void fast_camera_backward(const lfs::gpu_ops::FastRasterOps& ops, lfs::gpu_ops::FastSaved& frame,
                              const core::Tensor& image_gradient, const core::Tensor& normal_gradient,
                              core::Tensor& grad_w2c, core::Tensor& grad_position) {
        core::Tensor none;
        const lfs::gpu_ops::BackwardAdamParam disabled{none, none, none, none, none, none, none};
        const lfs::gpu_ops::BackwardAdam adam{.groups = {disabled, disabled, disabled, disabled, disabled, disabled},
                                              .scale_reg_loss = none,
                                              .opacity_reg_loss = none,
                                              .grad_w2c = grad_w2c,
                                              .grad_cam_position = grad_position};
        ops.backward(frame, {image_gradient, none, none, normal_gradient}, none, none, none, none, adam, DensificationType::None);
    }

    RenderOutput fast_infer(
        const lfs::gpu_ops::FastRasterOps& ops,
        lfs::gpu_ops::FastSaved& saved,
        core::Camera& camera,
        core::SplatData& model,
        core::Tensor& bg_color,
        const bool mip_filter,
        const core::Tensor& bg_image,
        const bool render_normal,
        const float dilation_scale,
        const FastRenderOptions& options) {
        RenderOutput output;
        const auto result = fast_render(
            ops, saved, camera, model, bg_color, 0, 0, 0, 0, mip_filter, bg_image, render_normal, true, output, dilation_scale, /*update_screen_share=*/false, options);
        if (result.code != lfs::gpu_ops::RasterResult::Code::Success) {
            throw lfs::Exception(fast_raster_error(result));
        }
        ops.release(saved);
        return output;
    }

} // namespace lfs::training
