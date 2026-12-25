/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/appearance_cuda.hpp"
#include "core/assert.hpp"
#include "core/tensor.hpp"
#include "core/tensor_cuda_interop.hpp"
#include "lfs/kernels/ssim.cuh"
#include "training/kernels/bilateral_grid.cuh"
#include "training/kernels/borrowed_loss_view.hpp"
#include "training/kernels/ppisp.cuh"

#include <initializer_list>

namespace lfs::training {
    namespace {
        using namespace lfs::gpu_ops;

        static_assert(kAppearanceSolidAlpha == kernels::kSealSolidAlpha);

        // Every kernel runs on the current stream; parameters and images may come from other ones.
        cudaStream_t bind(const std::initializer_list<const Tensor*> inputs, const std::initializer_list<Tensor*> outputs) {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            for (const auto* tensor : inputs) {
                if (tensor->is_valid())
                    tensor->sync_to_stream(stream);
            }
            for (auto* tensor : outputs) {
                if (!tensor->is_valid())
                    continue;
                tensor->sync_to_stream(stream);
                if (tensor->stream() != stream)
                    tensor->set_stream(stream);
            }
            return stream;
        }

        // The storage of a gradient may outlive this pass on its producer's stream.
        class BorrowedGradient {
        public:
            explicit BorrowedGradient(In tensor)
                : tensor_(tensor),
                  producer_(tensor.is_valid() ? tensor.stream() : nullptr) {}
            void used_on(const cudaStream_t stream) const {
                if (tensor_.is_valid())
                    kernels::record_borrowed_loss_view_use(tensor_, stream, producer_);
            }

        private:
            In tensor_;
            cudaStream_t producer_;
        };

        float* data(Out tensor) { return tensor.is_valid() ? tensor.ptr<float>() : nullptr; }
        const float* data(In tensor) { return tensor.is_valid() ? tensor.ptr<float>() : nullptr; }
        int extent(In tensor, const int dim) { return static_cast<int>(tensor.shape()[dim]); }

        kernels::AppearanceGradientGate native(const AppearanceGate& gate) {
            if (!gate.seal.is_valid())
                return {};
            return {.seal = gate.seal.ptr<uint8_t>(),
                    .alpha = gate.alpha.ptr<float>(),
                    .full_width = gate.full_width,
                    .full_height = gate.full_height,
                    .tile_x_offset = gate.tile_x_offset,
                    .tile_y_offset = gate.tile_y_offset};
        }

        kernels::GridCoordinates native(const AppearanceCoordinates& coordinates) {
            return {.uv = coordinates.uv.is_valid() ? reinterpret_cast<const float2*>(coordinates.uv.ptr<float>()) : nullptr,
                    .periodic = coordinates.periodic};
        }

        kernels::PPISPParamsView native(const AppearanceFrame& frame) {
            return {.exposure = frame.exposure.ptr<float>(),
                    .vignetting = frame.vignetting.ptr<float>(),
                    .color = frame.color.ptr<float>(),
                    .crf = frame.crf.ptr<float>(),
                    .camera_idx = frame.camera_index,
                    .frame_idx = frame.frame_index};
        }

        kernels::PPISPAdamGroup native(const AppearanceAdamGroup& group, const bool zero_gradient) {
            if (!group.parameter.is_valid())
                return {};
            return {group.parameter.ptr<float>(), group.moment1.ptr<float>(), group.moment2.ptr<float>(),
                    group.gradient.ptr<float>(), static_cast<int>(group.parameter.numel()),
                    group.steps.is_valid() ? group.steps.ptr<int32_t>() : nullptr, group.lr_scale,
                    zero_gradient ? group.gradient.ptr<float>() : nullptr};
        }

        void ppisp_forward(const AppearanceFrame& p, In rgb, Out corrected, const int x_offset, const int y_offset,
                           const int full_width, const int full_height, const bool clamp_01) {
            const auto stream = bind({&p.exposure, &p.vignetting, &p.color, &p.crf, &rgb}, {&corrected});
            kernels::launch_ppisp_forward_chw_region(
                p.exposure.ptr<float>(), p.vignetting.ptr<float>(), p.color.ptr<float>(), p.crf.ptr<float>(),
                kernels::FloatImageView(rgb), kernels::MutableFloatImageView(corrected), extent(rgb, 1), extent(rgb, 2),
                x_offset, y_offset, full_width, full_height, p.cameras, p.frames, p.camera_index, p.frame_index, stream,
                clamp_01);
        }

        void ppisp_backward(const AppearanceFrame& p, In rgb, In grad_output, const PPISPOutputs& g, Out grad_rgb,
                            const bool restoring_highlight_clamp, const AppearanceGate& gate, In add_grad) {
            const BorrowedGradient output(grad_output), added(add_grad);
            const auto stream = bind({&p.exposure, &p.vignetting, &p.color, &p.crf, &rgb, &grad_output, &add_grad,
                                      &gate.seal, &gate.alpha},
                                     {&g.exposure, &g.vignetting, &g.color, &g.crf, &grad_rgb});
            kernels::launch_ppisp_backward_chw(
                p.exposure.ptr<float>(), p.vignetting.ptr<float>(), p.color.ptr<float>(), p.crf.ptr<float>(),
                kernels::FloatImageView(rgb), grad_output.ptr<float>(), data(g.exposure), data(g.vignetting),
                data(g.color), data(g.crf), data(grad_rgb), extent(rgb, 1), extent(rgb, 2), p.cameras, p.frames,
                p.camera_index, p.frame_index, stream, restoring_highlight_clamp, native(gate), data(add_grad));
            output.used_on(stream);
            added.used_on(stream);
        }

        void ppisp_adam(const std::array<AppearanceAdamGroup, 3>& groups, const PPISPAdamUpdateParams& p,
                        const bool zero_gradient) {
            cudaStream_t stream = core::getCurrentCUDAStream();
            for (const auto& g : groups)
                stream = bind({}, {&g.parameter, &g.moment1, &g.moment2, &g.gradient, &g.steps});
            kernels::launch_ppisp_adam_update_batched(native(groups[0], zero_gradient), {},
                                                      native(groups[1], zero_gradient), native(groups[2], zero_gradient),
                                                      p.lr, p.beta1, p.beta2, p.bc1_rcp, p.bc2_sqrt_rcp, p.eps, stream);
        }

        void vignetting_step(const AppearanceAdamGroup& g, const PPISPAdamUpdateParams& p, const float bound_r2,
                             const float min_falloff, const bool include_center_offset, const bool zero_gradient) {
            const auto stream = bind({}, {&g.parameter, &g.moment1, &g.moment2, &g.gradient});
            kernels::launch_ppisp_vignetting_step(
                g.parameter.ptr<float>(), g.moment1.ptr<float>(), g.moment2.ptr<float>(), g.gradient.ptr<float>(),
                static_cast<int>(g.parameter.numel() / 15), p.lr, p.beta1, p.beta2, p.bc1_rcp, p.bc2_sqrt_rcp, p.eps,
                bound_r2, min_falloff, stream, include_center_offset,
                zero_gradient ? g.gradient.ptr<float>() : nullptr);
        }

        void frame_mean_regularization(In exposure, In color, Out exposure_gradient, Out color_gradient, Out loss,
                                       const float exposure_mean, const float color_mean) {
            const auto stream = bind({&exposure, &color}, {&exposure_gradient, &color_gradient, &loss});
            kernels::launch_ppisp_frame_mean_reg(exposure.ptr<float>(), color.ptr<float>(), data(exposure_gradient),
                                                 data(color_gradient), data(loss), static_cast<int>(exposure.numel()),
                                                 exposure_mean, color_mean, stream);
        }

        void vignetting_regularization(In parameters, Out gradient, Out loss, const float center, const float channel,
                                       const float non_positive, const float magnitude, const float magnitude_r2) {
            const auto stream = bind({&parameters}, {&gradient, &loss});
            kernels::launch_ppisp_vignetting_reg(parameters.ptr<float>(), data(gradient), data(loss),
                                                 static_cast<int>(parameters.numel() / 15), center, channel,
                                                 non_positive, magnitude, stream, magnitude_r2);
        }

        void crf_regularization(In parameters, Out gradient, Out loss, const float channel) {
            const auto stream = bind({&parameters}, {&gradient, &loss});
            kernels::launch_ppisp_crf_reg(parameters.ptr<float>(), data(gradient), data(loss),
                                          static_cast<int>(parameters.numel() / 12), channel, stream);
        }

        static_assert(sizeof(kernels::PPISPWarmStartPartial) == 2 * sizeof(int32_t));

        void warm_start_exposure(const ExposureWarmStart& p, Out exposure, Out warm_started, In exposure_steps,
                                 Out scratch) {
            const auto stream = bind({&p.raw_rgb, &p.target, &p.alpha, &p.mask, &p.roi_weight, &p.gate.seal,
                                      &p.gate.alpha, &exposure_steps},
                                     {&exposure, &warm_started, &scratch});
            const bool float_mask = p.mask.is_valid() && p.mask.dtype() == core::DataType::Float32;
            const float* const mask_f32 = float_mask ? p.mask.ptr<float>() : nullptr;
            const uint8_t* const mask_u8 = p.mask.is_valid() && !float_mask ? p.mask.ptr<uint8_t>() : nullptr;
            const int width = extent(p.raw_rgb, 2);
            const int pixels = extent(p.raw_rgb, 1) * width;
            const auto launch = [&](const auto kernel, const auto* target) {
                kernel(p.raw_rgb.ptr<float>(), target, data(p.alpha), mask_f32, mask_u8, data(p.roi_weight),
                       p.segment_and_ignore, exposure.ptr<float>(), warm_started.ptr<int32_t>(),
                       exposure_steps.ptr<int32_t>(), p.frame_index, pixels, width, p.min_valid_pixels, p.damping,
                       p.max_abs_ev, stream, native(p.gate),
                       reinterpret_cast<kernels::PPISPWarmStartPartial*>(scratch.ptr<int32_t>()));
            };
            if (p.target.dtype() == core::DataType::UInt8)
                launch(kernels::launch_ppisp_warm_start_exposure_u8, p.target.ptr<uint8_t>());
            else
                launch(kernels::launch_ppisp_warm_start_exposure_f32, p.target.ptr<float>());
        }

        kernels::BilateralSliceMode slice_mode(const GridSliceParams& params) {
            return {.chw = params.layout == Layout::CHW,
                    .exposure_chroma = params.transform == GridTransform::ExposureChroma};
        }

        void grid_forward(In grid, In rgb, In shared_offset, Out output, const GridSliceParams& params,
                          const AppearanceCoordinates& coordinates, const bool clamp_01) {
            const auto stream = bind({&grid, &rgb, &shared_offset, &coordinates.uv}, {&output});
            const auto mode = slice_mode(params);
            kernels::launch_bilateral_grid_slice_forward(
                grid.ptr<float>(), kernels::FloatImageView(rgb), kernels::MutableFloatImageView(output),
                extent(grid, 2), extent(grid, 3), extent(grid, 4), extent(rgb, mode.chw ? 1 : 0),
                extent(rgb, mode.chw ? 2 : 1), shared_offset.ptr<float>(), mode, stream, native(coordinates), clamp_01);
        }

        void grid_backward(In grid, In rgb, In grad_output, In shared_offset, Out grad_grid, Out grad_rgb,
                           const GridSliceParams& params, const AppearanceCoordinates& coordinates,
                           const AppearanceGate& gate, In add_grad) {
            const BorrowedGradient output(grad_output), result(grad_rgb), added(add_grad);
            const auto stream = bind({&grid, &rgb, &grad_output, &shared_offset, &coordinates.uv, &gate.seal,
                                      &gate.alpha, &add_grad},
                                     {&grad_grid, &grad_rgb});
            const auto mode = slice_mode(params);
            kernels::launch_bilateral_grid_slice_backward(
                grid.ptr<float>(), kernels::FloatImageView(rgb), grad_output.ptr<float>(), grad_grid.ptr<float>(),
                grad_rgb.ptr<float>(), extent(grid, 2), extent(grid, 3), extent(grid, 4), extent(rgb, mode.chw ? 1 : 0),
                extent(rgb, mode.chw ? 2 : 1), shared_offset.ptr<float>(), mode, stream, native(coordinates),
                native(gate), data(add_grad));
            output.used_on(stream);
            if (grad_rgb.data_ptr() != grad_output.data_ptr())
                result.used_on(stream);
            added.used_on(stream);
        }

        void fused_forward(const AppearanceFrame& p, In grid, In rgb, In shared_offset, Out output,
                           const GridTransform transform, const AppearanceCoordinates& coordinates, const bool clamp_01) {
            const auto stream = bind({&p.exposure, &p.vignetting, &p.color, &p.crf, &grid, &rgb, &shared_offset,
                                      &coordinates.uv},
                                     {&output});
            kernels::launch_ppisp_bilateral_slice_forward_chw(
                native(p), grid.ptr<float>(), kernels::FloatImageView(rgb), kernels::MutableFloatImageView(output),
                extent(grid, 2), extent(grid, 3), extent(grid, 4), extent(rgb, 1), extent(rgb, 2),
                shared_offset.ptr<float>(), transform == GridTransform::ExposureChroma, stream, native(coordinates),
                clamp_01);
        }

        void fused_backward(const AppearanceFrame& p, In grid, In rgb, In grad_output, In shared_offset, Out grad_grid,
                            Out grad_middle, const GridTransform transform, const AppearanceCoordinates& coordinates,
                            const AppearanceGate& gate) {
            const BorrowedGradient output(grad_output);
            const auto stream = bind({&p.exposure, &p.vignetting, &p.color, &p.crf, &grid, &rgb, &grad_output,
                                      &shared_offset, &coordinates.uv, &gate.seal, &gate.alpha},
                                     {&grad_grid, &grad_middle});
            kernels::launch_ppisp_bilateral_slice_backward_chw(
                native(p), grid.ptr<float>(), kernels::FloatImageView(rgb), grad_output.ptr<float>(),
                grad_grid.ptr<float>(), grad_middle.ptr<float>(), extent(grid, 2), extent(grid, 3), extent(grid, 4),
                extent(rgb, 1), extent(rgb, 2), shared_offset.ptr<float>(), transform == GridTransform::ExposureChroma,
                stream, native(coordinates), native(gate));
            output.used_on(stream);
        }

        void grid_tv_forward(In grids, Out loss, Out reduction_temp, const int norm_n, const bool periodic) {
            const auto stream = bind({&grids}, {&loss, &reduction_temp});
            kernels::launch_bilateral_grid_tv_forward(
                grids.ptr<float>(), loss.ptr<float>(), reduction_temp.ptr<float>(), extent(grids, 0), extent(grids, 1),
                extent(grids, 2), extent(grids, 3), extent(grids, 4), norm_n, stream, periodic);
        }

        void grid_tv_backward(In grids, Out gradients, const float weight, const int norm_n, const bool periodic) {
            const auto stream = bind({&grids}, {&gradients});
            kernels::launch_bilateral_grid_tv_backward(
                grids.ptr<float>(), weight, gradients.ptr<float>(), extent(grids, 0), extent(grids, 1),
                extent(grids, 2), extent(grids, 3), extent(grids, 4), norm_n, stream, periodic);
        }

        void grid_project(Out grid, In identity, Out mean) {
            const auto stream = bind({&identity}, {&grid, &mean});
            kernels::launch_bilateral_grid_project_slice_in_place(
                grid.ptr<float>(), identity.ptr<float>(), data(mean), extent(grid, 1), extent(grid, 2), extent(grid, 3),
                extent(grid, 4), stream);
        }

        void grid_adam(Out grid, Out moment1, Out moment2, Out gradient, const AdamUpdateParams& p,
                       const float moment1_scale, const float moment2_scale, const bool zero_gradient) {
            const auto stream = bind({}, {&grid, &moment1, &moment2, &gradient});
            kernels::launch_bilateral_grid_adam_update(
                grid.ptr<float>(), moment1.ptr<float>(), moment2.ptr<float>(), gradient.ptr<float>(),
                static_cast<int>(grid.numel()), p.lr, p.beta1, p.beta2, p.bc1_rcp, p.bc2_sqrt_rcp, p.eps, stream,
                moment1_scale, moment2_scale, zero_gradient ? gradient.ptr<float>() : nullptr);
        }

        const AppearanceOps kCudaAppearanceOps{
            .ppisp_forward = ppisp_forward,
            .ppisp_backward = ppisp_backward,
            .ppisp_adam = ppisp_adam,
            .vignetting_step = vignetting_step,
            .frame_mean_regularization = frame_mean_regularization,
            .vignetting_regularization = vignetting_regularization,
            .crf_regularization = crf_regularization,
            .warm_start_exposure = warm_start_exposure,
            .warm_start_scratch_values = 2 * static_cast<size_t>(kernels::kPPISPWarmStartMaxBlocks),
            .grid_forward = grid_forward,
            .grid_backward = grid_backward,
            .fused_forward = fused_forward,
            .fused_backward = fused_backward,
            .grid_tv_forward = grid_tv_forward,
            .grid_tv_backward = grid_tv_backward,
            .grid_project = grid_project,
            .grid_adam = grid_adam,
        };
    } // namespace

    const gpu_ops::AppearanceOps& cuda_appearance_ops() { return kCudaAppearanceOps; }
} // namespace lfs::training
