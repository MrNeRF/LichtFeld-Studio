/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/photometric_cuda.hpp"

#include "core/tensor_cuda_interop.hpp"
#include "lfs/kernels/ssim.cuh"
#include "training/kernels/l1_loss.cuh"
#include "training/kernels/loss_tensor_contract.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace lfs::training {
    namespace {

        struct CudaPhotoState : lfs::gpu_ops::BackendState {
            kernels::LossWorkspaceArena arena;
            lfs::core::Tensor grad_buffer;
            lfs::core::Tensor loss_scalar;
            lfs::core::Tensor l1_reduction;
            size_t l1_blocks = 0;
            kernels::SSIMMapWorkspace error_maps;
            kernels::MaskedL1SSIMValueWorkspace value;
            // The last decoupled evaluate's raw-render gradient, added by add_raw_gradient.
            std::optional<kernels::DecoupledRawGradient> raw_gradient;
            // Keeps the last allocating metric's inputs alive until the next call.
            std::vector<lfs::core::Tensor> metric_keep;
            lfs::core::RankedDims l1_dims;
            bool l1_ready = false;

            void ensure_l1(const lfs::core::TensorShape& shape, const size_t num_blocks) {
                const lfs::core::RankedDims& dims = shape.dims();
                if (l1_ready && l1_dims == dims && l1_blocks == num_blocks) {
                    return;
                }
                grad_buffer = lfs::core::Tensor::empty(shape, lfs::core::Device::GPU);
                loss_scalar = lfs::core::Tensor::zeros({1}, lfs::core::Device::GPU);
                if (num_blocks > 0) {
                    l1_reduction = lfs::core::Tensor::empty({num_blocks}, lfs::core::Device::GPU);
                }
                l1_dims = dims;
                l1_blocks = num_blocks;
                l1_ready = true;
            }
        };

        template <typename Fn>
        void dispatch_target_ptr(const lfs::core::Tensor& target, Fn&& fn) {
            if (target.dtype() == lfs::core::DataType::UInt8) {
                fn(target.ptr<uint8_t>());
            } else {
                fn(target.ptr<float>());
            }
        }

        [[nodiscard]] CudaPhotoState& state_of(lfs::gpu_ops::PhotoSaved& saved) {
            if (!saved.backend) {
                throw std::logic_error("photometric op called without a created state");
            }
            return static_cast<CudaPhotoState&>(*saved.backend);
        }

        [[nodiscard]] const CudaPhotoState* state_of(const lfs::gpu_ops::PhotoSaved& saved) {
            return static_cast<const CudaPhotoState*>(saved.backend.get());
        }

        void publish_maps(lfs::gpu_ops::PhotoSaved& saved,
                          const lfs::core::Tensor& ssim_map,
                          const lfs::core::Tensor& cs_map) {
            saved.ssim_map = ssim_map;
            saved.cs_map = cs_map;
        }

        void squeeze_batch(lfs::core::Tensor& gradient, const lfs::core::Tensor& image) {
            if (image.ndim() == 3 && gradient.is_valid()) {
                gradient = gradient.squeeze(0);
            }
        }

        [[nodiscard]] size_t reserved_bytes(const lfs::core::Tensor& tensor) {
            if (!tensor.is_valid()) {
                return 0;
            }
            if (tensor.capacity() == 0 || tensor.ndim() == 0) {
                return tensor.bytes();
            }
            size_t row_elems = 1;
            if (tensor.ndim() > 1) {
                for (size_t dim = 1; dim < tensor.ndim(); ++dim) {
                    row_elems *= tensor.shape()[dim];
                }
            }
            return tensor.capacity() * row_elems * lfs::core::dtype_size(tensor.dtype());
        }

        void keep_metric(CudaPhotoState& state, std::vector<lfs::core::Tensor> tensors) {
            state.metric_keep = std::move(tensors);
        }

        lfs::gpu_ops::State photo_create() {
            return std::make_unique<CudaPhotoState>();
        }

        [[nodiscard]] kernels::DensifyMap native(const gpu_ops::PhotoMaps maps) {
            switch (maps) {
            case gpu_ops::PhotoMaps::None: return kernels::DensifyMap::None;
            case gpu_ops::PhotoMaps::Ssim: return kernels::DensifyMap::Ssim;
            case gpu_ops::PhotoMaps::ContrastStructure: return kernels::DensifyMap::ContrastStructure;
            case gpu_ops::PhotoMaps::Both: break;
            }
            return kernels::DensifyMap::Both;
        }

        [[nodiscard]] const float* device_denominator(const gpu_ops::PhotoParams& params) {
            if (!params.gpu_denominator.is_valid())
                return nullptr;
            params.gpu_denominator.sync_to_stream(core::getCurrentCUDAStream());
            return params.gpu_denominator.ptr<float>();
        }

        // A denominator on the GPU leaves no host value to report.
        void publish_denominator(gpu_ops::PhotoSaved& saved, const float value, const bool on_host) {
            saved.mask_denominator = on_host ? value : 0.f;
            saved.empty_mask = on_host && value <= kernels::SSIM_EPSILON;
        }

        void photo_evaluate(
            lfs::gpu_ops::PhotoSaved& saved,
            const lfs::gpu_ops::Tensor& corrected,
            const lfs::gpu_ops::Tensor& raw,
            const lfs::gpu_ops::Tensor& target,
            const lfs::gpu_ops::Tensor& mask,
            const lfs::gpu_ops::PhotoParams& params,
            lfs::gpu_ops::Tensor& loss,
            lfs::gpu_ops::Tensor& grad_corrected,
            lfs::gpu_ops::Tensor& grad_raw) {
            auto& state = state_of(saved);
            kernels::validate_loss_weight(params.ssim_weight);
            state.raw_gradient.reset();
            saved.empty_mask = false;
            grad_raw = {};
            const auto densify_map = native(params.maps);
            state.arena.set_want_cs_map(densify_map == kernels::DensifyMap::ContrastStructure ||
                                        densify_map == kernels::DensifyMap::Both);
            const float* const denominator = device_denominator(params);
            auto error_map = params.error_map;
            auto* const error_out = error_map.is_valid() ? &error_map : nullptr;

            // Window validity is a feature of the blur-tolerant pass, which without blur is the plain loss.
            if (params.blur_sigma > 0 || params.window_validity.is_valid()) {
                const bool decoupled = params.path == gpu_ops::PhotoPath::Decoupled || params.path == gpu_ops::PhotoPath::MaskedDecoupled;
                const bool masked = params.path == gpu_ops::PhotoPath::MaskedFused || params.path == gpu_ops::PhotoPath::MaskedDecoupled;
                auto result = kernels::blur_tolerant_loss(corrected, decoupled ? raw : core::Tensor{}, target, masked ? mask : core::Tensor{},
                                                          params.ssim_weight, params.blur_sigma, state.arena, params.denominator,
                                                          params.window_validity, 0, densify_map, denominator, error_out,
                                                          params.error_map_square, params.error_map_contrast);
                if (masked)
                    publish_denominator(saved, result.mask_sum_value, denominator == nullptr);
                loss = result.loss;
                grad_corrected = result.grad_corrected;
                squeeze_batch(grad_corrected, corrected);
                state.raw_gradient = std::move(result.raw);
                if (masked)
                    publish_maps(saved, state.arena.masked_decoupled().ssim_map, state.arena.masked_decoupled().cs_map);
                else
                    publish_maps(saved, state.arena.decoupled().ssim_map, state.arena.decoupled().cs_map);
            } else
                switch (params.path) {
                case lfs::gpu_ops::PhotoPath::L1: {
                    auto [rendered_4d, gt_4d] = kernels::prepare_loss_images(corrected, target);
                    const size_t count = rendered_4d.numel();
                    const size_t num_blocks = std::min((count + 255) / 256, size_t{1024});
                    state.ensure_l1(rendered_4d.shape(), num_blocks);
                    const auto stream = core::getCurrentCUDAStream();
                    for (auto* buffer : {&state.grad_buffer, &state.loss_scalar, &state.l1_reduction}) {
                        if (buffer->is_valid()) {
                            buffer->sync_to_stream(stream);
                            if (buffer->stream() != stream)
                                buffer->set_stream(stream);
                        }
                    }
                    lfs::core::pin_operands({&rendered_4d, &gt_4d});
                    dispatch_target_ptr(gt_4d, [&](auto* gt_ptr) {
                        kernels::launch_fused_l1_loss(
                            kernels::FloatImageView(rendered_4d),
                            gt_ptr,
                            state.grad_buffer.ptr<float>(),
                            state.loss_scalar.ptr<float>(),
                            state.l1_reduction.ptr<float>(),
                            count,
                            stream);
                    });
                    if (error_out) {
                        kernels::ssim_error_map_forward(corrected, target, state.error_maps, error_map,
                                                        params.error_map_contrast);
                        if (params.error_map_square)
                            error_map.mul_(error_map);
                    }
                    grad_corrected = state.grad_buffer;
                    loss = state.loss_scalar;
                    squeeze_batch(grad_corrected, corrected);
                    break;
                }
                case lfs::gpu_ops::PhotoPath::SSIM: {
                    // ssim_forward prepares the images and sizes the workspace.
                    auto& workspace = state.arena.pure_ssim();
                    auto [ssim_value, ssim_ctx] = kernels::ssim_forward(
                        corrected, target, workspace, params.valid_padding);
                    auto loss_tensor =
                        lfs::core::Tensor::full({1}, 1.0f, lfs::core::Device::GPU) - ssim_value;
                    loss = loss_tensor;
                    grad_corrected = kernels::ssim_backward(ssim_ctx, workspace, -1.0f);
                    squeeze_batch(grad_corrected, corrected);
                    publish_maps(saved, workspace.ssim_map, workspace.cs_map);
                    if (error_out)
                        kernels::launch_ssim_to_error_map(
                            params.error_map_contrast ? workspace.cs_map : workspace.ssim_map, error_map,
                            params.error_map_square);
                    break;
                }
                case lfs::gpu_ops::PhotoPath::Fused: {
                    // fused_l1_ssim_* prepares the images and sizes the workspace.
                    auto& workspace = state.arena.fused();
                    auto [loss_tensor, fused_ctx] = kernels::fused_l1_ssim_forward(
                        corrected, target, params.ssim_weight, workspace, params.valid_padding, error_out,
                        params.error_map_square, params.error_map_contrast);
                    grad_corrected = kernels::fused_l1_ssim_backward(fused_ctx, workspace);
                    loss = loss_tensor;
                    squeeze_batch(grad_corrected, corrected);
                    publish_maps(saved, workspace.ssim_map, workspace.cs_map);
                    break;
                }
                case lfs::gpu_ops::PhotoPath::Decoupled: {
                    auto& workspace = state.arena.decoupled();
                    auto [loss_tensor, ctx] = kernels::decoupled_fused_l1_ssim_forward(
                        corrected, raw, target, params.ssim_weight, workspace, params.valid_padding, error_out,
                        params.error_map_square, params.error_map_contrast);
                    auto grads = kernels::decoupled_fused_l1_ssim_backward(ctx, workspace);
                    loss = loss_tensor;
                    grad_corrected = grads.grad_corrected;
                    state.raw_gradient = kernels::decoupled_raw_gradient(ctx);
                    if (corrected.ndim() == 3) {
                        grad_corrected = grad_corrected.squeeze(0);
                    }
                    publish_maps(saved, workspace.ssim_map, workspace.cs_map);
                    break;
                }
                case lfs::gpu_ops::PhotoPath::MaskedFused: {
                    auto& workspace = state.arena.masked_fused();
                    auto [loss_tensor, ctx] = kernels::masked_fused_l1_ssim_forward(
                        corrected, target, mask, params.ssim_weight, workspace, params.denominator, denominator,
                        error_out, params.error_map_square, params.error_map_contrast);
                    publish_denominator(saved, ctx.mask_sum_value, denominator == nullptr);
                    grad_corrected = kernels::masked_fused_l1_ssim_backward(ctx, workspace);
                    loss = loss_tensor;
                    if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                        grad_corrected = grad_corrected.squeeze(0);
                    }
                    publish_maps(saved, workspace.ssim_map, workspace.cs_map);
                    break;
                }
                case lfs::gpu_ops::PhotoPath::MaskedDecoupled: {
                    auto& workspace = state.arena.masked_decoupled();
                    auto [loss_tensor, ctx] = kernels::masked_decoupled_fused_l1_ssim_forward(
                        corrected, raw, target, mask, params.ssim_weight, workspace, params.denominator, denominator,
                        error_out, params.error_map_square, params.error_map_contrast);
                    publish_denominator(saved, ctx.mask_sum_value, denominator == nullptr);
                    auto grads = kernels::masked_decoupled_fused_l1_ssim_backward(ctx, workspace);
                    loss = loss_tensor;
                    grad_corrected = grads.grad_corrected;
                    state.raw_gradient = kernels::decoupled_raw_gradient(ctx);
                    if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                        grad_corrected = grad_corrected.squeeze(0);
                    }
                    publish_maps(saved, workspace.ssim_map, workspace.cs_map);
                    break;
                }
                }
            // A gradient that is there already goes to the caller, who can add it in the appearance backward.
            if (state.raw_gradient && (params.calibration_fit || state.raw_gradient->precomputed.is_valid())) {
                if (state.raw_gradient->precomputed.is_valid())
                    grad_raw = state.raw_gradient->precomputed;
                else {
                    grad_raw = core::Tensor::from_blob(
                        state.arena.take_step_scratch(grad_corrected.numel() * sizeof(float), "loss.raw_gradient"),
                        grad_corrected.shape(), core::Device::GPU, core::DataType::Float32,
                        core::getCurrentCUDAStream());
                    kernels::compute_decoupled_raw_gradient(*state.raw_gradient, grad_raw);
                }
                squeeze_batch(grad_raw, corrected);
                state.raw_gradient.reset();
            }
        }

        void photo_masked_value(gpu_ops::PhotoSaved& saved, const core::Tensor& corrected, const core::Tensor& raw,
                                const core::Tensor& target, const core::Tensor& mask,
                                const gpu_ops::PhotoParams& params, core::Tensor& loss) {
            auto& state = state_of(saved);
            kernels::masked_fused_l1_ssim_value(corrected, raw, target, mask, params.ssim_weight, state.value,
                                                params.denominator, device_denominator(params));
            loss = state.value.loss;
        }

        lfs::gpu_ops::Tensor photo_metric(
            lfs::gpu_ops::PhotoSaved& saved,
            const lfs::gpu_ops::Tensor& predicted,
            const lfs::gpu_ops::Tensor& target,
            const bool maps,
            const bool valid_padding) {
            auto& state = state_of(saved);
            if (maps) {
                auto result = kernels::ssim_forward_map(predicted, target, valid_padding);
                publish_maps(saved, result.ssim_map, result.cs_map);
                auto value = result.ssim_value;
                keep_metric(state, {
                                       result.ssim_map,
                                       result.cs_map,
                                       result.ssim_value,
                                       result.ctx.img1,
                                       result.ctx.img2,
                                       result.ctx.dm_dmu1,
                                       result.ctx.dm_dsigma1_sq,
                                       result.ctx.dm_dsigma12,
                                   });
                return value;
            }

            auto [value, ctx] = kernels::ssim_forward(predicted, target, valid_padding);
            keep_metric(state, {
                                   value,
                                   ctx.img1,
                                   ctx.img2,
                                   ctx.dm_dmu1,
                                   ctx.dm_dsigma1_sq,
                                   ctx.dm_dsigma12,
                               });
            return value;
        }

        lfs::gpu_ops::Tensor photo_masked_metric_map(
            const lfs::gpu_ops::Tensor& predicted,
            const lfs::gpu_ops::Tensor& target,
            const lfs::gpu_ops::Tensor& mask) {
            return kernels::masked_ssim_map_forward(predicted, target, mask);
        }

        void photo_error_map(
            lfs::gpu_ops::PhotoSaved& saved,
            const lfs::gpu_ops::Tensor& predicted,
            const lfs::gpu_ops::Tensor& target,
            lfs::gpu_ops::Tensor& error,
            const bool contrast_structure_only) {
            kernels::ssim_error_map_forward(
                predicted, target, state_of(saved).error_maps, error, contrast_structure_only);
        }

        void photo_map_to_error(const lfs::gpu_ops::Tensor& map, lfs::gpu_ops::Tensor& error) {
            kernels::launch_ssim_to_error_map(map, error);
        }

        void photo_add_raw_gradient(lfs::gpu_ops::PhotoSaved& saved, lfs::gpu_ops::Tensor& grad_image) {
            if (!saved.backend) {
                return;
            }
            auto& state = state_of(saved);
            if (state.raw_gradient && grad_image.is_valid()) {
                kernels::accumulate_decoupled_raw_gradient(*state.raw_gradient, grad_image);
            }
            state.raw_gradient.reset();
            saved.empty_mask = false;
        }

        lfs::gpu_ops::PhotoWorkspaceBytes photo_workspace_bytes(const lfs::gpu_ops::PhotoSaved& saved) {
            const CudaPhotoState* state = state_of(saved);
            if (!state) {
                return {};
            }
            return lfs::gpu_ops::PhotoWorkspaceBytes{
                .required = state->arena.required_bytes(),
                .allocated = state->arena.allocated_bytes(),
                .error_map = reserved_bytes(state->error_maps.ssim_map),
            };
        }

        void photo_shrink_to_required(lfs::gpu_ops::PhotoSaved& saved) {
            if (saved.backend) {
                state_of(saved).raw_gradient.reset();
                state_of(saved).arena.shrink_to_required();
            }
        }

        void photo_reset(lfs::gpu_ops::PhotoSaved& saved) {
            if (saved.backend) {
                state_of(saved).raw_gradient.reset();
                state_of(saved).arena.reset();
                state_of(saved).value = {};
            }
        }

        const lfs::gpu_ops::PhotometricOps kCudaPhotometricOps{
            .create = photo_create,
            .evaluate = photo_evaluate,
            .metric = photo_metric,
            .masked_metric_map = photo_masked_metric_map,
            .error_map = photo_error_map,
            .map_to_error = photo_map_to_error,
            .workspace_bytes = photo_workspace_bytes,
            .shrink_to_required = photo_shrink_to_required,
            .reset = photo_reset,
            .add_raw_gradient = photo_add_raw_gradient,
            .bind_step_scratch = [](gpu_ops::PhotoSaved& saved, const gpu_ops::StepScratchAllocator& alloc) {
                if (alloc)
                    state_of(saved).arena.bind_step_scratch([alloc](size_t bytes) { return alloc(bytes).native; });
                else
                    state_of(saved).arena.release_step_scratch();
            },
            .fused_error_map = true,
            .gpu_denominator = true,
            .window_validity = true,
            .masked_value = photo_masked_value,
        };

    } // namespace

    const lfs::gpu_ops::PhotometricOps& cuda_photometric_ops() {
        return kCudaPhotometricOps;
    }

} // namespace lfs::training
