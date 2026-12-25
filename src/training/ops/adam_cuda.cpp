/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/adam_cuda.hpp"

#include "adam_api.h"
#include "core/cuda_error.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor_cuda_interop.hpp"

#include <cstdint>
#include <stdexcept>

namespace lfs::training {
    namespace {

        using lfs::gpu_ops::AdamHyper;
        using lfs::gpu_ops::AdamMasks;
        using lfs::gpu_ops::AdamModifiers;
        using lfs::gpu_ops::JointCodecParams;
        using lfs::gpu_ops::JointLayout;
        using lfs::gpu_ops::JointStep;
        using lfs::gpu_ops::LazyRows;
        using lfs::gpu_ops::ShColorGradient;
        using lfs::gpu_ops::ShStepParams;
        using lfs::gpu_ops::Tensor;

        template <typename T>
        [[nodiscard]] const T* optional_ptr(const Tensor& tensor) {
            return tensor.is_valid() && tensor.numel() > 0 ? tensor.ptr<T>() : nullptr;
        }

        [[nodiscard]] int count(const Tensor& tensor) {
            return static_cast<int>(tensor.numel());
        }

        [[nodiscard]] fast_lfs::optimizer::JointContiguousBatchEntry batch_entry(const JointStep& step) {
            if (step.bits != 16) {
                throw std::runtime_error("CUDA Adam: moments must be 16-bit");
            }
            return {
                .param = step.parameter.ptr<float>(),
                .packed = step.packed.ptr<std::uint8_t>(),
                .bounds = step.bounds.ptr<float>(),
                .grad = optional_ptr<float>(step.gradient),
                .n_prims = step.primitives,
                .n_attr = step.attributes,
                .lr = step.lr,
                .bias_correction1_rcp = step.bc1_rcp,
                .bias_correction2_sqrt_rcp = step.bc2_sqrt_rcp,
                .apply_mean_step = step.apply_mean_step ? 1 : 0,
                .apply_screen_share = step.apply_screen_share ? 1 : 0,
            };
        }

        struct LazyTags {
            std::uint16_t* data = nullptr;
            int count = 0;
        };

        // Invalid tags mean a dense step.
        [[nodiscard]] LazyTags lazy_tags(const LazyRows& rows, const int primitives) {
            if (!rows.last_step.is_valid()) {
                return {};
            }
            if (rows.last_step.dtype() != lfs::core::DataType::UInt8 || rows.last_step.ndim() != 2 ||
                rows.last_step.size(1) != 2 || rows.last_step.size(0) < static_cast<size_t>(primitives)) {
                throw std::runtime_error("CUDA Adam: lazy step tags must be UInt8 [primitives, 2]");
            }
            auto tags = rows.last_step;
            return {reinterpret_cast<std::uint16_t*>(tags.ptr<std::uint8_t>()), static_cast<int>(tags.size(0))};
        }

        // Exportable storage can move on growth; resolve through its live block.
        [[nodiscard]] float* live_ptr(const Tensor& tensor) {
            return tensor.is_valid() ? static_cast<float*>(lfs::core::resolve_exportable_device_ptr(tensor)) : nullptr;
        }

        void adam_step_batch(
            const std::span<const JointStep> steps, const AdamMasks& masks,
            const AdamHyper& hyper, const AdamModifiers& modifiers) {
            fast_lfs::optimizer::JointContiguousBatchEntry entries[fast_lfs::optimizer::kMaxContiguousBatch];
            int n_entries = 0;
            for (const JointStep& step : steps) {
                if (!step.parameter.is_valid()) {
                    continue;
                }
                if (n_entries == fast_lfs::optimizer::kMaxContiguousBatch) {
                    throw std::runtime_error("adam_step_batch: too many steps");
                }
                entries[n_entries++] = batch_entry(step);
            }
            fast_lfs::optimizer::adam_step_joint_contiguous_batched(
                entries,
                n_entries,
                optional_ptr<bool>(masks.frozen),
                count(masks.frozen),
                modifiers.frozen_lr_scale,
                optional_ptr<bool>(masks.crop_damping),
                count(masks.crop_damping),
                modifiers.cropbox_lr_scale,
                hyper.beta1,
                hyper.beta2,
                hyper.eps,
                lfs::core::getCurrentCUDAStream(),
                optional_ptr<float>(masks.mean_step_scales),
                count(masks.mean_step_scales),
                modifiers.mean_step_median_extent,
                optional_ptr<bool>(masks.mean_step_far),
                count(masks.mean_step_far),
                optional_ptr<float>(masks.screen_share),
                count(masks.screen_share),
                modifiers.screen_share_limit,
                modifiers.screen_share_penalty,
                /*zero_grad=*/true);
        }

        void adam_step_lazy(
            const JointStep& sh0, const JointStep& rotation, const LazyRows& rows,
            const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers) {
            const auto tags = lazy_tags(rows, sh0.primitives);
            if (tags.data == nullptr) {
                throw std::runtime_error("CUDA Adam: a lazy step needs step tags");
            }
            fast_lfs::optimizer::adam_step_lazy_sh0_rot(
                batch_entry(sh0),
                batch_entry(rotation),
                tags.data,
                tags.count,
                rows.current_step,
                optional_ptr<bool>(masks.frozen),
                count(masks.frozen),
                modifiers.frozen_lr_scale,
                optional_ptr<bool>(masks.crop_damping),
                count(masks.crop_damping),
                modifiers.cropbox_lr_scale,
                hyper.beta1,
                hyper.beta2,
                hyper.eps,
                /*zero_grad=*/true,
                lfs::core::getCurrentCUDAStream());
        }

        void adam_settle(
            const JointStep& sh0, const JointStep& rotation, const LazyRows& rows,
            const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers) {
            const auto tags = lazy_tags(rows, sh0.primitives);
            if (tags.data == nullptr) {
                return;
            }
            const auto color = batch_entry(sh0);
            const auto turn = batch_entry(rotation);
            fast_lfs::optimizer::flush_lazy_geom_raw(
                color.param,
                color.packed,
                color.bounds,
                color.lr * color.bias_correction1_rcp,
                color.bias_correction2_sqrt_rcp,
                turn.param,
                turn.packed,
                turn.bounds,
                turn.lr * turn.bias_correction1_rcp,
                turn.bias_correction2_sqrt_rcp,
                tags.data,
                tags.count,
                rows.current_step,
                optional_ptr<bool>(masks.frozen),
                count(masks.frozen),
                modifiers.frozen_lr_scale,
                optional_ptr<bool>(masks.crop_damping),
                count(masks.crop_damping),
                modifiers.cropbox_lr_scale,
                sh0.primitives,
                hyper.beta1,
                hyper.beta2,
                hyper.eps,
                lfs::core::getCurrentCUDAStream());
        }

        void adam_step_sh_lazy(
            Tensor& parameter, Tensor& packed, Tensor& bounds, Tensor& value_bounds,
            const Tensor& gradient, const ShColorGradient* const color, const LazyRows& rows,
            const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers,
            const ShStepParams& params) {
            fast_lfs::optimizer::ShNColorGradSource source;
            if (color != nullptr) {
                source = {
                    .color_grad = color->color_gradient.ptr<float>(),
                    .color_stride = static_cast<std::uint32_t>(color->color_gradient.size(1)),
                    .means = color->means.ptr<float>(),
                    .viewmat = color->view.ptr<float>(),
                };
            }
            const auto tags = lazy_tags(rows, params.primitives);
            fast_lfs::optimizer::adam_step_shN_joint_from_grad(
                live_ptr(parameter),
                packed.ptr<std::uint8_t>(),
                bounds.ptr<float>(),
                live_ptr(value_bounds),
                color == nullptr ? gradient.ptr<float>() : nullptr,
                optional_ptr<bool>(masks.frozen),
                count(masks.frozen),
                modifiers.frozen_lr_scale,
                optional_ptr<bool>(masks.crop_damping),
                count(masks.crop_damping),
                modifiers.cropbox_lr_scale,
                params.primitives,
                params.layout_slots,
                params.active_bases,
                params.value_bits,
                params.value_cells,
                params.step_size,
                hyper.beta1,
                hyper.beta2,
                hyper.eps,
                params.bc2_sqrt_rcp,
                lfs::core::getCurrentCUDAStream(),
                /*zero_grad=*/true,
                tags.data,
                tags.count,
                tags.data != nullptr ? rows.current_step : 0u,
                color != nullptr ? &source : nullptr);
        }

        void adam_step_sh(
            Tensor& parameter, Tensor& packed, Tensor& bounds, Tensor& value_bounds,
            const Tensor& gradient, const AdamMasks& masks,
            const AdamHyper& hyper, const AdamModifiers& modifiers,
            const ShStepParams& params) {
            adam_step_sh_lazy(parameter, packed, bounds, value_bounds, gradient, nullptr, {},
                              masks, hyper, modifiers, params);
        }

        void adam_settle_sh(
            Tensor& parameter, Tensor& packed, Tensor& bounds, Tensor& value_bounds, const LazyRows& rows,
            const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers,
            const ShStepParams& params) {
            const auto tags = lazy_tags(rows, params.primitives);
            if (tags.data == nullptr) {
                return;
            }
            fast_lfs::optimizer::flush_lazy_shN_raw(
                live_ptr(parameter),
                packed.ptr<std::uint8_t>(),
                bounds.ptr<float>(),
                live_ptr(value_bounds),
                optional_ptr<bool>(masks.frozen),
                count(masks.frozen),
                modifiers.frozen_lr_scale,
                optional_ptr<bool>(masks.crop_damping),
                count(masks.crop_damping),
                modifiers.cropbox_lr_scale,
                params.primitives,
                params.layout_slots,
                params.active_bases,
                params.value_bits,
                params.value_cells,
                params.step_size,
                hyper.beta1,
                hyper.beta2,
                hyper.eps,
                params.bc2_sqrt_rcp,
                tags.data,
                tags.count,
                rows.current_step,
                lfs::core::getCurrentCUDAStream());
        }

        void adam_tighten_sh_bounds(Tensor& packed, Tensor& bounds, const int primitives, const int layout_slots) {
            fast_lfs::optimizer::tighten_shN_joint_bounds(
                packed.ptr<std::uint8_t>(),
                bounds.ptr<float>(),
                primitives,
                layout_slots,
                lfs::core::getCurrentCUDAStream());
        }

        void adam_encode_zero(
            Tensor& packed, Tensor& bounds, const Tensor& indices,
            const JointCodecParams& params) {
            const bool swizzled_sh = params.layout == JointLayout::SwizzledSH;
            const fast_lfs::optimizer::JointZeroBatchEntry entry{
                .packed = packed.ptr<std::uint8_t>(),
                .bounds = bounds.ptr<float>(),
                .cells_per_row = params.attributes_or_slots * (swizzled_sh ? 4 : 1),
                .bits = params.bits,
                .swizzled_sh = swizzled_sh,
            };
            fast_lfs::optimizer::joint_encode_zero_at_indices(
                &entry, 1, indices.ptr<int64_t>(), count(indices), params.primitives,
                lfs::core::getCurrentCUDAStream());
        }

        const lfs::gpu_ops::AdamOps kCudaAdamOps{
            .step_batch = adam_step_batch,
            .step_sh = adam_step_sh,
            .encode_zero = adam_encode_zero,
            .clears_gradients = true,
            .lazy = true,
            .step_lazy = adam_step_lazy,
            .settle = adam_settle,
            .step_sh_lazy = adam_step_sh_lazy,
            .settle_sh = adam_settle_sh,
            .tighten_sh_bounds = adam_tighten_sh_bounds,
        };

    } // namespace

    const lfs::gpu_ops::AdamOps& cuda_adam_ops() {
        return kCudaAdamOps;
    }

} // namespace lfs::training
