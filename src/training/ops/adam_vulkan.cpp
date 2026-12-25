/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/adam_vulkan.hpp"

#include "core/assert.hpp"
#include "core/tensor/backend/vulkan/vk_context.hpp"
#include "core/tensor/backend/vulkan/vk_ops_common.hpp"
#include "vulkan/lazy_adam.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <stdexcept>
#include <vector>

namespace lfs::training {
    namespace {
        using namespace lfs::core::internal;
        using namespace lfs::gpu_ops;

        struct Params {
            uint64_t parameter, packed, bounds, gradient, value_bounds;
            uint64_t frozen, crop, screen_share;
            uint64_t indices, scratch;
            uint32_t primitives, attributes, bits, operation;
            uint32_t slots, active_bases, value_bits, value_cells;
            uint32_t index_count, layout, entry_count, stage;
            uint32_t frozen_count, crop_count;
            uint32_t screen_count;
            float lr, bc1, bc2, beta1, beta2, eps;
            float frozen_scale, crop_scale;
            float screen_limit, screen_penalty, step_size;
            uint64_t mean_scales, mean_far;
            uint32_t mean_scale_count, mean_far_count;
            float mean_median;
            uint32_t color_stride;
            uint64_t color, means, view;
        };
        static_assert(sizeof(Params) == 240);
        static_assert(offsetof(Params, primitives) == 80);
        static_assert(offsetof(Params, lr) == 140);

        // Bits of Params::entry_count.
        constexpr uint32_t kMeanStep = 1, kScreenShare = 2, kClearGradient = 4;

        using vulkan::address;
        using vulkan::ref;

        // `groups` covers every block; the shader strides where a device allows fewer.
        void launch(const Params& params, const std::span<const StorageRef> reads,
                    const std::span<const StorageRef> writes, const uint32_t groups) {
            if (groups == 0)
                return;
            vulkan::dispatch("adam", params, reads, writes,
                             std::min(groups, acquire_vulkan_context()->caps().max_workgroup_count[0]), params.operation);
        }

        uint32_t groups(const size_t work) {
            const auto context = acquire_vulkan_context();
            return vk::dispatch_groups(*context, work);
        }

        template <typename T>
        uint64_t optional(const Tensor& tensor) {
            (void)sizeof(T);
            return tensor.is_valid() && tensor.numel() != 0 ? address(tensor) : 0;
        }

        uint32_t optional_count(const Tensor& tensor) {
            return tensor.is_valid() ? vk::checked_u32(tensor.numel(), "Adam mask count exceeds 32-bit indexing") : 0;
        }

        void step_rows(std::span<const JointStep> steps, const AdamMasks& masks,
                       const AdamHyper& hyper, const AdamModifiers& modifiers, const bool fused) {
            std::vector<const JointStep*> present;
            for (const auto& step : steps) {
                if (step.parameter.is_valid())
                    present.push_back(&step);
            }
            if (present.empty())
                return;
            if (present.size() > 6)
                throw std::runtime_error("adam_step_batch: too many steps");
            for (const JointStep* step : present) {
                if (step->bits != 16 && !(fused && step->bits == 8))
                    throw std::runtime_error("adam_step_batch: moments must be 16-bit");
                LFS_ASSERT_MSG(step->primitives > 0 && step->attributes > 0 && step->attributes <= 16,
                               "Vulkan Adam rows require 1..16 attributes and positive rows");
                Params p{};
                p.parameter = address(step->parameter);
                p.packed = address(step->packed);
                p.bounds = address(step->bounds);
                p.gradient = address(step->gradient);
                p.frozen = optional<bool>(masks.frozen);
                p.crop = optional<bool>(masks.crop_damping);

                p.screen_share = optional<float>(masks.screen_share);
                p.frozen_count = optional_count(masks.frozen);
                p.crop_count = optional_count(masks.crop_damping);

                p.screen_count = optional_count(masks.screen_share);
                p.primitives = vk::checked_u32(step->primitives, "Adam row count exceeds 32-bit indexing");
                p.attributes = static_cast<uint32_t>(step->attributes);
                p.bits = static_cast<uint32_t>(step->bits);
                p.operation = 0;
                p.lr = step->lr;
                p.bc1 = step->bc1_rcp;
                p.bc2 = step->bc2_sqrt_rcp;
                p.beta1 = hyper.beta1;
                p.beta2 = hyper.beta2;
                p.eps = hyper.eps;
                p.frozen_scale = modifiers.frozen_lr_scale;
                p.crop_scale = modifiers.cropbox_lr_scale;

                p.screen_limit = modifiers.screen_share_limit;
                p.screen_penalty = modifiers.screen_share_penalty;
                p.entry_count = (step->apply_screen_share ? kScreenShare : 0u) | (step->apply_mean_step ? kMeanStep : 0u) |
                                // The FastGS backward steps from gradients it overwrites on every frame.
                                (fused ? 0u : kClearGradient);
                p.mean_scales = optional<float>(masks.mean_step_scales);
                p.mean_far = optional<bool>(masks.mean_step_far);
                p.mean_scale_count = optional_count(masks.mean_step_scales);
                p.mean_far_count = optional_count(masks.mean_step_far);
                p.mean_median = modifiers.mean_step_median_extent;
                std::vector<StorageRef> reads{ref(step->parameter), ref(step->packed), ref(step->bounds),
                                              ref(step->gradient)};
                for (const Tensor* tensor : {&masks.frozen, &masks.crop_damping, &masks.screen_share,
                                             &masks.mean_step_scales, &masks.mean_step_far}) {
                    if (tensor->is_valid() && tensor->numel() != 0)
                        reads.push_back(ref(*tensor));
                }
                std::vector<StorageRef> writes{ref(step->parameter), ref(step->packed), ref(step->bounds)};
                if (!fused)
                    writes.push_back(ref(step->gradient));
                launch(p, reads, writes, (p.primitives + 255u) / 256u);
            }
        }

        void step_batch(std::span<const JointStep> steps, const AdamMasks& masks,
                        const AdamHyper& hyper, const AdamModifiers& modifiers) {
            step_rows(steps, masks, hyper, modifiers, false);
        }

        void check_color(const ShColorGradient& color, const size_t rows) {
            const auto& gradient = color.color_gradient;
            LFS_ASSERT_MSG(gradient.is_valid() && gradient.dtype() == core::DataType::Float32 && gradient.is_contiguous() &&
                               gradient.ndim() == 2 && gradient.shape()[0] == rows && gradient.shape()[1] >= 3,
                           "SH Adam needs one contiguous float32 row of color gradients per splat");
            LFS_ASSERT_MSG(color.means.is_valid() && color.means.numel() == rows * 3 && color.view.is_valid() && color.view.numel() == 16,
                           "SH Adam needs the positions and the 4x4 view the colors were evaluated with");
        }

        // A null `color` reads the stored gradient, which `clear` empties.
        void step_sh_dense(Out parameter, Out packed, Out bounds, Out value_bounds, In gradient, const ShColorGradient* color,
                           const AdamMasks& masks, const AdamHyper& hyper,
                           const AdamModifiers& modifiers, const ShStepParams& step, const bool clear) {
            if (step.primitives <= 0 || step.layout_slots <= 0)
                return;
            LFS_ASSERT_MSG(step.active_bases == 4 || step.active_bases == 9 || step.active_bases == 16,
                           "Vulkan SH Adam active_bases must be 4, 9, or 16");
            LFS_ASSERT_MSG(step.value_bits == 0 || step.value_bits == 16,
                           "Vulkan SH Adam value_bits must be 0 or 16");
            Params p{};
            p.parameter = address(parameter);
            p.packed = address(packed);
            p.bounds = address(bounds);
            p.gradient = color ? 0 : address(gradient);
            p.value_bounds = optional<float>(value_bounds);
            p.frozen = optional<bool>(masks.frozen);
            p.crop = optional<bool>(masks.crop_damping);
            p.primitives = static_cast<uint32_t>(step.primitives);
            p.slots = static_cast<uint32_t>(step.layout_slots);
            p.active_bases = static_cast<uint32_t>(step.active_bases);
            p.value_bits = static_cast<uint32_t>(step.value_bits);
            p.value_cells = static_cast<uint32_t>(step.value_cells);
            p.frozen_count = optional_count(masks.frozen);
            p.crop_count = optional_count(masks.crop_damping);
            p.bits = 8;
            p.operation = 1;
            p.lr = step.step_size;
            p.step_size = step.step_size;
            p.bc2 = step.bc2_sqrt_rcp;
            p.beta1 = hyper.beta1;
            p.beta2 = hyper.beta2;
            p.eps = hyper.eps;
            p.frozen_scale = modifiers.frozen_lr_scale;
            p.crop_scale = modifiers.cropbox_lr_scale;
            p.entry_count = clear && !color ? kClearGradient : 0;
            std::vector<StorageRef> reads{ref(parameter), ref(packed), ref(bounds)};
            std::vector<StorageRef> writes{ref(parameter), ref(packed), ref(bounds)};
            if (color) {
                check_color(*color, p.primitives);
                p.color = address(color->color_gradient);
                p.color_stride = uint32_t(color->color_gradient.shape()[1]);
                p.means = address(color->means);
                p.view = address(color->view);
                for (const Tensor* tensor : {&color->color_gradient, &color->means, &color->view})
                    reads.push_back(ref(*tensor));
            } else {
                reads.push_back(ref(gradient));
                if (clear)
                    writes.push_back(ref(gradient));
            }
            if (value_bounds.is_valid()) {
                reads.push_back(ref(value_bounds));
                writes.push_back(ref(value_bounds));
            }
            for (const Tensor* tensor : {&masks.frozen, &masks.crop_damping}) {
                if (tensor->is_valid() && tensor->numel() != 0)
                    reads.push_back(ref(*tensor));
            }
            launch(p, reads, writes, (p.primitives + 255u) / 256u);
        }

        void step_sh(Out parameter, Out packed, Out bounds, Out value_bounds, In gradient,
                     const AdamMasks& masks, const AdamHyper& hyper,
                     const AdamModifiers& modifiers, const ShStepParams& step) {
            step_sh_dense(parameter, packed, bounds, value_bounds, gradient, nullptr, masks, hyper, modifiers, step, true);
        }

        using vulkan::LazyOperation;
        using vulkan::LazyStep;

        // Binds sh0 and rotation, which share their step tags. The absent one is skipped.
        LazyStep lazy_rows(const JointStep& sh0, const JointStep& rotation, const LazyRows& lazy,
                           const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers, const bool gradients) {
            const auto& any = sh0.parameter.is_valid() ? sh0 : rotation;
            LazyStep step(any.parameter.is_valid() ? size_t(any.primitives) : 0, hyper);
            for (const auto& [slot, row, attributes] : {std::tuple{AdamSlot::Sh0, &sh0, 3}, std::tuple{AdamSlot::Rotation, &rotation, 4}}) {
                if (!row->parameter.is_valid())
                    continue;
                LFS_ASSERT_MSG(row->bits == 16 && row->attributes == attributes && row->primitives == any.primitives,
                               std::format("Lazy Adam steps rows of {} values with 16-bit moments", attributes));
                LFS_ASSERT_MSG(!row->apply_screen_share && !row->apply_mean_step, "Lazy Adam has no screen share or mean step factor");
                step.group(slot, row->parameter, row->packed, row->bounds, row->lr * row->bc1_rcp, row->bc2_sqrt_rcp);
                step.masks(slot, masks.frozen, modifiers.frozen_lr_scale, masks.crop_damping, modifiers.cropbox_lr_scale);
                if (gradients)
                    step.push.gradients[static_cast<size_t>(slot)] = step.write(row->gradient);
            }
            if (step.push.rows != 0) {
                step.row_tags(lazy);
                LFS_ASSERT_MSG(step.push.row_tag_count != 0, "Lazy Adam needs the rows' step tags");
                step.push.seed = lazy.current_step;
            }
            return step;
        }

        void step_lazy(const JointStep& sh0, const JointStep& rotation, const LazyRows& lazy,
                       const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers) {
            lazy_rows(sh0, rotation, lazy, masks, hyper, modifiers, true).run(LazyOperation::StepRows);
        }

        void settle(const JointStep& sh0, const JointStep& rotation, const LazyRows& lazy,
                    const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers) {
            lazy_rows(sh0, rotation, lazy, masks, hyper, modifiers, false).run(LazyOperation::SettleRows);
        }

        uint32_t rest_bands(const int slots) {
            LFS_ASSERT_MSG(slots == 3 || slots == 6 || slots == 12, std::format("SH-rest rows have 3, 6 or 12 slots, not {}", slots));
            return slots == 12 ? 15 : slots == 6 ? 8
                                                 : 3;
        }

        LazyStep lazy_sh(Out parameter, Out packed, Out bounds, Out value_bounds, const LazyRows& lazy, const AdamMasks& masks,
                         const AdamHyper& hyper, const AdamModifiers& modifiers, const ShStepParams& step) {
            LFS_ASSERT_MSG(step.active_bases == 4 || step.active_bases == 9 || step.active_bases == 16,
                           "Vulkan SH Adam active_bases must be 4, 9, or 16");
            LazyStep lazy_step(size_t(step.primitives), hyper);
            lazy_step.group(AdamSlot::ShN, parameter, packed, bounds, step.step_size, step.bc2_sqrt_rcp);
            lazy_step.masks(AdamSlot::ShN, masks.frozen, modifiers.frozen_lr_scale, masks.crop_damping, modifiers.cropbox_lr_scale);
            const auto storage = step.value_bits == 0                              ? ShStorage::Float32
                                 : value_bounds.is_valid() && step.value_cells > 0 ? ShStorage::Q16
                                                                                   : ShStorage::IeeeFloat16;
            lazy_step.sh_layout(storage, rest_bands(step.layout_slots), uint32_t(step.active_bases), value_bounds, uint32_t(step.value_cells));
            lazy_step.sh_tags(lazy);
            lazy_step.push.seed = lazy.current_step;
            return lazy_step;
        }

        void step_sh_lazy(Out parameter, Out packed, Out bounds, Out value_bounds, In gradient, const ShColorGradient* color,
                          const LazyRows& lazy, const AdamMasks& masks, const AdamHyper& hyper, const AdamModifiers& modifiers,
                          const ShStepParams& step) {
            if (step.primitives <= 0 || step.layout_slots <= 0)
                return;
            if (!lazy.last_step.is_valid()) {
                step_sh_dense(parameter, packed, bounds, value_bounds, gradient, color, masks, hyper, modifiers, step, true);
                return;
            }
            auto lazy_step = lazy_sh(parameter, packed, bounds, value_bounds, lazy, masks, hyper, modifiers, step);
            if (!color) {
                lazy_step.push.gradients[static_cast<size_t>(AdamSlot::ShN)] = lazy_step.write(gradient);
                lazy_step.run(LazyOperation::StepSh);
                return;
            }
            check_color(*color, size_t(step.primitives));
            lazy_step.push.color = lazy_step.read(color->color_gradient);
            lazy_step.push.color_stride = uint32_t(color->color_gradient.shape()[1]);
            lazy_step.push.means = lazy_step.read(color->means);
            lazy_step.push.view = lazy_step.read(color->view);
            lazy_step.run(LazyOperation::StepShColor);
        }

        void settle_sh(Out parameter, Out packed, Out bounds, Out value_bounds, const LazyRows& lazy, const AdamMasks& masks,
                       const AdamHyper& hyper, const AdamModifiers& modifiers, const ShStepParams& step) {
            if (step.primitives <= 0 || step.layout_slots <= 0)
                return;
            LFS_ASSERT_MSG(lazy.last_step.is_valid(), "Lazy Adam needs the rows' step tags");
            lazy_sh(parameter, packed, bounds, value_bounds, lazy, masks, hyper, modifiers, step).run(LazyOperation::SettleSh);
        }

        void tighten_sh_bounds(Out packed, Out bounds, const int primitives, const int layout_slots) {
            if (primitives <= 0 || layout_slots <= 0)
                return;
            LazyStep step(size_t(primitives), {});
            Tensor none;
            step.group(AdamSlot::ShN, none, packed, bounds, 0.f, 1.f);
            step.push.rest = rest_bands(layout_slots);
            step.push.active_bases = step.push.rest + 1;
            step.run(LazyOperation::TightenSh);
        }

        void encode_zero(Out packed, Out bounds, In indices, const JointCodecParams& codec) {
            if (indices.numel() == 0)
                return;
            LFS_ASSERT_MSG(codec.primitives > 0 && codec.attributes_or_slots > 0 &&
                               (codec.bits == 8 || codec.bits == 16),
                           "Vulkan Adam encode_zero parameters are invalid");
            Params p{};
            p.packed = address(packed);
            p.bounds = address(bounds);
            p.indices = address(indices);
            p.primitives = static_cast<uint32_t>(codec.primitives);
            p.attributes = codec.layout == JointLayout::Rows ? codec.attributes_or_slots : 0;
            p.slots = codec.layout == JointLayout::SwizzledSH ? codec.attributes_or_slots : 0;
            p.bits = static_cast<uint32_t>(codec.bits);
            p.layout = codec.layout == JointLayout::Rows ? 0u : 1u;
            p.operation = 2;
            p.index_count = vk::checked_u32(indices.numel(), "Adam index count exceeds 32-bit indexing");
            const uint32_t blocks = (p.primitives + 255u) / 256u;
            auto flags = Tensor::zeros({size_t(p.primitives) + blocks}, core::Device::GPU, core::DataType::Int32);
            p.scratch = address(flags);
            const std::array mark_reads{ref(indices)};
            const std::array mark_writes{ref(flags)};
            p.operation = 3;
            launch(p, mark_reads, mark_writes, groups(p.index_count));
            p.operation = 2;
            const std::array reads{ref(packed), ref(bounds), ref(flags)};
            const std::array writes{ref(packed), ref(bounds)};
            launch(p, reads, writes, blocks);
        }

        const AdamOps kVulkanAdamOps{
            .step_batch = step_batch,
            .step_sh = step_sh,
            .encode_zero = encode_zero,
            .clears_gradients = true,
            .lazy = true,
            .step_lazy = step_lazy,
            .settle = settle,
            .step_sh_lazy = step_sh_lazy,
            .settle_sh = settle_sh,
            .tighten_sh_bounds = tighten_sh_bounds,
        };
    } // namespace

    void vulkan_fused_adam_rows(const gpu_ops::JointStep& step, const gpu_ops::AdamMasks& masks,
                                const gpu_ops::AdamHyper& hyper, const gpu_ops::AdamModifiers& modifiers) {
        step_rows(std::span(&step, 1), masks, hyper, modifiers, true);
    }

    void vulkan_fused_adam_sh(gpu_ops::Out parameter, gpu_ops::Out packed, gpu_ops::Out bounds, gpu_ops::Out value_bounds,
                              gpu_ops::In gradient, const gpu_ops::AdamMasks& masks, const gpu_ops::AdamHyper& hyper,
                              const gpu_ops::AdamModifiers& modifiers, const gpu_ops::ShStepParams& step) {
        step_sh_dense(parameter, packed, bounds, value_bounds, gradient, nullptr, masks, hyper, modifiers, step, false);
    }

    const AdamOps& vulkan_adam_ops() { return kVulkanAdamOps; }
} // namespace lfs::training
