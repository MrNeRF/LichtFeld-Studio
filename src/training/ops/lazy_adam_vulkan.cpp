/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/assert.hpp"
#include "core/tensor/backend/vulkan/vk_context.hpp"
#include "vulkan/lazy_adam.hpp"
#include <algorithm>
#include <format>

namespace lfs::training::vulkan {
    using namespace gpu_ops;
    namespace {
        constexpr std::array<int, 5> kWidths{3, 3, 4, 1, 3};
        bool bound(In t) { return t.is_valid() && t.numel() != 0; }
        uint32_t rest_of(uint32_t layout_bases) { return layout_bases - 1; }
    } // namespace
    uint32_t lazy_tags(const LazyRows& lazy, size_t rows) {
        if (!lazy.last_step.is_valid())
            return 0;
        LFS_ASSERT_MSG(lazy.last_step.dtype() == core::DataType::UInt8 && lazy.last_step.is_contiguous() && lazy.last_step.numel() == rows * 2,
                       std::format("Lazy Adam needs one 16-bit step tag for each of {} rows, got {} bytes", rows, lazy.last_step.numel()));
        LFS_ASSERT_MSG(lazy.current_step > 0, "Lazy Adam steps count from 1");
        return uint32_t(rows);
    }
    LazyStep::LazyStep(size_t rows, const AdamHyper& hyper) {
        push.rows = uint32_t(rows);
        push.beta1 = hyper.beta1;
        push.beta2 = hyper.beta2;
        push.eps = hyper.eps;
        push.dc_limit = dc_limit;
    }
    uint64_t LazyStep::read(In t) {
        if (!bound(t))
            return 0;
        reads_.push_back(ref(t));
        return address(t);
    }
    uint64_t LazyStep::write(const Tensor& t) {
        if (!bound(t))
            return 0;
        reads_.push_back(ref(t));
        writes_.push_back(ref(t));
        return address(t);
    }
    AdamGroup& LazyStep::group(AdamSlot slot, Out parameter, Out packed, Out bounds, float step, float bc2) {
        const auto i = static_cast<size_t>(slot);
        LFS_ASSERT_MSG(bound(packed) && bound(bounds), "Lazy Adam group is missing its moments");
        if (i < kWidths.size())
            LFS_ASSERT_MSG(parameter.numel() == size_t(push.rows) * kWidths[i] && packed.bytes() == parameter.numel() * 4,
                           std::format("Lazy Adam group {} does not have {} rows of 16-bit moments", i, push.rows));
        auto& g = push.groups[i];
        g.enabled = 1;
        g.bits = i < kWidths.size() ? 16 : 8;
        g.parameter = write(parameter);
        g.packed = write(packed);
        g.bounds = write(bounds);
        g.step = step;
        g.bc2 = bc2;
        g.frozen_scale = g.crop_scale = 1.f;
        if (i < kWidths.size()) {
            g.attributes = uint32_t(kWidths[i]);
            push.slots |= 1u << i;
        }
        return g;
    }
    void LazyStep::masks(AdamSlot slot, In frozen, float frozen_scale, In crop, float crop_scale) {
        auto& g = push.groups[static_cast<size_t>(slot)];
        g.frozen = read(frozen);
        g.frozen_count = bound(frozen) ? uint32_t(frozen.numel()) : 0;
        g.frozen_scale = frozen_scale;
        g.crop = read(crop);
        g.crop_count = bound(crop) ? uint32_t(crop.numel()) : 0;
        g.crop_scale = crop_scale;
    }
    void LazyStep::sh_layout(ShStorage storage, uint32_t rest, uint32_t active_bases, Out value_bounds, uint32_t value_cells) {
        push.sh_format = storage == ShStorage::Float32 ? 1 : storage == ShStorage::IeeeFloat16 ? 2
                                                                                               : 3;
        push.rest = rest;
        push.active_bases = std::min(active_bases, rest + 1);
        if (storage != ShStorage::Q16)
            return;
        LFS_ASSERT_MSG(bound(value_bounds) && value_cells == rest * 3, "Lazy Adam needs the bounds of Q16 SH values and one code per coefficient");
        auto& g = push.groups[static_cast<size_t>(AdamSlot::ShN)];
        g.value_bounds = write(value_bounds);
        g.value_cells = value_cells;
    }
    void LazyStep::row_tags(const LazyRows& lazy) {
        push.row_tag_count = lazy_tags(lazy, push.rows);
        push.row_tags = write(lazy.last_step);
        push.row_step = lazy.current_step;
    }
    void LazyStep::sh_tags(const LazyRows& lazy) {
        push.sh_tag_count = lazy_tags(lazy, push.rows);
        push.sh_tags = write(lazy.last_step);
        push.sh_step = lazy.current_step;
    }
    void LazyStep::run(LazyOperation operation) const {
        if (push.rows == 0)
            return;
        const auto context = core::internal::acquire_vulkan_context();
        dispatch("adam_lazy", push, reads_, writes_, std::min((push.rows + 255) / 256, context->caps().max_workgroup_count[0]),
                 static_cast<uint32_t>(operation));
    }
    void settle_lazy(const BackwardAdam& adam, const ShParams& sh, uint32_t rows_step, uint32_t sh_step) {
        const AdamHyper hyper{adam.beta1, adam.beta2, adam.eps};
        const auto bind = [&](LazyStep& step, AdamSlot slot) {
            const auto& g = adam.groups[static_cast<size_t>(slot)];
            auto& bindings = step.group(slot, g.parameter, g.packed_moments, g.joint_bounds, g.step_size, g.bc2_sqrt_rcp);
            step.masks(slot, g.frozen_mask, g.frozen_lr_scale, g.crop_damping_mask, g.cropbox_lr_scale);
            bindings.hold = g.hold_invisible;
        };
        if (adam.lazy_geometry.last_step.is_valid() && rows_step > 0) {
            LazyStep step(adam.lazy_geometry.last_step.numel() / 2, hyper);
            for (const auto slot : {AdamSlot::Means, AdamSlot::Rotation, AdamSlot::Sh0})
                if (adam.groups[static_cast<size_t>(slot)].enabled && (slot != AdamSlot::Means || adam.fold.hold_invisible_means))
                    bind(step, slot);
            if (adam.fold.hold_invisible_means)
                step.push.groups[0].hold = 1;
            step.push.dc_pull = 2.f * adam.dc_reg_weight / 3.f;
            step.row_tags({adam.lazy_geometry.last_step, rows_step});
            step.push.seed = rows_step;
            step.run(LazyOperation::SettleRows);
        }
        const auto& rest = adam.groups[static_cast<size_t>(AdamSlot::ShN)];
        if (adam.lazy_sh_rest.last_step.is_valid() && sh_step > 0 && rest.enabled && sh.active_bases > 1) {
            LazyStep step(adam.lazy_sh_rest.last_step.numel() / 2, hyper);
            bind(step, AdamSlot::ShN);
            step.sh_layout(sh.storage, rest_of(sh.layout_bases), sh.active_bases, rest.sh_value_bounds, uint32_t(rest.value_cells));
            const float cells = float((sh.active_bases - 1) * 3);
            step.push.sh_pull = 2.f * (adam.sh_rest_reg_weight / (float(step.push.rows) * cells));
            step.sh_tags({adam.lazy_sh_rest.last_step, sh_step});
            step.run(LazyOperation::SettleSh);
        }
    }
    void tag_lazy(const LazyRows& rows, const LazyRows& sh) {
        const auto& any = rows.last_step.is_valid() ? rows : sh;
        if (!any.last_step.is_valid())
            return;
        LazyStep step(any.last_step.numel() / 2, {});
        if (rows.last_step.is_valid())
            step.row_tags(rows);
        if (sh.last_step.is_valid())
            step.sh_tags(sh);
        step.run(LazyOperation::TagRows);
    }
} // namespace lfs::training::vulkan
