/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "dispatch.hpp"
#include "lfs/training/ops/adam.hpp"
#include "lfs/training/ops/raster.hpp"
#include <array>
#include <vector>
namespace lfs::training::vulkan {
    // AdamGroup of shaders/adam_group.slangh, by gpu_ops::AdamSlot.
    struct AdamGroup {
        uint64_t parameter, packed, bounds, value_bounds, frozen, crop, share;
        uint32_t enabled, bits, attributes, value_bits, value_cells, frozen_count, crop_count, share_count;
        float step, bc2, frozen_scale, crop_scale, share_limit, share_penalty;
        uint32_t hold, padding;
    };
    static_assert(sizeof(AdamGroup) == 120);
    // Parameters of shaders/adam_lazy.slang.
    struct LazyPush {
        std::array<AdamGroup, 6> groups;
        std::array<uint64_t, 6> gradients;
        uint64_t row_tags, sh_tags, color, means, view;
        uint32_t rows, seed, row_tag_count, row_step, sh_tag_count, sh_step;
        uint32_t slots, sh_format, rest, active_bases, color_stride, padding;
        float beta1, beta2, eps, dc_limit, dc_pull, sh_pull;
    };
    static_assert(sizeof(LazyPush) == 880);
    static_assert(offsetof(LazyPush, rows) == 808);
    enum class LazyOperation : uint32_t { StepRows,
                                          SettleRows,
                                          StepSh,
                                          StepShColor,
                                          SettleSh,
                                          TightenSh,
                                          TagRows };
    // Collects the bindings of one lazy dispatch.
    class LazyStep {
    public:
        LazyStep(size_t rows, const gpu_ops::AdamHyper& hyper);
        // `step` is the learning rate with its first bias correction.
        AdamGroup& group(gpu_ops::AdamSlot slot, gpu_ops::Out parameter, gpu_ops::Out packed, gpu_ops::Out bounds,
                         float step, float bc2);
        void masks(gpu_ops::AdamSlot slot, gpu_ops::In frozen, float frozen_scale, gpu_ops::In crop, float crop_scale);
        void sh_layout(gpu_ops::ShStorage storage, uint32_t rest, uint32_t active_bases, gpu_ops::Out value_bounds, uint32_t value_cells);
        // The tags of the 16-bit groups, and of SH-rest. Bound only when valid.
        void row_tags(const gpu_ops::LazyRows& lazy);
        void sh_tags(const gpu_ops::LazyRows& lazy);
        uint64_t read(gpu_ops::In tensor);
        uint64_t write(const core::Tensor& tensor);
        void run(LazyOperation operation) const;
        LazyPush push{};

    private:
        std::vector<StorageRef> reads_, writes_;
    };
    // Number of rows LazyRows::last_step has tags for, 0 when the caller steps densely.
    uint32_t lazy_tags(const gpu_ops::LazyRows& lazy, size_t rows);
    // FastRasterOps::settle_lazy up to a step of its own, for the rows of lazy_geometry and lazy_sh_rest.
    void settle_lazy(const gpu_ops::BackwardAdam& adam, const gpu_ops::ShParams& sh, uint32_t rows_step, uint32_t sh_step);
    // Marks every row as stepped, after a dense step of the same groups.
    void tag_lazy(const gpu_ops::LazyRows& rows, const gpu_ops::LazyRows& sh);
    // Gradient per unit of distance the DC pull and the SH-rest pull give.
    inline constexpr float dc_limit = 0.5f / 0.28209479177387814f;
} // namespace lfs::training::vulkan
