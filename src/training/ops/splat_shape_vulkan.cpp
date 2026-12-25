/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lfs/training/ops/extensions.hpp"

#include "core/assert.hpp"
#include "dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace lfs::training {
    namespace {
        using core::Tensor;

        // Push of splat_shape.slang.
        struct Push {
            uint64_t scales, frozen, deleted, skip, flat_skip;
            uint64_t packed, bounds, moments;
            uint32_t count, first_block;
            uint32_t frozen_count, deleted_count, skip_count, flat_skip_count;
            float log_elongation, log_thickness;
        };
        static_assert(sizeof(Push) == 96);

        void clamp_shapes(Tensor& log_scales, const Tensor& frozen, const gpu_ops::ShapeClamp& clamp,
                          const gpu_ops::LidarMoments& moments) {
            LFS_ASSERT_MSG(log_scales.ndim() == 2 && log_scales.size(1) == 3 && log_scales.is_contiguous() &&
                               log_scales.dtype() == core::DataType::Float32,
                           "Shape limits need contiguous float [N, 3] log scales");
            const size_t rows = log_scales.size(0);
            LFS_ASSERT_MSG(rows <= UINT32_MAX, "Shape limits exceed 32-bit rows");
            const bool elongation = std::isfinite(clamp.max_elongation) && clamp.max_elongation > 1.f;
            const bool thickness = std::isfinite(clamp.min_thickness) && clamp.min_thickness > 0.f && clamp.min_thickness < 1.f;
            if (rows == 0 || (!elongation && !thickness))
                return;

            std::vector<vulkan::StorageRef> reads{vulkan::ref(log_scales)}, writes{vulkan::ref(log_scales)};
            Push push{};
            push.scales = vulkan::address(log_scales);
            push.count = static_cast<uint32_t>(rows);
            push.log_elongation = elongation ? std::log(clamp.max_elongation) : 0.f;
            push.log_thickness = thickness ? std::log(clamp.min_thickness) : 0.f;
            const auto bind_mask = [&](const Tensor& mask, uint64_t& address, uint32_t& count) {
                if (!mask.is_valid() || mask.numel() == 0)
                    return;
                LFS_ASSERT_MSG(mask.is_contiguous() && core::dtype_size(mask.dtype()) == 1, "Shape masks need one byte per row");
                reads.push_back(vulkan::ref(mask));
                address = vulkan::address(mask);
                count = static_cast<uint32_t>(std::min(mask.numel(), rows));
            };
            bind_mask(frozen, push.frozen, push.frozen_count);
            bind_mask(clamp.deleted, push.deleted, push.deleted_count);
            bind_mask(clamp.skip, push.skip, push.skip_count);
            bind_mask(clamp.flat_skip, push.flat_skip, push.flat_skip_count);
            const auto bind_moments = [&](const Tensor& tensor) {
                reads.push_back(vulkan::ref(tensor));
                writes.push_back(vulkan::ref(tensor));
                return vulkan::address(tensor);
            };
            if (moments.packed.is_valid()) {
                if (moments.bits == 32) {
                    push.moments = bind_moments(moments.packed);
                } else {
                    LFS_ASSERT_MSG(moments.bits == 16 && moments.bounds.is_valid(),
                                   "Packed scaling moments must have 16 bits and bounds");
                    push.packed = bind_moments(moments.packed);
                    push.bounds = bind_moments(moments.bounds);
                }
            }
            const auto blocks = static_cast<uint32_t>((rows + 255) / 256);
            const uint32_t most = core::internal::acquire_vulkan_context()->caps().max_workgroup_count[0];
            for (push.first_block = 0; push.first_block < blocks; push.first_block += std::min(most, blocks - push.first_block))
                vulkan::dispatch("splat_shape", push, reads, writes, std::min(most, blocks - push.first_block));
        }
    } // namespace

    const gpu_ops::SplatShapeOps& vulkan_splat_shape_ops() {
        static const gpu_ops::SplatShapeOps ops{.clamp = clamp_shapes};
        return ops;
    }
} // namespace lfs::training
