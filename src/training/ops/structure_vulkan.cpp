/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lfs/training/ops/structure_vulkan.hpp"
#include "core/tensor/backend/vulkan/vk_context.hpp"
#include "structure_gpu.hpp"
#include "structure_terms_portable.hpp"
#include "vulkan/dispatch.hpp"
#include <algorithm>
#include <array>
#include <vector>
namespace lfs::training {
    namespace {
        struct Backend {
            static uint64_t address(const core::Tensor& tensor) {
                return tensor.is_valid() ? vulkan::address(tensor) : 0;
            }
            static void launch(uint32_t operation, const structure_detail::Parameters& p,
                               std::initializer_list<const core::Tensor*> reads,
                               std::initializer_list<const core::Tensor*> writes, size_t items) {
                std::vector<vulkan::StorageRef> r, w;
                for (auto* t : reads)
                    if (t->is_valid())
                        r.push_back(vulkan::ref(*t));
                for (auto* t : writes)
                    if (t->is_valid())
                        w.push_back(vulkan::ref(*t));
                vulkan::dispatch("structure", p, r, w, static_cast<uint32_t>((items + 255) / 256), operation);
            }
        };
        using Portable = structure_detail::Implementation<Backend>;

        struct RidgePush {
            uint64_t image, mask, output;
            int32_t width, height;
            uint32_t first_tile, tiles_x;
        };
        static_assert(sizeof(RidgePush) == 40);
        // structure_ridge.slang keeps one tile and its border in group memory.
        constexpr uint32_t kRidgeSharedBytes = (28 * 52 + 3 * 28 * 32 + 1) * 4;

        void ridge(const core::Tensor& image, core::Tensor& output, kernels::RidgeWorkspace& workspace,
                   const core::Tensor& photometric_mask, const gpu_ops::MaskPhotoMode mask_mode) {
            const auto& caps = core::internal::acquire_vulkan_context()->caps();
            if (caps.shared_memory_size < kRidgeSharedBytes)
                return Portable::ridge(image, output, workspace, photometric_mask, mask_mode);
            const auto mask = Portable::check_ridge(image, output, photometric_mask);
            const bool masked = mask.is_valid();
            workspace.horizontal = {};
            workspace.ensure_reduction(masked);
            const auto h = image.shape()[1], w = image.shape()[2];
            RidgePush push{.image = vulkan::address(image),
                           .mask = vulkan::address(mask),
                           .output = vulkan::address(output),
                           .width = static_cast<int32_t>(w),
                           .height = static_cast<int32_t>(h),
                           .first_tile = 0,
                           .tiles_x = static_cast<uint32_t>((w + 31) / 32)};
            const bool image_bytes = image.dtype() == core::DataType::UInt8;
            const bool mask_bytes = masked && mask.dtype() != core::DataType::Float32;
            const uint32_t variant = (masked ? 1u : 0u) | (image_bytes ? 2u : 0u) | (mask_bytes ? 4u : 0u) |
                                     (masked && mask_mode != gpu_ops::MaskPhotoMode::BinaryGt0 ? 8u : 0u);
            std::vector<vulkan::StorageRef> reads{vulkan::ref(image)};
            if (masked)
                reads.push_back(vulkan::ref(mask));
            const std::array writes{vulkan::ref(output)};
            const size_t tiles = size_t(push.tiles_x) * ((h + 7) / 8);
            for (size_t first = 0; first < tiles; first += caps.max_workgroup_count[0]) {
                push.first_tile = static_cast<uint32_t>(first);
                vulkan::dispatch("structure_ridge", push, reads, writes,
                                 static_cast<uint32_t>(std::min<size_t>(tiles - first, caps.max_workgroup_count[0])), variant);
            }
            auto p = Portable::ridge_parameters(image, output, workspace, mask, mask_mode);
            Portable::normalize(p, image, output, workspace);
        }
    } // namespace
    const gpu_ops::StructureOps& vulkan_structure_ops() {
        static const gpu_ops::StructureOps ops = [] {
            auto table = Portable::table();
            table.ridge = ridge;
            add_portable_structure_terms(table);
            return table;
        }();
        return ops;
    }
} // namespace lfs::training
