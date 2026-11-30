/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/pieces.hpp"

#include <vulkan/vulkan.h>

namespace lfs::rendering {

    // Records a copy of the first `bytes` of `src` to `dst` in pieces of core::kPieceBytes, each at its own offsets:
    // through MoltenVK a region past 4 GiB does not arrive whole.
    inline void copy_buffer_in_pieces(const VkCommandBuffer command, const VkBuffer src, const VkBuffer dst,
                                      const VkDeviceSize bytes) {
        core::for_each_piece(bytes, core::kPieceBytes, [&](const std::size_t first, const std::size_t count) {
            const VkBufferCopy region{first, first, count};
            vkCmdCopyBuffer(command, src, dst, 1, &region);
        });
    }

} // namespace lfs::rendering
