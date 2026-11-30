/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <vulkan/vulkan.h>

namespace lfs::rendering {

    // Records a copy of the first `bytes` of `src` to `dst` in regions of at most 2^31 bytes, each at its own offsets:
    // through MoltenVK a region past 4 GiB does not arrive whole.
    inline void copy_buffer_in_pieces(const VkCommandBuffer command, const VkBuffer src, const VkBuffer dst,
                                      const VkDeviceSize bytes) {
        constexpr VkDeviceSize kPiece = VkDeviceSize{1} << 31;
        for (VkDeviceSize done = 0; done < bytes; done += kPiece) {
            const VkBufferCopy region{done, done, std::min(kPiece, bytes - done)};
            vkCmdCopyBuffer(command, src, dst, 1, &region);
        }
    }

} // namespace lfs::rendering
