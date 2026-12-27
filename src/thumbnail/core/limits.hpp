/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace lfs::thumbnail {

    inline constexpr uint64_t kMaxLichtPreviewBytes = 16ull * 1024ull * 1024ull;
    inline constexpr uint32_t kMaxPngSide = 32768u;
    inline constexpr uint64_t kMaxPngSourcePixels = 32ull * 1024ull * 1024ull;
    inline constexpr uint32_t kMaxPngChunks = 4096u;
    inline constexpr uint32_t kDefaultOutputSide = 512u;
    inline constexpr uint32_t kMaxOutputSide = 1024u;
    inline constexpr uint32_t kMinOutputSide = 16u;
    inline constexpr size_t kLinuxMaxLiveAllocBytes = 96u * 1024u * 1024u;
    inline constexpr size_t kLinuxMaxSingleAllocBytes = 64u * 1024u * 1024u;

    [[nodiscard]] constexpr bool checkedAdd(const uint64_t a, const uint64_t b, uint64_t& out) noexcept {
        if (b > std::numeric_limits<uint64_t>::max() - a) {
            return false;
        }
        out = a + b;
        return true;
    }

    [[nodiscard]] constexpr bool checkedMul(const uint64_t a, const uint64_t b, uint64_t& out) noexcept {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
            return false;
        }
        out = a * b;
        return true;
    }

} // namespace lfs::thumbnail
