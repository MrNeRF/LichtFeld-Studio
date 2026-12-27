/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "../core/limits.hpp"
#include "../core/png_validator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <thumbcache.h>
#include <windows.h>
#endif

namespace lfs::thumbnail {

    // Conservative preflight estimate for WIC working memory (encoded stream +
    // decoded source frame + output 32-bit DIB), preventing 16-bit or large-frame
    // memory spikes before WIC touches any input bytes.
    inline constexpr uint64_t kWicMaxEstimatedWorkingBytes = 160ull * 1024ull * 1024ull;

    // Computes aspect-preserving Windows thumbnail dimensions fitting within
    // cx (minimum 1, capped at kMaxOutputSide). Never enlarges and never
    // exceeds the caller-requested cx.
    inline constexpr std::pair<uint32_t, uint32_t> computeWindowsThumbnailFitSize(
        const uint32_t src_w, const uint32_t src_h, const uint32_t max_side) noexcept {
        if (src_w == 0 || src_h == 0 || max_side == 0) {
            return {0u, 0u};
        }
        const uint32_t limit = std::min(max_side, kMaxOutputSide);
        if (src_w <= limit && src_h <= limit) {
            return {src_w, src_h};
        }
        if (src_w >= src_h) {
            const uint64_t scaled_h =
                (static_cast<uint64_t>(src_h) * static_cast<uint64_t>(limit) +
                 static_cast<uint64_t>(src_w) / 2ull) /
                static_cast<uint64_t>(src_w);
            const uint32_t dst_h = static_cast<uint32_t>(
                std::clamp<uint64_t>(scaled_h, 1ull, static_cast<uint64_t>(limit)));
            return {limit, dst_h};
        }
        const uint64_t scaled_w =
            (static_cast<uint64_t>(src_w) * static_cast<uint64_t>(limit) +
             static_cast<uint64_t>(src_h) / 2ull) /
            static_cast<uint64_t>(src_h);
        const uint32_t dst_w = static_cast<uint32_t>(
            std::clamp<uint64_t>(scaled_w, 1ull, static_cast<uint64_t>(limit)));
        return {dst_w, limit};
    }

    inline constexpr bool checkWicWorkingSetBudget(const PngInfo& info, const size_t encoded_bytes,
                                                   const uint32_t dst_w,
                                                   const uint32_t dst_h) noexcept {
        if (info.width == 0 || info.height == 0 || info.width > kMaxPngSide ||
            info.height > kMaxPngSide) {
            return false;
        }
        if (dst_w == 0 || dst_h == 0 || dst_w > kMaxOutputSide || dst_h > kMaxOutputSide) {
            return false;
        }
        if (encoded_bytes == 0 || encoded_bytes > kMaxLichtPreviewBytes) {
            return false;
        }

        uint64_t channels = 0;
        switch (info.color_type) {
        case 0: // Grayscale
        case 3: // Indexed-color
            channels = 1;
            break;
        case 2: // Truecolor RGB
            channels = 3;
            break;
        case 4: // Grayscale + alpha
            channels = 2;
            break;
        case 6: // Truecolor RGBA
            channels = 4;
            break;
        default:
            return false;
        }

        uint64_t bytes_per_channel = 0;
        if (info.bit_depth == 1 || info.bit_depth == 2 || info.bit_depth == 4 ||
            info.bit_depth == 8) {
            bytes_per_channel = 1;
        } else if (info.bit_depth == 16) {
            bytes_per_channel = 2;
        } else {
            return false;
        }

        const uint64_t pixels = static_cast<uint64_t>(info.width) * static_cast<uint64_t>(info.height);
        if (pixels > kMaxPngSourcePixels) {
            return false;
        }

        const uint64_t bytes_per_pixel = channels * bytes_per_channel;
        if (pixels > std::numeric_limits<uint64_t>::max() / bytes_per_pixel) {
            return false;
        }
        const uint64_t decoded_source_bytes = pixels * bytes_per_pixel;
        const uint64_t output_dib_bytes =
            static_cast<uint64_t>(dst_w) * static_cast<uint64_t>(dst_h) * 4ull;

        const uint64_t encoded64 = static_cast<uint64_t>(encoded_bytes);
        if (decoded_source_bytes > kWicMaxEstimatedWorkingBytes ||
            output_dib_bytes > kWicMaxEstimatedWorkingBytes - decoded_source_bytes ||
            encoded64 > kWicMaxEstimatedWorkingBytes - decoded_source_bytes - output_dib_bytes) {
            return false;
        }
        return true;
    }

#ifdef _WIN32
    HRESULT decodeAndScalePngToDib(const uint8_t* png_data, size_t png_len, uint32_t max_side,
                                   HBITMAP* out_hbmp, WTS_ALPHATYPE* out_alpha) noexcept;
#endif

} // namespace lfs::thumbnail
