/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "../core/limits.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace lfs::thumbnail {

    struct DibLayout {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t stride_bytes = 0;
        uint32_t total_bytes = 0;
    };

    inline constexpr bool computeDib32Layout(const uint32_t width, const uint32_t height,
                                             DibLayout& out,
                                             const uint32_t max_side = kMaxOutputSide) noexcept {
        out = {};
        if (width == 0 || height == 0 || max_side == 0 || width > max_side || height > max_side) {
            return false;
        }

        // BITMAPINFOHEADER::biWidth and negative top-down biHeight are signed 32-bit LONGs.
        constexpr uint64_t kMaxSignedLong =
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        if (static_cast<uint64_t>(width) > kMaxSignedLong ||
            static_cast<uint64_t>(height) > kMaxSignedLong) {
            return false;
        }

        const uint64_t stride64 = static_cast<uint64_t>(width) * 4ull;
        if (stride64 > kMaxSignedLong) {
            return false;
        }

        const uint64_t total64 = stride64 * static_cast<uint64_t>(height);
        constexpr uint64_t kMaxBufferBytes =
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
        if (total64 > kMaxBufferBytes ||
            total64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }

        out.width = width;
        out.height = height;
        out.stride_bytes = static_cast<uint32_t>(stride64);
        out.total_bytes = static_cast<uint32_t>(total64);
        return true;
    }

    inline constexpr uint8_t premultiplyChannel(const uint8_t channel,
                                                const uint8_t alpha) noexcept {
        return static_cast<uint8_t>(
            (static_cast<uint32_t>(channel) * static_cast<uint32_t>(alpha) + 127u) / 255u);
    }

    inline bool packRgbaToPbgra(const uint8_t* src_rgba, const size_t src_len,
                                const uint32_t width, const uint32_t height,
                                uint8_t* dst_pbgra, const size_t dst_len,
                                const uint32_t max_side = kMaxOutputSide) noexcept {
        DibLayout layout{};
        if (!computeDib32Layout(width, height, layout, max_side)) {
            return false;
        }
        if (src_rgba == nullptr || dst_pbgra == nullptr) {
            return false;
        }
        const size_t expected_bytes = static_cast<size_t>(layout.total_bytes);
        if (src_len < expected_bytes || dst_len < expected_bytes) {
            return false;
        }

        for (size_t i = 0; i < expected_bytes; i += 4) {
            const uint8_t r = src_rgba[i + 0];
            const uint8_t g = src_rgba[i + 1];
            const uint8_t b = src_rgba[i + 2];
            const uint8_t a = src_rgba[i + 3];
            dst_pbgra[i + 0] = premultiplyChannel(b, a);
            dst_pbgra[i + 1] = premultiplyChannel(g, a);
            dst_pbgra[i + 2] = premultiplyChannel(r, a);
            dst_pbgra[i + 3] = a;
        }
        return true;
    }

    inline bool copyPbgraRows(const uint8_t* src_pbgra, const uint32_t src_stride,
                              const uint32_t width, const uint32_t height,
                              uint8_t* dst_pbgra, const uint32_t dst_stride,
                              const uint32_t max_side = kMaxOutputSide) noexcept {
        DibLayout layout{};
        if (!computeDib32Layout(width, height, layout, max_side)) {
            return false;
        }
        if (src_pbgra == nullptr || dst_pbgra == nullptr) {
            return false;
        }
        if (src_stride < layout.stride_bytes || dst_stride < layout.stride_bytes) {
            return false;
        }

        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* src_row = src_pbgra + static_cast<size_t>(y) * src_stride;
            uint8_t* dst_row = dst_pbgra + static_cast<size_t>(y) * dst_stride;
            std::memcpy(dst_row, src_row, layout.stride_bytes);
        }
        return true;
    }

    inline constexpr bool validatePbgraPremultiplied(const uint8_t* pbgra,
                                                     const size_t len) noexcept {
        if (pbgra == nullptr || (len % 4u) != 0u) {
            return false;
        }
        for (size_t i = 0; i < len; i += 4) {
            const uint8_t a = pbgra[i + 3];
            if (pbgra[i + 0] > a || pbgra[i + 1] > a || pbgra[i + 2] > a) {
                return false;
            }
        }
        return true;
    }

#ifdef _WIN32
    HRESULT createTopDownDibSection(uint32_t width, uint32_t height, HBITMAP* out_hbmp,
                                    void** out_bits, uint32_t* out_stride = nullptr,
                                    uint32_t* out_buffer_bytes = nullptr) noexcept;

    HRESULT createTopDownDibFromPbgra(const uint8_t* pbgra, uint32_t width, uint32_t height,
                                      uint32_t src_stride, HBITMAP* out_hbmp) noexcept;

    HRESULT createTopDownDibFromRgba(const uint8_t* rgba, size_t rgba_len, uint32_t width,
                                     uint32_t height, HBITMAP* out_hbmp) noexcept;
#endif

} // namespace lfs::thumbnail
