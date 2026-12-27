/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lfs::thumbnail {

    struct PngInfo {
        uint32_t width = 0;
        uint32_t height = 0;
        uint8_t bit_depth = 0;
        uint8_t color_type = 0;
        bool has_transparency = false;
    };

    // Validates PNG signature, IHDR, chunk ordering, PLTE/tRNS/IDAT/IEND rules,
    // dimensions/pixel/chunk limits, and IEEE CRC32 on every chunk.
    // When out_stripped is non-null, writes a sanitized PNG containing only
    // critical chunks plus tRNS (stripping iCCP, zTXt, iTXt, tEXt, etc.).
    [[nodiscard]] bool validateAndStripPng(const uint8_t* data, size_t len,
                                           PngInfo& out_info,
                                           std::vector<uint8_t>* out_stripped = nullptr);

    // Strictly verifies the RFC-1950 zlib wrapper, RFC-1951 DEFLATE stream,
    // Adler-32 checksum, and exact uncompressed filtered-scanline byte count
    // across all IDAT chunks using a bounded 32 KiB sliding window.
    [[nodiscard]] bool verifyPngIdatStream(const uint8_t* data, size_t len);

} // namespace lfs::thumbnail
