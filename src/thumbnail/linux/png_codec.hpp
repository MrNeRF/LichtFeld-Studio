/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/image.hpp"
#include "core/limits.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lfs::thumbnail {

    struct PngAllocLimits {
        size_t max_live_bytes = kLinuxMaxLiveAllocBytes;
        size_t max_single_alloc_bytes = kLinuxMaxSingleAllocBytes;
    };

    // Validates, strips ancillary chunks, and decodes PNG bytes into straight RGBA8
    // under the bounded thread-local allocator.
    [[nodiscard]] bool decodePngToRgba(const uint8_t* data, size_t len,
                                       RgbaImage& out_image,
                                       std::string* out_error = nullptr,
                                       PngAllocLimits limits = {});

    // Encodes straight RGBA8 pixels to a minimal normalized PNG (IHDR + IDAT + IEND)
    // using a bounded, non-asserting compressor path.
    [[nodiscard]] bool encodeRgbaToPng(const RgbaImage& image,
                                       std::vector<uint8_t>& out_png,
                                       std::string* out_error = nullptr,
                                       PngAllocLimits limits = {});

    // Full Tier 1 Linux pipeline: validate -> strip -> decode -> downscale -> re-encode.
    // Never passes untrusted PNG bytes through without decoding.
    [[nodiscard]] bool normalizePngThumbnail(const uint8_t* data, size_t len,
                                             uint32_t max_side,
                                             std::vector<uint8_t>& out_png,
                                             std::string* out_error = nullptr,
                                             PngAllocLimits limits = {});

} // namespace lfs::thumbnail
