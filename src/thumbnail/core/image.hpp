/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace lfs::thumbnail {

    // Straight (unpremultiplied) RGBA8 image buffer.
    struct RgbaImage {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> rgba;
    };

    // Computes aspect-preserving target dimensions fitting within max_side
    // (clamped to [kMinOutputSide, kMaxOutputSide]). Never enlarges; returns at
    // least 1x1 for non-empty inputs and {0, 0} when either source side is 0.
    [[nodiscard]] std::pair<uint32_t, uint32_t> computeFitSize(
        uint32_t src_w, uint32_t src_h, uint32_t max_side) noexcept;

    // Area-weighted box downscale in premultiplied alpha space, returning
    // straight RGBA8. Never enlarges. Returns an empty image on invalid input.
    [[nodiscard]] RgbaImage downscalePremultBox(const RgbaImage& src, uint32_t max_side);

} // namespace lfs::thumbnail
