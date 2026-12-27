/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "image.hpp"
#include "limits.hpp"
#include "ply_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lfs::thumbnail {

    enum class RasterStatus {
        Ok,
        EmptyScene,
        InvalidParams,
        OutOfMemory,
        Timeout,
    };

    // Auto-frames (robust percentile bounds, -Y up, 3/4 view) and CPU EWA-rasterizes
    // Gaussian splats front-to-back with early saturation (T < 1/255) into a
    // straight RGBA8 image of `width x height` pixels.
    // `out_image_charge` retains the live memory charge of `out_image.rgba` in
    // `budget` until the caller releases `out_image`.
    [[nodiscard]] RasterStatus rasterizeGaussianSplats(const std::vector<GaussianSplat>& splats,
                                                       uint32_t width,
                                                       uint32_t height,
                                                       RgbaImage& out_image,
                                                       ScopedMemoryCharge& out_image_charge,
                                                       MemoryBudget& budget,
                                                       const Deadline& deadline,
                                                       std::string* out_error = nullptr);

    [[nodiscard]] RasterStatus rasterizeGaussianSplats(const std::vector<GaussianSplat>& splats,
                                                       uint32_t width,
                                                       uint32_t height,
                                                       RgbaImage& out_image,
                                                       MemoryBudget& budget,
                                                       const Deadline& deadline,
                                                       std::string* out_error = nullptr);

} // namespace lfs::thumbnail
