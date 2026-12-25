/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/tensor.hpp"

#include <optional>

namespace lfs::training {

    // The black a lens-corrected or straightened photo development leaves in the image corners and along its
    // borders: the pixels black in every channel (0 in 8 bits) that run in from an edge, per row from the left or the
    // right edge and per column from the top or the bottom edge, kept only in the rows (columns) that reach an image
    // corner through such runs without a break. They show no scene, so neither the training loss nor the evaluation
    // scores them. Black that touches an edge only away from the corners, or no edge, is kept, and so is a photo
    // whose corner black covers under a thousandth of it (a dark corner of the scene) or more than a tenth (a black
    // background or a night sky).
    struct CornerWedges {
        int height = 0;
        int width = 0;
        lfs::core::Tensor left;   // Int32 [height] CUDA, 0 outside the corner spans
        lfs::core::Tensor right;  // Int32 [height] CUDA
        lfs::core::Tensor top;    // Int32 [width] CUDA
        lfs::core::Tensor bottom; // Int32 [width] CUDA
    };

    // Training and evaluation read photos resampled to their size, by a Lanczos kernel of size 2 or by undistortion,
    // so the pixels along a wedge's edge mix its black with the scene. The kernel reaches 2 pixels, but its outer
    // lobe carries little: one pixel of growth takes nearly all of the wedge's black out while masking little scene.
    inline constexpr int kResampledPhotoReach = 1;

    // image: [channels, height, width] CUDA, floats in [0, 1] or bytes. Each corner span's runs grow by `reach`
    // pixels once the share is judged. Empty when the photo has too little corner black or too much. Reads back to
    // the host, so callers find the wedges once per photo and keep them.
    [[nodiscard]] std::optional<CornerWedges> find_corner_wedges(const lfs::core::Tensor& image, int reach);

    // Float32 [height, width] CUDA weight of the window at (x0, y0): 0 on the wedges, 1 elsewhere.
    [[nodiscard]] lfs::core::Tensor corner_wedge_weight(const CornerWedges& wedges, int x0, int y0, int width,
                                                        int height);

} // namespace lfs::training
