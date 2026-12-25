/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor_fwd.hpp"
#include "io/video/cube_lut.hpp"

namespace lfs::io::video {

    // Applies the LUT to a float32 [3, height, width] image and clamps the result to [0, 1].
    // `image` stays on its device, the CPU or any GPU backend, and is replaced when it is not contiguous.
    void applyCubeLut(core::Tensor& image, const CubeLut& lut);

} // namespace lfs::io::video
