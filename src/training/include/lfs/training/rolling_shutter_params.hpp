/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

namespace fast_lfs::rasterization {

    struct RollingConstants;

    struct RollingShutterParams {
        // FastGS reserves zero for the default-constructed global shutter.
        enum { Global,
               TopToBottom,
               LeftToRight,
               BottomToTop,
               RightToLeft };
        const float* w2c_start = nullptr;
        const float* w2c_end = nullptr;
        int shutter_type = Global;
        // Zero dimensions select the render dimensions. Crops use full-sensor timing.
        int width = 0, height = 0, offset_x = 0, offset_y = 0;
        // Optional per-frame GPU-prepared motion constants (96 bytes), owned by the live frame/stream.
        const RollingConstants* prepared = nullptr;
    };

} // namespace fast_lfs::rasterization
