/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"

namespace lfs::core {
    class Camera;
}

namespace lfs::training::kernels {

    // The lens the depth and LiDAR projections share with FastGS. Throws std::invalid_argument for a camera FastGS
    // cannot project. Host code, so that GPU translation units need no std::expected.
    [[nodiscard]] core::NativeLens resolve_depth_lens(const core::Camera& camera);

} // namespace lfs::training::kernels
