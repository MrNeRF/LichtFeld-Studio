/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "background_sh.hpp"

#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // out [3, H, W] = the [3, pano_height, pano_width] panorama sampled along each pixel's world ray, rotated by
    // yaw_degrees like the viewport environment. camera.world_to_camera is a device pointer.
    void launch_equirect_background(
        const float* panorama,
        int pano_width,
        int pano_height,
        const BackgroundShCamera& camera,
        float yaw_degrees,
        float* out,
        cudaStream_t stream = nullptr);

} // namespace lfs::training::kernels
