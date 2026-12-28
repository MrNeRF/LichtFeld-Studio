/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// Equirectangular training background: a 2:1 panorama sampled along each pixel's world ray. The ray comes from the
// skybox camera model (background_sh_math.hpp) and the panorama lookup from the viewport environment map
// (rendering/environment_math.hpp), so a panorama trained against here lines up with the viewport's "Equirectangular
// HDRI" environment at the same rotation. Host and device share these functions.

#include "../../rendering/environment_math.hpp" // header-only, shared with the viewport environment
#include "background_sh_math.hpp"

#if defined(__CUDACC__)
#define LFS_EQR_HD __host__ __device__ __forceinline__
#else
#define LFS_EQR_HD inline
#endif

namespace lfs::training::background_equirect {

    namespace envmath = lfs::rendering::envmath;

    // Dataset world axes (+Y down, +Z forward) to the visualizer world the viewport samples its environment in
    // (+Y up, -Z forward; DATA_TO_VISUALIZER_WORLD_AXES), then the viewport's environment yaw (rotate_y in
    // environment.frag) given as its cosine and sine.
    LFS_EQR_HD envmath::Vec3 viewport_direction(const float data_x, const float data_y, const float data_z,
                                                const float cos_yaw, const float sin_yaw) {
        return envmath::normalized(envmath::rotateAroundYCosSin({data_x, -data_y, -data_z}, cos_yaw, sin_yaw));
    }

    LFS_EQR_HD envmath::EquirectUv uv_for_data_direction(const float data_x, const float data_y, const float data_z,
                                                         const float cos_yaw, const float sin_yaw) {
        return envmath::equirectUvForDirection(viewport_direction(data_x, data_y, data_z, cos_yaw, sin_yaw));
    }

    // A yaw only moves the longitude: u at yaw y equals u at yaw 0 minus y / (2 pi), wrapped.
    LFS_EQR_HD float shift_u_for_yaw(const float u_at_zero_yaw, const float yaw_radians) {
        return u_at_zero_yaw - yaw_radians * (0.5f / envmath::kPi);
    }

    // Unit data-world direction of a camera-space ray.
    LFS_EQR_HD void data_direction(const float* w2c, const float cam[3], float out[3]) {
        lfs::training::background_sh::world_direction<float>(w2c, cam, out);
        const float len = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
        const float inv = len > 0.0f ? 1.0f / len : 0.0f;
        out[0] *= inv;
        out[1] *= inv;
        out[2] *= inv;
    }

    // Unit data-world direction of the ray through pixel (px, py) of a camera, see background_sh::camera_ray.
    LFS_EQR_HD void pixel_data_direction(const float* w2c, const int model, const int px, const int py,
                                         const int width, const int height, const float fx, const float fy,
                                         const float cx, const float cy, float out[3]) {
        float cam[3];
        lfs::training::background_sh::camera_ray<float>(model, px, py, width, height, fx, fy, cx, cy, cam);
        data_direction(w2c, cam, out);
    }

    // Bilinear sample of a [3, height, width] panorama at (u, v), u wrapping and v clamped like the viewport.
    LFS_EQR_HD envmath::Vec3 sample_chw(const float* pano, const int width, const int height, const float u,
                                        const float v) {
        const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
        const auto fetch = [&](const int x, const int y) -> envmath::Vec3 {
            const size_t i = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
            return {pano[i], pano[plane + i], pano[2 * plane + i]};
        };
        return envmath::sampleEnvironmentBilinear(fetch, u, v, width, height);
    }

} // namespace lfs::training::background_equirect

#undef LFS_EQR_HD
