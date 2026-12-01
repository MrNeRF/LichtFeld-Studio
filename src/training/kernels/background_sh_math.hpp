/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// A learned sky behind the scene: the background colour of a pixel is
//   bg = max(0.5 + sum_k c_k Y_k(d), 0)
// with d the unit world direction of the pixel's ray and Y_k the real spherical harmonics up to degree three. Zero
// coefficients give a neutral grey. Host and device share these functions, so tests evaluate the same model in double.

#include "core/skybox_sh_snapshot.hpp"

#include <cmath>

#if defined(__CUDACC__)
#define LFS_SKY_HD __host__ __device__ __forceinline__
#else
#define LFS_SKY_HD inline
#endif

namespace lfs::training::background_sh {

    inline constexpr int kMaxDegree = lfs::core::kSkyboxShMaxDegree;
    inline constexpr int kMaxCoeffs = lfs::core::kSkyboxShMaxCoeffs;
    inline constexpr float kColorOffset = lfs::core::kSkyboxShColorOffset;

    LFS_SKY_HD constexpr int num_coeffs(const int degree) { return lfs::core::skybox_sh_num_coeffs(degree); }

    // Real spherical harmonics of the unit direction (x, y, z), in the order and sign convention of the splat colours,
    // up to degree three. Writes num_coeffs(Degree) values.
    template <int Degree, typename T>
    LFS_SKY_HD void eval_basis(const T x, const T y, const T z, T* out) {
        lfs::core::eval_sh_basis<Degree, T>(x, y, z, out);
    }

    // Camera model codes, the values of lfs::core::CameraModelType.
    inline constexpr int kModelPinhole = 0;
    inline constexpr int kModelOrtho = 1;
    inline constexpr int kModelFisheye = 2;
    inline constexpr int kModelEquirectangular = 3;
    inline constexpr int kModelThinPrismFisheye = 4;

    // Unit direction in the camera's axes (x right, y down, z forward) through the centre of pixel (px, py). Lens
    // distortion is left out: a pinhole uses its ideal rays, a fisheye the ideal equidistant ones. The sky is smooth, so
    // this only shifts it by the distortion, and every pixel keeps a finite direction.
    template <typename T>
    LFS_SKY_HD void camera_ray(const int model, const int px, const int py, const int width, const int height,
                               const T fx, const T fy, const T cx, const T cy, T dir[3]) {
        const T sx = static_cast<T>(px) + T(0.5);
        const T sy = static_cast<T>(py) + T(0.5);
        if (model == kModelOrtho) {
            dir[0] = T(0);
            dir[1] = T(0);
            dir[2] = T(1);
            return;
        }
        if (model == kModelEquirectangular) {
            constexpr T PI = T(3.14159265358979323846);
            const T azimuth = T(2) * PI * (sx / static_cast<T>(width) - T(0.5));
            const T elevation = PI * (sy / static_cast<T>(height) - T(0.5));
            const T ce = std::cos(elevation);
            dir[0] = ce * std::sin(azimuth);
            dir[1] = std::sin(elevation);
            dir[2] = ce * std::cos(azimuth);
            return;
        }
        const T u = (sx - cx) / fx;
        const T v = (sy - cy) / fy;
        if (model == kModelFisheye || model == kModelThinPrismFisheye) {
            const T theta = std::sqrt(u * u + v * v);
            const T s = theta > T(1e-7) ? std::sin(theta) / theta : T(1);
            dir[0] = s * u;
            dir[1] = s * v;
            dir[2] = std::cos(theta);
            return;
        }
        const T inv = T(1) / std::sqrt(u * u + v * v + T(1));
        dir[0] = u * inv;
        dir[1] = v * inv;
        dir[2] = inv;
    }

    // world = R^T camera, R the rotation of the row-major world-to-camera matrix.
    template <typename T>
    LFS_SKY_HD void world_direction(const float* w2c, const T cam[3], T world[3]) {
        world[0] = T(w2c[0]) * cam[0] + T(w2c[4]) * cam[1] + T(w2c[8]) * cam[2];
        world[1] = T(w2c[1]) * cam[0] + T(w2c[5]) * cam[1] + T(w2c[9]) * cam[2];
        world[2] = T(w2c[2]) * cam[0] + T(w2c[6]) * cam[1] + T(w2c[10]) * cam[2];
    }

} // namespace lfs::training::background_sh
