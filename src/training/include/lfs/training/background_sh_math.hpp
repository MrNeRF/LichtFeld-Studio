/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// A learned sky behind the scene: the background colour of a pixel is
//   bg = max(0.5 + sum_k c_k Y_k(d), 0)
// with d the unit world direction of the pixel's ray and Y_k the real spherical harmonics up to degree three. Zero
// coefficients give a neutral grey. Host and device share these functions, so tests evaluate the same model in double.

#include "core/device/portability.cuh"
#include "core/skybox_sh_snapshot.hpp"

#include <cmath>
#include <cstdint>

#define LFS_SKY_HD LFS_HOST_DEVICE LFS_FORCEINLINE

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

    // Directions of the positivity floor, one row of its SH basis each.
    inline constexpr int kBackgroundShFloorSamples = 64;

    // Thumbnails of other photographs that verify what a view takes for sky.
    inline constexpr int kSfmThumbChannels = 4;
    inline constexpr std::uint8_t kSfmThumbValid = 255; // alpha of texels the source photograph covers; others are 0
    inline constexpr int kMaxSfmThumbCount = 256;

    struct SfmThumbCamera {
        float r[9]; // row-major R_w2c
        float c[3]; // camera center C_world
        float fx, fy, cx, cy;
        int width, height;
        std::uint32_t rgb_offset; // byte offset into uint8_t HWC RGBA buffer
        std::uint32_t pad;        // photograph uid + 1; zero means unknown
    };
    static_assert(sizeof(SfmThumbCamera) == 80, "SfmThumbCamera must be 80 bytes");

    // Exact mirror of compute_fisheye_first_fold_angle_d in gsplat Cameras.cuh so GUT and BackgroundSH
    // share the bit-identical double-precision radial fold limit.
    LFS_HOST_DEVICE inline double compute_fisheye_first_fold_angle_d(
        const float k1, const float k2, const float k3, const float k4) {
        constexpr double kPiD = 3.14159265358979323846;
        const double hi = kPiD * kPiD;
        const double p0 = 1.0;
        const double p1 = 3.0 * static_cast<double>(k1);
        const double p2 = 5.0 * static_cast<double>(k2);
        const double p3 = 7.0 * static_cast<double>(k3);
        const double p4 = 9.0 * static_cast<double>(k4);
        auto eval_p = [&](const double s) -> double {
            return (((p4 * s + p3) * s + p2) * s + p1) * s + p0;
        };
        auto eval_p_scale = [&](const double s) -> double {
            const double s2 = s * s;
            const double s3 = s2 * s;
            const double s4 = s2 * s2;
            return fmax(fmax(fabs(p0), fabs(p1) * s),
                        fmax(fmax(fabs(p2) * s2, fabs(p3) * s3), fabs(p4) * s4));
        };
        auto eval_dp = [&](const double s) -> double {
            return ((4.0 * p4 * s + 3.0 * p3) * s + 2.0 * p2) * s + p1;
        };
        double dd_pts[4] = {0.0, hi, 0.0, 0.0};
        int n_dd = 1;
        const double qa = 12.0 * p4;
        const double qb = 6.0 * p3;
        const double qc = 2.0 * p2;
        double cands[2] = {-1.0, -1.0};
        int n_cand = 0;
        if (fabs(qa) > 0.0) {
            const double disc = qb * qb - 4.0 * qa * qc;
            if (disc >= 0.0) {
                const double sd = sqrt(disc);
                double r0 = -1.0;
                double r1 = -1.0;
                if (qb == 0.0) {
                    r0 = -sd / (2.0 * qa);
                    r1 = sd / (2.0 * qa);
                } else {
                    const double q = -0.5 * (qb + copysign(sd, qb));
                    r0 = q / qa;
                    r1 = (q != 0.0) ? (qc / q) : 0.0;
                }
                if (std::isfinite(r0) && std::isfinite(r1)) {
                    cands[0] = r0 < r1 ? r0 : r1;
                    cands[1] = r0 < r1 ? r1 : r0;
                    n_cand = 2;
                } else if (std::isfinite(r0)) {
                    cands[0] = r0;
                    n_cand = 1;
                } else if (std::isfinite(r1)) {
                    cands[0] = r1;
                    n_cand = 1;
                }
            }
        } else if (fabs(qb) > 0.0) {
            cands[0] = -qc / qb;
            n_cand = 1;
        }
        for (int i = 0; i < n_cand; ++i) {
            if (cands[i] > 0.0 && cands[i] < hi)
                dd_pts[n_dd++] = cands[i];
        }
        dd_pts[n_dd++] = hi;
        double d_pts[5];
        int n_d = 0;
        d_pts[n_d++] = 0.0;
        for (int i = 0; i + 1 < n_dd; ++i) {
            const double a = dd_pts[i];
            const double b = dd_pts[i + 1];
            const double va = eval_dp(a);
            const double vb = eval_dp(b);
            if (va == 0.0) {
                if (a > 0.0 && d_pts[n_d - 1] < a)
                    d_pts[n_d++] = a;
            } else if ((va > 0.0) != (vb > 0.0)) {
                double la = a, lb = b;
                const bool pos = va > 0.0;
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (la + lb);
                    if (mid <= la || mid >= lb)
                        break;
                    if ((eval_dp(mid) > 0.0) == pos)
                        la = mid;
                    else
                        lb = mid;
                }
                const double r = 0.5 * (la + lb);
                if (r > 0.0 && r < hi && d_pts[n_d - 1] < r)
                    d_pts[n_d++] = r;
            }
        }
        d_pts[n_d++] = hi;
        auto above = [&](const double s) -> bool {
            return eval_p(s) > 1e-12 * eval_p_scale(s);
        };
        for (int i = 0; i + 1 < n_d; ++i) {
            double la = d_pts[i];
            double lb = d_pts[i + 1];
            if (!above(la))
                return sqrt(la);
            if (!above(lb)) {
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (la + lb);
                    if (mid <= la || mid >= lb)
                        break;
                    if (above(mid))
                        la = mid;
                    else
                        lb = mid;
                }
                return sqrt(la);
            }
        }
        return kPiD;
    }

} // namespace lfs::training::background_sh
