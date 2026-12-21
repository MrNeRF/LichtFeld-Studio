/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LFS_DISTORTION_HD __host__ __device__
#else
#define LFS_DISTORTION_HD
#endif

// Forward lens models shared by geometry, undistortion and mesh evaluation.
namespace lfs::core::detail {

    // COLMAP sensor/models.h (BSD-3 licensed formulas)
    template <typename Scalar>
    LFS_DISTORTION_HD inline void apply_distortion_pinhole(
        const Scalar x, const Scalar y,
        const Scalar* __restrict dist, const int num_dist,
        Scalar& dx, Scalar& dy) {

        const Scalar r2 = x * x + y * y;
        const Scalar r4 = r2 * r2;
        const Scalar r6 = r4 * r2;

        const Scalar k1 = num_dist > 0 ? dist[0] : Scalar(0.0f);
        const Scalar k2 = num_dist > 1 ? dist[1] : Scalar(0.0f);
        const Scalar k3 = num_dist > 2 ? dist[2] : Scalar(0.0f);
        const Scalar numerator = Scalar(1.0f) + k1 * r2 + k2 * r4 + k3 * r6;
        Scalar radial = numerator;
        if (num_dist >= 6) {
            const Scalar denominator =
                Scalar(1.0f) + dist[3] * r2 + dist[4] * r4 + dist[5] * r6;
            radial = numerator / denominator;
        }

        const int tangential_offset = num_dist >= 6 ? 6 : 3;
        const Scalar p1 = num_dist > tangential_offset ? dist[tangential_offset] : Scalar(0.0f);
        const Scalar p2 = num_dist > tangential_offset + 1 ? dist[tangential_offset + 1] : Scalar(0.0f);

        dx = x * radial + Scalar(2.0f) * p1 * x * y + p2 * (r2 + Scalar(2.0f) * x * x);
        dy = y * radial + p1 * (r2 + Scalar(2.0f) * y * y) + Scalar(2.0f) * p2 * x * y;
    }

    template <typename Scalar>
    LFS_DISTORTION_HD inline void apply_distortion_fisheye(
        const Scalar x, const Scalar y,
        const Scalar* __restrict dist, const int num_dist,
        Scalar& dx, Scalar& dy) {

        const Scalar r = std::sqrt(x * x + y * y);
        if (r < Scalar(1e-8)) {
            dx = x;
            dy = y;
            return;
        }

        const Scalar theta = std::atan(r);
        const Scalar theta2 = theta * theta;
        const Scalar theta4 = theta2 * theta2;
        const Scalar theta6 = theta4 * theta2;
        const Scalar theta8 = theta4 * theta4;

        const Scalar k1 = num_dist > 0 ? dist[0] : Scalar(0.0f);
        const Scalar k2 = num_dist > 1 ? dist[1] : Scalar(0.0f);
        const Scalar k3 = num_dist > 2 ? dist[2] : Scalar(0.0f);
        const Scalar k4 = num_dist > 3 ? dist[3] : Scalar(0.0f);

        const Scalar theta_d = theta * (Scalar(1.0f) + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8);
        const Scalar scale = theta_d / r;

        dx = x * scale;
        dy = y * scale;
    }

    // COLMAP ThinPrismFisheyeCameraModel evaluates the tangential and prism terms on the
    // theta-scaled point (uu, vv), |(uu, vv)| = theta, independently of the radial polynomial.
    template <typename Scalar>
    LFS_DISTORTION_HD inline void thin_prism_increment(
        const Scalar uu, const Scalar vv,
        const Scalar* __restrict dist, const int num_dist,
        Scalar& tx, Scalar& ty) {
        const Scalar p1 = num_dist > 4 ? dist[4] : Scalar(0.0f);
        const Scalar p2 = num_dist > 5 ? dist[5] : Scalar(0.0f);
        const Scalar sx1 = num_dist > 6 ? dist[6] : Scalar(0.0f);
        const Scalar sx2 = num_dist > 7 ? dist[7] : Scalar(0.0f);
        const Scalar sy1 = num_dist > 8 ? dist[8] : Scalar(0.0f);
        const Scalar sy2 = num_dist > 9 ? dist[9] : Scalar(0.0f);
        const Scalar u2 = uu * uu;
        const Scalar uv = uu * vv;
        const Scalar v2 = vv * vv;
        const Scalar r2 = u2 + v2;
        const Scalar r4 = r2 * r2;
        tx = Scalar(2.0f) * p1 * uv + p2 * (r2 + Scalar(2.0f) * u2) + sx1 * r2 + sx2 * r4;
        ty = Scalar(2.0f) * p2 * uv + p1 * (r2 + Scalar(2.0f) * v2) + sy1 * r2 + sy2 * r4;
    }

    template <typename Scalar>
    LFS_DISTORTION_HD inline void thin_prism_fisheye_from_theta_point(
        const Scalar uu, const Scalar vv,
        const Scalar* __restrict dist, const int num_dist,
        Scalar& dx, Scalar& dy) {
        const Scalar k1 = num_dist > 0 ? dist[0] : Scalar(0.0f);
        const Scalar k2 = num_dist > 1 ? dist[1] : Scalar(0.0f);
        const Scalar k3 = num_dist > 2 ? dist[2] : Scalar(0.0f);
        const Scalar k4 = num_dist > 3 ? dist[3] : Scalar(0.0f);
        const Scalar r2 = uu * uu + vv * vv;
        const Scalar r4 = r2 * r2;
        const Scalar r6 = r4 * r2;
        const Scalar r8 = r6 * r2;
        const Scalar radial = k1 * r2 + k2 * r4 + k3 * r6 + k4 * r8;
        Scalar tx, ty;
        thin_prism_increment(uu, vv, dist, num_dist, tx, ty);
        dx = uu + uu * radial + tx;
        dy = vv + vv * radial + ty;
    }

    // Jacobian of thin_prism_fisheye_from_theta_point in the angular plane, k packed as
    // packCameraDistortion (k1 k2 k3 k4 p1 p2 sx1 sx2 sy1 sy2, all ten read).
    template <typename Scalar>
    LFS_DISTORTION_HD inline void thin_prism_fisheye_jacobian(
        const Scalar* __restrict k, const Scalar u, const Scalar v,
        Scalar& xx, Scalar& xy, Scalar& yx, Scalar& yy) {
        const Scalar r = u * u + v * v;
        const Scalar radial = 1 + r * (k[0] + r * (k[1] + r * (k[2] + r * k[3])));
        const Scalar dr = 2 * (k[0] + r * (2 * k[1] + r * (3 * k[2] + 4 * r * k[3])));
        const Scalar tx = 2 * (k[6] + 2 * r * k[7]), ty = 2 * (k[8] + 2 * r * k[9]);
        const Scalar cross = dr * u * v + 2 * (k[4] * u + k[5] * v);
        xx = radial + dr * u * u + 2 * k[4] * v + (6 * k[5] + tx) * u;
        xy = cross + tx * v;
        yx = cross + ty * u;
        yy = radial + dr * v * v + 2 * k[5] * u + (6 * k[4] + ty) * v;
    }

    template <typename Scalar>
    LFS_DISTORTION_HD inline void apply_distortion_thin_prism_fisheye(
        const Scalar x, const Scalar y,
        const Scalar* __restrict dist, const int num_dist,
        Scalar& dx, Scalar& dy) {

        const Scalar r = std::sqrt(x * x + y * y);
        if (r < Scalar(1e-8)) {
            dx = x;
            dy = y;
            return;
        }

        const Scalar theta_over_r = std::atan(r) / r;
        thin_prism_fisheye_from_theta_point(
            x * theta_over_r, y * theta_over_r, dist, num_dist, dx, dy);
    }

    template <typename Scalar>
    LFS_DISTORTION_HD inline void project_fisheye_ray(
        Scalar x, Scalar y, Scalar z, CameraModelType model, const Scalar* dist, int count,
        Scalar& dx, Scalar& dy) {
        const Scalar r = std::hypot(x, y);
        const Scalar scale = r > 0 ? std::atan2(r, z) / r : Scalar(0);
        thin_prism_fisheye_from_theta_point(x * scale, y * scale, dist,
                                            model == CameraModelType::FISHEYE && count > 4 ? 4 : count, dx, dy);
    }

    template <typename Scalar>
    LFS_DISTORTION_HD inline void apply_distortion(
        const Scalar x, const Scalar y,
        const CameraModelType model,
        const Scalar* __restrict dist, const int num_dist,
        Scalar& dx, Scalar& dy) {

        switch (model) {
        case CameraModelType::PINHOLE:
            apply_distortion_pinhole(x, y, dist, num_dist, dx, dy);
            break;
        case CameraModelType::FISHEYE:
            apply_distortion_fisheye(x, y, dist, num_dist, dx, dy);
            break;
        case CameraModelType::THIN_PRISM_FISHEYE:
            apply_distortion_thin_prism_fisheye(x, y, dist, num_dist, dx, dy);
            break;
        default:
            dx = x;
            dy = y;
            break;
        }
    }

} // namespace lfs::core::detail

namespace lfs::core {

    namespace detail {
        inline long double polynomial_value(const long double* c, const int degree, const long double s) {
            long double value = c[degree];
            for (int i = degree - 1; i >= 0; --i)
                value = value * s + c[i];
            return value;
        }

        // The largest |c[i] s^i|, the scale of the rounding error of polynomial_value at s.
        inline long double polynomial_term_scale(const long double* c, const int degree, const long double s) {
            long double scale = 0.0L, power = 1.0L;
            for (int i = 0; i <= degree; ++i, power *= s) {
                const long double term = std::fabs(c[i] * power);
                if (term > scale)
                    scale = term;
            }
            return scale;
        }

        // The points of (lo, hi), ascending, where c[0] + c[1] s + ... + c[degree] s^degree (degree <= 4) passes
        // from above margin times its largest term to at or below it, or back. The sign changes of its derivative
        // split (lo, hi) into pieces on which it is monotone, so each piece holds at most one; bisection keeps its
        // last side above.
        inline int polynomial_sign_changes(const long double* c, const int degree, const long double lo,
                                           const long double hi, const long double margin, long double* changes) {
            if (degree <= 0)
                return 0;
            long double derivative[4];
            for (int i = 1; i <= degree; ++i)
                derivative[i - 1] = i * c[i];
            long double bounds[6];
            int count = 0;
            bounds[count++] = lo;
            count += polynomial_sign_changes(derivative, degree - 1, lo, hi, 0.0L, bounds + count);
            bounds[count++] = hi;
            const auto above = [&](const long double s) {
                return polynomial_value(c, degree, s) > margin * polynomial_term_scale(c, degree, s);
            };
            int found = 0;
            for (int i = 0; i + 1 < count; ++i) {
                long double a = bounds[i], b = bounds[i + 1];
                const bool positive = above(a);
                if (positive == above(b))
                    continue;
                for (int j = 0; j < 200; ++j) {
                    const long double mid = 0.5L * (a + b);
                    if (mid <= a || mid >= b)
                        break;
                    (above(mid) == positive ? a : b) = mid;
                }
                changes[found++] = positive ? a : b;
            }
            return found;
        }
    } // namespace detail

    // The angle off the axis at which the radial polynomial of a fisheye, theta (1 + k1 theta^2 + k2 theta^4 +
    // k3 theta^6 + k4 theta^8), stops increasing, or pi if it increases all the way: beyond it the lens folds rays
    // back onto radii it already holds. Its slope is the quartic 1 + 3 k1 s + 5 k2 s^2 + 7 k3 s^3 + 9 k4 s^4 in
    // s = theta^2. The first point of [0, pi^2] where it is not above 1e-12 of its largest term is isolated in
    // extended precision through the roots of its derivatives: no turning point between samples is missed, no
    // later one is taken for it, and a near-tangent minimum whose sign rounding could hide counts as a fold.
    // k holds k1..k4.
    inline double fisheye_radial_limit(const float* k) {
        constexpr long double pi = 3.14159265358979323846264338327950288L;
        const long double slope[5] = {1.0L, 3.0L * k[0], 5.0L * k[1], 7.0L * k[2], 9.0L * k[3]};
        long double changes[4];
        if (detail::polynomial_sign_changes(slope, 4, 0.0L, pi * pi, 1e-12L, changes) == 0)
            return static_cast<double>(pi);
        return static_cast<double>(std::sqrt(changes[0]));
    }

} // namespace lfs::core

#undef LFS_DISTORTION_HD
