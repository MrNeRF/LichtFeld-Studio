/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/device/portability.cuh"

#include "core/camera_types.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>

#if LFS_DEVICE_COMPILER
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

    // Rational radial factor of the OpenCV pinhole lens, h = N / Q with N = 1 + k1 s + k2 s^2 + k3 s^3 and
    // Q = 1 + k4 s + k5 s^2 + k6 s^3 in s = a^2 + b^2, with dh/ds and d2h/ds2. k holds k1..k6; returns Q.
    template <typename Scalar>
    LFS_DISTORTION_HD inline Scalar opencv_radial(const Scalar* __restrict k, const Scalar s,
                                                  Scalar& h, Scalar& dh, Scalar& ddh) {
        const Scalar n = Scalar(1) + s * (k[0] + s * (k[1] + s * k[2]));
        const Scalar dn = k[0] + s * (Scalar(2) * k[1] + Scalar(3) * s * k[2]);
        const Scalar ddn = Scalar(2) * k[1] + Scalar(6) * s * k[2];
        const Scalar q = Scalar(1) + s * (k[3] + s * (k[4] + s * k[5]));
        const Scalar dq = k[3] + s * (Scalar(2) * k[4] + Scalar(3) * s * k[5]);
        const Scalar ddq = Scalar(2) * k[4] + Scalar(6) * s * k[5];
        const Scalar inv_q = Scalar(1) / q;
        h = n * inv_q;
        dh = (dn - h * dq) * inv_q;
        ddh = (ddn - Scalar(2) * dh * dq - h * ddq) * inv_q;
        return q;
    }

    // The OpenCV pinhole lens at (a, b) = (x / z, y / z), k packed k1 k2 k3 k4 k5 k6 p1 p2 as apply_distortion_pinhole
    // reads eight coefficients: D = h (a, b) + (2 p1 a b + p2 (s + 2 a^2), p1 (s + 2 b^2) + 2 p2 a b) and its Jacobian,
    // which is symmetric. True where D unfolds: Q, the radial slope h + 2 s h' and det J_D are positive.
    template <typename Scalar>
    LFS_DISTORTION_HD inline bool opencv_lens(const Scalar* __restrict k, const Scalar a, const Scalar b,
                                              Scalar& dx, Scalar& dy, Scalar& xx, Scalar& xy, Scalar& yy) {
        const Scalar s = a * a + b * b;
        Scalar h, dh, ddh;
        const Scalar q = opencv_radial(k, s, h, dh, ddh);
        const Scalar p1 = k[6], p2 = k[7];
        dx = a * h + Scalar(2) * p1 * a * b + p2 * (s + Scalar(2) * a * a);
        dy = b * h + p1 * (s + Scalar(2) * b * b) + Scalar(2) * p2 * a * b;
        xx = h + Scalar(2) * a * a * dh + Scalar(2) * p1 * b + Scalar(6) * p2 * a;
        xy = Scalar(2) * (a * b * dh + p1 * a + p2 * b);
        yy = h + Scalar(2) * b * b * dh + Scalar(6) * p1 * b + Scalar(2) * p2 * a;
        return q > Scalar(0) && h + Scalar(2) * s * dh > Scalar(0) && xx * yy - xy * xy > Scalar(0);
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

    struct SourcePosition {
        float x, y;
    };

    template <bool FusedProjection = false, typename Lens>
    LFS_DISTORTION_HD inline SourcePosition source_position(float pixel_x, float pixel_y, const Lens& p) {
        const float nx = (pixel_x - p.dst_cx) / p.dst_fx;
        const float ny = (pixel_y - p.dst_cy) / p.dst_fy;
        const auto model = static_cast<CameraModelType>(p.model_type);
        float dx, dy;
        if (p.view) {
            const auto* r = p.view_rotation;
            const float x = r[0] * nx + r[1] * ny + r[2];
            const float y = r[3] * nx + r[4] * ny + r[5];
            const float z = r[6] * nx + r[7] * ny + r[8];
            if (model == CameraModelType::EQUIRECTANGULAR) {
                dx = std::atan2(x, z);
                dy = std::atan2(y, std::hypot(x, z));
            } else {
                project_fisheye_ray(x, y, z, model, p.distortion, p.num_distortion, dx, dy);
            }
        } else {
            apply_distortion(nx, ny, model, p.distortion, p.num_distortion, dx, dy);
        }
        if constexpr (FusedProjection) {
            return {std::fma(dx, p.src_fx, p.src_cx) - 0.5f, std::fma(dy, p.src_fy, p.src_cy) - 0.5f};
        }
        return {dx * p.src_fx + p.src_cx - 0.5f, dy * p.src_fy + p.src_cy - 0.5f};
    }

    // Moves a tap that leaves a panorama over the pole or the seam back onto it. Crossing a pole turns half the
    // width, which in an odd-width panorama ends between two columns: `half` asks for the mean of x and x + 1.
    LFS_DISTORTION_HD inline bool remap_tap(int& x, int& y, bool& half, int width, int height, bool panorama) {
        half = false;
        if (x >= 0 && x < width && y >= 0 && y < height)
            return true;
        if (!panorama)
            return false;
        while (y < 0 || y >= height) {
            y = y < 0 ? -1 - y : height - 1 - (y - height);
            if (width % 2) {
                if (half)
                    ++x;
                half = !half;
            }
            x += width / 2;
        }
        x %= width;
        if (x < 0)
            x += width;
        return true;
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

        // The highest degree polynomial_sign_changes isolates: the tangential factors of perspective_lens_limit.
        inline constexpr int kMaxIsolatedDegree = 13;

        // The points of (lo, hi), ascending, where c[0] + c[1] s + ... + c[degree] s^degree (degree <=
        // kMaxIsolatedDegree) passes from above margin times its largest term to at or below it, or back. The sign
        // changes of its derivative split (lo, hi) into pieces on which it is monotone, so each piece holds at most
        // one; bisection keeps its last side above.
        inline int polynomial_sign_changes(const long double* c, const int degree, const long double lo,
                                           const long double hi, const long double margin, long double* changes) {
            if (degree <= 0)
                return 0;
            long double derivative[kMaxIsolatedDegree];
            for (int i = 1; i <= degree; ++i)
                derivative[i - 1] = i * c[i];
            long double bounds[kMaxIsolatedDegree + 1];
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

    // The radius of (x / z, y / z) below which the OpenCV pinhole lens of opencv_lens unfolds radially, or max_radius
    // if it does all the way there. In s = r^2 that is the first point of [0, max_radius^2] where Q, N or the
    // numerator of the radial slope d(r h)/dr = (N Q + 2 s (N' Q - N Q')) / Q^2, of degree at most six, is not above
    // 1e-12 of its largest term, isolated in extended precision as fisheye_radial_limit isolates its fold. k holds
    // k1..k6.
    inline double perspective_radial_limit(const float* k, const double max_radius) {
        const long double n[4] = {1.0L, k[0], k[1], k[2]};
        const long double q[4] = {1.0L, k[3], k[4], k[5]};
        // s (N' Q - N Q') sums (i - j) n_i q_j s^(i + j).
        long double slope[7] = {};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                slope[i + j] += (1 + 2 * (i - j)) * n[i] * q[j];
        const long double hi = static_cast<long double>(max_radius) * max_radius;
        const long double* polynomials[3] = {q, n, slope};
        constexpr int degrees[3] = {3, 3, 6};
        long double limit = hi, changes[6];
        for (int i = 0; i < 3; ++i)
            if (detail::polynomial_sign_changes(polynomials[i], degrees[i], 0.0L, hi, 1e-12L, changes) > 0 &&
                changes[0] < limit)
                limit = changes[0];
        return static_cast<double>(std::sqrt(limit));
    }

    // The radius of (x / z, y / z) below which the OpenCV pinhole lens of opencv_lens unfolds at every azimuth, or
    // max_radius if it does all the way there: below perspective_radial_limit, the first radius at which det J_D
    // stops being positive in some direction. With (p2, p1) = P (cos psi, sin psi), A = h + 2 s h', B = h and
    // c = cos(phi - psi) at azimuth phi, J_D in the radial and tangential directions is
    //   [A + 6 r P c, 2 r P sin(phi - psi); 2 r P sin(phi - psi), B + 2 r P c],
    // so det J_D = A B - 4 r^2 P^2 + 2 r P (A + 3 B) c + 16 r^2 P^2 c^2 is convex in c on [-1, 1]. Below the radial
    // limit A and B are positive and its vertex c* = -(A + 3 B) / (16 r P) negative, so its minimum over all azimuths
    // is (A - 6 r P)(B - 2 r P) at c = -1 while c* <= -1 and s h' (4 h - s h') / 4 - 4 r^2 P^2 at the vertex once
    // c* >= -1. Times Q^2 the factors at c = -1 are polynomials of degree 13 in r, times 4 Q^4 the vertex value one of
    // degree 13 in s; their first fold is isolated as the radial one. Where c* reaches -1 with the vertex value not
    // positive the factors share it, so a root of the vertex value counts only where c* >= -1. k holds k1..k6 p1 p2.
    inline double perspective_lens_limit(const float* k, const double max_radius) {
        const double radial = perspective_radial_limit(k, max_radius);
        const long double pp = static_cast<long double>(k[6]) * k[6] + static_cast<long double>(k[7]) * k[7];
        if (!(pp > 0.0L))
            return radial;
        const long double p = std::sqrt(pp);
        const long double n[4] = {1.0L, k[0], k[1], k[2]};
        const long double q[4] = {1.0L, k[3], k[4], k[5]};
        // In s: N Q = Q^2 h, W = s (N' Q - N Q') = Q^2 s h' and Q^2.
        long double nq[7] = {}, w[7] = {}, qq[7] = {};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                nq[i + j] += n[i] * q[j];
                w[i + j] += (i - j) * n[i] * q[j];
                qq[i + j] += q[i] * q[j];
            }
        // In r: Q^2 (A - 6 r P) and Q^2 (B - 2 r P), and Q^2 (A + 3 B - 16 r P), at or below zero where c* >= -1.
        // In s: 4 Q^4 times the vertex value, W (4 N Q - W) - 16 P^2 s Q^4.
        long double slope_factor[14] = {}, value_factor[14] = {}, vertex_side[14] = {}, vertex[14] = {};
        for (int i = 0; i <= 6; ++i) {
            slope_factor[2 * i] = nq[i] + 2.0L * w[i];
            slope_factor[2 * i + 1] = -6.0L * p * qq[i];
            value_factor[2 * i] = nq[i];
            value_factor[2 * i + 1] = -2.0L * p * qq[i];
            vertex_side[2 * i] = 4.0L * nq[i] + 2.0L * w[i];
            vertex_side[2 * i + 1] = -16.0L * p * qq[i];
            for (int j = 0; j <= 6; ++j) {
                vertex[i + j] += w[i] * (4.0L * nq[j] - w[j]);
                vertex[i + j + 1] -= 16.0L * pp * qq[i] * qq[j];
            }
        }
        constexpr int degree = detail::kMaxIsolatedDegree;
        constexpr long double margin = 1e-12L;
        const auto above = [](const long double* c, const long double x) {
            return detail::polynomial_value(c, degree, x) > margin * detail::polynomial_term_scale(c, degree, x);
        };
        long double limit = radial, changes[degree];
        for (const long double* factor : {slope_factor, value_factor})
            if (detail::polynomial_sign_changes(factor, degree, 0.0L, limit, margin, changes) > 0)
                limit = changes[0];
        const int count = detail::polynomial_sign_changes(vertex, degree, 0.0L, limit * limit, margin, changes);
        bool vertex_above = above(vertex, 0.0L);
        for (int i = 0; i < count; ++i) {
            vertex_above = !vertex_above;
            const long double r = std::sqrt(changes[i]);
            if (!vertex_above && !above(vertex_side, r)) {
                limit = std::min(limit, r);
                break;
            }
        }
        return static_cast<double>(limit);
    }

} // namespace lfs::core

#undef LFS_DISTORTION_HD
