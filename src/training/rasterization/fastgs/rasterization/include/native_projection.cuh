/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/distortion_model.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#include "rasterization_config.h"
#define LFS_NATIVE_HD __host__ __device__ __forceinline__
#else
#define LFS_NATIVE_HD inline
#endif

// Native lens projection at the FastGS projected-record boundary: pi(P) = c + F D(B(P)) and
// J = F J_D J_B. For a fisheye B is the equidistant base B(P) = theta (x, y) / r with theta = atan2(r, z), so rays
// past 90 degrees project, and D the packed fisheye polynomial with its tangential and thin-prism terms. For a
// distorted perspective B is (x, y) / z and D the OpenCV lens of core::detail::opencv_lens.
namespace fast_lfs::rasterization {

    using lfs::core::NativeLens;
    using lfs::core::ProjectionKind;
    static_assert(std::is_trivially_copyable_v<NativeLens>);

    // A type tag keeps the four-coefficient path separate in both passes.
    struct RadialNativeLens : NativeLens {};
    // Avoid carrying the surface-plane adjoint through ordinary colour and centre-depth training.
    struct CenterRadialNativeLens : RadialNativeLens {};

    LFS_NATIVE_HD bool lens_is_radial_fisheye(const NativeLens& lens) {
        if (lens.kind != ProjectionKind::Fisheye)
            return false;
        for (int i = 4; i < 12; ++i)
            if (lens.distortion[i] != 0.f)
                return false;
        return true;
    }

    template <class Launch>
    inline void dispatch_native_lens(NativeLens lens, bool surface, Launch launch) {
        const bool radial = lens_is_radial_fisheye(lens);
        if (lens.kind == ProjectionKind::Fisheye)
            lens.has_prism_or_tangential = !radial;
        if (!radial)
            launch(lens);
        else if (surface)
            launch(RadialNativeLens{lens});
        else
            launch(CenterRadialNativeLens{RadialNativeLens{lens}});
    }

    struct NativeLensTiles {
        const std::uint32_t* bits = nullptr;
        unsigned stride = 0, x = 0, y = 0;

        LFS_NATIVE_HD bool active(bool along_x, unsigned scan, unsigned cross) const {
            if (!bits)
                return true;
            const unsigned i = (y + (along_x ? scan : cross)) * stride + x + (along_x ? cross : scan);
            return (bits[i / 32] & (1u << (i % 32))) != 0;
        }
    };

    // Surface = false compiles the surface plane out of the forward pass when no surface depth is rendered.
    template <class Lens, bool Surface = true>
    struct ForwardNativeLens : Lens {
        static constexpr bool kSurface = Surface && !std::is_same_v<Lens, CenterRadialNativeLens>;
        NativeLensTiles tiles;
    };

    // Kernels take their lens as an optional trailing parameter pack: empty for pinhole projection, which keeps the
    // pinhole entry points and their parameter banks exactly as they were, or one NativeLens for the native ones,
    // whose kind selects the projection at run time.
    template <typename... NativeLensArg>
    inline constexpr bool native_lens_pack_v =
        sizeof...(NativeLensArg) <= 1 && (std::is_base_of_v<NativeLens, NativeLensArg> && ...);
    template <typename... NativeLensArg>
    inline constexpr bool native_lens_v = sizeof...(NativeLensArg) == 1;

    namespace native {

        // Below s = (r / z)^2 = 1/16 the base terms come from their seven-term axis series, whose
        // truncation stays under float precision there; the closed forms cancel towards the axis.
        inline constexpr double kAxisSeriesLimit = 0.0625;

        template <typename S>
        LFS_NATIVE_HD bool finite(const S v) {
#if defined(__CUDA_ARCH__)
            return isfinite(v);
#else
            return std::isfinite(v);
#endif
        }

        // A finite determinant can have a subnormal reciprocal that flushes to zero under fast math.
        LFS_NATIVE_HD bool valid_ellipse_diagonals(const float cov_xx, const float cov_yy,
                                                   const float conic_x, const float conic_z) {
            return cov_xx > 0.0f && cov_yy > 0.0f && finite(cov_xx) && finite(cov_yy) &&
                   conic_x > 0.0f && conic_z > 0.0f && finite(conic_x) && finite(conic_z);
        }

        // -Q G Q, Q = inverse covariance. Fold the scale into the normalized inverse
        // determinant: 1/(s det(C/s)) = 1/(det(C)/s). Reuse the forward determinant
        // to avoid cancellation after normalization. Neither s nor 1/det is squared.
        template <typename Vec3>
        LFS_NATIVE_HD Vec3 inverse_covariance_grad(float a, float b, float c, float det, Vec3 g) {
            const float s = fmaxf(fmaxf(fabsf(a), fabsf(b)), fabsf(c));
            const float inv = 1.f / (det / s);
            const float x = (c / s) * inv, y = -(b / s) * inv, z = (a / s) * inv;
            const float u = x * g.x + y * g.y, v = x * g.y + y * g.z;
            return {-(u * x + v * y), -(u * y + v * z),
                    -((y * g.x + z * g.y) * y + (y * g.y + z * g.z) * z)};
        }

        // Pixel and tile boxes are packed as ushorts. Leave room on both sides for closed-edge rounding.
        LFS_NATIVE_HD float clamp_box_edge(const float edge) {
            return fminf(fmaxf(edge, -1.0f), 65536.0f);
        }

        // The shared emitter floors both tile coordinates and adds one to the upper end. The last
        // float below 2^31 leaves room for that increment. Check actual spans, including shear.
        LFS_NATIVE_HD bool tile_span_in_int_range(const float lo, const float hi, const unsigned tile_size) {
            const float limit = 0x1p31f * tile_size;
            return lo >= -limit && lo < limit && hi >= -limit && hi < limit;
        }

        // For a fisheye P = |P| u with u the unit direction. On the unit sphere beta = theta / r, gamma =
        // d(beta)/dr / r and delta = d(gamma)/dr / r are O(1); J_B(P) = J_B(u) / |P| and its second derivatives scale
        // with 1 / |P|^2, so the factors stay in float range at every scene scale. With r and z of u,
        // J_B(u) = beta [I 0] + gamma (ux, uy)^T (ux, uy, 0) - (ux, uy)^T (0, 0, 1). A distorted perspective holds
        // (a, b) in (ux, uy), beta = 1 and gamma = delta = 0, with inv_depth = 1 / z.
        template <typename S>
        struct Projection {
            S ux, uy, uz;
            S beta, gamma, delta, inv_depth;
            S a, b;
            S jd_xx, jd_xy, jd_yx, jd_yy;
            S mean_x, mean_y;
            S j[6];
            S depth;
            bool valid;
        };

        template <typename S, class Lens>
        LFS_NATIVE_HD void load_distortion(const Lens& lens, S (&k)[10]) {
            for (int i = 0; i < 10; ++i)
                k[i] = std::is_base_of_v<RadialNativeLens, Lens> && i >= 4 ? S(0) : static_cast<S>(lens.distortion[i]);
        }

        template <typename S>
        LFS_NATIVE_HD void base_jacobian(const Projection<S>& p, S (&jb)[6]) {
            const S gxy = p.ux * p.uy * p.gamma;
            jb[0] = (p.beta + p.ux * p.ux * p.gamma) * p.inv_depth;
            jb[1] = gxy * p.inv_depth;
            jb[2] = -p.ux * p.inv_depth;
            jb[3] = gxy * p.inv_depth;
            jb[4] = (p.beta + p.uy * p.uy * p.gamma) * p.inv_depth;
            jb[5] = -p.uy * p.inv_depth;
        }

        template <typename S, class Lens>
        LFS_NATIVE_HD Projection<S> project(const Lens& lens,
                                            const S fx, const S fy, const S cx, const S cy,
                                            const S x, const S y, const S z) {
            using std::atan2;
            using std::sqrt;
            Projection<S> p{};
            p.mean_x = cx;
            p.mean_y = cy;
            S k[10];
            load_distortion(lens, k);
            S dx, dy;
            if (!std::is_base_of_v<RadialNativeLens, Lens> && lens.kind == ProjectionKind::DistortedPerspective) {
                // B(P) = (x, y) / z with camera z as depth: J_B is base_jacobian with beta = 1, gamma = 0 and
                // (ux, uy) = (a, b).
                if (!(z > S(0) && finite(z)))
                    return p;
                p.depth = z;
                p.inv_depth = S(1) / z;
                p.a = p.ux = x * p.inv_depth;
                p.b = p.uy = y * p.inv_depth;
                p.beta = S(1);
                const S limit = static_cast<S>(lens.domain_limit);
                if (!(p.a * p.a + p.b * p.b < limit * limit) ||
                    !lfs::core::detail::opencv_lens(k, p.a, p.b, dx, dy, p.jd_xx, p.jd_xy, p.jd_yy) ||
                    !finite(p.jd_xx * p.jd_yy - p.jd_xy * p.jd_xy))
                    return p;
                if (lens.render_max_dx > lens.render_min_dx &&
                    (dx < static_cast<S>(lens.render_min_dx) || dx > static_cast<S>(lens.render_max_dx) ||
                     dy < static_cast<S>(lens.render_min_dy) || dy > static_cast<S>(lens.render_max_dy)))
                    return p;
                p.jd_yx = p.jd_xy;
            } else {
                const S d2 = x * x + y * y + z * z;
                if (!(d2 > S(0) && finite(d2)))
                    return p;
                p.depth = sqrt(d2);
                p.inv_depth = S(1) / p.depth;
                p.ux = x * p.inv_depth;
                p.uy = y * p.inv_depth;
                p.uz = z * p.inv_depth;
                const S r2 = p.ux * p.ux + p.uy * p.uy;
                if (r2 == S(0) && p.uz <= S(0))
                    return p;
                const S r = sqrt(r2);
                const S theta = atan2(r, p.uz);
                if (!(theta < static_cast<S>(lens.domain_limit)))
                    return p;
                // Resolved limits stay below 0.999 pi, so the closed forms see r >= sin(0.001 pi) behind the image
                // plane and r > 0.24 in front of the series edge.
                if (p.uz > S(0) && r2 <= static_cast<S>(kAxisSeriesLimit) * (p.uz * p.uz)) {
                    const S s = r2 / (p.uz * p.uz);
                    const S iz = S(1) / p.uz;
                    const S iz3 = iz * iz * iz;
                    p.beta = iz * (S(1) + s * (S(-1.0 / 3) + s * (S(1.0 / 5) + s * (S(-1.0 / 7) + s * (S(1.0 / 9) + s * (S(-1.0 / 11) + s * S(1.0 / 13)))))));
                    p.gamma = iz3 * (S(-2.0 / 3) + s * (S(4.0 / 5) + s * (S(-6.0 / 7) + s * (S(8.0 / 9) + s * (S(-10.0 / 11) + s * (S(12.0 / 13) + s * S(-14.0 / 15)))))));
                    p.delta = iz3 * iz * iz * (S(8.0 / 5) + s * (S(-24.0 / 7) + s * (S(48.0 / 9) + s * (S(-80.0 / 11) + s * (S(120.0 / 13) + s * (S(-168.0 / 15) + s * S(224.0 / 17)))))));
                } else {
                    p.beta = theta / r;
                    p.gamma = (p.uz - p.beta) / r2;
                    p.delta = -(S(2) * p.uz + S(3) * p.gamma) / r2;
                }
                p.a = p.beta * p.ux;
                p.b = p.beta * p.uy;

                constexpr bool radial = std::is_base_of_v<RadialNativeLens, Lens>;
                lfs::core::detail::thin_prism_fisheye_from_theta_point(p.a, p.b, k, radial ? 4 : 10, dx, dy);
                const S t = p.a * p.a + p.b * p.b;
                const S h = S(1) + t * (k[0] + t * (k[1] + t * (k[2] + t * k[3])));
                const S dh = k[0] + t * (S(2) * k[1] + t * (S(3) * k[2] + S(4) * t * k[3]));
                if constexpr (radial) {
                    const S dr = S(2) * dh;
                    p.jd_xx = h + dr * p.a * p.a;
                    p.jd_xy = p.jd_yx = dr * p.a * p.b;
                    p.jd_yy = h + dr * p.b * p.b;
                } else {
                    lfs::core::detail::thin_prism_fisheye_jacobian(k, p.a, p.b, p.jd_xx, p.jd_xy, p.jd_yx, p.jd_yy);
                }
                const S radial_slope = h + S(2) * t * dh;
                const S jd_det = p.jd_xx * p.jd_yy - p.jd_xy * p.jd_yx;
                if (!(finite(radial_slope) && radial_slope > S(0) && finite(jd_det) && jd_det > S(0)))
                    return p;
            }

            S jb[6];
            base_jacobian(p, jb);
            const S m00 = fx * p.jd_xx, m01 = fx * p.jd_xy, m10 = fy * p.jd_yx, m11 = fy * p.jd_yy;
            S j[6];
            for (int c = 0; c < 3; ++c) {
                j[c] = m00 * jb[c] + m01 * jb[3 + c];
                j[3 + c] = m10 * jb[c] + m11 * jb[3 + c];
            }
            const S mean_x = cx + fx * dx, mean_y = cy + fy * dy;
            bool valid = finite(mean_x) && finite(mean_y);
            for (int i = 0; i < 6; ++i)
                valid = valid && finite(j[i]);
            if (!valid)
                return p;
            p.mean_x = mean_x;
            p.mean_y = mean_y;
            for (int i = 0; i < 6; ++i)
                p.j[i] = j[i];
            p.valid = true;
            return p;
        }

        // Contracts dL/dJ_D (g00 g01; g10 g11) with the second derivatives of the distortion at (a, b), a radial
        // factor h(t) of t = a^2 + b^2 with dh = h'(t) and ddh = h''(t), tangential p1 p2 and prism sx1 sx2 sy1 sy2
        // terms: the packed fisheye of thin_prism_fisheye_jacobian, or the OpenCV lens of opencv_lens without prism.
        template <typename S>
        LFS_NATIVE_HD void distortion_jacobian_vjp(const S dh, const S ddh, const S p1, const S p2,
                                                   const S sx1, const S sx2, const S sy1, const S sy2,
                                                   const S a, const S b,
                                                   const S g00, const S g01, const S g10, const S g11,
                                                   S& grad_a, S& grad_b) {
            const S t = a * a + b * b;
            const S tx = sx1 + S(2) * t * sx2;
            const S ty = sy1 + S(2) * t * sy2;
            const S c_ab = S(2) * b * dh + S(4) * a * a * b * ddh + S(2) * p1;
            const S c_ba = S(2) * a * dh + S(4) * a * b * b * ddh + S(2) * p2;
            const S dxx_da = S(6) * a * dh + S(4) * a * a * a * ddh + S(6) * p2 + S(2) * tx + S(8) * a * a * sx2;
            const S dxx_db = c_ab + S(8) * a * b * sx2;
            const S dxy_db = c_ba + S(2) * tx + S(8) * b * b * sx2;
            const S dyx_da = c_ab + S(2) * ty + S(8) * a * a * sy2;
            const S dyx_db = c_ba + S(8) * a * b * sy2;
            const S dyy_db = S(6) * b * dh + S(4) * b * b * b * ddh + S(6) * p1 + S(2) * ty + S(8) * b * b * sy2;
            grad_a = g00 * dxx_da + g01 * dxx_db + g10 * dyx_da + g11 * dyx_db;
            grad_b = g00 * dxx_db + g01 * dxy_db + g10 * dyx_db + g11 * dyy_db;
        }

        // Gradient of a loss in (mean, J, depth) with respect to the camera-space point P:
        // J^T dL/dmean + <dL/dJ, dJ/dP> + dL/ddepth ddepth/dP, with dJ/dP through J_D and J_B and depth |P| for a
        // fisheye, z for a distorted perspective. The second derivatives of the fisheye J_B are contracted on the
        // unit sphere and scaled by 1 / |P|^2 last.
        template <typename S, class Lens>
        LFS_NATIVE_HD void project_vjp(const Lens& lens, const Projection<S>& p, const S fx, const S fy,
                                       const S grad_mean_x, const S grad_mean_y, const S (&grad_j)[6],
                                       const S grad_depth, S& grad_x, S& grad_y, S& grad_z) {
            grad_x = grad_y = grad_z = S(0);
            if (!p.valid)
                return;
            const S ux = p.ux, uy = p.uy, uz = p.uz;
            S jb[6];
            base_jacobian(p, jb);
            const S m00 = fx * p.jd_xx, m01 = fx * p.jd_xy, m10 = fy * p.jd_yx, m11 = fy * p.jd_yy;
            S g_base[6];
            for (int c = 0; c < 3; ++c) {
                g_base[c] = m00 * grad_j[c] + m10 * grad_j[3 + c];
                g_base[3 + c] = m01 * grad_j[c] + m11 * grad_j[3 + c];
            }
            const S g00 = fx * (grad_j[0] * jb[0] + grad_j[1] * jb[1] + grad_j[2] * jb[2]);
            const S g01 = fx * (grad_j[0] * jb[3] + grad_j[1] * jb[4] + grad_j[2] * jb[5]);
            const S g10 = fy * (grad_j[3] * jb[0] + grad_j[4] * jb[1] + grad_j[5] * jb[2]);
            const S g11 = fy * (grad_j[3] * jb[3] + grad_j[4] * jb[4] + grad_j[5] * jb[5]);

            S k[10];
            load_distortion(lens, k);
            const bool perspective = !std::is_base_of_v<RadialNativeLens, Lens> && lens.kind == ProjectionKind::DistortedPerspective;
            const S t = p.a * p.a + p.b * p.b;
            S dh, ddh;
            if (perspective) {
                S h;
                lfs::core::detail::opencv_radial(k, t, h, dh, ddh);
            } else {
                dh = k[0] + t * (S(2) * k[1] + t * (S(3) * k[2] + S(4) * t * k[3]));
                ddh = S(2) * k[1] + t * (S(6) * k[2] + S(12) * t * k[3]);
            }
            S grad_a, grad_b;
            // The inlined Hessian contraction sees compile-time zero prism and tangential
            // coefficients from load_distortion on both radial instantiations.
            distortion_jacobian_vjp(dh, ddh, perspective ? k[6] : k[4], perspective ? k[7] : k[5],
                                    perspective ? S(0) : k[6], perspective ? S(0) : k[7],
                                    perspective ? S(0) : k[8], perspective ? S(0) : k[9],
                                    p.a, p.b, g00, g01, g10, g11, grad_a, grad_b);
            const S gdx = fx * grad_mean_x, gdy = fy * grad_mean_y;
            grad_a += p.jd_xx * gdx + p.jd_yx * gdy;
            grad_b += p.jd_xy * gdx + p.jd_yy * gdy;

            const S trace = g_base[0] + g_base[4];
            const S axial = ux * g_base[2] + uy * g_base[5];
            const S inv_depth2 = p.inv_depth * p.inv_depth;
            if (perspective) {
                // J_B = (I, -(a, b)) / z and depth z: only the last column and 1 / z vary with P.
                grad_x = jb[0] * grad_a + jb[3] * grad_b - g_base[2] * inv_depth2;
                grad_y = jb[1] * grad_a + jb[4] * grad_b - g_base[5] * inv_depth2;
                grad_z = jb[2] * grad_a + jb[5] * grad_b + grad_depth + (S(2) * axial - trace) * inv_depth2;
            } else {
                const S cross = g_base[1] + g_base[3];
                const S quad = ux * ux * g_base[0] + ux * uy * cross + uy * uy * g_base[4];
                const S radial = p.gamma * trace + p.delta * quad + S(2) * axial;
                grad_x = jb[0] * grad_a + jb[3] * grad_b + grad_depth * ux +
                         (ux * radial + p.gamma * (S(2) * ux * g_base[0] + uy * cross) - g_base[2]) * inv_depth2;
                grad_y = jb[1] * grad_a + jb[4] * grad_b + grad_depth * uy +
                         (uy * radial + p.gamma * (ux * cross + S(2) * uy * g_base[4]) - g_base[5]) * inv_depth2;
                grad_z = jb[2] * grad_a + jb[5] * grad_b + grad_depth * uz +
                         (S(2) * (quad + uz * axial) - trace) * inv_depth2;
            }
            // The forward pass checks J_D, not its second derivatives: a finite but extreme calibration can overflow
            // them (k1 = 4e19 and k4 = 2e19 take h'' to -inf on the axis, where 0 * inf contracts to NaN). Such a
            // point passes no gradient to its mean rather than a non-finite one.
            if (!(finite(grad_x) && finite(grad_y) && finite(grad_z)))
                grad_x = grad_y = grad_z = S(0);
        }

#if defined(__CUDACC__)
        // Surface = false compiles the surface-plane adjoint out of the sparse backward pass.
        template <class Lens, bool Surface = true>
        struct SparseLens {
            static constexpr bool kSurface = Surface && !std::is_same_v<Lens, CenterRadialNativeLens>;
            Lens calibration;
            bool value_only;
        };
        template <class T>
        inline constexpr bool is_sparse_lens_v = false;
        template <class Lens, bool Surface>
        inline constexpr bool is_sparse_lens_v<SparseLens<Lens, Surface>> = true;

        // Columns of [d J; n^T]^-1. Normalize the pixel rows independently so the
        // conditioning test is relative to focal length, including at the horizon.
        struct RayDifferential {
            float3 n, du, dv, normal;
        };

        __device__ __forceinline__ bool finite3(float3 v) {
            return finite(v.x) && finite(v.y) && finite(v.z);
        }

        __device__ __forceinline__ bool ray_differential(const Projection<float>& p, bool radial, RayDifferential& r) {
            r.n = radial ? make_float3(p.ux, p.uy, p.uz) : make_float3(0.f, 0.f, 1.f);
            float3 u = p.depth * make_float3(p.j[0], p.j[1], p.j[2]);
            float3 v = p.depth * make_float3(p.j[3], p.j[4], p.j[5]);
            const float su = fmaxf(fabsf(u.x), fmaxf(fabsf(u.y), fabsf(u.z)));
            const float sv = fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
            if (!(su > 0 && sv > 0 && finite(su) && finite(sv)))
                return false;
            u = u / su;
            v = v / sv;
            const float3 cofactor = cross(v, r.n);
            const float det = dot(u, cofactor);
            if (!(fabsf(det) * fminf(su, sv) > 1e-5f * fmaxf(su, sv)))
                return false;
            r.du = (cofactor / det) / su;
            r.dv = (cross(r.n, u) / det) / sv;
            r.normal = cross(u, v) / det;
            return finite3(r.du) && finite3(r.dv) && finite3(r.normal);
        }

        template <class Matrix>
        __device__ __forceinline__ float3 rotate(const Matrix& m, float3 x) {
            return make_float3(m.m11 * x.x + m.m12 * x.y + m.m13 * x.z,
                               m.m21 * x.x + m.m22 * x.y + m.m23 * x.z,
                               m.m31 * x.x + m.m32 * x.y + m.m33 * x.z);
        }

        template <class Matrix>
        __device__ __forceinline__ float3 rotate_transpose(const Matrix& m, float3 x) {
            return make_float3(m.m11 * x.x + m.m21 * x.y + m.m31 * x.z,
                               m.m12 * x.x + m.m22 * x.y + m.m32 * x.z,
                               m.m13 * x.x + m.m23 * x.y + m.m33 * x.z);
        }

        __device__ __forceinline__ float2 apply_symmetric(float3 c, float2 x) {
            return make_float2(c.x * x.x + c.y * x.y, c.y * x.x + c.z * x.y);
        }

        struct SurfacePlane {
            RayDifferential ray;
            float3 inv_var, m, q;
            float2 raw, h, slope, ch;
            float inv_kappa, lambda, quad, threshold, limit;
            bool limited;
        };

        // Recompute the same branch in backward. A valid zero slope still has a derivative.
        template <class Matrix>
        __device__ __forceinline__ bool surface_plane(
            const NativeLens& lens, const Projection<float>& p, float3 x, const Matrix& rotation,
            float3 variance, float4 w0, float4 w1, float4 w2, float3 c, float4 ho, float kernel,
            SurfacePlane& s) {
            if (!ray_differential(p, lens.kind == ProjectionKind::Fisheye, s.ray))
                return false;
            const float3 u = rotate_transpose(rotation, x);
            s.inv_var = make_float3(1.f / fmaxf(variance.x, 1e-12f), 1.f / fmaxf(variance.y, 1e-12f), 1.f / fmaxf(variance.z, 1e-12f));
            s.m = s.inv_var * u;
            const float kappa = dot(u, s.m);
            if (!(finite(kappa) && kappa > 1e-20f))
                return false;
            s.inv_kappa = 1.f / kappa;
            s.q = rotate(rotation, s.m) * s.inv_kappa;
            const float3 qc = make_float3(dot(make_float3(w0), s.q), dot(make_float3(w1), s.q), dot(make_float3(w2), s.q));
            s.raw = make_float2(dot(qc, s.ray.du), dot(qc, s.ray.dv));
            s.lambda = dot(qc, s.ray.normal);
            const float3 conic = make_float3(ho);
            if (!(finite3(c) && finite3(conic) && c.x > 0 && c.z > 0 && conic.x > 0 && conic.z > 0 && finite(s.lambda)))
                return false;
            s.h = s.raw - kernel * apply_symmetric(conic, s.raw);
            s.ch = apply_symmetric(c, s.h);
            s.quad = dot(s.h, s.ch);
            // Near singular ellipses lose the small eigenvalue in float. Reject
            // footprints whose rounded conic cannot reliably bound the slope.
            if (c.y * c.y > 0.999f * c.x * c.z || conic.y * conic.y > 0.999f * conic.x * conic.z) {
                const double det = double(c.x) * c.z - double(c.y) * c.y;
                const double inv_det = double(conic.x) * conic.z - double(conic.y) * conic.y;
                if (!(det > 1e-5 * double(c.x) * c.z && inv_det > 1e-5 * double(conic.x) * conic.z))
                    return false;
                const double a = double(c.x) * s.h.x + double(c.y) * s.h.y;
                const double b = double(c.y) * s.h.x + double(c.z) * s.h.y;
                s.ch = make_float2(float(a), float(b));
                s.quad = float(a * s.h.x + b * s.h.y);
            }
            s.threshold = 2.f * logf(ho.w * config::min_alpha_threshold_rcp);
            const float rho = p.depth * sqrtf(s.threshold * s.quad);
            if (!(s.threshold >= 0 && s.quad >= 0 && finite(rho)) || (s.quad == 0 && (s.h.x != 0 || s.h.y != 0)))
                return false;
            s.limited = rho > 0.5f;
            s.limit = s.limited ? 0.5f / rho : 1.f;
            s.slope = s.limit * s.h;
            return finite(s.slope.x) && finite(s.slope.y);
        }

        // Row (j0, j1, j2) of the camera-space Jacobian times the world-to-camera rotation.
        __device__ __forceinline__ float3 jw_row(const float j0, const float j1, const float j2,
                                                 const float4 w2c_r1, const float4 w2c_r2, const float4 w2c_r3) {
            return make_float3(j0 * w2c_r1.x + j1 * w2c_r2.x + j2 * w2c_r3.x,
                               j0 * w2c_r1.y + j1 * w2c_r2.y + j2 * w2c_r3.y,
                               j0 * w2c_r1.z + j1 * w2c_r2.z + j2 * w2c_r3.z);
        }

        template <class Lens>
        __device__ __forceinline__ float3 mean3d_cam_grad(
            const Lens& lens, const Projection<float>& projection, const float fx, const float fy,
            const float2 grad_mean2d, const float grad_depth, const float3 grad_jw_r1, const float3 grad_jw_r2,
            const float4 w2c_r1, const float4 w2c_r2, const float4 w2c_r3, float3 jac0 = {}, float3 jac1 = {}) {
            const float grad_j[6] = {
                w2c_r1.x * grad_jw_r1.x + w2c_r1.y * grad_jw_r1.y + w2c_r1.z * grad_jw_r1.z + jac0.x,
                w2c_r2.x * grad_jw_r1.x + w2c_r2.y * grad_jw_r1.y + w2c_r2.z * grad_jw_r1.z + jac0.y,
                w2c_r3.x * grad_jw_r1.x + w2c_r3.y * grad_jw_r1.y + w2c_r3.z * grad_jw_r1.z + jac0.z,
                w2c_r1.x * grad_jw_r2.x + w2c_r1.y * grad_jw_r2.y + w2c_r1.z * grad_jw_r2.z + jac1.x,
                w2c_r2.x * grad_jw_r2.x + w2c_r2.y * grad_jw_r2.y + w2c_r2.z * grad_jw_r2.z + jac1.y,
                w2c_r3.x * grad_jw_r2.x + w2c_r3.y * grad_jw_r2.y + w2c_r3.z * grad_jw_r2.z + jac1.z};
            float3 grad;
            project_vjp<float>(lens, projection, fx, fy, grad_mean2d.x, grad_mean2d.y, grad_j, grad_depth,
                               grad.x, grad.y, grad.z);
            return grad;
        }
#endif

    } // namespace native
} // namespace fast_lfs::rasterization

#undef LFS_NATIVE_HD
