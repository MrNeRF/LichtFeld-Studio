/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>
#include <cuda_runtime.h>

#include "Cameras.cuh"
#include "Common.h"

namespace gsplat_lfs {

    // Exact 3D tangent-cone footprint of a 3DGUT Gaussian (eval3d: alpha = opac * exp(-0.5 * |grd x gro|^2),
    // with forward ray hit t* = -dot(grd, gro) / |grd|^2 > 0).
    //
    // Every forward ray with alpha >= ALPHA_THRESHOLD intersects the planar ellipse c0 + a cos(t) + b sin(t)
    // in camera space (or every forward ray hits when the camera lies inside the r-sigma ellipsoid).
    // mean_c and r_ell store the enclosing 3D ball of the r-sigma ellipsoid itself for tight dual-cone exclusion.
    struct FootprintDisc {
        glm::fvec3 c0;
        glm::fvec3 a;
        glm::fvec3 b;
        glm::fvec3 mean_c;
        float r_ell;
        bool inside;
        bool valid;
    };

    inline __device__ bool footprint_disc_contains(const FootprintDisc& d, const glm::fvec3& dir);

    namespace detail {

        inline __device__ bool finite_vec2(const glm::fvec2& v) {
            return isfinite(v.x) && isfinite(v.y);
        }

        inline __device__ bool finite_vec3(const glm::fvec3& v) {
            return isfinite(v.x) && isfinite(v.y) && isfinite(v.z);
        }

        inline __device__ bool finite_vec4(const glm::fvec4& v) {
            return isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w);
        }

        // Overflow/underflow-safe Euclidean norm of a 3D vector.
        inline __device__ float safe_length3(const glm::fvec3& v) {
            const float m = fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
            if (!(m > 0.0f) || !isfinite(m))
                return 0.0f;
            const glm::fvec3 u = v / m;
            return m * sqrtf(glm::dot(u, u));
        }

        // Exact maximum Euclidean radius max_t |a cos t + b sin t| (largest singular value of [a b]),
        // rescaled to avoid fp32 overflow/underflow.
        inline __device__ float disc_bounding_radius(const FootprintDisc& d) {
            const float s = fmaxf(
                fmaxf(fabsf(d.a.x), fmaxf(fabsf(d.a.y), fabsf(d.a.z))),
                fmaxf(fabsf(d.b.x), fmaxf(fabsf(d.b.y), fabsf(d.b.z))));
            if (!(s > 0.0f) || !isfinite(s))
                return 0.0f;
            const glm::fvec3 a = d.a / s;
            const glm::fvec3 b = d.b / s;
            const float aa = glm::dot(a, a);
            const float bb = glm::dot(b, b);
            const float ab = glm::dot(a, b);
            const float diff = 0.5f * (aa - bb);
            const float eig_max = 0.5f * (aa + bb) + sqrtf(fmaxf(0.0f, diff * diff + ab * ab));
            return s * sqrtf(fmaxf(eig_max, 0.0f));
        }

        // Exact max / min Z attained over the planar ellipse c0 + u*a + v*b (u^2 + v^2 <= 1).
        inline __device__ float disc_max_z(const FootprintDisc& d) {
            return d.c0.z + numerically_stable_norm2(d.a.z, d.b.z);
        }

        inline __device__ float disc_min_z(const FootprintDisc& d) {
            return d.c0.z - numerically_stable_norm2(d.a.z, d.b.z);
        }

        constexpr int kRimSamples = 8;
        constexpr int kRearPolySamples = 16;
        constexpr int kWideRimSamples = 32;
        // 1 / cos(pi / 8), 1 / cos(pi / 16), and 1 / cos(pi / 32): circumscribed regular polygons.
        constexpr float kOctagonInflate = 1.0823922f;
        constexpr float kHexadecagonInflate = 1.0195912f;
        constexpr float kWideInflate = 1.0048386f;

        inline __device__ glm::fvec3 rim_point(const FootprintDisc& d, const int k, const float radius) {
            constexpr float kCos[8] = {1.0f, 0.70710678f, 0.0f, -0.70710678f,
                                       -1.0f, -0.70710678f, 0.0f, 0.70710678f};
            return d.c0 + radius * (kCos[k] * d.a + kCos[(k + 6) & 7] * d.b);
        }

        // Unit eigenvector of the smaller eigenvalue of symmetric 2x2 [[sxx, sxy], [sxy, syy]] in double precision.
        inline __device__ glm::dvec2 minor_axis_exact_d(const double sxx, const double sxy, const double syy) {
            const double dm = fmax(fabs(sxx), fmax(fabs(sxy), fabs(syy)));
            if (!(dm > 0.0) || !isfinite(dm))
                return glm::dvec2(1.0, 0.0);
            const double a = sxx / dm;
            const double b = sxy / dm;
            const double c = syy / dm;
            const double half_tr = 0.5 * (a + c);
            const double diff = 0.5 * (a - c);
            const double disc = sqrt(fmax(0.0, diff * diff + b * b));
            const double lam1 = fmax(0.0, half_tr + disc);
            const double det = fmax(0.0, a * c - b * b);
            const double lam2 = lam1 > 0.0 ? fmax(0.0, det / lam1) : 0.0;
            const double ux = b, uy = lam2 - a;
            const double vx = lam2 - c, vy = b;
            const double uu = ux * ux + uy * uy;
            const double vv = vx * vx + vy * vy;
            if (!(fmax(uu, vv) > 1e-24))
                return glm::dvec2(1.0, 0.0);
            if (uu > vv) {
                const double inv = rsqrt(uu);
                return glm::dvec2(ux * inv, uy * inv);
            }
            const double inv = rsqrt(vv);
            return glm::dvec2(vx * inv, vy * inv);
        }

        // Unit eigenvector of the smaller eigenvalue of symmetric 2x2 [[sxx, sxy], [sxy, syy]].
        // Uses double precision and Vieta's product formula to avoid FP32 cancellation at extreme aspect ratios.
        inline __device__ glm::fvec2 minor_axis_d(const double sxx, const double sxy, const double syy) {
            const glm::dvec2 n = minor_axis_exact_d(sxx, sxy, syy);
            return glm::fvec2(static_cast<float>(n.x), static_cast<float>(n.y));
        }

        // Exact orthogonal semi-axes (major ea, minor eb) of 2x2 symmetric PSD covariance [[cov.x, cov.y], [cov.y, cov.z]].
        // Retained in double precision so tiny sub-ULP normalized ellipses survive distorted rim evaluation.
        inline __device__ void ellipse_axes_2d(
            const glm::dvec3& cov,
            glm::dvec2& ea,
            glm::dvec2& eb,
            double& r_major) {
            const double dm = fmax(fabs(cov.x), fmax(fabs(cov.y), fabs(cov.z)));
            if (!(dm > 0.0) || !isfinite(dm)) {
                ea = glm::dvec2(0.0);
                eb = glm::dvec2(0.0);
                r_major = 0.0;
                return;
            }
            const double a = cov.x / dm;
            const double b = cov.y / dm;
            const double c = cov.z / dm;
            const double half_tr = 0.5 * (a + c);
            const double diff = 0.5 * (a - c);
            const double disc = sqrt(fmax(0.0, diff * diff + b * b));
            const double lam1 = fmax(0.0, half_tr + disc);
            const double det = fmax(0.0, a * c - b * b);
            const double lam2 = lam1 > 0.0 ? fmax(0.0, det / lam1) : 0.0;
            const glm::dvec2 e2 = minor_axis_exact_d(cov.x, cov.y, cov.z);
            const glm::dvec2 e1(-e2.y, e2.x);
            r_major = sqrt(lam1 * dm);
            const double r_minor = sqrt(lam2 * dm);
            ea = e1 * r_major;
            eb = e2 * r_minor;
        }

        // Narrow-axis slab |slab.xy . p - slab.z| <= 1 centered at center_proj with half-width half_width along unit n.
        // Evaluates scaling directly from (center_proj, half_width) in double precision to avoid (c + w) - (c - w)
        // cancellation and pads for FP32 dot-product rounding when |center_proj| is large.
        inline __device__ glm::fvec3 make_slab_centered(
            const glm::fvec2& n, const double center_proj, const double half_width) {
            if (!isfinite(half_width) || !(half_width >= 0.0) || !isfinite(center_proj))
                return glm::fvec3(0.0f);
            const double safe_w = 1.001 * half_width + 0.01 + 1e-5 * fabs(center_proj);
            const double inv = 1.0 / safe_w;
            const glm::fvec3 s(
                static_cast<float>(static_cast<double>(n.x) * inv),
                static_cast<float>(static_cast<double>(n.y) * inv),
                static_cast<float>(center_proj * inv));
            return finite_vec3(s) ? s : glm::fvec3(0.0f);
        }

        // Cancellation-free slab for a rim-fitted ellipse mid + ha*cos(t) + hb*sin(t) padded by pad.
        // Evaluates half-width directly as sqrt((n.ha)^2 + (n.hb)^2) in double (sum of squares).
        inline __device__ glm::fvec3 rim_slab_d(
            const glm::dvec2& mid,
            const glm::dvec2& ha,
            const glm::dvec2& hb,
            const glm::dvec2& pad) {
            const glm::fvec2 n = minor_axis_d(
                ha.x * ha.x + hb.x * hb.x, ha.x * ha.y + hb.x * hb.y, ha.y * ha.y + hb.y * hb.y);
            const double nx = static_cast<double>(n.x), ny = static_cast<double>(n.y);
            const double dha = nx * ha.x + ny * ha.y;
            const double dhb = nx * hb.x + ny * hb.y;
            const double w = sqrt(dha * dha + dhb * dhb) + fabs(nx) * pad.x + fabs(ny) * pad.y;
            const double c_proj = nx * mid.x + ny * mid.y;
            return make_slab_centered(n, c_proj, w);
        }

        inline __device__ glm::fvec3 rim_slab(
            const glm::fvec2& mid,
            const glm::fvec2& ha,
            const glm::fvec2& hb,
            const glm::fvec2& pad) {
            return rim_slab_d(glm::dvec2(mid), glm::dvec2(ha), glm::dvec2(hb), glm::dvec2(pad));
        }

        inline __device__ void ellipse_bounds(
            const glm::dvec2& centre, const glm::dvec3& cov,
            const glm::dvec2& pad,
            glm::fvec4& aabb, glm::fvec3& slab) {
            const double hx = sqrt(fmax(cov.x, 0.0)) + pad.x;
            const double hy = sqrt(fmax(cov.z, 0.0)) + pad.y;
            aabb = glm::fvec4(
                static_cast<float>(centre.x - hx),
                static_cast<float>(centre.y - hy),
                static_cast<float>(centre.x + hx),
                static_cast<float>(centre.y + hy));
            const double dm = fmax(fabs(cov.x), fmax(fabs(cov.y), fabs(cov.z)));
            if (!(dm > 0.0) || !isfinite(dm)) {
                slab = glm::fvec3(0.0f);
                return;
            }
            const double a = cov.x / dm, b = cov.y / dm, c = cov.z / dm;
            const double half_tr = 0.5 * (a + c);
            const double diff = 0.5 * (a - c);
            const double lam1 = fmax(0.0, half_tr + sqrt(fmax(0.0, diff * diff + b * b)));
            const double lam2 = lam1 > 0.0 ? fmax(0.0, (a * c - b * b) / lam1) : 0.0;
            // Fail open to the exact AABB if extreme perspective conditioning exceeds double precision reliability.
            if (!(lam1 > 0.0) || !(lam2 > 1e-12 * lam1)) {
                slab = glm::fvec3(0.0f);
                return;
            }
            const glm::fvec2 n = minor_axis_d(cov.x, cov.y, cov.z);
            const double nx = static_cast<double>(n.x);
            const double ny = static_cast<double>(n.y);
            const double w2 = fmax(
                fmax(0.0, nx * nx * cov.x + 2.0 * nx * ny * cov.y + ny * ny * cov.z),
                lam2 * dm);
            const double w = sqrt(w2) + fabs(nx) * pad.x + fabs(ny) * pad.y;
            const double c_proj = nx * centre.x + ny * centre.y;
            slab = make_slab_centered(n, c_proj, w);
        }

        // Exact dual-conic ellipse for undistorted pinhole when disc lies strictly in front of z = 0.
        // Computed in double precision and projectively rescaled to preserve minor-axis accuracy on
        // ill-conditioned needles while avoiding overflow and catastrophic cancellation.
        inline __device__ bool pinhole_ellipse(
            const FootprintDisc& d,
            const glm::dvec2& focal,
            const glm::dvec2& pp,
            glm::dvec2& centre,
            glm::dvec3& cov) {
            if (d.inside || !d.valid)
                return false;
            const glm::dvec3 dc0(d.c0);
            const glm::dvec3 da(d.a);
            const glm::dvec3 db(d.b);
            const double rz = hypot(da.z, db.z);
            const double min_z = dc0.z - rz;
            const double max_z = dc0.z + rz;
            if (!(dc0.z > 0.0) || !(min_z > 1e-3 * dc0.z))
                return false;

            const double s = fmax(
                fmax(fabs(dc0.x), fmax(fabs(dc0.y), fabs(dc0.z))),
                fmax(
                    fmax(fabs(da.x), fmax(fabs(da.y), fabs(da.z))),
                    fmax(fabs(db.x), fmax(fabs(db.y), fabs(db.z)))));
            if (!(s > 0.0) || !isfinite(s))
                return false;

            const double inv_s = 1.0 / s;
            const glm::dvec3 c0 = dc0 * inv_s;
            const glm::dvec3 a = da * inv_s;
            const glm::dvec3 b = db * inv_s;
            const double den = (min_z * inv_s) * (max_z * inv_s);
            if (!(den > 0.0) || !isfinite(den))
                return false;

            const double inv = 1.0 / den;
            const glm::dvec2 ctr(
                (c0.x * c0.z - a.x * a.z - b.x * b.z) * inv,
                (c0.y * c0.z - a.y * a.z - b.y * b.z) * inv);
            const double ab_x = a.x * b.z - a.z * b.x;
            const double ab_y = a.y * b.z - a.z * b.y;
            const double ca_x = c0.x * a.z - c0.z * a.x;
            const double cb_x = c0.x * b.z - c0.z * b.x;
            const double ca_y = c0.y * a.z - c0.z * a.y;
            const double cb_y = c0.y * b.z - c0.z * b.y;
            centre = glm::dvec2(focal.x * ctr.x + pp.x, focal.y * ctr.y + pp.y);
            const double inv2 = inv * inv;
            cov = glm::dvec3(
                focal.x * focal.x * fmax(ca_x * ca_x + cb_x * cb_x - ab_x * ab_x, 0.0) * inv2,
                focal.x * focal.y * (ca_x * ca_y + cb_x * cb_y - ab_x * ab_y) * inv2,
                focal.y * focal.y * fmax(ca_y * ca_y + cb_y * cb_y - ab_y * ab_y, 0.0) * inv2);
            return isfinite(centre.x) && isfinite(centre.y) &&
                   isfinite(cov.x) && isfinite(cov.y) && isfinite(cov.z);
        }

        // FP32 counterpart of pinhole_ellipse + ellipse_bounds for well-conditioned discs. Returns false when the
        // disc needs the FP64 path (grazing or crossing the camera plane, or out of FP32 range).
        //
        // With everything divided by c0.z, the projected semi-axes A = c.xy * a.z - a.xy and B = c.xy * b.z - b.xy
        // give the image ellipse directly: its half-width along n is sqrt(p1^2 + p2^2 - (p2 * a.z - p1 * b.z)^2) / den
        // with p1 = n.A, p2 = n.B and den = 1 - a.z^2 - b.z^2. The subtraction keeps at least the fraction den of
        // p1^2 + p2^2, so den >= 0.25 bounds every relative error here by a few dozen ulp. Rounding of A and B and of
        // the centre offset is proportional to the axis magnitudes; kAxisError covers it more than twice over, and
        // the distance-proportional margin is 1.5x the FP64 one, so these bounds always contain the FP64 bounds.
        inline __device__ bool pinhole_bounds_fp32(
            const FootprintDisc& d,
            const glm::fvec2& focal,
            const glm::fvec2& pp,
            glm::fvec4& aabb,
            glm::fvec3& slab) {
            constexpr float kMaxDepthSpread2 = 0.75f;
            constexpr float kAxisError = 1e-5f;
            if (!(d.c0.z > 1e-18f && d.c0.z < 1e18f))
                return false;
            const float inv_z = 1.0f / d.c0.z;
            const float az = d.a.z * inv_z;
            const float bz = d.b.z * inv_z;
            const float spread2 = az * az + bz * bz;
            if (!(spread2 <= kMaxDepthSpread2))
                return false;
            const float inv_den = 1.0f / (1.0f - spread2);

            const glm::fvec2 c(d.c0.x * inv_z, d.c0.y * inv_z);
            const glm::fvec2 a(d.a.x * inv_z, d.a.y * inv_z);
            const glm::fvec2 b(d.b.x * inv_z, d.b.y * inv_z);
            const glm::fvec2 scale(focal.x * inv_den, focal.y * inv_den);
            const glm::fvec2 axis_a(scale.x * fmaf(c.x, az, -a.x), scale.y * fmaf(c.y, az, -a.y));
            const glm::fvec2 axis_b(scale.x * fmaf(c.x, bz, -b.x), scale.y * fmaf(c.y, bz, -b.y));
            const glm::fvec2 centre(
                focal.x * c.x + (axis_a.x * az + axis_b.x * bz) + pp.x,
                focal.y * c.y + (axis_a.y * az + axis_b.y * bz) + pp.y);

            const glm::fvec2 axis_error(
                kAxisError * (fabsf(axis_a.x) + fabsf(axis_b.x) + fabsf(scale.x) * (fabsf(a.x) + fabsf(b.x))),
                kAxisError * (fabsf(axis_a.y) + fabsf(axis_b.y) + fabsf(scale.y) * (fabsf(a.y) + fabsf(b.y))));
            const glm::fvec2 pad(
                fmaxf(2e-3f, 1.5e-5f * (fabsf(focal.x) + fabsf(pp.x) + fabsf(centre.x))) + axis_error.x,
                fmaxf(2e-3f, 1.5e-5f * (fabsf(focal.y) + fabsf(pp.y) + fabsf(centre.y))) + axis_error.y);

            const glm::fvec2 cross_ab(axis_b.x * az - axis_a.x * bz, axis_b.y * az - axis_a.y * bz);
            const float cov_xx =
                fmaxf(axis_a.x * axis_a.x + axis_b.x * axis_b.x - cross_ab.x * cross_ab.x, 0.0f);
            const float cov_yy =
                fmaxf(axis_a.y * axis_a.y + axis_b.y * axis_b.y - cross_ab.y * cross_ab.y, 0.0f);
            const glm::fvec2 half(sqrtf(cov_xx) + pad.x, sqrtf(cov_yy) + pad.y);
            const glm::fvec4 box(centre.x - half.x, centre.y - half.y, centre.x + half.x, centre.y + half.y);
            // Also rejects overflow of the squared axes. 1e9 px keeps every square below inside FP32 range.
            if (!(fabsf(box.x) < 1e9f && fabsf(box.y) < 1e9f && fabsf(box.z) < 1e9f && fabsf(box.w) < 1e9f))
                return false;
            aabb = box;
            slab = glm::fvec3(0.0f);

            // Any unit n gives a valid slab because its half-width is evaluated for that n; the minor axis only
            // makes it tight. The major axis is formed without cancellation from the larger of its two columns.
            const float cov_max = fmaxf(cov_xx, cov_yy);
            if (!(cov_max > 1e-30f))
                return true; // The box is already as tight as the margin.
            const float inv_max = 1.0f / cov_max;
            const float half_diff = 0.5f * (cov_xx - cov_yy) * inv_max;
            const float cov_xy =
                (axis_a.x * axis_a.y + axis_b.x * axis_b.y - cross_ab.x * cross_ab.y) * inv_max;
            const float radius = sqrtf(half_diff * half_diff + cov_xy * cov_xy);
            const float along = radius + fabsf(half_diff);
            const float len2 = along * along + cov_xy * cov_xy;
            glm::fvec2 n(1.0f, 0.0f);
            if (len2 > 1e-20f) {
                const float inv_len = rsqrtf(len2);
                n = half_diff >= 0.0f ? glm::fvec2(-cov_xy * inv_len, along * inv_len)
                                      : glm::fvec2(-along * inv_len, cov_xy * inv_len);
            }
            const float p1 = n.x * axis_a.x + n.y * axis_a.y;
            const float p2 = n.x * axis_b.x + n.y * axis_b.y;
            const float p3 = p2 * az - p1 * bz;
            const float width =
                sqrtf(fmaxf(p1 * p1 + p2 * p2 - p3 * p3, 0.0f)) + fabsf(n.x) * pad.x + fabsf(n.y) * pad.y;
            const float centre_proj = n.x * centre.x + n.y * centre.y;
            const float inv_width = 1.0f / (1.001f * width + 0.0125f + 1.2e-5f * fabsf(centre_proj));
            slab = glm::fvec3(n.x * inv_width, n.y * inv_width, centre_proj * inv_width);
            return true;
        }

        inline __device__ float interval_mul_lo(
            const float a_lo, const float a_hi, const float b_lo, const float b_hi) {
            return fminf(fminf(a_lo * b_lo, a_lo * b_hi), fminf(a_hi * b_lo, a_hi * b_hi));
        }

        inline __device__ float interval_mul_hi(
            const float a_lo, const float a_hi, const float b_lo, const float b_hi) {
            return fmaxf(fmaxf(a_lo * b_lo, a_lo * b_hi), fmaxf(a_hi * b_lo, a_hi * b_hi));
        }

        // Certified interval check that det(J_q(uv)) > 0 and beta(u) > 0 everywhere on u = |uv|^2 in [u_lo, u_hi].
        // When true, q is a local diffeomorphism on E_uv so by the Open Mapping Theorem every extreme of q(E_uv)
        // lies on the boundary q(dE_uv). When false, callers must use certified interior interval bounds.
        inline __device__ bool opencv_pinhole_certify_fold_free(
            const OpenCVPinholeCameraModel<>& cam,
            const float u_lo,
            const float u_hi) {
            if (!isfinite(u_lo) || !isfinite(u_hi) || !(u_lo >= 0.0f) || !(u_hi >= u_lo))
                return false;
            const float u_lo2 = u_lo * u_lo, u_hi2 = u_hi * u_hi;
            const float u_lo3 = u_lo2 * u_lo, u_hi3 = u_hi2 * u_hi;
            if (!isfinite(u_hi3))
                return false;

            const auto& k = cam.parameters.radial_coeffs;
            auto poly_range = [&](const float c1, const float c2, const float c3) -> glm::fvec2 {
                const float p_min = 1.0f + fminf(c1 * u_lo, c1 * u_hi) + fminf(c2 * u_lo2, c2 * u_hi2) +
                                    fminf(c3 * u_lo3, c3 * u_hi3);
                const float p_max = 1.0f + fmaxf(c1 * u_lo, c1 * u_hi) + fmaxf(c2 * u_lo2, c2 * u_hi2) +
                                    fmaxf(c3 * u_lo3, c3 * u_hi3);
                return glm::fvec2(p_min, p_max);
            };
            auto dpoly_range = [&](const float c1, const float c2, const float c3) -> glm::fvec2 {
                const float d_min = c1 + fminf(2.0f * c2 * u_lo, 2.0f * c2 * u_hi) +
                                    fminf(3.0f * c3 * u_lo2, 3.0f * c3 * u_hi2);
                const float d_max = c1 + fmaxf(2.0f * c2 * u_lo, 2.0f * c2 * u_hi) +
                                    fmaxf(3.0f * c3 * u_lo2, 3.0f * c3 * u_hi2);
                return glm::fvec2(d_min, d_max);
            };
            const glm::fvec2 alpha = poly_range(k[0], k[1], k[2]);
            const glm::fvec2 beta = poly_range(k[3], k[4], k[5]);
            const glm::fvec2 dalpha = dpoly_range(k[0], k[1], k[2]);
            const glm::fvec2 dbeta = dpoly_range(k[3], k[4], k[5]);
            if (!finite_vec2(alpha) || !finite_vec2(beta) || !finite_vec2(dalpha) || !finite_vec2(dbeta))
                return false;
            if (!(beta.x > 1e-6f) || !(alpha.x > 1e-6f))
                return false;

            // Eigenvalues of the radial Jacobian: lambda_t = alpha / beta,
            // lambda_r = (alpha * beta + 2*u*(alpha'*beta - alpha*beta')) / beta^2.
            const float lt_min = alpha.x / beta.y;
            const float ab_lo = alpha.x * beta.x;
            const float dab_lo = interval_mul_lo(dalpha.x, dalpha.y, beta.x, beta.y);
            const float adb_hi = interval_mul_hi(alpha.x, alpha.y, dbeta.x, dbeta.y);
            const float diff_lo = dab_lo - adb_hi;
            const float num_lo = ab_lo + 2.0f * (diff_lo >= 0.0f ? (u_lo * diff_lo) : (u_hi * diff_lo));
            if (!(num_lo > 0.0f) || !isfinite(num_lo))
                return false;
            const float lr_min = num_lo / (beta.y * beta.y);

            // Frobenius upper bound on tangential + thin-prism Jacobian perturbation ||J_delta||_2 <= ||J_delta||_F.
            const auto& p = cam.parameters.tangential_coeffs;
            const auto& s = cam.parameters.thin_prism_coeffs;
            const float r_max = sqrtf(u_hi);
            const float r_max3 = r_max * u_hi;
            const float j00 = (2.0f * fabsf(p[0]) + 6.0f * fabsf(p[1]) + 2.0f * fabsf(s[0])) * r_max +
                              4.0f * fabsf(s[1]) * r_max3;
            const float j01 = (2.0f * fabsf(p[0]) + 2.0f * fabsf(p[1]) + 2.0f * fabsf(s[0])) * r_max +
                              4.0f * fabsf(s[1]) * r_max3;
            const float j10 = (2.0f * fabsf(p[0]) + 2.0f * fabsf(p[1]) + 2.0f * fabsf(s[2])) * r_max +
                              4.0f * fabsf(s[3]) * r_max3;
            const float j11 = (6.0f * fabsf(p[0]) + 2.0f * fabsf(p[1]) + 2.0f * fabsf(s[2])) * r_max +
                              4.0f * fabsf(s[3]) * r_max3;
            const float m_delta = sqrtf(j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11);
            if (!isfinite(m_delta))
                return false;
            return lt_min > m_delta + 1e-4f && lr_min > m_delta + 1e-4f;
        }

        // Certified interval-arithmetic enclosure of OpenCVPinhole distortion q(u, v) over
        // x in [x_lo, x_hi], y in [y_lo, y_hi], r^2 in [u_lo, u_hi].
        // Fails open (returns false) if u_hi^3 overflows or rational denominator beta can vanish.
        inline __device__ bool opencv_pinhole_rect_interval_q(
            const OpenCVPinholeCameraModel<>& cam,
            const float x_lo,
            const float x_hi,
            const float y_lo,
            const float y_hi,
            const float u_lo,
            const float u_hi,
            float& qx_lo,
            float& qx_hi,
            float& qy_lo,
            float& qy_hi) {
            if (!isfinite(u_lo) || !isfinite(u_hi) || !(u_lo >= 0.0f) || !(u_hi >= u_lo))
                return false;
            const float u_lo2 = u_lo * u_lo, u_hi2 = u_hi * u_hi;
            const float u_lo3 = u_lo2 * u_lo, u_hi3 = u_hi2 * u_hi;
            if (!isfinite(u_hi3))
                return false;

            const auto& k = cam.parameters.radial_coeffs;
            auto poly_range = [&](const float c1, const float c2, const float c3) -> glm::fvec2 {
                const float p_min = 1.0f + fminf(c1 * u_lo, c1 * u_hi) + fminf(c2 * u_lo2, c2 * u_hi2) +
                                    fminf(c3 * u_lo3, c3 * u_hi3);
                const float p_max = 1.0f + fmaxf(c1 * u_lo, c1 * u_hi) + fmaxf(c2 * u_lo2, c2 * u_hi2) +
                                    fmaxf(c3 * u_lo3, c3 * u_hi3);
                return glm::fvec2(p_min, p_max);
            };
            const glm::fvec2 alpha = poly_range(k[0], k[1], k[2]);
            const glm::fvec2 beta = poly_range(k[3], k[4], k[5]);
            if (!finite_vec2(alpha) || !finite_vec2(beta) || !(beta.x > 1e-6f))
                return false;

            // Only icD > 0 points are valid rays, so clamp the valid icD range below at 0.
            const float icd_lo = fmaxf(0.0f, alpha.x >= 0.0f ? (alpha.x / beta.y) : (alpha.x / beta.x));
            const float icd_hi = fmaxf(0.0f, alpha.y >= 0.0f ? (alpha.y / beta.x) : (alpha.y / beta.y));
            if (!isfinite(icd_lo) || !isfinite(icd_hi))
                return false;

            const auto& p = cam.parameters.tangential_coeffs;
            const auto& s = cam.parameters.thin_prism_coeffs;
            const float dx_max = (fabsf(p[0]) + 3.0f * fabsf(p[1]) + fabsf(s[0])) * u_hi + fabsf(s[1]) * u_hi2;
            const float dy_max = (3.0f * fabsf(p[0]) + fabsf(p[1]) + fabsf(s[2])) * u_hi + fabsf(s[3]) * u_hi2;

            qx_lo = interval_mul_lo(icd_lo, icd_hi, x_lo, x_hi) - dx_max;
            qx_hi = interval_mul_hi(icd_lo, icd_hi, x_lo, x_hi) + dx_max;
            qy_lo = interval_mul_lo(icd_lo, icd_hi, y_lo, y_hi) - dy_max;
            qy_hi = interval_mul_hi(icd_lo, icd_hi, y_lo, y_hi) + dy_max;
            return isfinite(qx_lo) && isfinite(qx_hi) && isfinite(qy_lo) && isfinite(qy_hi);
        }

        // Certified interval-arithmetic pixel AABB over the entire interior of E_uv.
        // Used whenever a distortion fold cannot be excluded inside E_uv. Leaves fullscreen `aabb`
        // untouched and returns false if the rational denominator can vanish or overflow.
        inline __device__ bool opencv_pinhole_interval_box(
            const OpenCVPinholeCameraModel<>& cam,
            const glm::dvec2& ctr_uv,
            const glm::dvec3& cov_uv,
            const float u_lo,
            const float u_hi,
            const glm::fvec2& focal,
            const glm::fvec2& pp,
            glm::fvec4& aabb) {
            const double hx = sqrt(fmax(cov_uv.x, 0.0));
            const double hy = sqrt(fmax(cov_uv.z, 0.0));
            float qx_lo = 0.0f, qx_hi = 0.0f, qy_lo = 0.0f, qy_hi = 0.0f;
            if (!opencv_pinhole_rect_interval_q(
                    cam,
                    static_cast<float>(ctr_uv.x - hx), static_cast<float>(ctr_uv.x + hx),
                    static_cast<float>(ctr_uv.y - hy), static_cast<float>(ctr_uv.y + hy),
                    u_lo, u_hi, qx_lo, qx_hi, qy_lo, qy_hi)) {
                return false;
            }
            const float pad_min = fmaxf(0.05f, 2e-5f * fmaxf(fabsf(focal.x), fabsf(focal.y)));
            const float px_lo = fminf(focal.x * qx_lo, focal.x * qx_hi) + pp.x - pad_min;
            const float px_hi = fmaxf(focal.x * qx_lo, focal.x * qx_hi) + pp.x + pad_min;
            const float py_lo = fminf(focal.y * qy_lo, focal.y * qy_hi) + pp.y - pad_min;
            const float py_hi = fmaxf(focal.y * qy_lo, focal.y * qy_hi) + pp.y + pad_min;
            const glm::fvec4 box(px_lo, py_lo, px_hi, py_hi);
            if (!finite_vec4(box))
                return false;
            aabb = box;
            return true;
        }

        // Certified interval-arithmetic exclusion for OpenCVPinhole over squared-radius interval u in [u_lo, u_hi].
        // Returns true ONLY when mathematically proven that every uv with u_lo <= |uv|^2 <= u_hi either has
        // icD(uv) <= 0 (rejected by compute_undistortion_newton) or |q(uv)| > sqrt(reach2).
        inline __device__ bool opencv_pinhole_interval_excludes(
            const OpenCVPinholeCameraModel<>& cam,
            const float u_lo,
            const float u_hi,
            const float reach2) {
            if (!isfinite(u_lo) || !isfinite(u_hi) || !(u_lo >= 0.0f) || !(u_hi >= u_lo))
                return false;
            const float u_lo2 = u_lo * u_lo, u_hi2 = u_hi * u_hi;
            const float u_lo3 = u_lo2 * u_lo, u_hi3 = u_hi2 * u_hi;
            if (!isfinite(u_hi3))
                return false;

            const auto& k = cam.parameters.radial_coeffs;
            auto poly_range = [&](const float c1, const float c2, const float c3) -> glm::fvec2 {
                const float p_min = 1.0f + fminf(c1 * u_lo, c1 * u_hi) + fminf(c2 * u_lo2, c2 * u_hi2) +
                                    fminf(c3 * u_lo3, c3 * u_hi3);
                const float p_max = 1.0f + fmaxf(c1 * u_lo, c1 * u_hi) + fmaxf(c2 * u_lo2, c2 * u_hi2) +
                                    fmaxf(c3 * u_lo3, c3 * u_hi3);
                return glm::fvec2(p_min, p_max);
            };
            const glm::fvec2 alpha = poly_range(k[0], k[1], k[2]);
            const glm::fvec2 beta = poly_range(k[3], k[4], k[5]);
            if (!finite_vec2(alpha) || !finite_vec2(beta))
                return false;

            // Certified icD <= 0 everywhere on [u_lo, u_hi] (denominator stays strictly one sign).
            if ((alpha.y <= 0.0f && beta.x > 0.0f) || (alpha.x > 0.0f && beta.y <= 0.0f))
                return true;

            // Certified |q(uv)| > sqrt(reach2) everywhere on [u_lo, u_hi].
            if (alpha.x > 0.0f && beta.x > 0.0f && beta.y > 0.0f) {
                const float icD_min = alpha.x / beta.y;
                const auto& p = cam.parameters.tangential_coeffs;
                const auto& s = cam.parameters.thin_prism_coeffs;
                const float dx_max = (fabsf(p[0]) + 3.0f * fabsf(p[1]) + fabsf(s[0])) * u_hi + fabsf(s[1]) * u_hi2;
                const float dy_max = (3.0f * fabsf(p[0]) + fabsf(p[1]) + fabsf(s[2])) * u_hi + fabsf(s[3]) * u_hi2;
                const float delta_max = numerically_stable_norm2(dx_max, dy_max);
                if (isfinite(delta_max) && sqrtf(u_lo) * icD_min - delta_max > sqrtf(reach2) + 1e-4f)
                    return true;
            }
            return false;
        }

        // Evaluate OpenCVPinhole distortion directly on normalized (u, v) in double precision so
        // tiny sub-ULP normalized ellipses under steep distortion slopes never collapse onto one point.
        // Also outputs q_err_out bounding the normalized-coordinate displacement from FP32 inverse-ray
        // quantization (||J_q(u, v)|| * ULP(u, v)).
        inline __device__ bool opencv_pinhole_distort_uv_d(
            const OpenCVPinholeCameraModel<>& cam,
            const glm::dvec2& uv,
            const double reach2,
            glm::dvec2& q_out,
            glm::dvec2& q_err_out,
            bool& near_fold_out) {
            q_err_out = glm::dvec2(0.0);
            const double u = uv.x;
            const double v = uv.y;
            const double r2 = u * u + v * v;
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            const auto& k = cam.parameters.radial_coeffs;
            const auto& p = cam.parameters.tangential_coeffs;
            const auto& s = cam.parameters.thin_prism_coeffs;
            const double k0 = static_cast<double>(k[0]);
            const double k1 = static_cast<double>(k[1]);
            const double k2 = static_cast<double>(k[2]);
            const double k3 = static_cast<double>(k[3]);
            const double k4 = static_cast<double>(k[4]);
            const double k5 = static_cast<double>(k[5]);
            const double num = 1.0 + k0 * r2 + k1 * r4 + k2 * r6;
            const double den = 1.0 + k3 * r2 + k4 * r4 + k5 * r6;
            if (!(fabs(den) > 0.0) || !isfinite(den) || !isfinite(num)) {
                near_fold_out = true;
                const double uv_len = hypot(u, v);
                q_out = uv_len > 1e-20 ? uv * (sqrt(reach2) / uv_len) : glm::dvec2(0.0);
                return false;
            }
            const double icD = num / den;
            if (!(icD > 0.0) || !isfinite(icD)) {
                near_fold_out = true;
                const double uv_len = hypot(u, v);
                q_out = uv_len > 1e-20 ? uv * (sqrt(reach2) / uv_len) : glm::dvec2(0.0);
                return false;
            }
            const double dnum = k0 + 2.0 * k1 * r2 + 3.0 * k2 * r4;
            const double dden = k3 + 2.0 * k4 * r2 + 3.0 * k5 * r4;
            const double dicD = (dnum * den - num * dden) / (den * den);
            const double p0d = static_cast<double>(p[0]);
            const double p1d = static_cast<double>(p[1]);
            const double s0d = static_cast<double>(s[0]), s1d = static_cast<double>(s[1]);
            const double s2d = static_cast<double>(s[2]), s3d = static_cast<double>(s[3]);
            const double sx_r = s0d + 2.0 * s1d * r2;
            const double sy_r = s2d + 2.0 * s3d * r2;
            const double e00 = 2.0 * p0d * v + 6.0 * p1d * u + 2.0 * u * sx_r;
            const double e01 = 2.0 * p0d * u + 2.0 * p1d * v + 2.0 * v * sx_r;
            const double e10 = 2.0 * p0d * u + 2.0 * p1d * v + 2.0 * u * sy_r;
            const double e11 = 6.0 * p0d * v + 2.0 * p1d * u + 2.0 * v * sy_r;
            const double dqx_du = icD + 2.0 * u * u * dicD + e00;
            const double dqx_dv = 2.0 * u * v * dicD + e01;
            const double dqy_du = 2.0 * u * v * dicD + e10;
            const double dqy_dv = icD + 2.0 * v * v * dicD + e11;
            const double det_j =
                icD * (icD + 2.0 * r2 * dicD) +
                icD * (e00 + e11) +
                2.0 * dicD * (v * v * e00 + u * u * e11 - u * v * (e01 + e10)) +
                (e00 * e11 - e01 * e10);
            if (!(det_j > 0.1) || !isfinite(det_j))
                near_fold_out = true;

            const double num_abs = 1.0 + fabs(k0) * r2 + fabs(k1) * r4 + fabs(k2) * r6;
            const double den_abs = 1.0 + fabs(k3) * r2 + fabs(k4) * r4 + fabs(k5) * r6;
            const double icd_err = 8e-7 * (num_abs + fabs(icD) * den_abs) / fabs(den);
            const double a1 = 2.0 * u * v;
            const double a2 = r2 + 2.0 * u * u;
            const double a3 = r2 + 2.0 * v * v;
            const double dx_abs = fabs(p0d * a1) + fabs(p1d * a2) + r2 * (fabs(s0d) + r2 * fabs(s1d));
            const double dy_abs = fabs(p0d * a3) + fabs(p1d * a1) + r2 * (fabs(s2d) + r2 * fabs(s3d));
            const double uv_ulp = 2e-7 * fmax(1.0, hypot(u, v));
            q_err_out = glm::dvec2(
                (fabs(dqx_du) + fabs(dqx_dv)) * uv_ulp + icd_err * fabs(u) + 8e-7 * dx_abs,
                (fabs(dqy_du) + fabs(dqy_dv)) * uv_ulp + icd_err * fabs(v) + 8e-7 * dy_abs);
            if (!isfinite(q_err_out.x) || !isfinite(q_err_out.y)) {
                near_fold_out = true;
                q_err_out = glm::dvec2(0.0);
            }

            const double qx = icD * u + p0d * a1 + p1d * a2 + r2 * (s0d + r2 * s1d);
            const double qy = icD * v + p0d * a3 + p1d * a1 + r2 * (s2d + r2 * s3d);
            const glm::dvec2 q(qx, qy);
            const double q2 = q.x * q.x + q.y * q.y;
            if (!isfinite(q2)) {
                near_fold_out = true;
                q_out = glm::dvec2(0.0);
                return false;
            }
            if (q2 > reach2) {
                q_out = q * sqrt(reach2 / q2);
                return false;
            }
            q_out = q;
            return true;
        }

        // Sutherland-Hodgman clip of a 3D convex polygon against half-space dot(n, v) >= -eps.
        inline __device__ int clip_polygon_halfspace(
            const glm::fvec3* in_pts,
            const int in_n,
            const glm::fvec3& n,
            const float eps,
            glm::fvec3* out_pts,
            const int max_out) {
            if (in_n <= 0)
                return 0;
            int out_n = 0;
            glm::fvec3 prev = in_pts[in_n - 1];
            float d_prev = glm::dot(n, prev) + eps;
            for (int i = 0; i < in_n; ++i) {
                const glm::fvec3 cur = in_pts[i];
                const float d_cur = glm::dot(n, cur) + eps;
                const bool prev_in = d_prev >= 0.0f;
                const bool cur_in = d_cur >= 0.0f;
                if (prev_in != cur_in) {
                    const float denom = d_prev - d_cur;
                    const float t = fabsf(denom) > 1e-30f ? fminf(fmaxf(d_prev / denom, 0.0f), 1.0f) : 0.5f;
                    if (out_n < max_out)
                        out_pts[out_n++] = prev + t * (cur - prev);
                }
                if (cur_in && out_n < max_out)
                    out_pts[out_n++] = cur;
                prev = cur;
                d_prev = d_cur;
            }
            return out_n;
        }

        // Certified 32-edge boundary interval enclosure for fold-free distorted OpenCV pinhole ellipses.
        // Because the caller certified det(J) > 0 and beta > 0 across the entire circumscribed 32-gon P_32,
        // by the Open Mapping Theorem all extrema of (qx, qy) over E_uv <= P_32 occur on d(P_32).
        // Evaluating unclamped interval arithmetic on every edge of d(P_32) certifies complete coverage
        // without reach2-clamping loss, while failing open to fullscreen on overflow or vanishing beta.
        inline __device__ bool opencv_pinhole_wide_box(
            const FootprintDisc& d,
            const OpenCVPinholeCameraModel<>& cam,
            const glm::dvec2& ctr_uv,
            const glm::dvec2& ea,
            const glm::dvec2& eb,
            const float u_lo,
            const float u_hi,
            const uint32_t width,
            const uint32_t height,
            glm::fvec4& aabb) {
            aabb = glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
            const glm::fvec2 focal(cam.parameters.focal_length[0], cam.parameters.focal_length[1]);
            const glm::fvec2 pp(cam.parameters.principal_point[0], cam.parameters.principal_point[1]);
            const glm::fvec2 corner(
                fmaxf(pp.x, static_cast<float>(width) - pp.x) / fabsf(focal.x),
                fmaxf(pp.y, static_cast<float>(height) - pp.y) / fabsf(focal.y));
            const float reach2 = 1.1f * glm::dot(corner, corner);

            if (!footprint_disc_contains(d, glm::fvec3(0.0f, 0.0f, 1.0f)) &&
                opencv_pinhole_interval_excludes(cam, u_lo, u_hi, reach2)) {
                return false;
            }

            constexpr double kStep = 6.28318530717958648 / static_cast<double>(kWideRimSamples);
            constexpr double kInflate = static_cast<double>(kWideInflate);
            glm::dvec2 prev_uv = ctr_uv + kInflate * ea;
            float qx_min = 1e30f, qx_max = -1e30f;
            float qy_min = 1e30f, qy_max = -1e30f;
            for (int k = 1; k <= kWideRimSamples; ++k) {
                const double ang = (k == kWideRimSamples) ? 0.0 : kStep * static_cast<double>(k);
                const glm::dvec2 cur_uv = ctr_uv + kInflate * (cos(ang) * ea + sin(ang) * eb);
                const double x_lo_d = fmin(prev_uv.x, cur_uv.x);
                const double x_hi_d = fmax(prev_uv.x, cur_uv.x);
                const double y_lo_d = fmin(prev_uv.y, cur_uv.y);
                const double y_hi_d = fmax(prev_uv.y, cur_uv.y);
                const float x_lo = static_cast<float>(x_lo_d - 1e-6 * fabs(x_lo_d));
                const float x_hi = static_cast<float>(x_hi_d + 1e-6 * fabs(x_hi_d));
                const float y_lo = static_cast<float>(y_lo_d - 1e-6 * fabs(y_lo_d));
                const float y_hi = static_cast<float>(y_hi_d + 1e-6 * fabs(y_hi_d));
                const glm::dvec2 e = cur_uv - prev_uv;
                const double e2 = e.x * e.x + e.y * e.y;
                const double t_near = e2 > 1e-30 ? fmin(fmax(-(prev_uv.x * e.x + prev_uv.y * e.y) / e2, 0.0), 1.0) : 0.0;
                const glm::dvec2 p_near = prev_uv + t_near * e;
                const float r2_lo = static_cast<float>(fmax(0.0, (p_near.x * p_near.x + p_near.y * p_near.y) * (1.0 - 1e-5)));
                const float r2_hi = static_cast<float>(
                    fmax(prev_uv.x * prev_uv.x + prev_uv.y * prev_uv.y,
                         cur_uv.x * cur_uv.x + cur_uv.y * cur_uv.y) *
                    (1.0 + 1e-5));

                float ex_lo = 0.0f, ex_hi = 0.0f, ey_lo = 0.0f, ey_hi = 0.0f;
                if (!opencv_pinhole_rect_interval_q(
                        cam, x_lo, x_hi, y_lo, y_hi, r2_lo, r2_hi, ex_lo, ex_hi, ey_lo, ey_hi)) {
                    return true;
                }
                qx_min = fminf(qx_min, ex_lo);
                qx_max = fmaxf(qx_max, ex_hi);
                qy_min = fminf(qy_min, ey_lo);
                qy_max = fmaxf(qy_max, ey_hi);
                prev_uv = cur_uv;
            }

            const float pad_min = fmaxf(0.05f, 2e-5f * fmaxf(fabsf(focal.x), fabsf(focal.y)));
            const float px_lo = fminf(focal.x * qx_min, focal.x * qx_max) + pp.x - pad_min;
            const float px_hi = fmaxf(focal.x * qx_min, focal.x * qx_max) + pp.x + pad_min;
            const float py_lo = fminf(focal.y * qy_min, focal.y * qy_max) + pp.y - pad_min;
            const float py_hi = fmaxf(focal.y * qy_min, focal.y * qy_max) + pp.y + pad_min;
            const glm::fvec4 box(px_lo, py_lo, px_hi, py_hi);
            if (finite_vec4(box))
                aabb = box;
            return true;
        }

        // Fisheye normalized distorted coordinates (used for both OpenCVFisheye and ThinPrismFisheye).
        template <class FisheyeModel>
        inline __device__ bool fisheye_distort_ray(
            const FisheyeModel& cam,
            const glm::fvec3& p,
            const float reach2,
            glm::fvec2& q_out) {
            const float xy_norm = numerically_stable_norm2(p.x, p.y);
            if (xy_norm <= 0.0f) {
                if (p.z <= 0.0f) {
                    q_out = glm::fvec2(0.0f);
                    return false;
                }
                q_out = glm::fvec2(0.0f);
                return true;
            }
            const float theta_full = atan2f(xy_norm, p.z);
            bool in_view = static_cast<double>(theta_full) < cam.max_angle_d;
            const float theta = in_view ? theta_full : cam.max_angle;
            const float thetad = eval_poly_odd_horner(cam.forward_poly_odd, theta);
            if (!(thetad > 0.0f) || !isfinite(thetad)) {
                q_out = glm::fvec2(0.0f);
                return false;
            }
            const glm::fvec2 dir_xy(p.x / xy_norm, p.y / xy_norm);
            glm::fvec2 q = dir_xy * thetad;
            if constexpr (requires { cam.thin_prism_terms(glm::fvec2{}); }) {
                q += cam.thin_prism_terms(dir_xy * theta);
            }
            const float q2 = glm::dot(q, q);
            if (!isfinite(q2)) {
                q_out = glm::fvec2(0.0f);
                return false;
            }
            if (q2 > reach2) {
                in_view = false;
                q *= sqrtf(reach2 / q2);
            }
            q_out = q;
            return in_view;
        }

        // Proven minimum polar angle theta from +Z over the ellipsoid using the tighter of
        // B(mean_c, r_ell) (exact for spheres up to 90 deg) and B(d.c0, r_disc) (tight for radial cigars).
        inline __device__ float dual_cone_min_theta(
            const FootprintDisc& d,
            const float r_disc,
            const float dist_len) {
            float min_theta = 0.0f;
            const float mean_len = safe_length3(d.mean_c);
            if (d.r_ell < mean_len && mean_len > 0.0f) {
                const float c_ang = atan2f(numerically_stable_norm2(d.mean_c.x, d.mean_c.y), d.mean_c.z);
                const float half_ang = asinf(fminf(d.r_ell / mean_len, 1.0f));
                min_theta = fmaxf(min_theta, c_ang - half_ang);
            }
            if (r_disc < dist_len && dist_len > 0.0f) {
                const float c_ang = atan2f(numerically_stable_norm2(d.c0.x, d.c0.y), d.c0.z);
                const float half_ang = asinf(fminf(r_disc / dist_len, 1.0f));
                min_theta = fmaxf(min_theta, c_ang - half_ang);
            }
            return min_theta;
        }

        // Proven conservative AABB of the circular annulus sector [theta_lo, theta_hi] x [phi_c - dphi, phi_c + dphi]
        // under monotonic radial fisheye distortion (plus exact thin-prism perturbation margin if applicable).
        template <class FisheyeModel>
        inline __device__ bool fisheye_annulus_sector_box(
            const FisheyeModel& cam,
            const glm::fvec2& focal,
            const glm::fvec2& pp,
            const float theta_lo,
            const float theta_hi,
            const float phi_c,
            const float dphi,
            glm::fvec4& aabb) {
            const float r_lo = fmaxf(0.0f, eval_poly_odd_horner(cam.forward_poly_odd, theta_lo));
            const float r_hi = fmaxf(r_lo, eval_poly_odd_horner(cam.forward_poly_odd, theta_hi));
            if (!isfinite(r_lo) || !isfinite(r_hi))
                return false;

            const float phi_lo = phi_c - dphi;
            const float phi_hi = phi_c + dphi;
            glm::fvec2 q_lo(1e30f), q_hi(-1e30f);
            auto add_angle = [&](const float phi) {
                const glm::fvec2 dir(cosf(phi), sinf(phi));
                q_lo = glm::min(q_lo, glm::min(dir * r_lo, dir * r_hi));
                q_hi = glm::max(q_hi, glm::max(dir * r_lo, dir * r_hi));
            };
            add_angle(phi_lo);
            add_angle(phi_hi);
            const int k_min = static_cast<int>(ceilf(phi_lo / (0.5f * PI)));
            const int k_max = static_cast<int>(floorf(phi_hi / (0.5f * PI)));
            for (int k = k_min; k <= k_max && k <= k_min + 4; ++k) {
                add_angle(static_cast<float>(k) * (0.5f * PI));
            }

            glm::fvec2 tp_pad(0.0f);
            if constexpr (requires { cam.thin_prism_terms(glm::fvec2{}); }) {
                const auto& tp = cam.parameters.thin_prism_coeffs;
                const float t2 = theta_hi * theta_hi;
                tp_pad.x = (fabsf(tp[0]) + 3.0f * fabsf(tp[1]) + fabsf(tp[2])) * t2;
                tp_pad.y = (3.0f * fabsf(tp[0]) + fabsf(tp[1]) + fabsf(tp[3])) * t2;
            }

            const float pad_px = fmaxf(0.05f, 2e-5f * fmaxf(fabsf(focal.x), fabsf(focal.y)));
            const glm::fvec2 p0 = focal * (q_lo - tp_pad) + pp;
            const glm::fvec2 p1 = focal * (q_hi + tp_pad) + pp;
            const glm::fvec2 lo = glm::min(p0, p1) - pad_px;
            const glm::fvec2 hi = glm::max(p0, p1) + pad_px;
            if (!finite_vec2(lo) || !finite_vec2(hi))
                return false;
            aabb = glm::fvec4(lo, hi);
            return true;
        }

        // Certified upper bound on the polar angle theta <= cam.max_angle that can project within
        // normalized corner radius r_corner (accounting conservatively for thin-prism terms if present).
        template <class FisheyeModel>
        inline __device__ float fisheye_visible_max_angle(const FisheyeModel& cam, const float r_corner) {
            float r_eff = r_corner + 1e-4f;
            if constexpr (requires { cam.thin_prism_terms(glm::fvec2{}); }) {
                const auto& tp = cam.parameters.thin_prism_coeffs;
                const float t2 = cam.max_angle * cam.max_angle;
                const float tx = (fabsf(tp[0]) + 3.0f * fabsf(tp[1]) + fabsf(tp[2])) * t2;
                const float ty = (3.0f * fabsf(tp[0]) + fabsf(tp[1]) + fabsf(tp[3])) * t2;
                r_eff += numerically_stable_norm2(tx, ty);
            }
            const float max_ang_hi =
                static_cast<double>(cam.max_angle) < cam.max_angle_d ? nextafterf(cam.max_angle, 4.0f) : cam.max_angle;
            const float f_max = eval_poly_odd_horner(cam.forward_poly_odd, max_ang_hi);
            if (!isfinite(f_max) || f_max <= r_eff)
                return max_ang_hi;
            // forward_poly_odd is strictly increasing on [0, max_ang_hi]; bisect for guaranteed upper bound.
            float lo = 0.0f;
            float hi = max_ang_hi;
            for (int i = 0; i < 14; ++i) {
                const float mid = 0.5f * (lo + hi);
                if (eval_poly_odd_horner(cam.forward_poly_odd, mid) <= r_eff)
                    lo = mid;
                else
                    hi = mid;
            }
            return hi;
        }

        // Certified exclusion when the entire tangent disc lies strictly inside the convex rear cone
        // {p_z < 0, theta(p) > theta_limit} (valid whenever theta_limit > pi / 2).
        // Because the circumscribed 16-gon contains the disc and the rear cone is strictly convex,
        // all 16 vertices lying inside the cone proves no ray hitting the ellipsoid has theta <= theta_limit.
        inline __device__ bool disc_inside_convex_rear_cone(const FootprintDisc& d, const float theta_limit) {
            if (!(theta_limit > 0.5f * PI + 1e-4f))
                return false;
            constexpr float kStep = 6.28318530717958648f / static_cast<float>(kRearPolySamples);
            for (int k = 0; k < kRearPolySamples; ++k) {
                const float ang = kStep * static_cast<float>(k);
                const glm::fvec3 p = d.c0 + kHexadecagonInflate * (cosf(ang) * d.a + sinf(ang) * d.b);
                if (!(p.z < 0.0f))
                    return false;
                const float th = atan2f(numerically_stable_norm2(p.x, p.y), p.z);
                if (!(th > theta_limit + 1e-5f))
                    return false;
            }
            return true;
        }

        // Accumulate the pure radial annulus sector [r_lo, r_hi] x [phi_c - dphi, phi_c + dphi]
        // into normalized distorted bounds [q_lo, q_hi].
        inline __device__ void fisheye_accum_radial_sector(
            const float r_lo,
            const float r_hi,
            const float phi_c,
            const float dphi,
            glm::fvec2& q_lo,
            glm::fvec2& q_hi) {
            const float phi_lo = phi_c - dphi;
            const float phi_hi = phi_c + dphi;
            auto add_angle = [&](const float phi) {
                const glm::fvec2 dir(cosf(phi), sinf(phi));
                q_lo = glm::min(q_lo, glm::min(dir * r_lo, dir * r_hi));
                q_hi = glm::max(q_hi, glm::max(dir * r_lo, dir * r_hi));
            };
            add_angle(phi_lo);
            add_angle(phi_hi);
            const int k_min = static_cast<int>(ceilf(phi_lo / (0.5f * PI)));
            const int k_max = static_cast<int>(floorf(phi_hi / (0.5f * PI)));
            for (int k = k_min; k <= k_max && k <= k_min + 4; ++k) {
                add_angle(static_cast<float>(k) * (0.5f * PI));
            }
        }

        // Exact stationary parameter t* of cos(theta(t)) = P_z(t) / |P(t)| along 3D segment P(t) = A + t*(B - A).
        // Because the numerator of d/dt cos(theta(t)) is strictly linear in t, theta(t) has at most one interior extremum.
        inline __device__ float segment_theta_extremum_t(const glm::fvec3& a_in, const glm::fvec3& b_in) {
            const float m = fmaxf(
                fmaxf(fabsf(a_in.x), fmaxf(fabsf(a_in.y), fabsf(a_in.z))),
                fmaxf(fabsf(b_in.x), fmaxf(fabsf(b_in.y), fabsf(b_in.z))));
            if (!(m > 0.0f) || !isfinite(m))
                return -1.0f;
            const float inv_m = 1.0f / m;
            const glm::fvec3 a = a_in * inv_m;
            const glm::fvec3 e = (b_in - a_in) * inv_m;
            const float aa = glm::dot(a, a);
            const float ae = glm::dot(a, e);
            const float ee = glm::dot(e, e);
            const float num = a.z * ae - e.z * aa;
            const float den = e.z * ae - a.z * ee;
            if (fabsf(den) <= 1e-12f * fmaxf(aa, fmaxf(ee, 1e-12f)))
                return -1.0f;
            const float t = num / den;
            return (isfinite(t) && t > 0.0f && t < 1.0f) ? t : -1.0f;
        }

        // Accumulate one 3D linear sub-segment [a, b] into certified radial bounds [q_lo, q_hi].
        template <class FisheyeModel>
        inline __device__ void fisheye_accum_segment_certified(
            const FisheyeModel& cam,
            const glm::fvec3& a,
            const glm::fvec3& b,
            const float theta_vis_max,
            glm::fvec2& q_lo,
            glm::fvec2& q_hi,
            float& max_vis_theta,
            bool& any_vis,
            bool& failed_open) {
            constexpr float kRayRotEps = 4e-6f;
            const glm::fvec3 e = b - a;
            const float e_xy2 = e.x * e.x + e.y * e.y;
            const float t_xy = e_xy2 > 1e-30f ? fminf(fmaxf(-(a.x * e.x + a.y * e.y) / e_xy2, 0.0f), 1.0f) : 0.0f;
            const glm::fvec3 p_xy = a + t_xy * e;
            const float min_xy = numerically_stable_norm2(p_xy.x, p_xy.y);
            const float max_len = fmaxf(safe_length3(a), safe_length3(b));
            const float rot_xy_err = kRayRotEps * max_len;

            // Segment crosses or grazes the Z axis (within FP32 world-ray rotation uncertainty).
            if (min_xy <= fmaxf(1e-5f * fmaxf(fabsf(p_xy.z), 1e-6f), rot_xy_err)) {
                if (!(p_xy.z > 0.0f)) {
                    failed_open = true;
                    return;
                }
                // Crosses +Z (theta = 0): two radial sectors from theta = 0 to a and b.
                any_vis = true;
                const glm::fvec3 ends[2] = {a, b};
                for (int i = 0; i < 2; ++i) {
                    const float xy = numerically_stable_norm2(ends[i].x, ends[i].y);
                    const float end_len = safe_length3(ends[i]);
                    const float end_rot_err = kRayRotEps * end_len;
                    const float th = fminf(theta_vis_max, atan2f(xy, ends[i].z) + 1e-5f);
                    max_vis_theta = fmaxf(max_vis_theta, th);
                    const float r_hi = fmaxf(0.0f, eval_poly_odd_horner(cam.forward_poly_odd, th));
                    if (!isfinite(r_hi)) {
                        failed_open = true;
                        return;
                    }
                    if (xy > fmaxf(end_rot_err, 1e-20f)) {
                        const float phi_i = atan2f(ends[i].y, ends[i].x);
                        const float dphi_i = fminf(PI, asinf(fminf(end_rot_err / xy, 1.0f)) + 1e-5f);
                        fisheye_accum_radial_sector(0.0f, r_hi, phi_i, dphi_i, q_lo, q_hi);
                    } else {
                        q_lo = glm::min(q_lo, glm::fvec2(-r_hi));
                        q_hi = glm::max(q_hi, glm::fvec2(r_hi));
                    }
                }
                return;
            }

            const float th0 = atan2f(numerically_stable_norm2(a.x, a.y), a.z);
            const float th1 = atan2f(numerically_stable_norm2(b.x, b.y), b.z);
            float th_min = fminf(th0, th1);
            float th_max = fmaxf(th0, th1);
            const float t_star = segment_theta_extremum_t(a, b);
            if (t_star > 0.0f) {
                const glm::fvec3 ps = a + t_star * e;
                const float ths = atan2f(numerically_stable_norm2(ps.x, ps.y), ps.z);
                th_min = fminf(th_min, ths);
                th_max = fmaxf(th_max, ths);
            }
            const float theta_lo = fmaxf(0.0f, th_min - 1e-5f);
            const float theta_hi = fminf(PI, th_max + 1e-5f);
            if (theta_lo <= theta_vis_max + 1e-5f)
                any_vis = true;

            const float t_lo = fminf(theta_lo, theta_vis_max);
            const float t_hi = fminf(theta_hi, theta_vis_max);
            max_vis_theta = fmaxf(max_vis_theta, t_hi);
            const float r_lo = fmaxf(0.0f, eval_poly_odd_horner(cam.forward_poly_odd, t_lo));
            const float r_hi = fmaxf(r_lo, eval_poly_odd_horner(cam.forward_poly_odd, t_hi));
            if (!isfinite(r_lo) || !isfinite(r_hi)) {
                failed_open = true;
                return;
            }

            const float phi0 = atan2f(a.y, a.x);
            const float phi1 = atan2f(b.y, b.x);
            float dphi = phi1 - phi0;
            if (dphi > PI)
                dphi -= 2.0f * PI;
            else if (dphi < -PI)
                dphi += 2.0f * PI;
            // Disambiguate near-antipodal XY segments with the exact 2D signed cross product.
            if (fabsf(dphi) > PI - 1e-3f) {
                const float cross_xy = a.x * b.y - a.y * b.x;
                dphi = (cross_xy >= 0.0f) ? fabsf(dphi) : -fabsf(dphi);
            }
            const float phi_mid = phi0 + 0.5f * dphi;
            // Propagate FP32 world-ray rotation uncertainty into azimuth bounds (amplifies by 1/sin(theta) near poles).
            const float dphi_rot = asinf(fminf(rot_xy_err / min_xy, 1.0f));
            const float half_dphi = fminf(PI, 0.5f * fabsf(dphi) + 1e-5f + dphi_rot);
            fisheye_accum_radial_sector(r_lo, r_hi, phi_mid, half_dphi, q_lo, q_hi);
        }

        // Certified 32-edge spherical-segment enclosure for OpenCVFisheye and ThinPrismFisheye.
        // Because forward_poly_odd is strictly increasing on [0, theta_vis_max] and -Z is outside the
        // circumscribed 32-gon K >= D, the meridian theorem certifies that the union of the radially
        // projected edge annulus sectors encloses every visible point p in D (plus exact thin-prism pad).
        template <class FisheyeModel>
        inline __device__ bool fisheye_wide_box(
            const FootprintDisc& d,
            const FisheyeModel& cam,
            const float r_disc,
            const float dist_len,
            const float theta_vis_max,
            const uint32_t width,
            const uint32_t height,
            glm::fvec4& aabb) {
            aabb = glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
            const glm::fvec2 focal(cam.parameters.focal_length[0], cam.parameters.focal_length[1]);
            const glm::fvec2 pp(cam.parameters.principal_point[0], cam.parameters.principal_point[1]);

            auto fail_open_visible_disk = [&]() -> bool {
                (void)fisheye_annulus_sector_box(cam, focal, pp, 0.0f, theta_vis_max, 0.0f, PI, aabb);
                return true;
            };

            // 1) Certify whether the circumscribed 32-gon K intersects the -Z or +Z optical axis.
            bool contains_plus_z = footprint_disc_contains(d, glm::fvec3(0.0f, 0.0f, 1.0f));
            const float det_xy = d.a.x * d.b.y - d.a.y * d.b.x;
            const float scale_xy =
                fmaxf(fabsf(d.a.x), fabsf(d.a.y)) * fmaxf(fabsf(d.b.x), fabsf(d.b.y));
            const float r_lim = kWideInflate + 1e-3f;
            if (fabsf(det_xy) > 1e-6f * fmaxf(scale_xy, 1e-20f)) {
                const float u0 = (-d.c0.x * d.b.y + d.c0.y * d.b.x) / det_xy;
                const float v0 = (-d.a.x * d.c0.y + d.a.y * d.c0.x) / det_xy;
                if (isfinite(u0) && isfinite(v0) && (u0 * u0 + v0 * v0) <= r_lim * r_lim) {
                    const float z0 = d.c0.z + u0 * d.a.z + v0 * d.b.z;
                    if (!(z0 > 0.0f))
                        return fail_open_visible_disk();
                    contains_plus_z = true;
                }
            } else {
                // Plane of the disc is nearly parallel to the Z axis: check if XY strip can cover (0, 0).
                const float axy = numerically_stable_norm2(d.a.x, d.a.y);
                const float bxy = numerically_stable_norm2(d.b.x, d.b.y);
                const glm::fvec2 major_xy = (axy >= bxy) ? glm::fvec2(d.a.x, d.a.y) : glm::fvec2(d.b.x, d.b.y);
                const float m_len = fmaxf(axy, bxy);
                bool strip_hits_z = true;
                if (m_len > 1e-20f) {
                    const glm::fvec2 n_xy(-major_xy.y / m_len, major_xy.x / m_len);
                    const float dist_z = fabsf(d.c0.x * n_xy.x + d.c0.y * n_xy.y);
                    const float half_w =
                        r_lim * (fabsf(d.a.x * n_xy.x + d.a.y * n_xy.y) + fabsf(d.b.x * n_xy.x + d.b.y * n_xy.y));
                    strip_hits_z = dist_z <= half_w + 1e-4f * fmaxf(dist_len, 1e-6f);
                }
                if (strip_hits_z) {
                    const float z_half = r_lim * numerically_stable_norm2(d.a.z, d.b.z);
                    if (d.c0.z - z_half <= 0.0f)
                        return fail_open_visible_disk();
                    contains_plus_z = true;
                }
            }

            // 2) -Z is strictly outside K: accumulate exact certified annulus sectors over all 32 edges.
            constexpr float kStep = 6.28318530717958648f / static_cast<float>(kWideRimSamples);
            glm::fvec3 prev_p = d.c0 + kWideInflate * d.a;
            glm::fvec2 q_lo(1e30f), q_hi(-1e30f);
            float max_vis_theta = 0.0f;
            bool any_vis = false;
            bool failed_open = false;

            auto process_subsegment = [&](const glm::fvec3& s0, const glm::fvec3& s1) {
                const float p0 = atan2f(s0.y, s0.x);
                const float p1 = atan2f(s1.y, s1.x);
                float dp = fabsf(p1 - p0);
                if (dp > PI)
                    dp = 2.0f * PI - dp;
                // Subdivide wide-azimuth sub-segments (e.g. anisotropic needles crossing near +Z)
                // so the certified box stays tight while keeping O(1) cost for typical edges.
                const int n_sub = (dp > 0.12f) ? min(8, static_cast<int>(ceilf(dp / 0.12f))) : 1;
                glm::fvec3 cur_a = s0;
                for (int s = 1; s <= n_sub && !failed_open; ++s) {
                    const float frac = static_cast<float>(s) / static_cast<float>(n_sub);
                    const glm::fvec3 cur_b = (s == n_sub) ? s1 : (s0 + frac * (s1 - s0));
                    fisheye_accum_segment_certified(
                        cam, cur_a, cur_b, theta_vis_max, q_lo, q_hi, max_vis_theta, any_vis, failed_open);
                    cur_a = cur_b;
                }
            };

            for (int k = 1; k <= kWideRimSamples && !failed_open; ++k) {
                const float ang = (k == kWideRimSamples) ? 0.0f : kStep * static_cast<float>(k);
                const glm::fvec3 cur_p = d.c0 + kWideInflate * (cosf(ang) * d.a + sinf(ang) * d.b);
                const float t_star = segment_theta_extremum_t(prev_p, cur_p);
                if (t_star > 0.0f) {
                    const glm::fvec3 mid_p = prev_p + t_star * (cur_p - prev_p);
                    process_subsegment(prev_p, mid_p);
                    if (!failed_open)
                        process_subsegment(mid_p, cur_p);
                } else {
                    process_subsegment(prev_p, cur_p);
                }
                prev_p = cur_p;
            }

            if (failed_open)
                return fail_open_visible_disk();
            if (!any_vis && !contains_plus_z)
                return false;
            if (contains_plus_z) {
                q_lo = glm::min(q_lo, glm::fvec2(0.0f));
                q_hi = glm::max(q_hi, glm::fvec2(0.0f));
            }

            glm::fvec2 tp_pad(0.0f);
            if constexpr (requires { cam.thin_prism_terms(glm::fvec2{}); }) {
                const auto& tp = cam.parameters.thin_prism_coeffs;
                const float t2 = max_vis_theta * max_vis_theta;
                tp_pad.x = (fabsf(tp[0]) + 3.0f * fabsf(tp[1]) + fabsf(tp[2])) * t2;
                tp_pad.y = (3.0f * fabsf(tp[0]) + fabsf(tp[1]) + fabsf(tp[3])) * t2;
            }

            const float pad_px = fmaxf(0.05f, 2e-5f * fmaxf(fabsf(focal.x), fabsf(focal.y)));
            const glm::fvec2 p0 = focal * (q_lo - tp_pad) + pp;
            const glm::fvec2 p1 = focal * (q_hi + tp_pad) + pp;
            const glm::fvec2 lo = glm::min(p0, p1) - pad_px;
            const glm::fvec2 hi = glm::max(p0, p1) + pad_px;
            const glm::fvec4 box(lo, hi);
            if (finite_vec4(box))
                aabb = box;
            return true;
        }

    } // namespace detail

    inline __device__ FootprintDisc compute_footprint_disc(
        const glm::fvec3& mean_c,
        const glm::fmat3& R_c, // columns = splat local axes in camera space
        const glm::fvec3& scale,
        const float r2) {
        FootprintDisc d{};
        d.valid = false;
        d.inside = false;
        d.mean_c = mean_c;
        d.r_ell = 0.0f;
        if (!(r2 > 0.0f) || !isfinite(r2) ||
            !detail::finite_vec3(mean_c) || !detail::finite_vec3(scale) ||
            !(scale.x >= 0.0f && scale.y >= 0.0f && scale.z >= 0.0f)) {
            return d;
        }
        // Bounds only: slightly thickening needle-thin splats strictly contains the real ellipsoid
        // and keeps s_safe / s_max in [1e-3, 1].
        const float max_s = fmaxf(scale.x, fmaxf(scale.y, scale.z));
        const float floor_s = fmaxf(1e-3f * max_s, 1e-12f);
        const glm::fvec3 s_safe(
            fmaxf(scale.x, floor_s),
            fmaxf(scale.y, floor_s),
            fmaxf(scale.z, floor_s));
        const float s_max = fmaxf(s_safe.x, fmaxf(s_safe.y, s_safe.z));
        d.r_ell = sqrtf(r2) * s_max;

        const glm::fvec3 mc_local = glm::transpose(R_c) * mean_c;
        if (!detail::finite_vec3(mc_local)) {
            return d;
        }
        const float m_scale = fmaxf(fabsf(mc_local.x), fmaxf(fabsf(mc_local.y), fabsf(mc_local.z)));
        if (!(m_scale > 0.0f)) {
            d.valid = true;
            d.inside = true;
            d.c0 = mean_c;
            d.a = glm::fvec3(0.0f);
            d.b = glm::fvec3(0.0f);
            return d;
        }

        // Rescaled h_scaled has components in [-1000, 1000]: cannot overflow or underflow in fp32.
        const glm::fvec3 h_scaled = (mc_local / m_scale) / (s_safe / s_max);
        const float h_scaled_len = sqrtf(glm::dot(h_scaled, h_scaled));
        if (!(h_scaled_len > 0.0f) || !isfinite(h_scaled_len)) {
            return d;
        }

        // True |h_raw| = h_scaled_len * (m_scale / s_max), so sqrt(r2 / |h_raw|^2) = ratio.
        const float ratio = (sqrtf(r2) / h_scaled_len) * (s_max / m_scale);
        if (isnan(ratio)) {
            return d;
        }
        // hh <= 1.001 * r2  <=>  ratio^2 >= 1 / 1.001
        const float k = ratio * ratio;
        if (!(k < (1.0f / 1.001f))) {
            d.valid = true;
            d.inside = true;
            d.c0 = mean_c;
            d.a = glm::fvec3(0.0f);
            d.b = glm::fvec3(0.0f);
            return d;
        }

        const float rho = sqrtf(fmaxf(0.0f, r2 * (1.0f - k)));
        const glm::fvec3 h = h_scaled / h_scaled_len;

        // Orthonormal basis (u1, u2) perpendicular to unit vector h (Duff et al. 2017).
        const float sg = h.z >= 0.0f ? 1.0f : -1.0f;
        const float p = -1.0f / (sg + h.z);
        const float o = h.x * h.y * p;
        const glm::fvec3 u1(1.0f + sg * h.x * h.x * p, sg * o, -sg * h.x);
        const glm::fvec3 u2(o, sg + h.y * h.y * p, -h.y);

        d.inside = false;
        d.c0 = mean_c * (1.0f - k);
        d.a = R_c * (rho * s_safe * u1);
        d.b = R_c * (rho * s_safe * u2);
        d.valid = detail::finite_vec3(d.c0) && detail::finite_vec3(d.a) && detail::finite_vec3(d.b);
        return d;
    }

    // Whether the forward ray along `dir` from the camera origin intersects `d`.
    // Separately normalizes a and b to avoid 8th-order overflow/underflow.
    inline __device__ bool footprint_disc_contains(const FootprintDisc& d, const glm::fvec3& dir) {
        if (!d.valid)
            return false;
        if (d.inside)
            return true;
        const float la = detail::safe_length3(d.a);
        const float lb = detail::safe_length3(d.b);
        if (!(la > 0.0f) || !(lb > 0.0f))
            return false;
        const glm::fvec3 a_hat = d.a / la;
        const glm::fvec3 b_hat = d.b / lb;
        const glm::fvec3 n = glm::cross(a_hat, b_hat);
        const float n_len = detail::safe_length3(n);
        if (!(n_len > 1e-12f))
            return false;
        const glm::fvec3 n_hat = n / n_len;
        const float num = glm::dot(d.c0, n_hat);
        const float den = glm::dot(dir, n_hat);
        if (den == 0.0f || num == 0.0f || (num > 0.0f) != (den > 0.0f))
            return false;
        const float t = num / den;
        if (!(t > 0.0f) || !isfinite(t))
            return false;
        const glm::fvec3 p = dir * t - d.c0;
        const float u = (glm::dot(glm::cross(p, b_hat), n_hat) / n_len) / la;
        const float v = (glm::dot(glm::cross(a_hat, p), n_hat) / n_len) / lb;
        return isfinite(u) && isfinite(v) && (u * u + v * v <= 1.0f + 1e-5f);
    }

    struct PinholeFootprintBounds {
        glm::fvec4 aabb;
        glm::fvec3 slab;
        bool hit;
    };

    // The two exact PerfectPinhole paths below are rare, so they stay out of line and take and return only the
    // values they need: a reference to the caller's locals would pin them to stack memory on the FP32 path too,
    // and every register they use counts towards the calling kernel.

    // Exact conservative pixel AABB + narrow-axis slab in FP64 for a disc strictly in front of z = 0. No hit if the
    // inputs exceed the range of the FP64 formulation.
    static __device__ __noinline__ PinholeFootprintBounds pinhole_ellipse_bounds_exact(
        const glm::fvec3 c0,
        const glm::fvec3 a,
        const glm::fvec3 b,
        const glm::fvec2 focal,
        const glm::fvec2 pp) {
        PinholeFootprintBounds out{glm::fvec4(0.0f), glm::fvec3(0.0f), false};
        FootprintDisc d{};
        d.c0 = c0;
        d.a = a;
        d.b = b;
        d.valid = true;
        glm::dvec2 centre;
        glm::dvec3 cov;
        if (!detail::pinhole_ellipse(d, glm::dvec2(focal), glm::dvec2(pp), centre, cov))
            return out;
        // Conservative numerical margin covering FP32 pixel-center unprojection rounding
        // ((px - pp) / focal) near image edges and large principal-point offsets.
        const glm::dvec2 pad(
            fmax(1e-3, 1e-5 * (fabs(static_cast<double>(focal.x)) +
                               fabs(static_cast<double>(pp.x)) + fabs(centre.x))),
            fmax(1e-3, 1e-5 * (fabs(static_cast<double>(focal.y)) +
                               fabs(static_cast<double>(pp.y)) + fabs(centre.y))));
        detail::ellipse_bounds(centre, cov, pad, out.aabb, out.slab);
        out.hit = true;
        return out;
    }

    // Disc crosses or grazes z = 0: clip the circumscribed octagon directly against
    // the 5 homogeneous frustum planes (z >= 0 and the 4 image border planes).
    static __device__ __noinline__ PinholeFootprintBounds pinhole_clipped_bounds(
        const glm::fvec3 c0,
        const glm::fvec3 a,
        const glm::fvec3 b,
        const glm::fvec2 focal,
        const glm::fvec2 pp,
        const uint32_t width,
        const uint32_t height) {
        PinholeFootprintBounds out{
            glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)), glm::fvec3(0.0f), true};
        FootprintDisc d{};
        d.c0 = c0;
        d.a = a;
        d.b = b;
        glm::fvec3 poly_a[16];
        glm::fvec3 poly_b[16];
        float v_scale = 0.0f;
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            poly_a[k] = detail::rim_point(d, k, detail::kOctagonInflate);
            v_scale = fmaxf(v_scale, fmaxf(fabsf(poly_a[k].x), fmaxf(fabsf(poly_a[k].y), fabsf(poly_a[k].z))));
        }
        if (!(v_scale > 0.0f) || !isfinite(v_scale))
            return out;
        const float inv_s = 1.0f / v_scale;
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            poly_a[k] *= inv_s;
        }

        const float u0 = (0.0f - pp.x) / focal.x;
        const float u1 = (static_cast<float>(width) - pp.x) / focal.x;
        const float v0 = (0.0f - pp.y) / focal.y;
        const float v1 = (static_cast<float>(height) - pp.y) / focal.y;
        const float u_min = fminf(u0, u1);
        const float u_max = fmaxf(u0, u1);
        const float v_min = fminf(v0, v1);
        const float v_max = fmaxf(v0, v1);
        const float u_eps = 1e-5f * (1.0f + fmaxf(fabsf(u_min), fabsf(u_max)));
        const float v_eps = 1e-5f * (1.0f + fmaxf(fabsf(v_min), fabsf(v_max)));

        int n = detail::clip_polygon_halfspace(poly_a, detail::kRimSamples, glm::fvec3(0.0f, 0.0f, 1.0f), 0.0f, poly_b, 16);
        n = detail::clip_polygon_halfspace(poly_b, n, glm::fvec3(1.0f, 0.0f, -u_min), u_eps, poly_a, 16);
        n = detail::clip_polygon_halfspace(poly_a, n, glm::fvec3(-1.0f, 0.0f, u_max), u_eps, poly_b, 16);
        n = detail::clip_polygon_halfspace(poly_b, n, glm::fvec3(0.0f, 1.0f, -v_min), v_eps, poly_a, 16);
        n = detail::clip_polygon_halfspace(poly_a, n, glm::fvec3(0.0f, -1.0f, v_max), v_eps, poly_b, 16);
        if (n == 0) {
            out.hit = false;
            return out;
        }

        glm::fvec2 lo(1e30f), hi(-1e30f);
        for (int i = 0; i < n; ++i) {
            if (!(poly_b[i].z > 1e-7f))
                return out; // Clipped polygon reaches the camera origin: fail open to full image.
            const glm::fvec2 px(
                focal.x * (poly_b[i].x / poly_b[i].z) + pp.x,
                focal.y * (poly_b[i].y / poly_b[i].z) + pp.y);
            if (!detail::finite_vec2(px))
                return out;
            lo = glm::min(lo, px);
            hi = glm::max(hi, px);
        }
        out.aabb = glm::fvec4(lo - 1e-2f, hi + 1e-2f);
        return out;
    }

    // Conservative pixel AABB [lo.x, lo.y, hi.x, hi.y] + narrow-axis slab for PerfectPinhole: FP32 for ordinary
    // splats, FP64 for those that graze the camera plane or leave the FP32 range, clipping for those that cross it.
    inline __device__ bool footprint_bounds_perfect_pinhole(
        const FootprintDisc& d,
        const glm::fvec2& focal,
        const glm::fvec2& pp,
        const uint32_t width,
        const uint32_t height,
        glm::fvec4& aabb,
        glm::fvec3& slab) {
        aabb = glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
        slab = glm::fvec3(0.0f);
        if (!d.valid)
            return false;
        if (d.inside)
            return true;
        if (!(detail::disc_max_z(d) > 0.0f))
            return false;
        if (detail::pinhole_bounds_fp32(d, focal, pp, aabb, slab))
            return true;
        // The FP64 ellipse needs the whole disc farther from z = 0 than 1e-3 of its depth. The FP32 test sits just
        // below that, so rounding can only send a disc to the ellipse needlessly; it is then clipped like the others.
        if (detail::disc_min_z(d) > 0.999e-3f * d.c0.z) {
            const PinholeFootprintBounds exact = pinhole_ellipse_bounds_exact(d.c0, d.a, d.b, focal, pp);
            if (exact.hit) {
                aabb = exact.aabb;
                slab = exact.slab;
                return true;
            }
        }
        const PinholeFootprintBounds clipped = pinhole_clipped_bounds(d.c0, d.a, d.b, focal, pp, width, height);
        aabb = clipped.aabb;
        return clipped.hit;
    }

    // Exact conservative pixel AABB + narrow-axis slab for OpenCVPinhole (rational radial + tangential + prism).
    inline __device__ bool footprint_bounds_opencv_pinhole(
        const FootprintDisc& d,
        const OpenCVPinholeCameraModel<>& cam,
        const uint32_t width,
        const uint32_t height,
        glm::fvec4& aabb,
        glm::fvec3& slab) {
        aabb = glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
        slab = glm::fvec3(0.0f);
        if (!d.valid)
            return false;
        if (d.inside)
            return true;
        if (!(detail::disc_max_z(d) > 0.0f))
            return false;

        glm::dvec2 ctr_uv_d(0.0);
        glm::dvec3 cov_uv_d(0.0);
        const bool have_ellipse = detail::pinhole_ellipse(
            d, glm::dvec2(1.0, 1.0), glm::dvec2(0.0, 0.0), ctr_uv_d, cov_uv_d);
        if (!have_ellipse) {
            // Disc crosses or grazes z = 0 with max_z > 0: undistorted rays reach unbounded (u, v),
            // which arbitrary OpenCV distortion can map anywhere; fail open conservatively.
            return true;
        }
        glm::dvec2 ea_d(0.0), eb_d(0.0);
        double r_uv_max_d = 0.0;
        detail::ellipse_axes_2d(cov_uv_d, ea_d, eb_d, r_uv_max_d);

        const glm::fvec2 focal(cam.parameters.focal_length[0], cam.parameters.focal_length[1]);
        const glm::fvec2 pp(cam.parameters.principal_point[0], cam.parameters.principal_point[1]);
        const glm::dvec2 focal_d(focal);
        const glm::dvec2 pp_d(pp);
        const glm::dvec2 corner_d(
            fmax(pp_d.x, static_cast<double>(width) - pp_d.x) / fabs(focal_d.x),
            fmax(pp_d.y, static_cast<double>(height) - pp_d.y) / fabs(focal_d.y));
        const double reach2_d = 1.1 * (corner_d.x * corner_d.x + corner_d.y * corner_d.y);
        const float reach2 = static_cast<float>(reach2_d);

        const double c_uv_d = hypot(ctr_uv_d.x, ctr_uv_d.y);
        const double r_min_d = fmax(0.0, c_uv_d - static_cast<double>(detail::kWideInflate) * r_uv_max_d);
        const double r_max_d = c_uv_d + static_cast<double>(detail::kWideInflate) * r_uv_max_d;
        const float u_lo = static_cast<float>(fmax(0.0, r_min_d * r_min_d * (1.0 - 1e-4)));
        const float u_hi = static_cast<float>(r_max_d * r_max_d * (1.0 + 1e-4));

        // Certify that distortion is fold-free across the entire interior of P_32 >= E_uv before
        // using boundary enclosure. If a fold cannot be excluded, use certified interior interval arithmetic.
        if (!detail::opencv_pinhole_certify_fold_free(cam, u_lo, u_hi)) {
            if (detail::opencv_pinhole_interval_excludes(cam, u_lo, u_hi, reach2))
                return false;
            (void)detail::opencv_pinhole_interval_box(cam, ctr_uv_d, cov_uv_d, u_lo, u_hi, focal, pp, aabb);
            return true;
        }

        constexpr double kCos[8] = {1.0, 0.70710678118654752, 0.0, -0.70710678118654752,
                                    -1.0, -0.70710678118654752, 0.0, 0.70710678118654752};
        glm::dvec2 px[detail::kRimSamples];
        bool seen[detail::kRimSamples];
        int n_seen = 0;
        bool any_near_fold = false;
        glm::dvec2 max_q_err(0.0);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            const glm::dvec2 uv = ctr_uv_d + kCos[k] * ea_d + kCos[(k + 6) & 7] * eb_d;
            glm::dvec2 q, q_err;
            seen[k] = detail::opencv_pinhole_distort_uv_d(cam, uv, reach2_d, q, q_err, any_near_fold);
            max_q_err = glm::max(max_q_err, q_err);
            px[k] = focal_d * q + pp_d;
            n_seen += seen[k] ? 1 : 0;
        }

        const float r_disc = detail::disc_bounding_radius(d);
        const float dist_len = detail::safe_length3(d.c0);
        const bool big = (r_disc > 0.25f * dist_len) || (r_uv_max_d > 0.15) || any_near_fold;

        if (n_seen < detail::kRimSamples || big)
            return detail::opencv_pinhole_wide_box(d, cam, ctr_uv_d, ea_d, eb_d, u_lo, u_hi, width, height, aabb);

        glm::dvec2 mid(0.0), ha(0.0), hb(0.0);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            mid += 0.125 * px[k];
            ha += 0.25 * kCos[k] * px[k];
            hb += 0.25 * kCos[(k + 6) & 7] * px[k];
        }
        glm::dvec2 pad(0.0);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k)
            pad = glm::max(pad, glm::abs(px[k] - mid - kCos[k] * ha - kCos[(k + 6) & 7] * hb));
        const double pad_min = fmax(0.05, 2e-5 * fmax(fabs(focal_d.x), fabs(focal_d.y)));
        // Account for FP32 inverse-ray quantization amplified by the distortion Jacobian.
        const glm::dvec2 quant_pad(fabs(focal_d.x) * max_q_err.x, fabs(focal_d.y) * max_q_err.y);
        pad = 2.0 * pad + pad_min + quant_pad;
        const glm::dvec2 half(
            sqrt(fmax(ha.x * ha.x + hb.x * hb.x, 0.0)) + pad.x,
            sqrt(fmax(ha.y * ha.y + hb.y * hb.y, 0.0)) + pad.y);
        const glm::dvec2 span = 2.0 * half / glm::abs(focal_d);
        if (fmax(span.x, span.y) > 0.5)
            return detail::opencv_pinhole_wide_box(d, cam, ctr_uv_d, ea_d, eb_d, u_lo, u_hi, width, height, aabb);

        const glm::fvec4 box(
            static_cast<float>(mid.x - half.x),
            static_cast<float>(mid.y - half.y),
            static_cast<float>(mid.x + half.x),
            static_cast<float>(mid.y + half.y));
        if (!detail::finite_vec4(box))
            return true;
        aabb = box;
        slab = detail::rim_slab_d(mid, ha, hb, pad);
        return true;
    }

    // Exact conservative pixel AABB + narrow-axis slab for OpenCVFisheye and ThinPrismFisheye,
    // using caller-precomputed (reach2, theta_vis_max) so per-Gaussian threads skip the 14-step bisection.
    template <class FisheyeModel>
    inline __device__ bool footprint_bounds_fisheye_precomp(
        const FootprintDisc& d,
        const FisheyeModel& cam,
        const uint32_t width,
        const uint32_t height,
        const float reach2,
        const float theta_vis_max,
        glm::fvec4& aabb,
        glm::fvec3& slab) {
        aabb = glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
        slab = glm::fvec3(0.0f);
        if (!d.valid)
            return false;
        if (d.inside)
            return true;

        const glm::fvec2 focal(cam.parameters.focal_length[0], cam.parameters.focal_length[1]);
        const glm::fvec2 pp(cam.parameters.principal_point[0], cam.parameters.principal_point[1]);

        // Certified exclusion BEFORE rim sampling or back-pole fallback:
        // 1) Dual-ball angular lower bound (B(mean_c, r_ell) and B(c0, r_disc)) > theta_vis_max.
        // 2) When theta_vis_max > pi/2, convex rear-cone test on the circumscribed 16-gon of the disc
        //    (culls thin rear pancakes and spheres whose bounding ball over-inflates along Z).
        const float r_disc = detail::disc_bounding_radius(d);
        const float dist_len = detail::safe_length3(d.c0);
        if (detail::dual_cone_min_theta(d, r_disc, dist_len) > theta_vis_max + 1e-5f ||
            detail::disc_inside_convex_rear_cone(d, theta_vis_max)) {
            return false;
        }

        glm::fvec2 uv[detail::kRimSamples];
        bool seen[detail::kRimSamples];
        int n_seen = 0;
        bool near_fold = false;
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            const glm::fvec3 p = detail::rim_point(d, k, 1.0f);
            glm::fvec2 q;
            seen[k] = detail::fisheye_distort_ray(cam, p, reach2, q);
            if (seen[k]) {
                const float th = atan2f(numerically_stable_norm2(p.x, p.y), p.z);
                const float t2 = th * th;
                const auto& df = cam.dforward_poly_even;
                const float slope = df[0] + t2 * (df[1] + t2 * (df[2] + t2 * (df[3] + t2 * df[4])));
                if (th > 0.85f * cam.max_angle || !(slope > 0.25f))
                    near_fold = true;
            }
            uv[k] = focal * q + pp;
            n_seen += seen[k] ? 1 : 0;
        }

        // Only a splat that BOTH contains the back pole AND cannot be excluded from the visible cone
        // wraps around the visible rim.
        if (footprint_disc_contains(d, glm::fvec3(0.0f, 0.0f, -1.0f)))
            return true;

        const bool big = (r_disc > 0.25f * dist_len) || !(d.c0.z > 0.25f * dist_len) || near_fold;
        const float pad_px = fmaxf(0.05f, 2e-5f * fmaxf(fabsf(focal.x), fabsf(focal.y)));
        if (n_seen < detail::kRimSamples || big)
            return detail::fisheye_wide_box(d, cam, r_disc, dist_len, theta_vis_max, width, height, aabb);

        constexpr float kCos[8] = {1.0f, 0.70710678f, 0.0f, -0.70710678f,
                                   -1.0f, -0.70710678f, 0.0f, 0.70710678f};
        glm::fvec2 mid(0.0f), ha(0.0f), hb(0.0f);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            mid += 0.125f * uv[k];
            ha += 0.25f * kCos[k] * uv[k];
            hb += 0.25f * kCos[(k + 6) & 7] * uv[k];
        }
        glm::fvec2 pad(0.0f);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k)
            pad = glm::max(pad, glm::abs(uv[k] - mid - kCos[k] * ha - kCos[(k + 6) & 7] * hb));
        pad = 2.0f * pad + pad_px;
        const glm::fvec3 cov(ha.x * ha.x + hb.x * hb.x, ha.x * ha.y + hb.x * hb.y, ha.y * ha.y + hb.y * hb.y);
        const glm::fvec2 half(sqrtf(fmaxf(cov.x, 0.0f)) + pad.x, sqrtf(fmaxf(cov.z, 0.0f)) + pad.y);
        const glm::fvec2 span = 2.0f * half / glm::abs(focal);
        if (fmaxf(span.x, span.y) > 0.5f || big)
            return detail::fisheye_wide_box(d, cam, r_disc, dist_len, theta_vis_max, width, height, aabb);

        const glm::fvec4 box(mid - half, mid + half);
        if (!detail::finite_vec4(box))
            return true;
        aabb = box;
        slab = detail::rim_slab(mid, ha, hb, pad);
        return true;
    }

    // Exact conservative pixel AABB + narrow-axis slab for OpenCVFisheye and ThinPrismFisheye.
    template <class FisheyeModel>
    inline __device__ bool footprint_bounds_fisheye(
        const FootprintDisc& d,
        const FisheyeModel& cam,
        const uint32_t width,
        const uint32_t height,
        glm::fvec4& aabb,
        glm::fvec3& slab) {
        const glm::fvec2 focal(cam.parameters.focal_length[0], cam.parameters.focal_length[1]);
        const glm::fvec2 pp(cam.parameters.principal_point[0], cam.parameters.principal_point[1]);
        const glm::fvec2 corner(
            fmaxf(pp.x, static_cast<float>(width) - pp.x) / fabsf(focal.x),
            fmaxf(pp.y, static_cast<float>(height) - pp.y) / fabsf(focal.y));
        const float r_corner = numerically_stable_norm2(corner.x, corner.y);
        const float reach2 = 1.1f * glm::dot(corner, corner);
        const float theta_vis_max = detail::fisheye_visible_max_angle(cam, r_corner);
        return footprint_bounds_fisheye_precomp(
            d, cam, width, height, reach2, theta_vis_max, aabb, slab);
    }

    // Exact conservative pixel AABB + narrow-axis slab for Equirectangular (with tile-offset support).
    inline __device__ bool footprint_bounds_equirect(
        const FootprintDisc& d,
        const uint32_t full_width,
        const uint32_t full_height,
        const float tile_x_offset,
        const float tile_y_offset,
        const uint32_t width,
        const uint32_t height,
        glm::fvec4& aabb,
        glm::fvec3& slab) {
        aabb = glm::fvec4(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height));
        slab = glm::fvec3(0.0f);
        if (!d.valid)
            return false;
        if (d.inside)
            return true;

        const float fw = static_cast<float>(full_width);
        const float fh = static_cast<float>(full_height);
        const float fy = fh / PI;
        const float cy = 0.5f * fh;
        const float r_disc = detail::disc_bounding_radius(d);
        const float dist_len = detail::safe_length3(d.c0);
        const float mean_len = detail::safe_length3(d.mean_c);

        // Pole-accurate, cancellation-free equirectangular projection (y = -1 is top py = 0, y = +1 is bottom py = fh).
        auto proj_eq = [&](const glm::fvec3& p) -> glm::fvec2 {
            const float xz = numerically_stable_norm2(p.x, p.z);
            const float az = atan2f(p.x, p.z);
            const float py = p.y < 0.0f
                                 ? (atan2f(xz, -p.y) / PI) * fh
                                 : fh - (atan2f(xz, p.y) / PI) * fh;
            return glm::fvec2((az / (2.0f * PI) + 0.5f) * fw, py);
        };

        // Exact proven dual-sphere spherical-cap bound intersecting B(mean_c, r_ell) and B(c0, r_disc).
        // Avoids fullscreen fallbacks for large spheres up to 90 deg half-angle as well as long radial cigars.
        // Propagate FP32 world-ray rotation uncertainty (~4e-6 rad) into angular bounds so polar azimuth
        // amplification (1 / cos(lat)) never misses valid pixels under arbitrary camera rotations.
        constexpr float kRayRotEps = 4e-6f;
        auto spherical_cap_box = [&]() -> bool {
            float lo_y = 0.0f;
            float hi_y = fh;
            float lo_x = 0.0f;
            float hi_x = fw;
            bool any_cone = false;
            auto tighten_cone = [&](const glm::fvec3& center, const float radius, const float len) {
                if (!(len > 0.0f))
                    return;
                const float eff_r = radius + kRayRotEps * len;
                if (!(eff_r < len))
                    return;
                any_cone = true;
                const float xz = numerically_stable_norm2(center.x, center.z);
                const float half_ang = asinf(fminf(eff_r / len, 1.0f));
                const float alpha_north = atan2f(xz, -center.y);
                const float alpha_south = atan2f(xz, center.y);
                if (alpha_north > half_ang)
                    lo_y = fmaxf(lo_y, fmaxf(0.0f, ((alpha_north - half_ang) / PI) * fh - 0.05f));
                if (alpha_south > half_ang)
                    hi_y = fminf(hi_y, fminf(fh, fh - ((alpha_south - half_ang) / PI) * fh + 0.05f));
                if (eff_r < xz && alpha_north > half_ang && alpha_south > half_ang) {
                    const float az_c = atan2f(center.x, center.z);
                    const float d_az = asinf(eff_r / xz);
                    const float x_lo = ((az_c - d_az) / (2.0f * PI) + 0.5f) * fw - 0.05f;
                    const float x_hi = ((az_c + d_az) / (2.0f * PI) + 0.5f) * fw + 0.05f;
                    if (x_lo >= 0.0f && x_hi <= fw) {
                        lo_x = fmaxf(lo_x, x_lo);
                        hi_x = fminf(hi_x, x_hi);
                    }
                }
            };
            tighten_cone(d.mean_c, d.r_ell, mean_len);
            tighten_cone(d.c0, r_disc, dist_len);
            if (!any_cone)
                return true;
            if (lo_y > hi_y) {
                lo_y = 0.0f;
                hi_y = fh;
            }
            if (lo_x > hi_x) {
                lo_x = 0.0f;
                hi_x = fw;
            }
            aabb = glm::fvec4(lo_x - tile_x_offset, lo_y - tile_y_offset,
                              hi_x - tile_x_offset, hi_y - tile_y_offset);
            return true;
        };

        const float xz_c0 = numerically_stable_norm2(d.c0.x, d.c0.z);
        const float r_disc_eff = r_disc + kRayRotEps * dist_len;
        if (!(r_disc_eff < dist_len) || !(dist_len > 0.0f) || r_disc_eff > 0.25f * dist_len ||
            r_disc_eff > 0.25f * xz_c0)
            return spherical_cap_box();

        const glm::fvec2 uc = proj_eq(d.c0);
        glm::fvec2 uv[detail::kRimSamples];
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            uv[k] = proj_eq(detail::rim_point(d, k, 1.0f));
            uv[k].x -= fw * roundf((uv[k].x - uc.x) / fw);
        }

        constexpr float kCos[8] = {1.0f, 0.70710678f, 0.0f, -0.70710678f,
                                   -1.0f, -0.70710678f, 0.0f, 0.70710678f};
        glm::fvec2 mid(0.0f), ha(0.0f), hb(0.0f);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k) {
            mid += 0.125f * uv[k];
            ha += 0.25f * kCos[k] * uv[k];
            hb += 0.25f * kCos[(k + 6) & 7] * uv[k];
        }
        glm::fvec2 pad(0.0f);
#pragma unroll
        for (int k = 0; k < detail::kRimSamples; ++k)
            pad = glm::max(pad, glm::abs(uv[k] - mid - kCos[k] * ha - kCos[(k + 6) & 7] * hb));
        const float ray_pad_y = (kRayRotEps / PI) * fh;
        const float min_xz = fmaxf(xz_c0 - r_disc_eff, 1e-12f);
        const float ray_pad_x = (asinf(fminf(kRayRotEps * dist_len / min_xz, 1.0f)) / (2.0f * PI)) * fw;
        pad = 2.0f * pad + glm::fvec2(0.05f + ray_pad_x, 0.05f + ray_pad_y);
        const glm::fvec3 cov(ha.x * ha.x + hb.x * hb.x, ha.x * ha.y + hb.x * hb.y, ha.y * ha.y + hb.y * hb.y);
        const glm::fvec2 half(sqrtf(fmaxf(cov.x, 0.0f)) + pad.x, sqrtf(fmaxf(cov.z, 0.0f)) + pad.y);
        glm::fvec2 lo = mid - half;
        glm::fvec2 hi = mid + half;

        const float span_y = (hi.y - lo.y) / fy;
        if (span_y > 0.5f || !detail::finite_vec2(lo) || !detail::finite_vec2(hi))
            return spherical_cap_box();

        // Equirectangular: y = -1 is top (py = 0), y = +1 is bottom (py = fh).
        const bool north = footprint_disc_contains(d, glm::fvec3(0.0f, -1.0f, 0.0f));
        const bool south = footprint_disc_contains(d, glm::fvec3(0.0f, 1.0f, 0.0f));
        const float lat = fmaxf(fabsf(lo.y - cy), fabsf(hi.y - cy)) / fy;
        const float size = fmaxf(hi.y - lo.y, (hi.x - lo.x) * cosf(fminf(lat, 0.5f * PI))) / fy;
        const bool spans_full_x = north || south || (0.5f * PI - lat < size) || (lo.x < 0.0f) || (hi.x > fw);
        if (spans_full_x) {
            lo.x = 0.0f;
            hi.x = fw;
        }
        if (north)
            lo.y = 0.0f;
        if (south)
            hi.y = fh;

        aabb = glm::fvec4(lo.x - tile_x_offset, lo.y - tile_y_offset,
                          hi.x - tile_x_offset, hi.y - tile_y_offset);
        if (!spans_full_x) {
            const glm::fvec2 mid_local(mid.x - tile_x_offset, mid.y - tile_y_offset);
            slab = detail::rim_slab(mid_local, ha, hb, pad);
        }
        return true;
    }

} // namespace gsplat_lfs
