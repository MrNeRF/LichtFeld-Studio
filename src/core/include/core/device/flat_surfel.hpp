/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/mask_sampling.hpp"

#include <cmath>
#include <cstddef>

// The per-point math of the flat surfel initialization, shared by the CUDA kernels and the host pass.
namespace lfs::core::flat_surfel {

    // Self plus 31 nearest neighbors: halves Livox range-noise sv on flat walls while rejecting 3D foliage.
    inline constexpr int kNeighbors = 32;

    struct LocalShape {
        float normal[3] = {0.0f, 1.0f, 0.0f};
        float major_axis[3] = {0.0f, 0.0f, 1.0f};
        float planarity = 0.0f;
        float linearity = 0.0f;
    };

    LFS_HOST_DEVICE inline float inverse_sqrt(const float x) {
#if defined(__CUDA_ARCH__)
        return rsqrtf(x);
#else
        return 1.0f / sqrtf(x);
#endif
    }

    // Smallest eigenvector + local planarity/linearity + principal axis of a 3x3 symmetric matrix via cyclic Jacobi.
    LFS_HOST_DEVICE inline LocalShape shape_from_covariance(
        float a00, float a01, float a02,
        float a11, float a12, float a22) {
        float A[3][3] = {
            {a00, a01, a02},
            {a01, a11, a12},
            {a02, a12, a22},
        };
        float V[3][3] = {
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
        };
        constexpr int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for (int sweep = 0; sweep < 6; ++sweep) {
            for (int pair = 0; pair < 3; ++pair) {
                const int p = pairs[pair][0];
                const int q = pairs[pair][1];
                const float apq = A[p][q];
                if (fabsf(apq) <= 1e-12f)
                    continue;
                const float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
                const float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabsf(tau) + sqrtf(1.0f + tau * tau));
                const float c = inverse_sqrt(1.0f + t * t);
                const float s = t * c;
                const float app = A[p][p];
                const float aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0f;
                const int r = 3 - p - q;
                const float arp = A[r][p];
                const float arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;
                for (int k = 0; k < 3; ++k) {
                    const float vkp = V[k][p];
                    const float vkq = V[k][q];
                    V[k][p] = c * vkp - s * vkq;
                    V[k][q] = s * vkp + c * vkq;
                }
            }
        }
        const float d0 = fmaxf(A[0][0], 0.0f);
        const float d1 = fmaxf(A[1][1], 0.0f);
        const float d2 = fmaxf(A[2][2], 0.0f);
        int min_col = 0;
        float lam0 = d0;
        if (d1 < lam0) {
            min_col = 1;
            lam0 = d1;
        }
        if (d2 < lam0) {
            min_col = 2;
            lam0 = d2;
        }
        int max_col = (min_col == 0) ? 1 : 0;
        float lam2 = (max_col == 0) ? d0 : d1;
        for (int c = 0; c < 3; ++c) {
            if (c == min_col)
                continue;
            const float dc = (c == 0) ? d0 : ((c == 1) ? d1 : d2);
            if (dc > lam2) {
                max_col = c;
                lam2 = dc;
            }
        }
        const int mid_col = 3 - min_col - max_col;
        const float lam1 = (mid_col == 0) ? d0 : ((mid_col == 1) ? d1 : d2);
        const float lam_sum = lam0 + lam1 + lam2;
        const float s0 = sqrtf(lam0);
        const float s1 = sqrtf(lam1);
        const float s2 = sqrtf(lam2);
        // Livox-calibrated Demantke planarity gate (K=32): require a2D > a3D (non-volumetric),
        // s1 >= 0.25*s2 (non-1D while allowing wall corners/border strips), and surface
        // variation lam0 / sum(lam) < 0.065 (rejects 30%-thick foliage whose local K=32 sv p10
        // is ~0.14 while accepting real Livox Mid-360 walls/asphalt with ~1.8cm range noise).
        float score = 0.0f;
        if (s2 > 1e-6f && s1 > 1e-6f && lam_sum > 1e-12f) {
            const float inv_s2 = 1.0f / s2;
            const float a2D = (s1 - s0) * inv_s2;
            const float a3D = s0 * inv_s2;
            const float sv = lam0 / lam_sum;
            if (a2D > a3D && s1 >= 0.25f * s2 && sv < 0.065f) {
                score = fminf(fmaxf(1.0f - lam0 / fmaxf(lam1, 1e-10f), 0.0f), 1.0f);
            }
        }
        LocalShape shape;
        shape.planarity = score;
        shape.linearity = (lam2 > 1e-10f)
                              ? fminf(fmaxf((lam2 - lam1) / lam2, 0.0f), 1.0f)
                              : 0.0f;
        const float mx = V[0][max_col];
        const float my = V[1][max_col];
        const float mz = V[2][max_col];
        const float inv_m = inverse_sqrt(fmaxf(mx * mx + my * my + mz * mz, 1e-12f));
        shape.major_axis[0] = mx * inv_m;
        shape.major_axis[1] = my * inv_m;
        shape.major_axis[2] = mz * inv_m;
        const float nx = V[0][min_col];
        const float ny = V[1][min_col];
        const float nz = V[2][min_col];
        const float inv = inverse_sqrt(fmaxf(nx * nx + ny * ny + nz * nz, 1e-12f));
        shape.normal[0] = nx * inv;
        shape.normal[1] = ny * inv;
        shape.normal[2] = nz * inv;
        return shape;
    }

    // Fits the plane or line through `count` points; `point(k, xyz)` reads the k-th neighbor and returns whether
    // it exists. Too few points or a collapsed neighborhood keep the defaults.
    template <class PointAt>
    LFS_HOST_DEVICE inline LocalShape shape_from_neighbors(const int count, const PointAt& point) {
        float mx = 0.0f, my = 0.0f, mz = 0.0f, q[3];
        int cnt = 0;
        for (int k = 0; k < count; ++k) {
            if (!point(k, q))
                continue;
            mx += q[0];
            my += q[1];
            mz += q[2];
            ++cnt;
        }
        if (cnt < 3)
            return {};
        const float inv_c = 1.0f / static_cast<float>(cnt);
        mx *= inv_c;
        my *= inv_c;
        mz *= inv_c;
        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
        float c11 = 0.0f, c12 = 0.0f, c22 = 0.0f;
        for (int k = 0; k < count; ++k) {
            if (!point(k, q))
                continue;
            const float dx = q[0] - mx;
            const float dy = q[1] - my;
            const float dz = q[2] - mz;
            c00 += dx * dx;
            c01 += dx * dy;
            c02 += dx * dz;
            c11 += dy * dy;
            c12 += dy * dz;
            c22 += dz * dz;
        }
        if (!(c00 + c11 + c22 > 1e-12f))
            return {};
        return shape_from_covariance(c00, c01, c02, c11, c12, c22);
    }

    // Shortest-arc quaternion (wxyz) mapping local +Z = (0, 0, 1) to the unit vector u: R(q)[:, 2] == u.
    LFS_HOST_DEVICE inline void shortest_arc_z_to_unit(const float ux, const float uy, const float uz, float* q) {
        if (uz > -0.99999f) {
            const float one_plus_z = 1.0f + uz;
            const float q_inv = inverse_sqrt(2.0f * one_plus_z);
            q[0] = one_plus_z * q_inv;
            q[1] = -uy * q_inv;
            q[2] = ux * q_inv;
            q[3] = 0.0f;
            return;
        }
        q[0] = 0.0f;
        q[1] = 1.0f;
        q[2] = 0.0f;
        q[3] = 0.0f;
    }

    // Points +Z of `q` along `axis`, or leaves the identity when the axis is not a usable direction.
    LFS_HOST_DEVICE inline void orient_z(const float* axis, float* q) {
        q[0] = 1.0f;
        q[1] = q[2] = q[3] = 0.0f;
        if (axis == nullptr)
            return;
        const float norm2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        if (!detail::finite_value(norm2) || !(norm2 > 0.0625f))
            return;
        const float inv = inverse_sqrt(norm2);
        shortest_arc_z_to_unit(axis[0] * inv, axis[1] * inv, axis[2] * inv, q);
    }

    // Turns the isotropic log scale of one splat into a flat or needle-shaped one. Null shape pointers
    // treat every point as part of a surface.
    LFS_HOST_DEVICE inline void init_flat_surfel(const float* normal, const float* planarity, const float* linearity,
                                                 const float* major_axis, float* scaling, float* rotation,
                                                 const float log_tangent_mult, const float log_flat_ratio,
                                                 const float min_log_scale) {
        const float s_tan = fmaxf(scaling[0] + log_tangent_mult, min_log_scale);
        if (planarity != nullptr && linearity != nullptr && major_axis != nullptr) {
            if (detail::finite_value(*linearity) && *linearity >= 0.60f) {
                // 1D linear structure (wrought-iron bar, pole, cable): needle aligned to major axis (+Z).
                const float s_perp = fminf(s_tan, fmaxf(s_tan + logf(0.25f), logf(0.003f)));
                scaling[0] = s_perp;
                scaling[1] = s_perp;
                scaling[2] = s_tan;
                orient_z(major_axis, rotation);
                return;
            }
            if (!(detail::finite_value(*planarity) && *planarity >= 0.65f)) {
                // Non-planar, non-linear (foliage, ornament, corners): isotropic MRNF-native init.
                scaling[0] = scaling[1] = scaling[2] = s_tan;
                orient_z(nullptr, rotation);
                return;
            }
        }
        scaling[0] = s_tan;
        scaling[1] = s_tan;
        scaling[2] = fmaxf(s_tan + log_flat_ratio, min_log_scale);
        orient_z(normal, rotation);
    }

} // namespace lfs::core::flat_surfel
