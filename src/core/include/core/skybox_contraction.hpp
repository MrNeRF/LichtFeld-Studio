/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/mask_sampling.hpp"
#include "core/splat_transform_math.hpp"

#include <cmath>

namespace lfs::core::splat_transform {

    // Contracts finite live Gaussians beyond r0 into the interior of a sphere of radius r_c. The model-to-skybox
    // map is x -> linear_m2s x + trans_m2s in row-major order, linear_s2m the inverse of its linear part.
    // With `is_identity` both linear parts are I and the translation is 0.
    struct SkyboxContraction {
        double center[3];
        double r_c;
        double r0;
        double linear_m2s[9];
        double trans_m2s[3];
        double linear_s2m[9];
        bool is_identity;
    };

    // Moves one splat by the C^1 monotone map g(r) = r_c - (r_c - r0)^2 / (r - 2 r0 + r_c) and transforms its
    // covariance by the local Jacobian. Returns false, leaving the splat alone, inside r0 or for a nonfinite mean.
    LFS_HOST_DEVICE inline bool contract_splat(const SkyboxContraction& params, float* mean,
                                               float* log_scale, float* quaternion) {
        const double mx = mean[0];
        const double my = mean[1];
        const double mz = mean[2];
        if (!detail::finite_value(mx) || !detail::finite_value(my) || !detail::finite_value(mz))
            return false;

        const double* L = params.linear_m2s;
        const double* Linv = params.linear_s2m;
        double sx = mx, sy = my, sz = mz;
        if (!params.is_identity) {
            sx = L[0] * mx + L[1] * my + L[2] * mz + params.trans_m2s[0];
            sy = L[3] * mx + L[4] * my + L[5] * mz + params.trans_m2s[1];
            sz = L[6] * mx + L[7] * my + L[8] * mz + params.trans_m2s[2];
        }
        const double dx = sx - params.center[0];
        const double dy = sy - params.center[1];
        const double dz = sz - params.center[2];
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        if (!detail::finite_value(r) || r <= params.r0)
            return false;

        const double inv_r = 1.0 / r;
        const double u[3] = {dx * inv_r, dy * inv_r, dz * inv_r};
        const double delta = params.r_c - params.r0;
        const double denom = (r - params.r0) + delta;
        // Clamp slightly below r_c so float32 rounding never lands on or beyond r_c.
        const double g = fmin(params.r_c - (delta * delta) / denom, params.r_c * (1.0 - 1.0e-6));
        const double a = g * inv_r;
        const double b = fmax((delta * delta) / (denom * denom), 1.0e-12 * a);

        const double nx = params.center[0] + g * u[0];
        const double ny = params.center[1] + g * u[1];
        const double nz = params.center[2] + g * u[2];
        if (params.is_identity) {
            mean[0] = static_cast<float>(nx);
            mean[1] = static_cast<float>(ny);
            mean[2] = static_cast<float>(nz);
        } else {
            const double tx = nx - params.trans_m2s[0];
            const double ty = ny - params.trans_m2s[1];
            const double tz = nz - params.trans_m2s[2];
            for (int i = 0; i < 3; ++i)
                mean[i] = static_cast<float>(Linv[3 * i] * tx + Linv[3 * i + 1] * ty + Linv[3 * i + 2] * tz);
        }

        // Local skybox-frame Jacobian J = a * I + (b - a) * u * u^T, taken to the model frame as L^-1 J L.
        double jacobian[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                jacobian[3 * i + j] = (i == j ? a : 0.0) + (b - a) * u[i] * u[j];
        LinearTransform linear{};
        if (params.is_identity) {
            for (int k = 0; k < 9; ++k)
                linear.rows[k] = static_cast<float>(jacobian[k]);
        } else {
            double jacobian_l[9];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    jacobian_l[3 * i + j] = jacobian[3 * i] * L[j] + jacobian[3 * i + 1] * L[3 + j] +
                                            jacobian[3 * i + 2] * L[6 + j];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    linear.rows[3 * i + j] = static_cast<float>(
                        Linv[3 * i] * jacobian_l[j] + Linv[3 * i + 1] * jacobian_l[3 + j] +
                        Linv[3 * i + 2] * jacobian_l[6 + j]);
        }

        float scale_out[3];
        float quaternion_out[4];
        affine_geometry(linear, log_scale, quaternion, scale_out, quaternion_out);
        for (int i = 0; i < 3; ++i)
            log_scale[i] = scale_out[i];
        for (int i = 0; i < 4; ++i)
            quaternion[i] = quaternion_out[i];
        return true;
    }

} // namespace lfs::core::splat_transform
