/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>

namespace lfs::training::mrnf_strategy {

    // Immutable camera-oriented ground support envelope for classifying conservative
    // subsurface burial and observer-ray terrain crossings during MRNF refinement.
    struct SupportEnvelopeParams {
        const float* grid = nullptr; // [nx * ny] float32 CUDA: local h_cut (NaN if unsupported/ambiguous)
        int nx = 0;
        int ny = 0;
        float n_x = 0.0f;
        float n_y = 0.0f;
        float n_z = 0.0f;
        float e1_x = 0.0f;
        float e1_y = 0.0f;
        float e1_z = 0.0f;
        float e2_x = 0.0f;
        float e2_y = 0.0f;
        float e2_z = 0.0f;
        float u0 = 0.0f;
        float v0 = 0.0f;
        float inv_cell = 0.0f;
        float floor_h = 0.0f;
        float floor_margin = 0.0f;
    };

#ifdef __CUDACC__
    __device__ __forceinline__ float lookup_h_cut_dev(
        const SupportEnvelopeParams& env,
        const float u,
        const float v) {
        const int iu = __float2int_rd((u - env.u0) * env.inv_cell);
        const int iv = __float2int_rd((v - env.v0) * env.inv_cell);
        if (iu < 0 || iu >= env.nx || iv < 0 || iv >= env.ny)
            return nanf("");
        return env.grid[iu * env.ny + iv];
    }

    // Returns true if the Gaussian at (u_m, v_m, h_m) sits strictly below a finite supported local
    // cutoff by more than min_depth while its observer anchor sits strictly above that cutoff.
    __device__ __forceinline__ bool eval_local_burial_dev(
        const SupportEnvelopeParams& env,
        const float u_m,
        const float v_m,
        const float h_m,
        const float h_a,
        const float min_depth) {
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f))
            return false;
        const float h_cut = lookup_h_cut_dev(env, u_m, v_m);
        return isfinite(h_cut) && (h_a > h_cut) && ((h_cut - h_m) > min_depth);
    }

    // Grid-clipped 2D DDA traversal over the descending segment from observer anchor
    // (u_a, v_a, h_a) to Gaussian center (u_m, v_m, h_m). Returns true only when the ray
    // descends steeper than min_plunge_tan (sparing shallow horizon/ocean/distant-terrain rays),
    // crosses strictly from above (h_enter >= h_cut) to below (h_exit < h_cut) within a
    // single finite supported cell, and terminates more than min_depth below that cutoff.
    __device__ __forceinline__ bool eval_observer_ray_crossing_dda_dev(
        const SupportEnvelopeParams& env,
        const float u_a,
        const float v_a,
        const float h_a,
        const float u_m,
        const float v_m,
        const float h_m,
        const float min_depth,
        const float min_plunge_tan = 0.0f) {
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f))
            return false;
        const float dh = h_m - h_a;
        if (!(dh < -1e-6f))
            return false;
        if (min_plunge_tan > 0.0f) {
            const float du = u_m - u_a;
            const float dv = v_m - v_a;
            const float horiz2 = du * du + dv * dv;
            const float drop = -dh;
            if (!(drop * drop > (min_plunge_tan * min_plunge_tan) * horiz2))
                return false;
        }

        const float gx0 = (u_a - env.u0) * env.inv_cell;
        const float gy0 = (v_a - env.v0) * env.inv_cell;
        const float gx1 = (u_m - env.u0) * env.inv_cell;
        const float gy1 = (v_m - env.v0) * env.inv_cell;
        const float dgx = gx1 - gx0;
        const float dgy = gy1 - gy0;
        const float fnx = static_cast<float>(env.nx);
        const float fny = static_cast<float>(env.ny);

        float t_min = 0.0f;
        float t_max = 1.0f;
        if (fabsf(dgx) < 1e-8f) {
            if (gx0 < 0.0f || gx0 >= fnx)
                return false;
        } else {
            const float inv_dx = 1.0f / dgx;
            const float tx0 = (0.0f - gx0) * inv_dx;
            const float tx1 = (fnx - gx0) * inv_dx;
            t_min = fmaxf(t_min, fminf(tx0, tx1));
            t_max = fminf(t_max, fmaxf(tx0, tx1));
        }
        if (fabsf(dgy) < 1e-8f) {
            if (gy0 < 0.0f || gy0 >= fny)
                return false;
        } else {
            const float inv_dy = 1.0f / dgy;
            const float ty0 = (0.0f - gy0) * inv_dy;
            const float ty1 = (fny - gy0) * inv_dy;
            t_min = fmaxf(t_min, fminf(ty0, ty1));
            t_max = fminf(t_max, fmaxf(ty0, ty1));
        }
        if (!(t_min < t_max))
            return false;

        const float sx = fmaf(t_min, dgx, gx0);
        const float sy = fmaf(t_min, dgy, gy0);
        int ix = __float2int_rd(sx);
        int iy = __float2int_rd(sy);
        ix = ix < 0 ? 0 : (ix >= env.nx ? env.nx - 1 : ix);
        iy = iy < 0 ? 0 : (iy >= env.ny ? env.ny - 1 : iy);

        const int step_x = dgx > 1e-8f ? 1 : (dgx < -1e-8f ? -1 : 0);
        const int step_y = dgy > 1e-8f ? 1 : (dgy < -1e-8f ? -1 : 0);
        const float t_delta_x = step_x != 0 ? fabsf(1.0f / dgx) : 1e30f;
        const float t_delta_y = step_y != 0 ? fabsf(1.0f / dgy) : 1e30f;

        float t_next_x = 1e30f;
        if (step_x > 0) {
            t_next_x = (static_cast<float>(ix + 1) - gx0) / dgx;
        } else if (step_x < 0) {
            t_next_x = (static_cast<float>(ix) - gx0) / dgx;
        }
        if (t_next_x < t_min)
            t_next_x = t_min;

        float t_next_y = 1e30f;
        if (step_y > 0) {
            t_next_y = (static_cast<float>(iy + 1) - gy0) / dgy;
        } else if (step_y < 0) {
            t_next_y = (static_cast<float>(iy) - gy0) / dgy;
        }
        if (t_next_y < t_min)
            t_next_y = t_min;

        float t_cur = t_min;
        const int max_steps = env.nx + env.ny + 4;
        for (int step = 0; step < max_steps && t_cur < t_max; ++step) {
            const float t_exit = fminf(t_max, fminf(t_next_x, t_next_y));
            if (t_exit > t_cur) {
                const float h_cut = env.grid[ix * env.ny + iy];
                if (isfinite(h_cut)) {
                    const float h_enter = fmaf(t_cur, dh, h_a);
                    const float h_exit = fmaf(t_exit, dh, h_a);
                    if (h_a > h_cut && h_enter >= h_cut && h_exit < h_cut && (h_cut - h_m) > min_depth) {
                        return true;
                    }
                }
            }
            if (t_next_x <= t_next_y) {
                t_cur = t_next_x;
                t_next_x += t_delta_x;
                ix += step_x;
            } else {
                t_cur = t_next_y;
                t_next_y += t_delta_y;
                iy += step_y;
            }
            if (ix < 0 || ix >= env.nx || iy < 0 || iy >= env.ny)
                break;
        }
        return false;
    }
#endif

} // namespace lfs::training::mrnf_strategy
