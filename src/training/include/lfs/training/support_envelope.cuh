/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>
#include <limits>

#ifdef __CUDACC__
#define LFS_SUPPORT_ENVELOPE_HD __host__ __device__ __forceinline__
#else
#define LFS_SUPPORT_ENVELOPE_HD inline
#endif

namespace lfs::training::mrnf_strategy {

    // Immutable camera-oriented ground support envelope for classifying conservative
    // subsurface burial, observer-ray terrain crossings, and preventing downward plunges
    // across ray-depth, ordinary Adam, and MRNF split updates.
    struct SupportEnvelopeParams {
        static constexpr int kMaxObserverAnchors = 32;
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
        const float* observer_uvh = nullptr; // [num_observers * 3] packed (u, v, h) training camera anchors
        int num_observers = 0;
    };

    LFS_SUPPORT_ENVELOPE_HD bool support_envelope_is_finite(const float x) {
#ifdef __CUDA_ARCH__
        return isfinite(x);
#else
        return std::isfinite(x);
#endif
    }

    LFS_SUPPORT_ENVELOPE_HD float lookup_h_cut(
        const SupportEnvelopeParams& env,
        const float u,
        const float v) {
#ifdef __CUDA_ARCH__
        const float kNaN = nanf("");
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f) ||
            !isfinite(u) || !isfinite(v)) {
            return kNaN;
        }
        const float fu = floorf((u - env.u0) * env.inv_cell);
        const float fv = floorf((v - env.v0) * env.inv_cell);
        if (!isfinite(fu) || !isfinite(fv) || fu < 0.0f || fv < 0.0f ||
            fu >= static_cast<float>(env.nx) || fv >= static_cast<float>(env.ny)) {
            return kNaN;
        }
        const int iu = static_cast<int>(fu);
        const int iv = static_cast<int>(fv);
#else
        const float kNaN = std::numeric_limits<float>::quiet_NaN();
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f) ||
            !std::isfinite(u) || !std::isfinite(v)) {
            return kNaN;
        }
        const double fu = std::floor((static_cast<double>(u) - static_cast<double>(env.u0)) *
                                     static_cast<double>(env.inv_cell));
        const double fv = std::floor((static_cast<double>(v) - static_cast<double>(env.v0)) *
                                     static_cast<double>(env.inv_cell));
        if (!std::isfinite(fu) || !std::isfinite(fv) || fu < 0.0 || fv < 0.0 ||
            fu >= static_cast<double>(env.nx) || fv >= static_cast<double>(env.ny)) {
            return kNaN;
        }
        const int iu = static_cast<int>(fu);
        const int iv = static_cast<int>(fv);
#endif
        if (iu < 0 || iu >= env.nx || iv < 0 || iv >= env.ny) {
            return kNaN;
        }
        return env.grid[static_cast<size_t>(iu) * static_cast<size_t>(env.ny) + static_cast<size_t>(iv)];
    }

    // Returns true when (u, v, h) lies outside the supported landmark bounding box and plunges
    // steeply below the global floor cutoff relative to its distance outside the supported
    // footprint (tan(plunge) > 0.30 with a 2-cell cushion), OR lies inside the bounding box on
    // an unsupported interior cell far below the global lowest scene floor. Shallow terrain and
    // valleys immediately outside the grid box are spared so distant slopes never suffer false burial.
    LFS_SUPPORT_ENVELOPE_HD bool is_steeply_below_global_floor(
        const SupportEnvelopeParams& env,
        const float u,
        const float v,
        const float h) {
        const float floor_cut = env.floor_h - env.floor_margin;
        const float drop = floor_cut - h;
        if (!(drop > 0.0f))
            return false;
        const float u1 = env.u0 + static_cast<float>(env.nx) / env.inv_cell;
        const float v1 = env.v0 + static_cast<float>(env.ny) / env.inv_cell;
        const float du_out = fmaxf(0.0f, fmaxf(env.u0 - u, u - u1));
        const float dv_out = fmaxf(0.0f, fmaxf(env.v0 - v, v - v1));
        const float d_out2 = du_out * du_out + dv_out * dv_out;
        const float cell = env.inv_cell > 0.0f ? (1.0f / env.inv_cell) : 1.0f;
        if (!(d_out2 > 0.0f)) {
            // Unsupported interior NaN cell inside the landmark footprint: flag geometry
            // plunging clearly below the global lowest floor of the scene.
            return drop > 1.5f * cell;
        }
        const float d_out = sqrtf(d_out2);
        return drop > fmaxf(2.0f * cell, 0.40f * d_out);
    }

    LFS_SUPPORT_ENVELOPE_HD float lookup_h_cut_or_floor(
        const SupportEnvelopeParams& env,
        const float u,
        const float v) {
        const float h_cut = lookup_h_cut(env, u, v);
        if (support_envelope_is_finite(h_cut))
            return h_cut;
        const float u1 = env.u0 + static_cast<float>(env.nx) / env.inv_cell;
        const float v1 = env.v0 + static_cast<float>(env.ny) / env.inv_cell;
        if (u >= env.u0 && u <= u1 && v >= env.v0 && v <= v1)
            return env.floor_h - env.floor_margin;
        return h_cut;
    }

    // Computes standard deviation of a 3D Gaussian along the support-envelope up normal n_hat
    // and returns true if a surface-level Gaussian (center >= h_cut) protrudes > 0.5 * cell
    // below the verified local ground cutoff. Used to flatten/shrink underground-protruding
    // volumes without penalizing their surface opacity.
    LFS_SUPPORT_ENVELOPE_HD bool protrudes_below_support_envelope(
        const SupportEnvelopeParams& env,
        const float x,
        const float y,
        const float z,
        const float* log_scales,
        const float* quat_wxyz) {
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f) ||
            log_scales == nullptr)
            return false;
        const float u = env.e1_x * x + env.e1_y * y + env.e1_z * z;
        const float v = env.e2_x * x + env.e2_y * y + env.e2_z * z;
        const float h = env.n_x * x + env.n_y * y + env.n_z * z;
        if (!support_envelope_is_finite(h))
            return false;
        const float h_cut = lookup_h_cut_or_floor(env, u, v);
        if (!support_envelope_is_finite(h_cut))
            return false;
        if (h < h_cut)
            return false;
        const float ls0 = log_scales[0], ls1 = log_scales[1], ls2 = log_scales[2];
        if (!support_envelope_is_finite(ls0) || !support_envelope_is_finite(ls1) || !support_envelope_is_finite(ls2))
            return false;
        const float s0 = expf(fminf(ls0, 20.0f));
        const float s1 = expf(fminf(ls1, 20.0f));
        const float s2 = expf(fminf(ls2, 20.0f));
        float sigma_n = fmaxf(s0, fmaxf(s1, s2));
        if (quat_wxyz != nullptr) {
            const float qw = quat_wxyz[0], qx = quat_wxyz[1], qy = quat_wxyz[2], qz = quat_wxyz[3];
            const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
            if (support_envelope_is_finite(qn2) && qn2 > 1e-12f) {
                const float inv_qn = 1.0f / sqrtf(qn2);
                const float w = qw * inv_qn, a = qx * inv_qn, b = qy * inv_qn, c = qz * inv_qn;
                // R^T * n_hat (project up normal onto Gaussian's 3 local principal axes)
                const float r00 = 1.0f - 2.0f * (b * b + c * c);
                const float r10 = 2.0f * (a * b + c * w);
                const float r20 = 2.0f * (a * c - b * w);
                const float r01 = 2.0f * (a * b - c * w);
                const float r11 = 1.0f - 2.0f * (a * a + c * c);
                const float r21 = 2.0f * (b * c + a * w);
                const float r02 = 2.0f * (a * c + b * w);
                const float r12 = 2.0f * (b * c - a * w);
                const float r22 = 1.0f - 2.0f * (a * a + b * b);
                const float n0 = r00 * env.n_x + r10 * env.n_y + r20 * env.n_z;
                const float n1 = r01 * env.n_x + r11 * env.n_y + r21 * env.n_z;
                const float n2 = r02 * env.n_x + r12 * env.n_y + r22 * env.n_z;
                sigma_n = sqrtf(fmaxf(0.0f, (n0 * s0) * (n0 * s0) + (n1 * s1) * (n1 * s1) + (n2 * s2) * (n2 * s2)));
            }
        }
        const float cell = 1.0f / env.inv_cell;
        return (h - 2.0f * sigma_n) < (h_cut - 0.5f * cell);
    }

    // Returns true when world point (x, y, z) lies strictly below the local supported ground cutoff
    // (when the local cell is supported) or steeply below the global floor cutoff when unsupported.
    // Never overrides a finite local cutoff.
    LFS_SUPPORT_ENVELOPE_HD bool is_buried_below_support_envelope(
        const SupportEnvelopeParams& env,
        const float x,
        const float y,
        const float z) {
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f))
            return false;
        const float u = env.e1_x * x + env.e1_y * y + env.e1_z * z;
        const float v = env.e2_x * x + env.e2_y * y + env.e2_z * z;
        const float h = env.n_x * x + env.n_y * y + env.n_z * z;
        if (!support_envelope_is_finite(h))
            return false;
        const float h_cut = lookup_h_cut(env, u, v);
        if (support_envelope_is_finite(h_cut))
            return h < h_cut;
        return is_steeply_below_global_floor(env, u, v, h);
    }

    // Returns true if moving from old_xyz to new_xyz descends below the ground support envelope.
    // - Supported destination cell (finite h_cut): enforces ONLY the local h_cut (never overridden by floor_h).
    // - Unsupported/out-of-grid destination cell: checks whether the step crossed a finite h_cut at the
    //   origin or midpoint before leaving supported ground, and otherwise enforces the global floor cutoff
    //   with a plunge guard (tan > 0.20) so shallow distant valleys and horizon slopes are spared.
    LFS_SUPPORT_ENVELOPE_HD bool support_envelope_blocks_descent(
        const SupportEnvelopeParams& env,
        const float* old_xyz,
        const float* new_xyz,
        const float* anchor_xyz = nullptr) {
        if (env.grid == nullptr || env.nx <= 0 || env.ny <= 0 || !(env.inv_cell > 0.0f))
            return false;
        const float h_old = env.n_x * old_xyz[0] + env.n_y * old_xyz[1] + env.n_z * old_xyz[2];
        const float h_new = env.n_x * new_xyz[0] + env.n_y * new_xyz[1] + env.n_z * new_xyz[2];
        if (!(h_new < h_old))
            return false;

        const float u_new = env.e1_x * new_xyz[0] + env.e1_y * new_xyz[1] + env.e1_z * new_xyz[2];
        const float v_new = env.e2_x * new_xyz[0] + env.e2_y * new_xyz[1] + env.e2_z * new_xyz[2];
        const float h_cut_new = lookup_h_cut(env, u_new, v_new);

        const float h_a = anchor_xyz != nullptr
                              ? (env.n_x * anchor_xyz[0] + env.n_y * anchor_xyz[1] + env.n_z * anchor_xyz[2])
                              : h_old;

        if (support_envelope_is_finite(h_cut_new)) {
            // Supported cell: local h_cut is authoritative (never overridden by global floor_h).
            if (h_new < h_cut_new && (anchor_xyz == nullptr || h_a > h_cut_new))
                return true;
            return false;
        }

        // Unsupported / out-of-grid destination: first check if the segment crossed a supported
        // cell's cutoff right before leaving the grid (at origin or midpoint).
        const float u_old = env.e1_x * old_xyz[0] + env.e1_y * old_xyz[1] + env.e1_z * old_xyz[2];
        const float v_old = env.e2_x * old_xyz[0] + env.e2_y * old_xyz[1] + env.e2_z * old_xyz[2];
        const float h_cut_old = lookup_h_cut(env, u_old, v_old);
        if (support_envelope_is_finite(h_cut_old) && h_old >= h_cut_old && h_new < h_cut_old &&
            (anchor_xyz == nullptr || h_a > h_cut_old)) {
            return true;
        }
        const float u_mid = 0.5f * (u_old + u_new);
        const float v_mid = 0.5f * (v_old + v_new);
        const float h_mid = 0.5f * (h_old + h_new);
        const float h_cut_mid = lookup_h_cut(env, u_mid, v_mid);
        if (support_envelope_is_finite(h_cut_mid) && h_mid < h_cut_mid &&
            (anchor_xyz == nullptr || h_a > h_cut_mid)) {
            return true;
        }

        // Unsupported region global floor fallback.
        const float floor_cut = env.floor_h - env.floor_margin;
        if (h_new < floor_cut) {
            if (anchor_xyz == nullptr)
                return is_steeply_below_global_floor(env, u_new, v_new, h_new);
            if (h_a > env.floor_h) {
                const float u_a = env.e1_x * anchor_xyz[0] + env.e1_y * anchor_xyz[1] + env.e1_z * anchor_xyz[2];
                const float v_a = env.e2_x * anchor_xyz[0] + env.e2_y * anchor_xyz[1] + env.e2_z * anchor_xyz[2];
                const float du = u_new - u_a;
                const float dv = v_new - v_a;
                const float drop = h_a - h_new;
                if (drop * drop > 0.04f * (du * du + dv * dv)) // tan(plunge) > 0.20
                    return true;
            }
        }
        return false;
    }

    // Removes the downward component along -n_hat from an ordinary position update when it would
    // plunge below the ground support envelope, preserving tangential sliding along the surface.
    LFS_SUPPORT_ENVELOPE_HD bool clamp_descent_against_support_envelope(
        const SupportEnvelopeParams& env,
        const float old_xyz[3],
        float new_xyz[3]) {
        if (!support_envelope_blocks_descent(env, old_xyz, new_xyz, nullptr))
            return false;
        const float dx = new_xyz[0] - old_xyz[0];
        const float dy = new_xyz[1] - old_xyz[1];
        const float dz = new_xyz[2] - old_xyz[2];
        const float dh = env.n_x * dx + env.n_y * dy + env.n_z * dz;
        if (dh < 0.0f) {
            new_xyz[0] -= dh * env.n_x;
            new_xyz[1] -= dh * env.n_y;
            new_xyz[2] -= dh * env.n_z;
        }
        return true;
    }

} // namespace lfs::training::mrnf_strategy

#undef LFS_SUPPORT_ENVELOPE_HD
