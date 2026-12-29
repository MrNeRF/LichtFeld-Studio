/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// A camera's pose offset (r, d) from its start pose W0 | b0 (row-major 4x4 world-to-camera), in the start camera's
// axes, r in radians and d the centre's move in scene units:
//   W = E W0,  b = E (b0 - d),  E = exp(-[r]x),  centre c = -W^T b.
// The rasterizer reports dL/d(w2c) and dL/d(centre) as independent inputs; offset_grad chains them to dL/d(r, d).

#include <cmath>

#if defined(__CUDACC__)
#define LFS_POSE_HD __host__ __device__ __forceinline__
#else
#define LFS_POSE_HD inline
#endif

namespace lfs::training::camera_pose {

    // Rotate the top three rows of a homogeneous pose or its gradient. The stored matrix maps draw to owner.
    template <bool Transpose, class T = float>
    LFS_POSE_HD void rotate_rows(const T rotation[9], const T in[16], T out[16]) {
        bool identity = true;
        for (int i = 0; i < 9; ++i)
            identity = identity && rotation[i] == (i % 4 == 0 ? T(1) : T(0));
        for (int i = 0; i < 16; ++i)
            out[i] = in[i];
        if (identity)
            return;
        for (int i = 0; i < 3; ++i) {
            const int first = Transpose ? i : 3 * i;
            const int stride = Transpose ? 3 : 1;
            for (int j = 0; j < 4; ++j)
                out[4 * i + j] = rotation[first] * in[j] + rotation[first + stride] * in[4 + j] +
                                 rotation[first + 2 * stride] * in[8 + j];
        }
    }

    // exp([phi]x), row-major; exactly the identity at phi = 0.
    template <class T>
    LFS_POSE_HD void exp_so3(const T phi[3], T E[9]) {
        const T th2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
        T A, B;
        if (th2 < T(1e-8)) {
            A = T(1) - th2 / T(6);
            B = T(0.5) - th2 / T(24);
        } else {
            const T th = std::sqrt(th2);
            A = std::sin(th) / th;
            B = (T(1) - std::cos(th)) / th2;
        }
        const T x = phi[0], y = phi[1], z = phi[2];
        E[0] = T(1) + B * (x * x - th2);
        E[1] = B * x * y - A * z;
        E[2] = B * x * z + A * y;
        E[3] = B * x * y + A * z;
        E[4] = T(1) + B * (y * y - th2);
        E[5] = B * y * z - A * x;
        E[6] = B * x * z - A * y;
        E[7] = B * y * z + A * x;
        E[8] = T(1) + B * (z * z - th2);
    }

    // Rigidly derive a child draw's world-to-camera pose and optical center from owner pose (W | b, c_owner),
    // fixed offset o (in owner camera frame), lens_to_owner R_lens, optional shared lens rotation rho
    // (applied as exp(-[rho]x) on lens_slot==1), and face draw_to_lens F:
    //   W_draw = F^T exp(-[rho]x) R_lens^T W
    //   b_draw = F^T exp(-[rho]x) R_lens^T (b - o)
    //   c_draw = c_owner + W^T o
    template <class T = float>
    LFS_POSE_HD void compose_rigid_draw(
        const T owner_pose[16],
        const T owner_center[3],
        const T draw_to_lens[9],
        const T lens_to_owner[9],
        const T offset_in_owner[3],
        const T* shared_rho,
        const bool use_shared_rho,
        T out_w2c[16],
        T out_center[3]) {
        T shifted[16];
        for (int i = 0; i < 16; ++i)
            shifted[i] = owner_pose[i];
        shifted[3] -= offset_in_owner[0];
        shifted[7] -= offset_in_owner[1];
        shifted[11] -= offset_in_owner[2];

        T lens0[16];
        rotate_rows<true>(lens_to_owner, shifted, lens0);
        if (use_shared_rho && shared_rho != nullptr) {
            T S[9];
            exp_so3(shared_rho, S); // S = exp([rho]x) -> S^T = exp(-[rho]x)
            T lens_rot[16];
            rotate_rows<true>(S, lens0, lens_rot);
            rotate_rows<true>(draw_to_lens, lens_rot, out_w2c);
        } else {
            rotate_rows<true>(draw_to_lens, lens0, out_w2c);
        }

        for (int j = 0; j < 3; ++j) {
            out_center[j] = owner_center[j] + owner_pose[j] * offset_in_owner[0] +
                            owner_pose[4 + j] * offset_in_owner[1] +
                            owner_pose[8 + j] * offset_in_owner[2];
        }
    }

    template <class T>
    LFS_POSE_HD void compose(const T w2c0[16], const T off[6], T w2c[16], T c[3]) {
        const T phi[3] = {-off[0], -off[1], -off[2]};
        T E[9];
        exp_so3(phi, E);
        const T u[3] = {w2c0[3] - off[3], w2c0[7] - off[4], w2c0[11] - off[5]};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                w2c[i * 4 + j] = E[i * 3] * w2c0[j] + E[i * 3 + 1] * w2c0[4 + j] + E[i * 3 + 2] * w2c0[8 + j];
            w2c[i * 4 + 3] = E[i * 3] * u[0] + E[i * 3 + 1] * u[1] + E[i * 3 + 2] * u[2];
        }
        for (int j = 0; j < 4; ++j)
            w2c[12 + j] = w2c0[12 + j];
        for (int j = 0; j < 3; ++j)
            c[j] = -(w2c[j] * w2c[3] + w2c[4 + j] * w2c[7] + w2c[8 + j] * w2c[11]);
    }

    // dL/d(dr, dd) of the left perturbation W(δ) = exp(-[dr]x) W, b(δ) = exp(-[dr]x) (b - dd), c(δ) = c + W^T dd
    // from g_w2c (rows 0-2 of dL/d(W | b)) and g_c = dL/dc.
    template <class T>
    LFS_POSE_HD void perturbation_grad(const T w2c[16], const T g_w2c[16], const T g_c[3], T g[6]) {
        // N_ij = W_i . (dL/dW)_j
        T N[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                N[i][j] = w2c[i * 4] * g_w2c[j * 4] + w2c[i * 4 + 1] * g_w2c[j * 4 + 1] + w2c[i * 4 + 2] * g_w2c[j * 4 + 2];
        const T b[3] = {w2c[3], w2c[7], w2c[11]};
        const T gb[3] = {g_w2c[3], g_w2c[7], g_w2c[11]};
        g[0] = N[2][1] - N[1][2] + gb[1] * b[2] - gb[2] * b[1];
        g[1] = N[0][2] - N[2][0] + gb[2] * b[0] - gb[0] * b[2];
        g[2] = N[1][0] - N[0][1] + gb[0] * b[1] - gb[1] * b[0];
        for (int i = 0; i < 3; ++i)
            g[3 + i] = -gb[i] + w2c[i * 4] * g_c[0] + w2c[i * 4 + 1] * g_c[1] + w2c[i * 4 + 2] * g_c[2];
    }

    // dL/d(dr, dd) of the left perturbation at the offset -> dL/d(r, d):
    // dL/dr = J_l(-r)^T dL/ddr (exact SO(3) left Jacobian), dL/dd = E^T dL/ddd.
    template <class T>
    LFS_POSE_HD void chain(const T off[6], const T g[6], T out[6]) {
        const T phi[3] = {-off[0], -off[1], -off[2]};
        const T th2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
        T a, b;
        if (th2 < T(1e-6)) {
            a = T(0.5) - th2 / T(24);
            b = T(1) / T(6) - th2 / T(120);
        } else {
            const T th = std::sqrt(th2);
            a = (T(1) - std::cos(th)) / th2;
            b = (th - std::sin(th)) / (th2 * th);
        }
        // J_l(phi)^T g = g - a (phi x g) + b (phi x (phi x g))
        const T pg[3] = {phi[1] * g[2] - phi[2] * g[1], phi[2] * g[0] - phi[0] * g[2], phi[0] * g[1] - phi[1] * g[0]};
        const T ppg[3] = {phi[1] * pg[2] - phi[2] * pg[1], phi[2] * pg[0] - phi[0] * pg[2], phi[0] * pg[1] - phi[1] * pg[0]};
        for (int k = 0; k < 3; ++k)
            out[k] = g[k] - a * pg[k] + b * ppg[k];
        T E[9];
        exp_so3(phi, E);
        for (int k = 0; k < 3; ++k)
            out[3 + k] = E[k] * g[3] + E[3 + k] * g[4] + E[6 + k] * g[5];
    }

    // dL/d(r, d) at the offset from the rasterizer's gradient of the pose it drew, compose(w2c0, off).
    template <class T>
    LFS_POSE_HD void offset_grad(const T w2c0[16], const T off[6], const T g_w2c[16], const T g_c[3], T out[6]) {
        T w2c[16], c[3], g[6];
        compose(w2c0, off, w2c, c);
        perturbation_grad(w2c, g_w2c, g_c, g);
        chain(off, g, out);
    }

    // Exact Euclidean projection of v onto {x : ||x|| <= max_norm (if >= 0), x.z <= z_upper (if < 1e29)}.
    // Computed in FP64 so magnitude clamping never pushes x.z back across z_upper.
    // max_norm == 0 strictly clamps v to {0, 0, 0} (use < 0 for unbounded norm).
    // Returns true if v was modified.
    LFS_POSE_HD bool project_ball_z(float v[3], const float max_norm, const float z_upper) {
        const bool has_ball = (max_norm >= 0.0f && max_norm < 1e30f);
        const bool has_z = (z_upper < 1e29f);
        if (!has_ball && !has_z)
            return false;
        const double x = static_cast<double>(v[0]);
        const double y = static_cast<double>(v[1]);
        const double z = static_cast<double>(v[2]);
        const double R = static_cast<double>(max_norm);
        const double U = static_cast<double>(z_upper);
        if (has_ball && has_z && U < -R) {
            const bool changed = (v[0] != 0.0f || v[1] != 0.0f || v[2] != -max_norm);
            v[0] = 0.0f;
            v[1] = 0.0f;
            v[2] = -max_norm;
            return changed;
        }
        double bx = x;
        double by = y;
        double bz = z;
        if (has_ball) {
            const double n2 = x * x + y * y + z * z;
            if (n2 > R * R) {
                const double s = R / std::sqrt(n2);
                bx = x * s;
                by = y * s;
                bz = z * s;
            }
        }
        if (has_z && bz > U) {
            bz = U;
            if (has_ball) {
                const double rem2 = R * R - U * U;
                const double r_xy = rem2 > 0.0 ? std::sqrt(rem2) : 0.0;
                const double xy2 = x * x + y * y;
                if (xy2 > r_xy * r_xy) {
                    const double s = (xy2 > 0.0) ? (r_xy / std::sqrt(xy2)) : 0.0;
                    bx = x * s;
                    by = y * s;
                } else {
                    bx = x;
                    by = y;
                }
            } else {
                bx = x;
                by = y;
            }
        }
        const float ox = static_cast<float>(bx);
        const float oy = static_cast<float>(by);
        float oz = static_cast<float>(bz);
        if (has_z && oz > z_upper) {
            oz = z_upper;
        }
        const bool changed = (ox != v[0] || oy != v[1] || oz != v[2]);
        v[0] = ox;
        v[1] = oy;
        v[2] = oz;
        return changed;
    }

} // namespace lfs::training::camera_pose
