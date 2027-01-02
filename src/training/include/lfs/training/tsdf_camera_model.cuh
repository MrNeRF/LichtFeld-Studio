/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/undistort/undistort.hpp"
#include "core/distortion_model.hpp"
#include "lfs/training/rolling_shutter_params.hpp"
#include "rasterization/fastgs/rasterization/include/native_projection.cuh"
#include <cfloat>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define LFS_TSDF_CAM_HD __host__ __device__ inline
#else
#define LFS_TSDF_CAM_HD inline
#endif

namespace lfs::training::tsdf_cam {

    LFS_TSDF_CAM_HD bool is_finite_f(const float x) {
#ifdef __CUDA_ARCH__
        return ::isfinite(x);
#else
        return std::isfinite(x);
#endif
    }

    // Compact calibration-compatible camera geometry shared across CPU and CUDA TSDF kernels.
    // Supports pinhole, distorted perspective, fisheye, thin-prism fisheye, equirectangular,
    // and all 4 rolling-shutter readout directions.
    struct TsdfCameraModel {
        float w2c[16] = {};       // Row-major 4x4 world-to-camera
        float R_c2w[9] = {};      // Row-major 3x3 camera-to-world rotation (R^T)
        float cam_center[3] = {}; // Camera center in world coordinates
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
        int native_width = 0;
        int native_height = 0;
        fast_lfs::rasterization::NativeLens lens{};
        lfs::core::UndistortParams undistort{};
        bool has_rolling_shutter = false;
        float w2c_start[16] = {};
        float w2c_end[16] = {};
        int shutter_type = 0; // Matches RollingShutterParams::ShutterType (1..4)
        int photo_uid = -1;
        bool calib_residual_zero = true;
        bool valid = false;
    };

    // Normalized scan-time u in [0, 1] for rolling-shutter pixel (px, py).
    LFS_TSDF_CAM_HD float rolling_shutter_time(const TsdfCameraModel& cam, const float px, const float py) {
        if (!cam.has_rolling_shutter || cam.shutter_type == 0)
            return 0.5f;
        const bool horizontal =
            (cam.shutter_type == fast_lfs::rasterization::RollingShutterParams::LeftToRight ||
             cam.shutter_type == fast_lfs::rasterization::RollingShutterParams::RightToLeft);
        const bool reverse =
            (cam.shutter_type == fast_lfs::rasterization::RollingShutterParams::BottomToTop ||
             cam.shutter_type == fast_lfs::rasterization::RollingShutterParams::RightToLeft);
        const int sz = horizontal ? cam.width : cam.height;
        if (sz <= 1)
            return 0.5f;
        const float coord = horizontal ? px : py;
        float u = (coord - 0.5f) / static_cast<float>(sz - 1);
        if (reverse)
            u = 1.0f - u;
        return ::fminf(::fmaxf(u, 0.0f), 1.0f);
    }

    LFS_TSDF_CAM_HD void rotmat3_to_quat_wxyz_d(const double m[9], double (&q)[4]) {
        const double tr = m[0] + m[4] + m[8];
        if (tr > 0.0) {
            const double s = ::sqrt(tr + 1.0) * 2.0;
            q[0] = 0.25 * s;
            q[1] = (m[7] - m[5]) / s;
            q[2] = (m[2] - m[6]) / s;
            q[3] = (m[3] - m[1]) / s;
        } else if (m[0] > m[4] && m[0] > m[8]) {
            const double s = ::sqrt(::fmax(1.0 + m[0] - m[4] - m[8], 1e-18)) * 2.0;
            q[0] = (m[7] - m[5]) / s;
            q[1] = 0.25 * s;
            q[2] = (m[1] + m[3]) / s;
            q[3] = (m[2] + m[6]) / s;
        } else if (m[4] > m[8]) {
            const double s = ::sqrt(::fmax(1.0 + m[4] - m[0] - m[8], 1e-18)) * 2.0;
            q[0] = (m[2] - m[6]) / s;
            q[1] = (m[1] + m[3]) / s;
            q[2] = 0.25 * s;
            q[3] = (m[5] + m[7]) / s;
        } else {
            const double s = ::sqrt(::fmax(1.0 + m[8] - m[0] - m[4], 1e-18)) * 2.0;
            q[0] = (m[3] - m[1]) / s;
            q[1] = (m[2] + m[6]) / s;
            q[2] = (m[5] + m[7]) / s;
            q[3] = 0.25 * s;
        }
        const double inv = 1.0 / ::fmax(::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-18);
        q[0] *= inv;
        q[1] *= inv;
        q[2] *= inv;
        q[3] *= inv;
    }

    // Interpolate world-to-camera pose at scan-time u matching FastGS rolling_shutter.cuh::pose_at_u.
    LFS_TSDF_CAM_HD void rolling_shutter_pose_at(const TsdfCameraModel& cam, const float u,
                                                 float (&R_out)[9], float (&t_out)[3], float (&C_out)[3]) {
        if (!cam.has_rolling_shutter || cam.shutter_type == 0) {
            R_out[0] = cam.w2c[0];
            R_out[1] = cam.w2c[1];
            R_out[2] = cam.w2c[2];
            R_out[3] = cam.w2c[4];
            R_out[4] = cam.w2c[5];
            R_out[5] = cam.w2c[6];
            R_out[6] = cam.w2c[8];
            R_out[7] = cam.w2c[9];
            R_out[8] = cam.w2c[10];
            t_out[0] = cam.w2c[3];
            t_out[1] = cam.w2c[7];
            t_out[2] = cam.w2c[11];
            C_out[0] = cam.cam_center[0];
            C_out[1] = cam.cam_center[1];
            C_out[2] = cam.cam_center[2];
            return;
        }
        const double ud = static_cast<double>(u);
        const double ad = 1.0 - ud;
        const double Rs[9] = {
            cam.w2c_start[0], cam.w2c_start[1], cam.w2c_start[2],
            cam.w2c_start[4], cam.w2c_start[5], cam.w2c_start[6],
            cam.w2c_start[8], cam.w2c_start[9], cam.w2c_start[10]};
        const double Re[9] = {
            cam.w2c_end[0], cam.w2c_end[1], cam.w2c_end[2],
            cam.w2c_end[4], cam.w2c_end[5], cam.w2c_end[6],
            cam.w2c_end[8], cam.w2c_end[9], cam.w2c_end[10]};
        double qs[4], qe[4];
        rotmat3_to_quat_wxyz_d(Rs, qs);
        rotmat3_to_quat_wxyz_d(Re, qe);
        double dot_q = qs[0] * qe[0] + qs[1] * qe[1] + qs[2] * qe[2] + qs[3] * qe[3];
        if (dot_q < 0.0) {
            dot_q = -dot_q;
            qe[0] = -qe[0];
            qe[1] = -qe[1];
            qe[2] = -qe[2];
            qe[3] = -qe[3];
        }
        double q[4];
        if (dot_q > 0.999999) {
            for (int k = 0; k < 4; ++k)
                q[k] = ad * qs[k] + ud * qe[k];
        } else {
            const double omega = ::acos(::fmin(::fmax(dot_q, -1.0), 1.0));
            const double inv_sin = 1.0 / ::sin(omega);
            const double ws = ::sin(ad * omega) * inv_sin;
            const double we = ::sin(ud * omega) * inv_sin;
            for (int k = 0; k < 4; ++k)
                q[k] = ws * qs[k] + we * qe[k];
        }
        const double q_inv = 1.0 / ::fmax(::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-18);
        const double qw = q[0] * q_inv, qx = q[1] * q_inv, qy = q[2] * q_inv, qz = q[3] * q_inv;
        const double Rd[9] = {
            1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw),
            2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw),
            2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)};
        const double td[3] = {
            ad * static_cast<double>(cam.w2c_start[3]) + ud * static_cast<double>(cam.w2c_end[3]),
            ad * static_cast<double>(cam.w2c_start[7]) + ud * static_cast<double>(cam.w2c_end[7]),
            ad * static_cast<double>(cam.w2c_start[11]) + ud * static_cast<double>(cam.w2c_end[11])};
        const double Cd[3] = {
            -(Rd[0] * td[0] + Rd[3] * td[1] + Rd[6] * td[2]),
            -(Rd[1] * td[0] + Rd[4] * td[1] + Rd[7] * td[2]),
            -(Rd[2] * td[0] + Rd[5] * td[1] + Rd[8] * td[2])};
        for (int k = 0; k < 9; ++k)
            R_out[k] = static_cast<float>(Rd[k]);
        for (int k = 0; k < 3; ++k) {
            t_out[k] = static_cast<float>(td[k]);
            C_out[k] = static_cast<float>(Cd[k]);
        }
    }

    LFS_TSDF_CAM_HD bool eval_native_lens_unfolded(const lfs::core::UndistortParams& p,
                                                   const bool perspective,
                                                   const float u, const float v,
                                                   float& f, float& g,
                                                   float& jxx, float& jxy, float& jyx, float& jyy) {
        if (perspective) {
            const bool unfolded = lfs::core::detail::opencv_lens(p.distortion, u, v, f, g, jxx, jxy, jyy);
            jyx = jxy;
            return unfolded;
        }
        const float r2 = u * u + v * v;
        const float* k = p.distortion;
        const float h = 1.0f + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * k[3])));
        const float dh = k[0] + r2 * (2.0f * k[1] + r2 * (3.0f * k[2] + 4.0f * r2 * k[3]));
        const float radial_slope = h + 2.0f * r2 * dh;
        lfs::core::detail::thin_prism_fisheye_jacobian(p.distortion, u, v, jxx, jxy, jyx, jyy);
        lfs::core::detail::thin_prism_fisheye_from_theta_point(u, v, p.distortion, p.num_distortion, f, g);
        return radial_slope > 0.0f && (jxx * jyy - jxy * jyx) > 0.0f;
    }

    LFS_TSDF_CAM_HD bool unproject_native_ray(const lfs::core::UndistortParams& p,
                                              const float x, const float y, const float limit,
                                              float (&d_out)[3]) {
        if (!(p.src_fx > 0.0f && p.src_fx <= FLT_MAX && p.src_fy > 0.0f && p.src_fy <= FLT_MAX))
            return false;
        const float a = (x - p.src_cx) / p.src_fx;
        const float b = (y - p.src_cy) / p.src_fy;
        if (!(a >= -FLT_MAX && a <= FLT_MAX && b >= -FLT_MAX && b <= FLT_MAX))
            return false;
        if (p.model_type == lfs::core::CameraModelType::EQUIRECTANGULAR) {
            d_out[0] = ::sinf(a) * ::cosf(b);
            d_out[1] = ::sinf(b);
            d_out[2] = ::cosf(a) * ::cosf(b);
            return true;
        }
        const bool perspective = (p.model_type == lfs::core::CameraModelType::PINHOLE);
        const float scale = ::fminf(1.0f, 0.9f * limit / ::fmaxf(::hypotf(a, b), 1e-8f));
        float u = a * scale;
        float v = b * scale;
        float f = 0.0f, g = 0.0f, jxx = 1.0f, jxy = 0.0f, jyx = 0.0f, jyy = 1.0f;
        for (int i = 0; i < 12 && !eval_native_lens_unfolded(p, perspective, u, v, f, g, jxx, jxy, jyx, jyy); ++i) {
            u *= 0.5f;
            v *= 0.5f;
        }
        for (int i = 0; i < 32; ++i) {
            if (!eval_native_lens_unfolded(p, perspective, u, v, f, g, jxx, jxy, jyx, jyy))
                return false;
            const float det = jxx * jyy - jxy * jyx;
            if (!(det > 1e-12f))
                return false;
            f -= a;
            g -= b;
            const float error = f * f + g * g;
            if (error < 2.5e-13f) {
                if (perspective) {
                    const float inv = 1.0f / ::sqrtf(u * u + v * v + 1.0f);
                    d_out[0] = u * inv;
                    d_out[1] = v * inv;
                    d_out[2] = inv;
                    return (u * u + v * v) < limit * limit;
                }
                const float t = ::hypotf(u, v);
                const float s = t > 0.0f ? ::sinf(t) / t : 1.0f;
                d_out[0] = s * u;
                d_out[1] = s * v;
                d_out[2] = ::cosf(t);
                return t < limit;
            }
            const float du = (jyy * f - jxy * g) / det;
            const float dv = (jxx * g - jyx * f) / det;
            float step = ::fminf(1.0f, 0.5f / ::fmaxf(::hypotf(du, dv), 1e-8f));
            bool accepted = false;
            for (int k = 0; k < 16; ++k, step *= 0.5f) {
                const float m = u - step * du;
                const float n = v - step * dv;
                float fm, gm, mxx, mxy, myx, myy;
                if (m * m + n * n >= limit * limit ||
                    !eval_native_lens_unfolded(p, perspective, m, n, fm, gm, mxx, mxy, myx, myy)) {
                    continue;
                }
                if ((fm - a) * (fm - a) + (gm - b) * (gm - b) < error) {
                    u = m;
                    v = n;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                return false;
        }
        return false;
    }

    LFS_TSDF_CAM_HD bool unproject_pixel(const TsdfCameraModel& cam, const float px, const float py,
                                         float (&origin_out)[3], float (&dir_out)[3]) {
        if (!cam.valid || !cam.calib_residual_zero)
            return false;
        if (px < 0.0f || px >= static_cast<float>(cam.width) ||
            py < 0.0f || py >= static_cast<float>(cam.height))
            return false;
        float d_cam[3] = {0.0f, 0.0f, 1.0f};
        if (cam.lens.kind == fast_lfs::rasterization::ProjectionKind::Pinhole) {
            if (!(cam.fx > 0.0f) || !(cam.fy > 0.0f))
                return false;
            const float ux = (px - cam.cx) / cam.fx;
            const float uy = (py - cam.cy) / cam.fy;
            const float inv = 1.0f / ::sqrtf(ux * ux + uy * uy + 1.0f);
            d_cam[0] = ux * inv;
            d_cam[1] = uy * inv;
            d_cam[2] = inv;
        } else {
            if (!unproject_native_ray(cam.undistort, px, py, cam.lens.domain_limit, d_cam))
                return false;
            const auto rt = fast_lfs::rasterization::native::project<float>(
                cam.lens, cam.fx, cam.fy, cam.cx, cam.cy, d_cam[0], d_cam[1], d_cam[2]);
            if (!rt.valid)
                return false;
            const float err = ::hypotf(rt.mean_x - px, rt.mean_y - py);
            if (!is_finite_f(err) || err >= 0.1f)
                return false;
        }
        float R_w2c[9], t_w2c[3], C_w[3];
        const float u_rs = rolling_shutter_time(cam, px, py);
        rolling_shutter_pose_at(cam, u_rs, R_w2c, t_w2c, C_w);
        dir_out[0] = R_w2c[0] * d_cam[0] + R_w2c[3] * d_cam[1] + R_w2c[6] * d_cam[2];
        dir_out[1] = R_w2c[1] * d_cam[0] + R_w2c[4] * d_cam[1] + R_w2c[7] * d_cam[2];
        dir_out[2] = R_w2c[2] * d_cam[0] + R_w2c[5] * d_cam[1] + R_w2c[8] * d_cam[2];
        const float dn = ::sqrtf(dir_out[0] * dir_out[0] + dir_out[1] * dir_out[1] + dir_out[2] * dir_out[2]);
        if (!is_finite_f(dn) || !(dn > 1e-8f))
            return false;
        dir_out[0] /= dn;
        dir_out[1] /= dn;
        dir_out[2] /= dn;
        origin_out[0] = C_w[0];
        origin_out[1] = C_w[1];
        origin_out[2] = C_w[2];
        return true;
    }

    LFS_TSDF_CAM_HD bool project_world_point(const TsdfCameraModel& cam,
                                             const float X[3],
                                             float& out_px, float& out_py, float& out_range,
                                             float* out_j_world = nullptr) {
        if (!cam.valid || !cam.calib_residual_zero)
            return false;
        float u_rs = 0.5f;
        const int max_iters = cam.has_rolling_shutter ? 8 : 1;
        float R_w2c[9], t_w2c[3], C_w[3];
        bool converged = !cam.has_rolling_shutter;
        float px = 0.0f, py = 0.0f, range = 0.0f;
        float j_cam[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int it = 0; it < max_iters; ++it) {
            rolling_shutter_pose_at(cam, u_rs, R_w2c, t_w2c, C_w);
            const float xc = R_w2c[0] * X[0] + R_w2c[1] * X[1] + R_w2c[2] * X[2] + t_w2c[0];
            const float yc = R_w2c[3] * X[0] + R_w2c[4] * X[1] + R_w2c[5] * X[2] + t_w2c[1];
            const float zc = R_w2c[6] * X[0] + R_w2c[7] * X[1] + R_w2c[8] * X[2] + t_w2c[2];
            const float dx = X[0] - C_w[0];
            const float dy = X[1] - C_w[1];
            const float dz = X[2] - C_w[2];
            range = ::sqrtf(dx * dx + dy * dy + dz * dz);
            if (!is_finite_f(range) || !(range > 0.0f))
                return false;

            if (cam.lens.kind == fast_lfs::rasterization::ProjectionKind::Pinhole) {
                if (!(zc > 0.0f) || !is_finite_f(zc))
                    return false;
                const float inv_z = 1.0f / zc;
                px = cam.fx * (xc * inv_z) + cam.cx;
                py = cam.fy * (yc * inv_z) + cam.cy;
                j_cam[0] = cam.fx * inv_z;
                j_cam[1] = 0.0f;
                j_cam[2] = -cam.fx * xc * inv_z * inv_z;
                j_cam[3] = 0.0f;
                j_cam[4] = cam.fy * inv_z;
                j_cam[5] = -cam.fy * yc * inv_z * inv_z;
            } else {
                const auto proj = fast_lfs::rasterization::native::project<float>(
                    cam.lens, cam.fx, cam.fy, cam.cx, cam.cy, xc, yc, zc);
                if (!proj.valid)
                    return false;
                px = proj.mean_x;
                py = proj.mean_y;
                for (int k = 0; k < 6; ++k)
                    j_cam[k] = proj.j[k];
            }
            if (!is_finite_f(px) || !is_finite_f(py))
                return false;
            if (cam.has_rolling_shutter) {
                const float target_u = rolling_shutter_time(cam, px, py);
                if (::fabsf(target_u - u_rs) < 1e-4f) {
                    converged = true;
                    break;
                }
                u_rs = target_u;
            }
        }
        if (!converged)
            return false;
        if (px < 0.0f || px >= static_cast<float>(cam.width) ||
            py < 0.0f || py >= static_cast<float>(cam.height))
            return false;
        out_px = px;
        out_py = py;
        out_range = range;
        if (out_j_world != nullptr) {
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 3; ++c) {
                    out_j_world[r * 3 + c] =
                        j_cam[r * 3 + 0] * R_w2c[0 * 3 + c] +
                        j_cam[r * 3 + 1] * R_w2c[1 * 3 + c] +
                        j_cam[r * 3 + 2] * R_w2c[2 * 3 + c];
                }
            }
        }
        return true;
    }

} // namespace lfs::training::tsdf_cam
