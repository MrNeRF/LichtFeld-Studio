/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "background_sh_math.hpp"
#include "camera_ray_cache.hpp"
#include "lfs/kernels/float_image_view.hpp"
#include "lfs/training/rolling_shutter_params.hpp"
#include "parent_projection.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    // The rays of one render: a row-major world-to-camera matrix on the device and the intrinsics of the rendered
    // image, which is width x height pixels.
    struct BackgroundShCamera {
        const float* world_to_camera = nullptr;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
        int model = 0; // lfs::core::CameraModelType
        // Calibration of a native fisheye or thin-prism fisheye: the packed lens coefficients and the angle below
        // which its rasterizer sees rays. Under GUT that is the physical fold clamped to GUT's max_angle, and pixels
        // also pass GUT's own inverse for exact parity; under FastGS it is the native lens limit, and nothing more.
        // Under FastGS a pinhole with an OpenCV lens is calibrated too: the NativeLens coefficients and its radius
        // limit of (x / z, y / z).
        float distortion[12]{};
        int num_distortion = 0;
        float radial_limit = 0.0f;
        float gut_max_angle = 0.0f;
        double gut_max_angle_d = 0.0;
        bool calibrated = false;
        bool native_lens_domain = false;
        const uint32_t* ray_lut = nullptr;
        int ray_stride = 0;
        fast_lfs::rasterization::RollingShutterParams shutter{};
        // FastGS may tighten the perspective domain at the sensor boundary.
        float render_min_dx = 0.f, render_max_dx = 0.f, render_min_dy = 0.f, render_max_dy = 0.f;
        // Matches FastGS rasterization mip-filter setting (0.1 I + sqrt(det_raw/det_mip) vs 0.3 I).
        bool mip_filter = true;
    };

    // Whether the intrinsics give finite rays. Models that divide by the focal lengths need them positive and finite.
    __host__ __device__ inline bool finite_intrinsics(const BackgroundShCamera& camera) {
        if (camera.model == background_sh::kModelOrtho || camera.model == background_sh::kModelEquirectangular)
            return true;
        return camera.fx > 0.0f && camera.fx <= FLT_MAX && camera.fy > 0.0f && camera.fy <= FLT_MAX &&
               fabsf(camera.cx) <= FLT_MAX && fabsf(camera.cy) <= FLT_MAX;
    }

    __host__ __device__ inline core::UndistortParams calibrated_lens(const BackgroundShCamera& camera) {
        core::UndistortParams lens{};
        lens.src_fx = camera.fx;
        lens.src_fy = camera.fy;
        lens.src_cx = camera.cx;
        lens.src_cy = camera.cy;
        lens.src_width = camera.width;
        lens.src_height = camera.height;
        lens.model_type = static_cast<core::CameraModelType>(camera.model);
        lens.num_distortion = camera.num_distortion;
        for (int i = 0; i < 12; ++i)
            lens.distortion[i] = camera.distortion[i];
        return lens;
    }

    // Exact mirror of compute_fisheye_first_fold_angle_d in gsplat Cameras.cuh so GUT and BackgroundSH
    // share the bit-identical double-precision radial fold limit.
    __host__ __device__ inline double compute_fisheye_first_fold_angle_d(
        const float k1, const float k2, const float k3, const float k4) {
        constexpr double kPiD = 3.14159265358979323846;
        const double hi = kPiD * kPiD;
        const double p0 = 1.0;
        const double p1 = 3.0 * static_cast<double>(k1);
        const double p2 = 5.0 * static_cast<double>(k2);
        const double p3 = 7.0 * static_cast<double>(k3);
        const double p4 = 9.0 * static_cast<double>(k4);
        auto eval_p = [&](const double s) -> double {
            return (((p4 * s + p3) * s + p2) * s + p1) * s + p0;
        };
        auto eval_p_scale = [&](const double s) -> double {
            const double s2 = s * s;
            const double s3 = s2 * s;
            const double s4 = s2 * s2;
            return fmax(fmax(fabs(p0), fabs(p1) * s),
                        fmax(fmax(fabs(p2) * s2, fabs(p3) * s3), fabs(p4) * s4));
        };
        auto eval_dp = [&](const double s) -> double {
            return ((4.0 * p4 * s + 3.0 * p3) * s + 2.0 * p2) * s + p1;
        };
        double dd_pts[4] = {0.0, hi, 0.0, 0.0};
        int n_dd = 1;
        const double qa = 12.0 * p4;
        const double qb = 6.0 * p3;
        const double qc = 2.0 * p2;
        double cands[2] = {-1.0, -1.0};
        int n_cand = 0;
        if (fabs(qa) > 0.0) {
            const double disc = qb * qb - 4.0 * qa * qc;
            if (disc >= 0.0) {
                const double sd = sqrt(disc);
                double r0 = -1.0;
                double r1 = -1.0;
                if (qb == 0.0) {
                    r0 = -sd / (2.0 * qa);
                    r1 = sd / (2.0 * qa);
                } else {
                    const double q = -0.5 * (qb + copysign(sd, qb));
                    r0 = q / qa;
                    r1 = (q != 0.0) ? (qc / q) : 0.0;
                }
                if (std::isfinite(r0) && std::isfinite(r1)) {
                    cands[0] = r0 < r1 ? r0 : r1;
                    cands[1] = r0 < r1 ? r1 : r0;
                    n_cand = 2;
                } else if (std::isfinite(r0)) {
                    cands[0] = r0;
                    n_cand = 1;
                } else if (std::isfinite(r1)) {
                    cands[0] = r1;
                    n_cand = 1;
                }
            }
        } else if (fabs(qb) > 0.0) {
            cands[0] = -qc / qb;
            n_cand = 1;
        }
        for (int i = 0; i < n_cand; ++i) {
            if (cands[i] > 0.0 && cands[i] < hi)
                dd_pts[n_dd++] = cands[i];
        }
        dd_pts[n_dd++] = hi;
        double d_pts[5];
        int n_d = 0;
        d_pts[n_d++] = 0.0;
        for (int i = 0; i + 1 < n_dd; ++i) {
            const double a = dd_pts[i];
            const double b = dd_pts[i + 1];
            const double va = eval_dp(a);
            const double vb = eval_dp(b);
            if (va == 0.0) {
                if (a > 0.0 && d_pts[n_d - 1] < a)
                    d_pts[n_d++] = a;
            } else if ((va > 0.0) != (vb > 0.0)) {
                double la = a, lb = b;
                const bool pos = va > 0.0;
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (la + lb);
                    if (mid <= la || mid >= lb)
                        break;
                    if ((eval_dp(mid) > 0.0) == pos)
                        la = mid;
                    else
                        lb = mid;
                }
                const double r = 0.5 * (la + lb);
                if (r > 0.0 && r < hi && d_pts[n_d - 1] < r)
                    d_pts[n_d++] = r;
            }
        }
        d_pts[n_d++] = hi;
        auto above = [&](const double s) -> bool {
            return eval_p(s) > 1e-12 * eval_p_scale(s);
        };
        for (int i = 0; i + 1 < n_d; ++i) {
            double la = d_pts[i];
            double lb = d_pts[i + 1];
            if (!above(la))
                return sqrt(la);
            if (!above(lb)) {
                for (int it = 0; it < 60; ++it) {
                    const double mid = 0.5 * (la + lb);
                    if (mid <= la || mid >= lb)
                        break;
                    if (above(mid))
                        la = mid;
                    else
                        lb = mid;
                }
                return sqrt(la);
            }
        }
        return kPiD;
    }

    struct SkyFisheyeDD {
        double hi;
        double lo;
    };

    __host__ __device__ inline double sky_dadd(const double a, const double b) {
#ifdef __CUDA_ARCH__
        return __dadd_rn(a, b);
#else
        return a + b;
#endif
    }

    __host__ __device__ inline double sky_dmul(const double a, const double b) {
#ifdef __CUDA_ARCH__
        return __dmul_rn(a, b);
#else
        return a * b;
#endif
    }

    __host__ __device__ inline double sky_ddiv(const double a, const double b) {
#ifdef __CUDA_ARCH__
        return __ddiv_rn(a, b);
#else
        return a / b;
#endif
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_quick_two_sum(const double a, const double b) {
        const double s = sky_dadd(a, b);
        const double e = sky_dadd(b, -sky_dadd(s, -a));
        return {s, e};
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_two_sum(const double a, const double b) {
        const double s = sky_dadd(a, b);
        const double v = sky_dadd(s, -a);
        const double e = sky_dadd(sky_dadd(a, -sky_dadd(s, -v)), sky_dadd(b, -v));
        return {s, e};
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_two_prod(const double a, const double b) {
        const double p = sky_dmul(a, b);
        const double e = fma(a, b, -p);
        return {p, e};
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_add(const SkyFisheyeDD a, const SkyFisheyeDD b) {
        SkyFisheyeDD s = sky_dd_two_sum(a.hi, b.hi);
        const SkyFisheyeDD t = sky_dd_two_sum(a.lo, b.lo);
        s.lo = sky_dadd(s.lo, t.hi);
        s = sky_dd_quick_two_sum(s.hi, s.lo);
        s.lo = sky_dadd(s.lo, t.lo);
        return sky_dd_quick_two_sum(s.hi, s.lo);
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_sub(const SkyFisheyeDD a, const SkyFisheyeDD b) {
        return sky_dd_add(a, {-b.hi, -b.lo});
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_mul(const SkyFisheyeDD a, const SkyFisheyeDD b) {
        SkyFisheyeDD p = sky_dd_two_prod(a.hi, b.hi);
        p.lo = sky_dadd(p.lo, sky_dadd(sky_dmul(a.hi, b.lo), sky_dmul(a.lo, b.hi)));
        return sky_dd_quick_two_sum(p.hi, p.lo);
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_mul_d(const SkyFisheyeDD a, const double b) {
        SkyFisheyeDD p = sky_dd_two_prod(a.hi, b);
        p.lo = sky_dadd(p.lo, sky_dmul(a.lo, b));
        return sky_dd_quick_two_sum(p.hi, p.lo);
    }

    __host__ __device__ inline SkyFisheyeDD sky_dd_div_d(const SkyFisheyeDD a, const double b) {
        const double q1 = sky_ddiv(a.hi, b);
        SkyFisheyeDD r = sky_dd_sub(a, sky_dd_two_prod(q1, b));
        const double q2 = sky_ddiv(r.hi, b);
        r = sky_dd_sub(r, sky_dd_two_prod(q2, b));
        const double q3 = sky_ddiv(r.hi, b);
        return sky_dd_add(sky_dd_quick_two_sum(q1, q2), {q3, 0.0});
    }

    // Exact mirror of image_point_to_camera_ray in gsplat Cameras.cuh (OpenCVFisheyeCameraModel and
    // ThinPrismFisheyeCameraModel) so BackgroundSH and GUT share the exact same domain, branch selection,
    // and unprojected ray. Change both together.
    __host__ __device__ inline bool gut_fisheye_unproject(const BackgroundShCamera& camera, const int px,
                                                          const int py, float3& dir_out) {
        constexpr double kPiD = 3.14159265358979323846;
        const double ma =
            (camera.gut_max_angle_d > 0.0) ? fmin(camera.gut_max_angle_d, kPiD) : fmin(static_cast<double>(camera.gut_max_angle), kPiD);
        if (!(ma > 0.0) || !(camera.fx > 0.0f) || !(camera.fy > 0.0f) ||
            camera.width <= 0 || camera.height <= 0)
            return false;
        const double k1d = static_cast<double>(camera.distortion[0]);
        const double k2d = static_cast<double>(camera.distortion[1]);
        const double k3d = static_cast<double>(camera.distortion[2]);
        const double k4d = static_cast<double>(camera.distortion[3]);
        const auto eval_odd_d = [&](const double x) {
            const double x2 = x * x;
            return x * (1.0 + x2 * (k1d + x2 * (k2d + x2 * (k3d + x2 * k4d))));
        };
        const auto eval_even_deriv_d = [&](const double x) {
            const double x2 = x * x;
            return 1.0 + x2 * (3.0 * k1d + x2 * (5.0 * k2d + x2 * (7.0 * k3d + x2 * (9.0 * k4d))));
        };
        const bool is_prism = camera.model == background_sh::kModelThinPrismFisheye;
        const double max_norm_d = eval_odd_d(ma);
        if (!(max_norm_d > 0.0) || !std::isfinite(max_norm_d))
            return false;
        const double init_slope_d = ma / max_norm_d;
        const auto invert_radial_d = [&](const double y, bool& converged) {
            converged = false;
            if (!(y >= 0.0) || !std::isfinite(y) || !(ma > 0.0))
                return 0.0;
            if (y == 0.0) {
                converged = true;
                return 0.0;
            }
            double lo = 0.0;
            double hi = ma;
            double x = fmin(fmax(init_slope_d * y, lo), hi);
            for (int j = 0; j < 60; ++j) {
                const double fx = eval_odd_d(x) - y;
                if (!std::isfinite(fx))
                    return x;
                if (fx < 0.0)
                    lo = x;
                else if (fx > 0.0)
                    hi = x;
                else {
                    converged = true;
                    return x;
                }
                if (hi - lo <= 1e-13 * fmax(1.0, x)) {
                    converged = true;
                    return 0.5 * (lo + hi);
                }
                const double dfdx = eval_even_deriv_d(x);
                double next = 0.5 * (lo + hi);
                if (dfdx > 0.0 && std::isfinite(dfdx)) {
                    const double cand = x - fx / dfdx;
                    if (cand > lo && cand < hi) {
                        if (fabs(cand - x) <= 1e-13 * fmax(1.0, x) &&
                            fabs(eval_odd_d(cand) - y) <= 1e-12 * fmax(1.0, y)) {
                            converged = true;
                            return cand;
                        }
                        next = cand;
                    }
                }
                x = next;
            }
            converged = (hi - lo <= 1e-12 * fmax(1.0, x));
            return 0.5 * (lo + hi);
        };

        const SkyFisheyeDD ud_dd = sky_dd_div_d(
            sky_dd_two_sum(static_cast<double>(static_cast<float>(px) + 0.5f), -static_cast<double>(camera.cx)),
            static_cast<double>(camera.fx));
        const SkyFisheyeDD vd_dd = sky_dd_div_d(
            sky_dd_two_sum(static_cast<double>(static_cast<float>(py) + 0.5f), -static_cast<double>(camera.cy)),
            static_cast<double>(camera.fy));
        const double ud = ud_dd.hi;
        const double vd = vd_dd.hi;
        if (!std::isfinite(ud) || !std::isfinite(vd))
            return false;
        if (!is_prism) {
            const double delta_d = hypot(ud, vd);
            if (!(delta_d < max_norm_d))
                return false;
            bool converged = false;
            const double theta_d = invert_radial_d(delta_d, converged);
            if (!converged || !(theta_d >= 0.0) || !(theta_d < ma))
                return false;
            if (delta_d >= 1e-6) {
                const double scale_factor = sin(theta_d) / delta_d;
                dir_out = make_float3(static_cast<float>(scale_factor * ud),
                                      static_cast<float>(scale_factor * vd),
                                      static_cast<float>(cos(theta_d)));
            } else {
                dir_out = make_float3(0.0f, 0.0f, 1.0f);
            }
            return true;
        }
        const double p1d = static_cast<double>(camera.distortion[4]);
        const double p2d = static_cast<double>(camera.distortion[5]);
        const double sx1d = static_cast<double>(camera.distortion[6]);
        const double sy1d = static_cast<double>(camera.distortion[8]);
        const bool has_prism = (p1d != 0.0 || p2d != 0.0 || sx1d != 0.0 || sy1d != 0.0);
        if (!has_prism) {
            const double delta_d = hypot(ud, vd);
            if (!(delta_d < max_norm_d))
                return false;
            bool converged = false;
            const double theta_d = invert_radial_d(delta_d, converged);
            if (!converged || !(theta_d >= 0.0) || !(theta_d < ma))
                return false;
            if (delta_d >= 1e-6) {
                const double scale_factor = sin(theta_d) / delta_d;
                dir_out = make_float3(static_cast<float>(scale_factor * ud),
                                      static_cast<float>(scale_factor * vd),
                                      static_cast<float>(cos(theta_d)));
            } else {
                dir_out = make_float3(0.0f, 0.0f, 1.0f);
            }
            return true;
        }
        auto eval_err_target = [&](const double x, const double y, const double tu, const double tv,
                                   double& ex_out, double& ey_out) {
            const double r2 = x * x + y * y;
            const double s = 1.0 + r2 * (k1d + r2 * (k2d + r2 * (k3d + r2 * k4d)));
            const double px_t = 2.0 * p1d * x * y + p2d * (r2 + 2.0 * x * x) + sx1d * r2;
            const double py_t = p1d * (r2 + 2.0 * y * y) + 2.0 * p2d * x * y + sy1d * r2;
            ex_out = s * x + px_t - tu;
            ey_out = s * y + py_t - tv;
        };
        auto eval_jac = [&](const double x, const double y, double& j00, double& j01, double& j10, double& j11) {
            const double r2 = x * x + y * y;
            const double s = 1.0 + r2 * (k1d + r2 * (k2d + r2 * (k3d + r2 * k4d)));
            const double c = 2.0 * k1d + r2 * (4.0 * k2d + r2 * (6.0 * k3d + r2 * (8.0 * k4d)));
            j00 = s + c * x * x + 2.0 * p1d * y + (6.0 * p2d + 2.0 * sx1d) * x;
            j01 = c * x * y + 2.0 * p1d * x + (2.0 * p2d + 2.0 * sx1d) * y;
            j10 = c * x * y + (2.0 * p1d + 2.0 * sy1d) * x + 2.0 * p2d * y;
            j11 = s + c * y * y + (6.0 * p1d + 2.0 * sy1d) * y + 2.0 * p2d * x;
            return j00 * j11 - j01 * j10;
        };
        auto jac_pos = [&](const double x, const double y, double& j00, double& j01, double& j10, double& j11,
                           double& det) {
            det = eval_jac(x, y, j00, j01, j10, j11);
            return (det > 0.0) && ((j00 + j11) > 0.0) && std::isfinite(det);
        };
        const double hx00 = 6.0 * p2d + 2.0 * sx1d;
        const double hx11 = 2.0 * p2d + 2.0 * sx1d;
        const double hy00 = 2.0 * p1d + 2.0 * sy1d;
        const double hy11 = 6.0 * p1d + 2.0 * sy1d;
        const double m_prism =
            sqrt(hx00 * hx00 + 8.0 * p1d * p1d + hx11 * hx11 + hy00 * hy00 + 8.0 * p2d * p2d + hy11 * hy11);
        auto lipschitz_bound = [&](const double R) {
            const double r2 = R * R;
            const double sp = fabs(k1d) + r2 * (2.0 * fabs(k2d) + r2 * (3.0 * fabs(k3d) + 4.0 * fabs(k4d) * r2));
            const double spp = 2.0 * fabs(k2d) + r2 * (6.0 * fabs(k3d) + 12.0 * fabs(k4d) * r2);
            return 6.0 * R * sp + 4.0 * R * r2 * spp + m_prism;
        };
        auto jac_inv_norm = [&](const double j00, const double j01, const double j10, const double j11,
                                const double det) {
            return sqrt(j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11) / det;
        };
        auto eval_err_dd = [&](const SkyFisheyeDD x, const SkyFisheyeDD y, double& ex_out, double& ey_out) {
            const SkyFisheyeDD x2 = sky_dd_mul(x, x);
            const SkyFisheyeDD y2 = sky_dd_mul(y, y);
            const SkyFisheyeDD r2 = sky_dd_add(x2, y2);
            const SkyFisheyeDD xy = sky_dd_mul(x, y);
            SkyFisheyeDD s = {k4d, 0.0};
            s = sky_dd_add(sky_dd_mul(s, r2), {k3d, 0.0});
            s = sky_dd_add(sky_dd_mul(s, r2), {k2d, 0.0});
            s = sky_dd_add(sky_dd_mul(s, r2), {k1d, 0.0});
            s = sky_dd_add(sky_dd_mul(s, r2), {1.0, 0.0});
            const SkyFisheyeDD pxt = sky_dd_add(
                sky_dd_add(sky_dd_mul_d(xy, 2.0 * p1d),
                           sky_dd_mul_d(sky_dd_add(r2, sky_dd_mul_d(x2, 2.0)), p2d)),
                sky_dd_mul_d(r2, sx1d));
            const SkyFisheyeDD pyt = sky_dd_add(
                sky_dd_add(sky_dd_mul_d(sky_dd_add(r2, sky_dd_mul_d(y2, 2.0)), p1d),
                           sky_dd_mul_d(xy, 2.0 * p2d)),
                sky_dd_mul_d(r2, sy1d));
            const SkyFisheyeDD ex = sky_dd_sub(sky_dd_add(sky_dd_mul(x, s), pxt), ud_dd);
            const SkyFisheyeDD ey = sky_dd_sub(sky_dd_add(sky_dd_mul(y, s), pyt), vd_dd);
            ex_out = ex.hi + ex.lo;
            ey_out = ey.hi + ey.lo;
        };
        auto certify_root = [&](double& x, double& y) -> bool {
            const double r = hypot(x, y);
            if (!(r < ma) || !std::isfinite(r))
                return false;
            double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
            if (!jac_pos(x, y, j00, j01, j10, j11, det))
                return false;
            double ex = 0.0, ey = 0.0;
            eval_err_target(x, y, ud, vd, ex, ey);
            const double dx = (j11 * ex - j01 * ey) / det;
            const double dy = (-j10 * ex + j00 * ey) / det;
            const double eta = hypot(dx, dy);
            const double beta = jac_inv_norm(j00, j01, j10, j11, det);
            const double r2 = x * x + y * y;
            const double abs_s = 1.0 + r2 * (fabs(k1d) + r2 * (fabs(k2d) + r2 * (fabs(k3d) + r2 * fabs(k4d))));
            const double mag =
                r * abs_s + (3.0 * (fabs(p1d) + fabs(p2d)) + fabs(sx1d) + fabs(sy1d)) * r2 + hypot(ud, vd);
            const double eps_f = 1e-14 * fmax(1.0, mag);
            const double eta_cert = eta + beta * eps_f;
            if (std::isfinite(eta_cert) && (r + 2.0 * eta_cert < ma) &&
                (eta_cert < 1e-7 * fmax(1.0, r)) &&
                (lipschitz_bound(r + 2.0 * eta_cert) * beta * eta_cert < 0.45))
                return true;
            if (hypot(ex, ey) <= 1e-9 * fmax(1.0, mag)) {
                SkyFisheyeDD qx = {x, 0.0};
                SkyFisheyeDD qy = {y, 0.0};
                double dex = 0.0, dey = 0.0;
                eval_err_dd(qx, qy, dex, dey);
                double derr2 = dex * dex + dey * dey;
                for (int it = 0; it < 64; ++it) {
                    const double qr = hypot(qx.hi, qy.hi);
                    if (!(qr < ma) || !jac_pos(qx.hi, qy.hi, j00, j01, j10, j11, det))
                        return false;
                    const double ddx = (j11 * dex - j01 * dey) / det;
                    const double ddy = (-j10 * dex + j00 * dey) / det;
                    const double deta = hypot(ddx, ddy);
                    const double dbeta = jac_inv_norm(j00, j01, j10, j11, det);
                    const double eps_dd = 1e-29 * fmax(1.0, mag);
                    const double deta_cert = deta + dbeta * eps_dd;
                    const double r_bound = qr + fabs(qx.lo) + fabs(qy.lo) + 2.0 * deta_cert;
                    if (std::isfinite(deta_cert) && (r_bound < ma) &&
                        (deta_cert < 1e-7 * fmax(1.0, qr)) &&
                        (lipschitz_bound(r_bound) * dbeta * deta_cert < 0.45)) {
                        x = qx.hi;
                        y = qy.hi;
                        return true;
                    }
                    if (!std::isfinite(deta) || deta == 0.0)
                        break;
                    double sc = fmin(1.0, 0.25 / fmax(deta, 1e-12));
                    bool accepted = false;
                    for (int ls = 0; ls < 16; ++ls) {
                        const SkyFisheyeDD nx = sky_dd_add(qx, {-sc * ddx, 0.0});
                        const SkyFisheyeDD ny = sky_dd_add(qy, {-sc * ddy, 0.0});
                        double cj00 = 0.0, cj01 = 0.0, cj10 = 0.0, cj11 = 0.0, cdet = 0.0;
                        if (hypot(nx.hi, ny.hi) < ma && jac_pos(nx.hi, ny.hi, cj00, cj01, cj10, cj11, cdet)) {
                            double nex = 0.0, ney = 0.0;
                            eval_err_dd(nx, ny, nex, ney);
                            const double nerr2 = nex * nex + ney * ney;
                            if (std::isfinite(nerr2) && nerr2 < derr2) {
                                qx = nx;
                                qy = ny;
                                dex = nex;
                                dey = ney;
                                derr2 = nerr2;
                                accepted = true;
                                break;
                            }
                        }
                        sc *= 0.5;
                    }
                    if (!accepted)
                        break;
                }
            }
            return false;
        };
        auto segment_pos = [&](const double x0, const double y0, const double x1, const double y1,
                               const int samples) -> bool {
            for (int k = 1; k <= samples; ++k) {
                const double s = static_cast<double>(k) / static_cast<double>(samples);
                const double x = x0 + s * (x1 - x0);
                const double y = y0 + s * (y1 - y0);
                double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                if (!(hypot(x, y) < ma) || !jac_pos(x, y, j00, j01, j10, j11, det))
                    return false;
            }
            return true;
        };
        auto segment_certified = [&](const double x0, const double y0, const double x1, const double y1) -> bool {
            const double seg_len = hypot(x1 - x0, y1 - y0);
            const double r_max = fmax(hypot(x0, y0), hypot(x1, y1));
            if (!(r_max < ma))
                return false;
            double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
            if (seg_len == 0.0)
                return jac_pos(x0, y0, j00, j01, j10, j11, det);
            const double m_lip = lipschitz_bound(r_max);
            double s = 0.0;
            for (int it = 0; it < 32 && s < 1.0; ++it) {
                const double x = x0 + s * (x1 - x0);
                const double y = y0 + s * (y1 - y0);
                if (!jac_pos(x, y, j00, j01, j10, j11, det))
                    return false;
                const double beta = jac_inv_norm(j00, j01, j10, j11, det);
                const double ds = (m_lip > 0.0) ? (0.8 / (m_lip * beta * seg_len)) : 1.0;
                if (!(ds > 1e-4))
                    return false;
                s = fmin(1.0, s + ds);
            }
            return (s >= 1.0) && jac_pos(x1, y1, j00, j01, j10, j11, det);
        };
        auto polar_connected = [&](const double x, const double y) -> bool {
            const double r = hypot(x, y);
            if (!(r < ma))
                return false;
            if (r == 0.0 || segment_certified(0.0, 0.0, x, y))
                return true;
            const double phi0 = atan2(y, x);
            const double offsets[7] = {
                0.25 * kPiD, -0.25 * kPiD, 0.5 * kPiD, -0.5 * kPiD, 0.75 * kPiD, -0.75 * kPiD, kPiD};
            for (int oi = 0; oi < 7; ++oi) {
                const double dphi = offsets[oi];
                const double phi_spoke = phi0 + dphi;
                const double sx = r * cos(phi_spoke);
                const double sy = r * sin(phi_spoke);
                if (!segment_pos(0.0, 0.0, sx, sy, 24))
                    continue;
                bool arc_ok = true;
                for (int k = 1; k <= 24; ++k) {
                    const double phi = phi_spoke - dphi * (static_cast<double>(k) / 24.0);
                    const double ax = r * cos(phi);
                    const double ay = r * sin(phi);
                    double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                    if (!jac_pos(ax, ay, j00, j01, j10, j11, det)) {
                        arc_ok = false;
                        break;
                    }
                }
                if (arc_ok)
                    return true;
            }
            return false;
        };
        auto damped_newton = [&](double& qx, double& qy, const double tu, const double tv,
                                 const int max_iters, const double stop_tol, const bool check_seg) -> bool {
            double ex = 0.0, ey = 0.0;
            eval_err_target(qx, qy, tu, tv, ex, ey);
            double err2 = ex * ex + ey * ey;
            const double stop2 = stop_tol * stop_tol;
            for (int it = 0; it < max_iters; ++it) {
                if (!std::isfinite(err2))
                    return false;
                if (err2 <= stop2)
                    return true;
                double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                if (!jac_pos(qx, qy, j00, j01, j10, j11, det))
                    return false;
                const double dx = (j11 * ex - j01 * ey) / det;
                const double dy = (-j10 * ex + j00 * ey) / det;
                const double step_len = hypot(dx, dy);
                if (!std::isfinite(step_len))
                    return false;
                if (step_len == 0.0)
                    break;
                double step_scale = fmin(1.0, 0.35 / fmax(step_len, 1e-12));
                bool accepted = false;
                for (int ls = 0; ls < 16; ++ls) {
                    const double cand_x = qx - step_scale * dx;
                    const double cand_y = qy - step_scale * dy;
                    double cj00 = 0.0, cj01 = 0.0, cj10 = 0.0, cj11 = 0.0, cdet = 0.0;
                    if (hypot(cand_x, cand_y) < ma && jac_pos(cand_x, cand_y, cj00, cj01, cj10, cj11, cdet) &&
                        (!check_seg || segment_pos(qx, qy, cand_x, cand_y, 4))) {
                        double cex = 0.0, cey = 0.0;
                        eval_err_target(cand_x, cand_y, tu, tv, cex, cey);
                        const double cand_err2 = cex * cex + cey * cey;
                        if (std::isfinite(cand_err2) && cand_err2 < err2) {
                            qx = cand_x;
                            qy = cand_y;
                            ex = cex;
                            ey = cey;
                            err2 = cand_err2;
                            accepted = true;
                            break;
                        }
                    }
                    step_scale *= 0.5;
                }
                if (!accepted)
                    break;
            }
            return std::isfinite(err2) && err2 <= stop2;
        };
        auto write_ray = [&](const double x, const double y) -> bool {
            const double th = hypot(x, y);
            if (th >= 1e-6) {
                const double scale_factor = sin(th) / th;
                dir_out = make_float3(static_cast<float>(scale_factor * x),
                                      static_cast<float>(scale_factor * y),
                                      static_cast<float>(cos(th)));
            } else {
                dir_out = make_float3(0.0f, 0.0f, 1.0f);
            }
            return true;
        };

        const double uv_norm = hypot(ud, vd);
        const double polish_tol = 1e-15 * fmax(1.0, uv_norm);
        double rx = ud;
        double ry = vd;
        double tx = 0.0;
        double ty = 0.0;
        bool fixed_point_ok = true;
        for (int i = 0; i <= 20; ++i) {
            if (i > 0) {
                const double r2 = tx * tx + ty * ty;
                const double px_t = 2.0 * p1d * tx * ty + p2d * (r2 + 2.0 * tx * tx) + sx1d * r2;
                const double py_t = p1d * (r2 + 2.0 * ty * ty) + 2.0 * p2d * tx * ty + sy1d * r2;
                rx = ud - px_t;
                ry = vd - py_t;
            }
            const double thetad = hypot(rx, ry);
            if (!(thetad < max_norm_d)) {
                fixed_point_ok = false;
                break;
            }
            bool converged = false;
            const double theta_d = invert_radial_d(thetad, converged);
            if (!converged || !(theta_d >= 0.0) || !(theta_d < ma)) {
                fixed_point_ok = false;
                break;
            }
            double next_tx = 0.0;
            double next_ty = 0.0;
            if (thetad >= 1e-6) {
                const double scale = theta_d / thetad;
                next_tx = rx * scale;
                next_ty = ry * scale;
            }
            const double step_x = next_tx - tx;
            const double step_y = next_ty - ty;
            tx = next_tx;
            ty = next_ty;
            if (i > 0 && fabs(step_x) < 1e-12 && fabs(step_y) < 1e-12)
                break;
        }
        if (fixed_point_ok && segment_certified(0.0, 0.0, tx, ty)) {
            damped_newton(tx, ty, ud, vd, 8, polish_tol, true);
            if (certify_root(tx, ty))
                return write_ray(tx, ty);
        }

        {
            double t = 0.0;
            double px_c = 0.0;
            double py_c = 0.0;
            double dt = 1.0;
            for (int step = 0; step < 64 && t < 1.0; ++step) {
                const double t_try = fmin(1.0, t + dt);
                double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
                if (!jac_pos(px_c, py_c, j00, j01, j10, j11, det))
                    break;
                const double pdx = (j11 * (t_try - t) * ud - j01 * (t_try - t) * vd) / det;
                const double pdy = (-j10 * (t_try - t) * ud + j00 * (t_try - t) * vd) / det;
                double qx = px_c;
                double qy = py_c;
                if (std::isfinite(pdx) && std::isfinite(pdy) && hypot(pdx, pdy) <= 0.25 &&
                    segment_pos(px_c, py_c, px_c + pdx, py_c + pdy, 4)) {
                    qx = px_c + pdx;
                    qy = py_c + pdy;
                }
                const double tol =
                    (t_try == 1.0) ? (1e-13 * fmax(1.0, uv_norm)) : (1e-6 * fmax(1.0, uv_norm));
                if (damped_newton(qx, qy, t_try * ud, t_try * vd, t_try == 1.0 ? 48 : 16, tol, true)) {
                    t = t_try;
                    px_c = qx;
                    py_c = qy;
                    dt = fmin(1.0 - t, dt * 2.0);
                } else {
                    dt *= 0.5;
                    if (dt < 1e-6)
                        break;
                }
            }
            if (t >= 1.0) {
                damped_newton(px_c, py_c, ud, vd, 24, polish_tol, true);
                if (certify_root(px_c, py_c))
                    return write_ray(px_c, py_c);
            }
        }

        bool found_polar = false;
        double best_r = ma + 1.0;
        double best_x = 0.0;
        double best_y = 0.0;
        auto try_polar_seed = [&](const double sx, const double sy) {
            double qx = sx;
            double qy = sy;
            double j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0, det = 0.0;
            if (!(hypot(qx, qy) < ma) || !jac_pos(qx, qy, j00, j01, j10, j11, det))
                return;
            damped_newton(qx, qy, ud, vd, 32, polish_tol, false);
            if (certify_root(qx, qy) && polar_connected(qx, qy)) {
                const double r = hypot(qx, qy);
                if (!found_polar || r < best_r) {
                    found_polar = true;
                    best_r = r;
                    best_x = qx;
                    best_y = qy;
                }
            }
        };
        if (fixed_point_ok)
            try_polar_seed(tx, ty);
        {
            const double cx_p = p2d + sx1d;
            const double cy_p = p1d + sy1d;
            const double c2 = cx_p * cx_p + cy_p * cy_p;
            const double r_max = ma * (1.0 - 1e-9);
            double r_cusp = -1.0;
            if (c2 > 0.0) {
                const double r0_sq = (ud * cx_p + vd * cy_p) / c2;
                if (r0_sq > 0.0 && r0_sq < r_max * r_max) {
                    r_cusp = sqrt(r0_sq);
                    const double p_norm = hypot(p2d, p1d);
                    const double s0 = 1.0 + r0_sq * (k1d + r0_sq * (k2d + r0_sq * (k3d + r0_sq * k4d)));
                    if (p_norm > 0.0) {
                        const double q_proj = -s0 / (2.0 * p_norm);
                        if (fabs(q_proj) <= r_cusp) {
                            const double perp = sqrt(fmax(0.0, r0_sq - q_proj * q_proj));
                            const double ux = p2d / p_norm;
                            const double uy = p1d / p_norm;
                            try_polar_seed(q_proj * ux - perp * uy, q_proj * uy + perp * ux);
                            try_polar_seed(q_proj * ux + perp * uy, q_proj * uy - perp * ux);
                        }
                    }
                }
            }
            constexpr int kRadialSteps = 128;
            for (int si = 0; si < 2; ++si) {
                const double sigma = (si == 0) ? 1.0 : -1.0;
                auto eval_h = [&](const double r, double& h_out, double& dh_out) {
                    const double r2 = r * r;
                    const double A = ud - cx_p * r2;
                    const double B = vd - cy_p * r2;
                    const double D2 = A * A + B * B;
                    const double D = hypot(A, B);
                    const double s = 1.0 + r2 * (k1d + r2 * (k2d + r2 * (k3d + r2 * k4d)));
                    const double q = r * s;
                    const double dq = 1.0 + r2 * (3.0 * k1d + r2 * (5.0 * k2d + r2 * (7.0 * k3d + r2 * 9.0 * k4d)));
                    const double T = p2d * A + p1d * B;
                    h_out = sigma * q * D + 2.0 * r2 * T - D2;
                    const double dA = -2.0 * cx_p * r;
                    const double dB = -2.0 * cy_p * r;
                    const double AdA_BdB = A * dA + B * dB;
                    const double dD = (D > 1e-15) ? (AdA_BdB / D) : 0.0;
                    const double dT = p2d * dA + p1d * dB;
                    dh_out = sigma * (dq * D + q * dD) + 4.0 * r * T + 2.0 * r2 * dT - 2.0 * AdA_BdB;
                };
                auto try_radius = [&](const double r) {
                    if (!(r > 0.0 && r < ma))
                        return;
                    const double r2 = r * r;
                    const double A = ud - cx_p * r2;
                    const double B = vd - cy_p * r2;
                    const double D = hypot(A, B);
                    if (D > 1e-15)
                        try_polar_seed(sigma * r * (A / D), sigma * r * (B / D));
                };
                auto bisect_h = [&](const double ra, const double rb, const double ha) {
                    double la = ra;
                    double lb = rb;
                    double hla = ha;
                    for (int it = 0; it < 24; ++it) {
                        const double mid = 0.5 * (la + lb);
                        double hm = 0.0, dhm = 0.0;
                        eval_h(mid, hm, dhm);
                        if ((hla <= 0.0) == (hm <= 0.0)) {
                            la = mid;
                            hla = hm;
                        } else {
                            lb = mid;
                        }
                    }
                    try_radius(0.5 * (la + lb));
                    try_radius(la);
                    try_radius(lb);
                };
                auto process_interval = [&](const double ra, const double ha, const double dha,
                                            const double rb, const double hb, const double dhb) {
                    if ((dha < 0.0 && dhb > 0.0) || (dha > 0.0 && dhb < 0.0)) {
                        double la = ra;
                        double lb = rb;
                        double dla = dha;
                        for (int it = 0; it < 24; ++it) {
                            const double mid = 0.5 * (la + lb);
                            double hm = 0.0, dhm = 0.0;
                            eval_h(mid, hm, dhm);
                            if ((dla <= 0.0) == (dhm <= 0.0)) {
                                la = mid;
                                dla = dhm;
                            } else {
                                lb = mid;
                            }
                        }
                        const double rext = 0.5 * (la + lb);
                        double he = 0.0, dhe = 0.0;
                        eval_h(rext, he, dhe);
                        if ((ha <= 0.0 && he >= 0.0) || (ha >= 0.0 && he <= 0.0))
                            bisect_h(ra, rext, ha);
                        if ((he <= 0.0 && hb >= 0.0) || (he >= 0.0 && hb <= 0.0))
                            bisect_h(rext, rb, he);
                        try_radius(rext);
                        try_radius(la);
                        try_radius(lb);
                    } else if ((ha <= 0.0 && hb >= 0.0) || (ha >= 0.0 && hb <= 0.0)) {
                        bisect_h(ra, rb, ha);
                    }
                };
                const double scan_max = found_polar ? fmin(r_max, best_r) : r_max;
                double prev_r = 0.0, prev_h = 0.0, prev_dh = 0.0;
                eval_h(0.0, prev_h, prev_dh);
                double prev_prev_abs_h = fabs(prev_h);
                for (int i = 1; i <= kRadialSteps; ++i) {
                    const double cur_r = scan_max * (static_cast<double>(i) / static_cast<double>(kRadialSteps));
                    if (r_cusp > prev_r && r_cusp < cur_r) {
                        double ch = 0.0, cdh = 0.0;
                        eval_h(r_cusp, ch, cdh);
                        process_interval(prev_r, prev_h, prev_dh, r_cusp, ch, cdh);
                        prev_prev_abs_h = fabs(prev_h);
                        prev_r = r_cusp;
                        prev_h = ch;
                        prev_dh = cdh;
                    }
                    double cur_h = 0.0, cur_dh = 0.0;
                    eval_h(cur_r, cur_h, cur_dh);
                    process_interval(prev_r, prev_h, prev_dh, cur_r, cur_h, cur_dh);
                    const double prev_abs_h = fabs(prev_h);
                    const double cur_abs_h = fabs(cur_h);
                    if (i >= 2 && prev_abs_h <= prev_prev_abs_h && prev_abs_h <= cur_abs_h)
                        try_radius(prev_r);
                    prev_prev_abs_h = prev_abs_h;
                    prev_r = cur_r;
                    prev_h = cur_h;
                    prev_dh = cur_dh;
                    if (found_polar && prev_r >= best_r)
                        break;
                }
            }
        }
        if (found_polar)
            return write_ray(best_x, best_y);
        return false;
    }

    __host__ __device__ inline bool gut_fisheye_unproject_valid(const BackgroundShCamera& camera, const int px,
                                                                const int py) {
        float3 unused_dir{};
        return gut_fisheye_unproject(camera, px, py, unused_dir);
    }

    // Camera-axis direction through the centre of pixel (px, py) and whether the lens sees it. A calibrated lens
    // inverts itself and rejects pixels off its unfolded branch or past its limit, which still get the ideal ray, so
    // renders stay finite; every other camera keeps the ideal ray of camera_ray. Degenerate intrinsics give the axis.
    __host__ __device__ inline bool calibrated_camera_ray(const BackgroundShCamera& camera, const int px, const int py,
                                                          float dir[3]) {
        if (camera.ray_lut) {
            float3 ray;
            const int stride = camera.ray_stride ? camera.ray_stride : camera.width;
            if (decode_oct_ray(camera.ray_lut[static_cast<size_t>(py) * stride + px], ray)) {
                dir[0] = ray.x;
                dir[1] = ray.y;
                dir[2] = ray.z;
                return true;
            }
            // The sky forward also shades invalid pixels with the ideal fallback direction.
            background_sh::camera_ray<float>(camera.model, px, py, camera.width, camera.height, camera.fx, camera.fy,
                                             camera.cx, camera.cy, dir);
            return false;
        }
        if (!finite_intrinsics(camera)) {
            dir[0] = 0.0f;
            dir[1] = 0.0f;
            dir[2] = 1.0f;
            return false;
        }
        background_sh::camera_ray<float>(camera.model, px, py, camera.width, camera.height, camera.fx, camera.fy,
                                         camera.cx, camera.cy, dir);
        if (!camera.calibrated)
            return true;
        if (!(camera.radial_limit > 0.0f))
            return false;
        float3 d;
        if (!camera.native_lens_domain &&
            (camera.model == background_sh::kModelFisheye ||
             camera.model == background_sh::kModelThinPrismFisheye)) {
            if (!gut_fisheye_unproject(camera, px, py, d))
                return false;
        } else if (!parent::unproject(calibrated_lens(camera), static_cast<float>(px) + 0.5f,
                                      static_cast<float>(py) + 0.5f, camera.radial_limit, d)) {
            return false;
        }
        dir[0] = d.x;
        dir[1] = d.y;
        dir[2] = d.z;
        return true;
    }

    // Continuous pixel position (pixel centres at +0.5) and depth of a camera-space point, the inverse of
    // calibrated_camera_ray. A pinhole needs finite positive z and gives z as depth; a calibrated one also rejects
    // points past its radial limit or on a fold of its lens. A calibrated fisheye gives the ray distance and accepts
    // points behind its optical plane, which lenses beyond 180 degrees see, but rejects the rear axis, directions
    // past its limit and directions with a degenerate Jacobian.
    __host__ __device__ inline bool project_camera_point(const BackgroundShCamera& camera, const float3 p,
                                                         float2& pixel, float& depth) {
        if (!finite_intrinsics(camera))
            return false;
        if (camera.calibrated && camera.model == background_sh::kModelPinhole) {
            depth = p.z;
            if (!(p.z > 0.0f && p.z <= FLT_MAX))
                return false;
            const float a = p.x / p.z, b = p.y / p.z;
            float x, y, xx, xy, yy;
            if (!(a * a + b * b < camera.radial_limit * camera.radial_limit) ||
                !core::detail::opencv_lens(camera.distortion, a, b, x, y, xx, xy, yy))
                return false;
            pixel = {camera.fx * x + camera.cx, camera.fy * y + camera.cy};
        } else if (camera.calibrated) {
            depth = sqrtf(p.x * p.x + p.y * p.y + p.z * p.z);
            if (!(depth > 0.0f && depth <= FLT_MAX))
                return false;
            const float3 d{p.x / depth, p.y / depth, p.z / depth};
            const auto lens = calibrated_lens(camera);
            if (!(parent::density(lens, d, camera.radial_limit) > 0.0f))
                return false;
            float x, y;
            core::detail::project_fisheye_ray(d.x, d.y, d.z, lens.model_type, lens.distortion, lens.num_distortion, x, y);
            pixel = {camera.fx * x + camera.cx, camera.fy * y + camera.cy};
        } else {
            depth = p.z;
            if (camera.model != background_sh::kModelPinhole || !(p.z > 0.0f && p.z <= FLT_MAX))
                return false;
            const float inv_z = 1.0f / p.z;
            pixel = {camera.fx * p.x * inv_z + camera.cx, camera.fy * p.y * inv_z + camera.cy};
        }
        return fabsf(pixel.x) <= FLT_MAX && fabsf(pixel.y) <= FLT_MAX;
    }

    // A photometric mask [H, W]: pixels it keeps show the kept background instead of the sky, and the sky learns only
    // from the others. Segment reads the mask value as the kept share; SegmentAndIgnore keeps its keep band.
    struct BackgroundShMask {
        const float* mask_f32 = nullptr;
        const uint8_t* mask_u8 = nullptr;
        const uint8_t* sky_fg_bwd_mask = nullptr; // optional [H, W] UInt8: 0 = verified open sky, != 0 = FG/HOLD
        bool segment_and_ignore = false;
        bool has_kept_solid = false;
        float kept_solid[3]{};
        bool has_skip_outside_circle = false;
        float skip_cx_px = 0.0f;
        float skip_cy_px = 0.0f;
        float skip_r2_px = 0.0f;
    };

    // Non-owning contiguous RGB view. Byte samples use the same rounding as the float conversion.
    struct PhotoCHW {
        const float* f32 = nullptr;
        const uint8_t* u8 = nullptr;

        PhotoCHW(const float* p = nullptr) : f32(p) {}
        PhotoCHW(const void* p, bool bytes)
            : f32(bytes ? nullptr : static_cast<const float*>(p)), u8(bytes ? static_cast<const uint8_t*>(p) : nullptr) {}

        __host__ __device__ explicit operator bool() const { return f32 || u8; }
        __host__ __device__ float operator[](size_t i) const {
            return u8 ? static_cast<float>(u8[i]) * (1.f / 255.f) : f32[i];
        }
    };

    inline constexpr int kBackgroundShFloorSamples = 64;
    // Lower-hemisphere cap (el < -20 deg) slice inside the 64-point Fibonacci sphere:
    // build_sphere_floor_basis generates z_m = -1 + (2m + 1) / 64 along +up, so m in [0, 21)
    // spans z in [-0.9844, -0.3594] (sin(-21.1 deg)).
    inline constexpr int kBackgroundShLowerCapStart = 0;
    inline constexpr int kBackgroundShLowerCapCount = 21;

    struct BackgroundShAdam {
        float lr_dc = 0.0f;
        float lr_rest = 0.0f;
        float beta1 = 0.0f;
        float beta2 = 0.0f;
        float eps = 0.0f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        float lambda_anc = 0.0f;
        float lambda_lap = 0.0f;
        float lambda_floor = 0.0f;
        float floor_min = 0.05f;
        float lambda_lower_soft = 0.0f;
        float lower_target = 0.20f;
    };

    struct SkyResidualGrid {
        const float* res_rgb = nullptr; // [height, width, 3] CUDA Float32
        const float* prior_p = nullptr; // optional [prior_el_bins, prior_az_bins] CUDA Float32 (SfM support gate)
        int width = 0;
        int height = 0;
        float el_min = -0.04f;
        int prior_az_bins = 0;
        int prior_el_bins = 0;
        float e1[3] = {1.0f, 0.0f, 0.0f};
        float e2[3] = {0.0f, 0.0f, 1.0f};
        float u[3] = {0.0f, -1.0f, 0.0f};
        float strength = 0.0f; // 0 during warmup, ramps to 1.0
    };

    struct SkyResidualAdam {
        float lr = 0.008f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        float lambda_tv = 1.5e-4f;
        float tv_eps = 2.0e-3f;
        float lambda_l2 = 1.0e-4f;
        float min_hits = 2.0f;
        float unhit_decay = 0.9995f;
        float* confidence = nullptr;
        const float* consensus = nullptr;
        float repeat = 0.f;
        float view_count = 0.f;
        float el_min = -0.04f;
        const float* coefficients = nullptr;
        const float* reference = nullptr;
        int degree = 0;
        SkyResidualGrid grid{};
    };

    // CHW background from SH plus gated residual, with a smooth shoulder for residual-enabled skies.
    // With a mask, kept pixels blend in kept_background [3, H, W] by their kept share.
    void launch_background_sh_forward(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        float* out,
        cudaStream_t stream = nullptr,
        const SkyResidualGrid* residual = nullptr);

    // Adds dL/d(coeffs) [K, 3] (and optionally dL/d(R_sky) [H, W, 3] + hit weights [H, W]) for a render composited
    // as image = colour + (1 - alpha) * background, from grad_image [3, H, W] = dL/d(image) and alpha [H, W].
    // When direct_target is provided alongside an explicit sky_fg_bwd_mask, certified open-sky pixels whose
    // foreground alpha blocks composited gradients still supply a direct residual-map fitting gradient so the
    // skybox can learn behind opaque sky cards.
    void launch_background_sh_backward(
        const float* coeffs,
        int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* grad_image,
        const float* alpha,
        float* grad_coeffs,
        bool allow_negative_recovery = true,
        cudaStream_t stream = nullptr,
        const SkyResidualGrid* residual = nullptr,
        float* grad_residual = nullptr,
        float* residual_hits = nullptr,
        PhotoCHW direct_target = {},
        const float* direct_exposure_ev = nullptr,
        const float* direct_valid_mask = nullptr);

    // One Adam step on state [3, K, 3] (coefficients, first and second moments) from grad [K, 3], which it clears.
    // Adds exact gradients of the convex anchor, Dirichlet l(l+1) smoothness, and 4pi positive-floor hinge regularizers
    // before moment updates. The DC row learns at lr_dc, higher degrees (l >= 1) at lr_rest.
    void launch_background_sh_adam(
        float* state,
        float* grad,
        const float* c_init,
        const float* y_sphere,
        int num_coeffs,
        const BackgroundShAdam& adam,
        cudaStream_t stream = nullptr);

    // One hit-gated Adam + cosine-weighted edge-preserving spherical TV step on residual [3, H, W, 3].
    void launch_background_sh_res_adam(
        float* state,
        float* grad,
        float* hits,
        int width,
        int height,
        const SkyResidualAdam& adam,
        cudaStream_t stream = nullptr);

    // Bakes gated effective residual G(d) * R_sky(d) into out_baked [H, W, 3] for snapshots & shell export.
    void launch_bake_sky_residual(
        const SkyResidualGrid& residual,
        float* out_baked,
        cudaStream_t stream = nullptr);

    struct SfmSkyPriorGrid {
        const float* p_sky = nullptr;   // [el_bins, az_bins] float32 in [0, 1]
        const float* rgb_sky = nullptr; // [el_bins, az_bins, 3] float32 in [0, 1]
        float e1[3] = {1.0f, 0.0f, 0.0f};
        float e2[3] = {0.0f, 0.0f, 1.0f};
        float u[3] = {0.0f, -1.0f, 0.0f};
        int az_bins = 64;
        int el_bins = 32;
    };

    void launch_complete_sphere(const SkyResidualGrid& grid, const float* coefficients, int degree,
                                const float* confidence, float* scratch, float* output, const float* reference, cudaStream_t stream);

    // Blends the smooth harmonic completion with the live residual by observation confidence,
    // collapsing zenith and nadir rows across azimuth for pole invariance.
    void launch_compose_sky_residual(const float* raw_state, const float* completed, const float* confidence,
                                     int width, int height, float* out_render, cudaStream_t stream = nullptr);

    inline constexpr int kSupportPatch = 16;

    inline constexpr int kSfmThumbChannels = 4;
    inline constexpr uint8_t kSfmThumbValid = 255; // alpha of texels the source photograph covers; others are 0
    inline constexpr int kMaxSfmThumbCount = 256;

    struct SfmThumbCamera {
        float r[9]; // row-major R_w2c
        float c[3]; // camera center C_world
        float fx, fy, cx, cy;
        int width, height;
        uint32_t rgb_offset; // byte offset into uint8_t HWC RGBA buffer
        uint32_t pad;        // photograph uid + 1; zero means unknown
    };
    static_assert(sizeof(SfmThumbCamera) == 80, "SfmThumbCamera must be 80 bytes");

    struct SfmMultiViewThumbs {
        const SfmThumbCamera* cams = nullptr;
        const uint8_t* rgb = nullptr;
        int count = 0;
    };

    // Geometry-aware workspace for launch_sfm_ray_labels: enables resolution-scaled 2x-frustum
    // depth-buffered support, planar finite-interior detection F, multi-view plane consistency
    // to separate solid walls from open apertures (lattices/arches), self-calibrated per-photo
    // sky gain, and topological open-sky flood O from verified anchors across all pinhole and
    // calibrated lens models.
    struct SfmSupportGeometry {
        int sup_scale = 1;                 // support cell size = kSupportPatch * sup_scale
        int scols = 0;                     // ceil(cols / sup_scale)
        int srows = 0;                     // ceil(rows / sup_scale)
        int off_x = 0;                     // scols / 2
        int off_y = 0;                     // srows / 2
        float max_finite_depth = 0.f;      // <= 0 disables distance cap for F / overhead support
        uint32_t* sup_count = nullptr;     // [srows_ex * scols_ex]
        uint32_t* sup_zmin_bits = nullptr; // [srows_ex * scols_ex]
        uint32_t* edge_hits = nullptr;     // [2 * scols]: [0..scols) top off-frame, [scols..2*scols) bottom off-frame
        uint8_t* cell_flags = nullptr;     // [srows * scols]: bit0=sup, bit1=overhead, bit2=F, bit3=open_aperture, bit4=landscape
        float* cell_plane_z = nullptr;     // [srows * scols]: fitted plane depth (>0 where bit2=F)
        float4* patch_dome = nullptr;      // [rows * cols]: (sr, sg, sb, packed p_max / chroma_ok)
        uint32_t* gain_hist = nullptr;     // [128]: [0..63] unclipped dome-matching, [64..127] clipped fallback
        float* photo_gain = nullptr;       // [2]: [0]=k80 (80th pct), [1]=k50 median (>=0.70 when valid, else 0)
        uint16_t* flood_links = nullptr;   // [rows * cols]: 4 bits/dir (L,R,U,D) step in [0..15]
        uint8_t* flood_a = nullptr;        // [rows * cols]
        uint8_t* flood_b = nullptr;        // [rows * cols]
        uint32_t* patch_sup = nullptr;     // bitset [(rows * cols + 31) / 32]: bit set if finite SfM point hits 16x16 patch
        SfmMultiViewThumbs mv_thumbs{};    // optional compact multi-view thumbnail bank for F verification
    };

    void launch_sfm_ray_labels(const BackgroundShCamera& camera, float3 up,
                               const float* points, int count, bool enclosed, float* scratch,
                               PhotoCHW photo, uint8_t* raw, uint8_t* clear,
                               uint8_t* seal, uint8_t* blocked, float* labels, cudaStream_t stream,
                               bool refine = false, const float* sh_coeffs = nullptr, int sh_degree = 0,
                               const SfmSkyPriorGrid* prior = nullptr,
                               const SfmSupportGeometry* geom = nullptr,
                               const uint8_t* valid = nullptr, SkyResidualGrid residual = {});

    void launch_sfm_ray_gradients(const float* labels, const float* alpha, float* rgb_grad,
                                  float* alpha_grad, float* error, int pixels, float repeat, cudaStream_t stream,
                                  const float* support = nullptr, float carve_weight = 1.0f);

    // Accumulates per-splat multi-view sky/FG visibility votes for sky-floater pruning.
    void launch_accumulate_sky_floater_votes(
        const float* means,
        const float* raw_opacities,
        const uint8_t* zone_flags,
        int zone_flags_n,
        const bool* core_mask,
        int core_mask_n,
        size_t num_splats,
        const BackgroundShCamera& camera,
        const float* seal_depth,
        const uint8_t* fg_bwd,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center, // Device pointer to 3 floats (world-space camera center)
        const float cap_center[3],
        float min_cap_radius,
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream = nullptr);

    // Suppresses splats unanimously observed inside eroded OPEN_SKY whose DC color matches sky/clouds.
    void launch_suppress_sky_floaters(
        const float* means,
        const float* sh0,
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        size_t num_splats,
        const float* coeffs,
        int degree,
        const SkyResidualGrid* residual,
        const float cap_center[3],
        int min_vis,
        float min_sky_ratio,
        float far_uncond_radius,
        uint32_t* out_killed_count,
        cudaStream_t stream = nullptr);

    // Accumulates occlusion-culled multi-view free-space sky vs verified-surface evidence:
    // - Sky ray (above horizon, eroded OPEN_SKY): compare corrected hypotheses when available.
    // - Surface support (above or below horizon): counted when the splat lies on the rendered
    //   surface (|z - rd| <= 0.25*rd + 0.5) and the post-PPISP render matches the photo, while
    //   blocking sky-colored renders inside verified open sky from earning foreground support.
    // Universal occlusion culling behind nearer opaque surfaces prevents misclassified walls
    // from voting against real geometry behind them.
    void launch_accumulate_sfm_sky_evidence(
        const float* means,
        const float* raw_opacities,
        size_t num_splats,
        const BackgroundShCamera& camera,
        const float* coeffs,
        int degree,
        const SkyResidualGrid* residual,
        const float* raw_render_chw,
        FloatImageView corr_render_chw,
        PhotoCHW photo_chw,
        const float* seal_depth,
        const uint8_t* fg_bwd_mask,
        const float* valid_mask,
        const float* rendered_alpha,
        const float* rendered_depth,
        const float* cam_center, // Device pointer to 3 floats (world-space camera center)
        const float up_axis[3],
        uint32_t* vis_cnt,
        uint32_t* sky_cnt,
        uint32_t* fg_cnt,
        cudaStream_t stream = nullptr, FloatImageView corrected_sky = {},
        const float* log_scales = nullptr,
        const float* rotations = nullptr);

    // Suppresses SfM splats whose multi-view free-space evidence decisively outweighs verified
    // surface support (vis_cnt >= min_vis && sky_cnt >= min_sky_hits && sky_cnt >= min_sky_to_fg_ratio * fg_cnt).
    void launch_suppress_sfm_sky_redundant(
        float* raw_opacities,
        const uint32_t* vis_cnt,
        const uint32_t* sky_cnt,
        const uint32_t* fg_cnt,
        size_t num_splats,
        int min_vis,
        int min_sky_hits,
        int min_sky_to_fg_ratio,
        uint32_t* out_killed_count,
        cudaStream_t stream = nullptr,
        const bool* frozen_mask = nullptr,
        size_t frozen_n = 0);

} // namespace lfs::training::kernels
