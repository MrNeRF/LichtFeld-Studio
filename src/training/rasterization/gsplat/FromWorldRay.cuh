#pragma once

#include "Cameras.cuh"
#include "Common.h"
#include "GeometryFeatures.h"
#include "Rasterization.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace gsplat_lfs {

    // Rays closer to the optical axis than this return the axis itself; the
    // camera models' min_2d_norm default.
    constexpr float kMin2dNorm = 1e-6f;

    // Global-shutter camera pose and focal terms, filled once per CTA. Trivial, so it can
    // live in __shared__ memory; a multiple of 16 bytes, so dynamic shared memory that
    // follows it stays float4-aligned.
    struct alignas(16) GlobalShutterPose {
        float r_inv[9]; // column-major camera-to-world rotation
        float cam_o[3];
        float focal[2];
        float center[2];

        inline __device__ vec3 origin() const {
            return vec3(cam_o[0], cam_o[1], cam_o[2]);
        }

        inline __device__ vec3 to_world(const vec3& camera_ray) const {
            const mat3 R_inv(
                r_inv[0], r_inv[1], r_inv[2],
                r_inv[3], r_inv[4], r_inv[5],
                r_inv[6], r_inv[7], r_inv[8]);
            return R_inv * camera_ray;
        }
    };
    static_assert(sizeof(GlobalShutterPose) == 64);

    // Same quaternion round trip as ShutterPose::camera_ray_to_world_ray.
    inline __device__ void init_global_shutter_pose(
        GlobalShutterPose& pose,
        const float* viewmat,
        const float* K) {
        const ShutterPose sp =
            interpolate_shutter_pose(0.f, RollingShutterParameters(viewmat, nullptr));
        const mat3 R_inv = glm::mat3_cast(glm::inverse(sp.q));
        const vec3 origin = -R_inv * sp.t;
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r)
                pose.r_inv[c * 3 + r] = R_inv[c][r];
            pose.cam_o[c] = origin[c];
        }
        pose.focal[0] = K[0];
        pose.focal[1] = K[4];
        pose.center[0] = K[2];
        pose.center[1] = K[5];
    }

    inline __device__ CameraRay perfect_pinhole_camera_ray(
        const GlobalShutterPose& pose,
        const float px,
        const float py) {
        PerfectPinholeCameraModel::Parameters cm_params = {};
        cm_params.shutter_type = ShutterType::GLOBAL;
        cm_params.principal_point = {pose.center[0], pose.center[1]};
        cm_params.focal_length = {pose.focal[0], pose.focal[1]};
        return PerfectPinholeCameraModel(cm_params).image_point_to_camera_ray(vec2(px, py));
    }

    // Everything about a global-shutter camera that does not depend on the pixel. Filled by one
    // thread per CTA into __shared__ memory; trivial for the same reason as GlobalShutterPose.
    struct CameraUnprojPrecomp {
        GlobalShutterPose pose;
        double fx, fy, cx, cy;
        double k1, k2, k3, k4;
        double p1, p2, sx1, sy1;
        double lens_max_angle_d;
        double max_angle_d;
        double ma;           // min(max_angle_d, pi)
        double max_norm_d;   // radial distance at ma
        double init_slope_d; // ma / max_norm_d
        double max_reach_d;  // no |q| < ma projects farther than this
        double r_cert_disk;  // the lens map is one-to-one and unfolded on |q| <= r_cert_disk
        float radial[6];
        float tangential[2];
        float thin_prism[4];
        uint32_t image_width;
        uint32_t image_height;
        CameraModelType model;
        bool has_radial;
        bool has_tangential;
        bool has_thin_prism;
        bool has_prism;
    };

    // Lower bound of p(t) = 1 + c1*t + c2*t^2 + c3*t^3 + c4*t^4 over 0 <= ta <= t <= tb, from the
    // exact expansion p(tm + u) = p0 + p1*u + q2*u^2 + q3*u^3 + c4*u^4 around the midpoint tm: the
    // quadratic part is minimised exactly, the two highest terms are bounded by their magnitude.
    inline __device__ double fisheye_even_poly_lower_bound(
        const double c1, const double c2, const double c3, const double c4,
        const double ta, const double tb) {
        const double tm = 0.5 * (ta + tb);
        const double ht = 0.5 * (tb - ta);
        const double p0 = 1.0 + tm * (c1 + tm * (c2 + tm * (c3 + tm * c4)));
        const double p1 = c1 + tm * (2.0 * c2 + tm * (3.0 * c3 + tm * (4.0 * c4)));
        const double q2 = c2 + tm * (3.0 * c3 + tm * (6.0 * c4));
        const double q3 = c3 + tm * (4.0 * c4);
        const double ht2 = ht * ht;

        double quad_min = -fabs(p1) * ht + q2 * ht2;
        if (q2 > 0.0) {
            const double u = fmin(fmax(-p1 / (2.0 * q2), -ht), ht);
            quad_min = p1 * u + q2 * u * u;
        }
        const double tail_min = -fabs(q3) * ht2 * ht + (c4 < 0.0 ? c4 * ht2 * ht2 : 0.0);
        // Rounding scales with the sum of the absolute terms, not with p0, which may cancel.
        const double magnitude =
            1.0 + tb * (fabs(c1) + tb * (fabs(c2) + tb * (fabs(c3) + tb * fabs(c4))));
        return p0 + quad_min + tail_min - 1e-12 * magnitude;
    }

    // Largest radius R <= ma for which the thin-prism lens map is provably unfolded on |q| <= R.
    // The radial Jacobian is symmetric with eigenvalues s(r^2) and d(r*s)/dr; the prism Jacobian is
    // linear in q with norm at most m_prism * |q|. While the smaller eigenvalue exceeds that norm,
    // v^T J v > 0 for every v, so det(J) > 0 and tr(J) > 0, and because the disk is convex the map
    // is one-to-one on it.
    inline __device__ double thin_prism_certified_radius(
        const double k1, const double k2, const double k3, const double k4,
        const double m_prism, const double ma) {
        constexpr int kIntervals = 32;
        double radius = 0.0;
        for (int i = 0; i < kIntervals; ++i) {
            const double a = ma * (static_cast<double>(i) / kIntervals);
            const double b = ma * (static_cast<double>(i + 1) / kIntervals);
            const double s_lo = fisheye_even_poly_lower_bound(k1, k2, k3, k4, a * a, b * b);
            const double df_lo = fisheye_even_poly_lower_bound(
                3.0 * k1, 5.0 * k2, 7.0 * k3, 9.0 * k4, a * a, b * b);
            if (!(fmin(s_lo, df_lo) > m_prism * b + 1e-5))
                break;
            radius = b;
        }
        return radius;
    }

    // viewmat and the coefficient pointers address one camera.
    inline __device__ void init_camera_unproj_precomp(
        CameraUnprojPrecomp& pc,
        const CameraModelType model,
        const uint32_t image_width,
        const uint32_t image_height,
        const float* viewmat,
        const float* K,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs) {
        init_global_shutter_pose(pc.pose, viewmat, K);
        pc.model = model;
        pc.image_width = image_width;
        pc.image_height = image_height;
        pc.has_radial = radial_coeffs != nullptr;
        pc.has_tangential = tangential_coeffs != nullptr;
        pc.has_thin_prism = thin_prism_coeffs != nullptr;
        // Pinhole cameras carry six radial coefficients, fisheye cameras four.
        const int radial_count = model == CameraModelType::PINHOLE ? 6 : 4;
        for (int i = 0; i < 6; ++i)
            pc.radial[i] = (pc.has_radial && i < radial_count) ? radial_coeffs[i] : 0.f;
        for (int i = 0; i < 2; ++i)
            pc.tangential[i] = pc.has_tangential ? tangential_coeffs[i] : 0.f;
        for (int i = 0; i < 4; ++i)
            pc.thin_prism[i] = pc.has_thin_prism ? thin_prism_coeffs[i] : 0.f;

        pc.has_prism = false;
        pc.max_norm_d = 0.0;
        pc.r_cert_disk = 0.0;
        if (model != CameraModelType::FISHEYE && model != CameraModelType::THIN_PRISM_FISHEYE)
            return;

        pc.fx = static_cast<double>(pc.pose.focal[0]);
        pc.fy = static_cast<double>(pc.pose.focal[1]);
        pc.cx = static_cast<double>(pc.pose.center[0]);
        pc.cy = static_cast<double>(pc.pose.center[1]);
        pc.k1 = static_cast<double>(pc.radial[0]);
        pc.k2 = static_cast<double>(pc.radial[1]);
        pc.k3 = static_cast<double>(pc.radial[2]);
        pc.k4 = static_cast<double>(pc.radial[3]);
        const bool thin_prism_model = model == CameraModelType::THIN_PRISM_FISHEYE;
        pc.p1 = thin_prism_model ? static_cast<double>(pc.thin_prism[0]) : 0.0;
        pc.p2 = thin_prism_model ? static_cast<double>(pc.thin_prism[1]) : 0.0;
        pc.sx1 = thin_prism_model ? static_cast<double>(pc.thin_prism[2]) : 0.0;
        pc.sy1 = thin_prism_model ? static_cast<double>(pc.thin_prism[3]) : 0.0;

        // Both fisheye models derive their angle limits from the same formula.
        {
            OpenCVFisheyeCameraModel<>::Parameters cm_params = {};
            cm_params.resolution = {image_width, image_height};
            cm_params.shutter_type = ShutterType::GLOBAL;
            cm_params.principal_point = {pc.pose.center[0], pc.pose.center[1]};
            cm_params.focal_length = {pc.pose.focal[0], pc.pose.focal[1]};
            cm_params.radial_coeffs = make_array<float, 4>(pc.radial);
            const OpenCVFisheyeCameraModel<> camera_model(cm_params);
            pc.lens_max_angle_d = camera_model.lens_max_angle_d;
            pc.max_angle_d = camera_model.max_angle_d;
        }
        constexpr double kPiD = 3.14159265358979323846;
        pc.ma = fmin(pc.max_angle_d, kPiD);
        pc.max_norm_d = eval_fisheye_odd_d(pc.k1, pc.k2, pc.k3, pc.k4, pc.ma);
        pc.init_slope_d = (pc.max_norm_d > 0.0) ? (pc.ma / pc.max_norm_d) : 1.0;
        pc.max_reach_d = pc.max_norm_d;
        pc.has_prism = pc.p1 != 0.0 || pc.p2 != 0.0 || pc.sx1 != 0.0 || pc.sy1 != 0.0;
        if (!pc.has_prism || !(pc.max_norm_d > 0.0) || !isfinite(pc.max_norm_d))
            return;

        const double ap1 = fabs(pc.p1), ap2 = fabs(pc.p2);
        const double asx = fabs(pc.sx1), asy = fabs(pc.sy1);
        const double prism_reach = hypot(ap1 + 3.0 * ap2 + asx, 3.0 * ap1 + ap2 + asy) * pc.ma * pc.ma;
        // The relative term covers rounding for lenses whose reach is far above one.
        pc.max_reach_d = (pc.max_norm_d + prism_reach) * (1.0 + 1e-12) + 1e-9;

        const double hx00 = 6.0 * pc.p2 + 2.0 * pc.sx1;
        const double hx11 = 2.0 * pc.p2 + 2.0 * pc.sx1;
        const double hy00 = 2.0 * pc.p1 + 2.0 * pc.sy1;
        const double hy11 = 6.0 * pc.p1 + 2.0 * pc.sy1;
        const double m_prism = sqrt(hx00 * hx00 + 8.0 * pc.p1 * pc.p1 + hx11 * hx11 +
                                    hy00 * hy00 + 8.0 * pc.p2 * pc.p2 + hy11 * hy11);
        pc.r_cert_disk = thin_prism_certified_radius(pc.k1, pc.k2, pc.k3, pc.k4, m_prism, pc.ma);
    }

    inline __device__ CameraRay rejected_camera_ray() {
        return {vec3(0.f, 0.f, 1.f), false};
    }

    // Camera rays are cached as octahedral unit vectors, whose coordinates stay within [-1, 1]. A
    // first coordinate with every exponent bit set marks a pixel without a ray. All tests are on
    // the bits: fast math may assume NaN and infinity away.
    constexpr uint32_t kFloatExponentBits = 0x7f800000u;
    constexpr uint32_t kOctInvalidBits = 0x7fc00000u;     // the pixel has no ray
    constexpr uint32_t kOctUncertifiedBits = 0x7f800000u; // the fallback kernel still has to solve it

    inline __device__ bool has_float_exponent_bits_set(const float v) {
        return (__float_as_uint(v) & kFloatExponentBits) == kFloatExponentBits;
    }

    inline __device__ float2 encode_camera_ray_oct(const CameraRay& ray) {
        const float invalid = __uint_as_float(kOctInvalidBits);
        const float x = ray.ray_dir.x, y = ray.ray_dir.y, z = ray.ray_dir.z;
        const float l1 = fabsf(x) + fabsf(y) + fabsf(z);
        if (!ray.valid_flag || !(l1 > 0.f) || has_float_exponent_bits_set(l1))
            return make_float2(invalid, invalid);
        const float ox = x / l1;
        const float oy = y / l1;
        if (z < 0.f) {
            return make_float2((1.f - fabsf(oy)) * (ox >= 0.f ? 1.f : -1.f),
                               (1.f - fabsf(ox)) * (oy >= 0.f ? 1.f : -1.f));
        }
        return make_float2(ox, oy);
    }

    inline __device__ CameraRay decode_camera_ray_oct(const float2 oct) {
        if (has_float_exponent_bits_set(oct.x))
            return rejected_camera_ray();
        float x = oct.x;
        float y = oct.y;
        const float z = 1.f - fabsf(x) - fabsf(y);
        if (z < 0.f) {
            x += x >= 0.f ? z : -z;
            y += y >= 0.f ? z : -z;
        }
        const float inv_len = rsqrtf(x * x + y * y + z * z);
        return {vec3(x * inv_len, y * inv_len, z * inv_len), true};
    }

    // FP32 Newton estimate of the angle whose radial distance is y. A starting guess only.
    inline __device__ float fisheye_radial_inverse_guess(const CameraUnprojPrecomp& pc, const double y) {
        const float k1 = pc.radial[0], k2 = pc.radial[1], k3 = pc.radial[2], k4 = pc.radial[3];
        const float ma = static_cast<float>(pc.ma);
        const float yf = static_cast<float>(y);
        float x = fminf(fmaxf(static_cast<float>(pc.init_slope_d * y), 0.f), ma);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x2 = x * x;
            const float f = x * (1.f + x2 * (k1 + x2 * (k2 + x2 * (k3 + x2 * k4)))) - yf;
            const float df = 1.f + x2 * (3.f * k1 + x2 * (5.f * k2 + x2 * (7.f * k3 + x2 * (9.f * k4))));
            const float step = df > 1e-6f ? f / df : 0.f;
            x = fminf(fmaxf(x - step, 0.f), ma);
        }
        return x;
    }

    // sin and cos of a bounded angle. The library versions carry an argument reduction for huge
    // angles that costs the calling kernel stack memory; sincospi has none.
    inline __device__ void bounded_sincos(const double angle, double& sine, double& cosine) {
        constexpr double kInvPi = 0.31830988618379067154;
        sincospi(angle * kInvPi, &sine, &cosine);
    }

    // Unit ray at angle theta from the axis, towards (x, y) of length norm.
    inline __device__ CameraRay fisheye_camera_ray(
        const double x, const double y, const double norm, const double theta) {
        if (!(norm >= static_cast<double>(kMin2dNorm)))
            return {vec3(0.f, 0.f, 1.f), true};
        double sine, cosine;
        bounded_sincos(theta, sine, cosine);
        const double scale_factor = sine / norm;
        return {vec3(static_cast<float>(scale_factor * x),
                     static_cast<float>(scale_factor * y),
                     static_cast<float>(cosine)),
                true};
    }

    // The unproject_*_fast functions solve a pixel with Newton steps and verify the result. They set
    // certified to false, and return no usable ray, where only the model's own solver can decide.

    // OpenCVFisheyeCameraModel::image_point_to_camera_ray without its per-pixel setup. The radial
    // map is monotonic on [0, ma], so any angle there that reproduces the distance is the root.
    inline __device__ CameraRay unproject_opencv_fisheye_fast(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py,
        bool& certified) {
        certified = true;
        const double ud = (static_cast<double>(px) - pc.cx) / pc.fx;
        const double vd = (static_cast<double>(py) - pc.cy) / pc.fy;
        if (!isfinite(ud) || !isfinite(vd))
            return rejected_camera_ray();
        const double delta_d = hypot(ud, vd);
        if (!(pc.max_norm_d > 0.0) || !isfinite(pc.max_norm_d) || !(delta_d < pc.max_norm_d))
            return rejected_camera_ray();
        if (delta_d == 0.0)
            return {vec3(0.f, 0.f, 1.f), true};

        double theta_d = static_cast<double>(fisheye_radial_inverse_guess(pc, delta_d));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const double f = eval_fisheye_odd_d(pc.k1, pc.k2, pc.k3, pc.k4, theta_d) - delta_d;
            const double df = eval_fisheye_even_deriv_d(pc.k1, pc.k2, pc.k3, pc.k4, theta_d);
            theta_d -= f / df;
        }
        const double residual =
            fabs(eval_fisheye_odd_d(pc.k1, pc.k2, pc.k3, pc.k4, theta_d) - delta_d);
        const double slope = eval_fisheye_even_deriv_d(pc.k1, pc.k2, pc.k3, pc.k4, theta_d);
        // The slope term bounds the angle error, which a small residual alone does not near the fold.
        certified = theta_d >= 0.0 && theta_d < pc.ma && isfinite(theta_d) &&
                    residual <= 1e-13 * fmax(1.0, delta_d) &&
                    residual <= 1e-12 * fmax(1.0, theta_d) * slope;
        if (!certified)
            return rejected_camera_ray();
        return fisheye_camera_ray(ud, vd, delta_d, theta_d);
    }

    inline __device__ CameraRay unproject_opencv_fisheye_precomp(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py) {
        bool certified;
        const CameraRay ray = unproject_opencv_fisheye_fast(pc, px, py, certified);
        if (certified)
            return ray;
        const double ud = (static_cast<double>(px) - pc.cx) / pc.fx;
        const double vd = (static_cast<double>(py) - pc.cy) / pc.fy;
        const double delta_d = hypot(ud, vd);
        bool converged = false;
        const double theta_d = eval_fisheye_radial_inverse_bracketed_d(
            pc.k1, pc.k2, pc.k3, pc.k4, pc.ma, pc.init_slope_d, delta_d, converged);
        if (!(theta_d >= 0.0) || !(theta_d < pc.ma) || !converged)
            return rejected_camera_ray();
        return fisheye_camera_ray(ud, vd, delta_d, theta_d);
    }

    // Direct Newton solve for thin-prism roots inside the certified disk, where the root is unique
    // and unfolded. The lens must have a prism term.
    inline __device__ CameraRay unproject_thin_prism_fisheye_fast(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py,
        bool& certified) {
        certified = true;
        const double ud = (static_cast<double>(px) - pc.cx) / pc.fx;
        const double vd = (static_cast<double>(py) - pc.cy) / pc.fy;
        if (!isfinite(ud) || !isfinite(vd) || !(pc.max_norm_d > 0.0) || !isfinite(pc.max_norm_d))
            return rejected_camera_ray();
        const double uv_norm = hypot(ud, vd);
        if (uv_norm > pc.max_reach_d)
            return rejected_camera_ray();

        if (pc.r_cert_disk > 0.0) {
            double x = 0.0;
            double y = 0.0;
            {
                const float k1 = pc.radial[0], k2 = pc.radial[1], k3 = pc.radial[2], k4 = pc.radial[3];
                const float p1 = pc.thin_prism[0], p2 = pc.thin_prism[1];
                const float sx1 = pc.thin_prism[2], sy1 = pc.thin_prism[3];
                const float uf = static_cast<float>(ud);
                const float vf = static_cast<float>(vd);
                const float theta = fisheye_radial_inverse_guess(pc, uv_norm);
                const float ratio = uv_norm > 0.0 ? theta / static_cast<float>(uv_norm) : 0.f;
                float qx = uf * ratio;
                float qy = vf * ratio;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float r2 = qx * qx + qy * qy;
                    const float s = 1.f + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
                    const float c = 2.f * k1 + r2 * (4.f * k2 + r2 * (6.f * k3 + r2 * (8.f * k4)));
                    const float ex = qx * s + 2.f * p1 * qx * qy + p2 * (r2 + 2.f * qx * qx) + sx1 * r2 - uf;
                    const float ey = qy * s + p1 * (r2 + 2.f * qy * qy) + 2.f * p2 * qx * qy + sy1 * r2 - vf;
                    const float j00 = s + c * qx * qx + 2.f * p1 * qy + (6.f * p2 + 2.f * sx1) * qx;
                    const float j01 = c * qx * qy + 2.f * p1 * qx + (2.f * p2 + 2.f * sx1) * qy;
                    const float j10 = c * qx * qy + (2.f * p1 + 2.f * sy1) * qx + 2.f * p2 * qy;
                    const float j11 = s + c * qy * qy + (6.f * p1 + 2.f * sy1) * qy + 2.f * p2 * qx;
                    const float det = j00 * j11 - j01 * j10;
                    const float inv_det = det > 1e-8f ? 1.f / det : 0.f;
                    qx -= (j11 * ex - j01 * ey) * inv_det;
                    qy -= (j00 * ey - j10 * ex) * inv_det;
                }
                x = static_cast<double>(qx);
                y = static_cast<double>(qy);
            }

            double ex = 0.0, ey = 0.0, dx = 0.0, dy = 0.0;
            // Residual and Newton step at (x, y); false where the map is folded or not finite.
            auto newton_step = [&]() -> bool {
                const double r2 = x * x + y * y;
                const double s = 1.0 + r2 * (pc.k1 + r2 * (pc.k2 + r2 * (pc.k3 + r2 * pc.k4)));
                const double c =
                    2.0 * pc.k1 + r2 * (4.0 * pc.k2 + r2 * (6.0 * pc.k3 + r2 * (8.0 * pc.k4)));
                ex = x * s + 2.0 * pc.p1 * x * y + pc.p2 * (r2 + 2.0 * x * x) + pc.sx1 * r2 - ud;
                ey = y * s + pc.p1 * (r2 + 2.0 * y * y) + 2.0 * pc.p2 * x * y + pc.sy1 * r2 - vd;
                const double j00 = s + c * x * x + 2.0 * pc.p1 * y + (6.0 * pc.p2 + 2.0 * pc.sx1) * x;
                const double j01 = c * x * y + 2.0 * pc.p1 * x + (2.0 * pc.p2 + 2.0 * pc.sx1) * y;
                const double j10 = c * x * y + (2.0 * pc.p1 + 2.0 * pc.sy1) * x + 2.0 * pc.p2 * y;
                const double j11 = s + c * y * y + (6.0 * pc.p1 + 2.0 * pc.sy1) * y + 2.0 * pc.p2 * x;
                const double det = j00 * j11 - j01 * j10;
                if (!(det > 0.0) || !((j00 + j11) > 0.0) || !isfinite(det))
                    return false;
                const double inv_det = 1.0 / det;
                dx = (j11 * ex - j01 * ey) * inv_det;
                dy = (j00 * ey - j10 * ex) * inv_det;
                return true;
            };
            bool verified = true;
            for (int i = 0; i < 2 && verified; ++i) {
                verified = newton_step();
                if (verified) {
                    x -= dx;
                    y -= dy;
                }
            }
            if (verified && newton_step()) {
                const double r = hypot(x, y);
                // The step bounds the distance to the root; the margin to ma matches the strict
                // containment the full solver certifies.
                if (isfinite(r) && r < pc.r_cert_disk && r + 1e-9 < pc.ma &&
                    hypot(ex, ey) <= 1e-13 * fmax(1.0, uv_norm) &&
                    hypot(dx, dy) <= 1e-12 * fmax(1.0, r)) {
                    return fisheye_camera_ray(x, y, r, r);
                }
            }
        }
        certified = false;
        return rejected_camera_ray();
    }

    // ThinPrismFisheyeCameraModel::image_point_to_camera_ray. Pixels the fast solve cannot certify,
    // including every pixel near a fold, take the model's own solver.
    inline __device__ CameraRay unproject_thin_prism_fisheye_precomp(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py) {
        bool certified;
        const CameraRay ray = unproject_thin_prism_fisheye_fast(pc, px, py, certified);
        if (certified)
            return ray;
        using Model = ThinPrismFisheyeCameraModel<>;
        Model::Parameters cm_params = {};
        cm_params.resolution = {pc.image_width, pc.image_height};
        cm_params.shutter_type = ShutterType::GLOBAL;
        cm_params.principal_point = {pc.pose.center[0], pc.pose.center[1]};
        cm_params.focal_length = {pc.pose.focal[0], pc.pose.focal[1]};
        cm_params.radial_coeffs = make_array<float, 4>(pc.radial);
        cm_params.thin_prism_coeffs = make_array<float, 4>(pc.thin_prism);
        return Model::image_point_to_camera_ray_precomp(
            vec2(px, py), cm_params, pc.max_angle_d, kMin2dNorm);
    }

    inline __device__ bool is_perfect_pinhole(const CameraUnprojPrecomp& pc) {
        return pc.model == CameraModelType::PINHOLE &&
               !pc.has_radial && !pc.has_tangential && !pc.has_thin_prism;
    }

    inline __device__ bool is_fisheye(const CameraUnprojPrecomp& pc) {
        return pc.model == CameraModelType::FISHEYE || pc.model == CameraModelType::THIN_PRISM_FISHEYE;
    }

    // EquirectangularCameraModel::image_point_to_camera_ray with bounded_sincos.
    inline __device__ CameraRay equirectangular_camera_ray(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py) {
        // K holds the full panorama size and the offset of the rendered region.
        const float full_width = static_cast<float>(static_cast<uint32_t>(pc.pose.focal[0]));
        const float full_height = static_cast<float>(static_cast<uint32_t>(pc.pose.focal[1]));
        const double azimuth = 2.0 * PI * ((px + pc.pose.center[0]) / full_width - 0.5);
        const double elevation = PI * ((py + pc.pose.center[1]) / full_height - 0.5);
        double sin_az, cos_az, sin_el, cos_el;
        bounded_sincos(azimuth, sin_az, cos_az);
        bounded_sincos(elevation, sin_el, cos_el);
        const vec3 ray(static_cast<float>(cos_el * sin_az),
                       static_cast<float>(sin_el),
                       static_cast<float>(cos_az * cos_el));
        return {ray / length(ray), true};
    }

    // camera_ray_precomp for the pixels that need no iterative model solver; certified is false for
    // the others. Must not instantiate those solvers: they cost a kernel its occupancy.
    inline __device__ CameraRay camera_ray_precomp_fast(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py,
        bool& certified) {
        certified = true;
        if (is_perfect_pinhole(pc))
            return perfect_pinhole_camera_ray(pc.pose, px, py);
        if (is_fisheye(pc)) {
            return pc.has_prism ? unproject_thin_prism_fisheye_fast(pc, px, py, certified)
                                : unproject_opencv_fisheye_fast(pc, px, py, certified);
        }
        if (pc.model == CameraModelType::EQUIRECTANGULAR)
            return equirectangular_camera_ray(pc, px, py);
        certified = false;
        return rejected_camera_ray();
    }

    inline __device__ CameraRay camera_ray_precomp(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py) {
        if (is_perfect_pinhole(pc))
            return perfect_pinhole_camera_ray(pc.pose, px, py);
        if (pc.model == CameraModelType::PINHOLE) {
            OpenCVPinholeCameraModel<>::Parameters cm_params = {};
            cm_params.resolution = {pc.image_width, pc.image_height};
            cm_params.shutter_type = ShutterType::GLOBAL;
            cm_params.principal_point = {pc.pose.center[0], pc.pose.center[1]};
            cm_params.focal_length = {pc.pose.focal[0], pc.pose.focal[1]};
            cm_params.radial_coeffs = make_array<float, 6>(pc.radial);
            cm_params.tangential_coeffs = make_array<float, 2>(pc.tangential);
            cm_params.thin_prism_coeffs = make_array<float, 4>(pc.thin_prism);
            return OpenCVPinholeCameraModel<>(cm_params).image_point_to_camera_ray(vec2(px, py));
        }
        if (is_fisheye(pc)) {
            return pc.has_prism ? unproject_thin_prism_fisheye_precomp(pc, px, py)
                                : unproject_opencv_fisheye_precomp(pc, px, py);
        }
        if (pc.model == CameraModelType::EQUIRECTANGULAR)
            return equirectangular_camera_ray(pc, px, py);
        assert(false);
        return rejected_camera_ray();
    }

    // Global-shutter world ray. Matches from_world_pixel_ray_generic for the same camera.
    inline __device__ WorldRay world_ray_precomp(
        const CameraUnprojPrecomp& pc,
        const float px,
        const float py) {
        const CameraRay camera_ray = camera_ray_precomp(pc, px, py);
        if (!camera_ray.valid_flag)
            return {vec3(0.f), vec3(0.f), false};
        return {pc.pose.origin(), pc.pose.to_world(camera_ray.ray_dir), true};
    }

    // Per-pixel setup for every camera and shutter. Only the rolling-shutter ray prepass may
    // instantiate it: inlining it into a raster kernel costs that kernel its occupancy.
    inline __device__ WorldRay from_world_pixel_ray_generic(
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const uint32_t image_width,
        const uint32_t image_height,
        const float px,
        const float py,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        const uint32_t cid,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs) {
        auto rs_params = RollingShutterParameters(
            viewmats0 + cid * 16,
            viewmats1 == nullptr ? nullptr : viewmats1 + cid * 16);
        const vec2 focal_length = {Ks[cid * 9 + 0], Ks[cid * 9 + 4]};
        const vec2 principal_point = {Ks[cid * 9 + 2], Ks[cid * 9 + 5]};

        WorldRay ray;
        if (camera_model_type == CameraModelType::PINHOLE) {
            if (radial_coeffs == nullptr && tangential_coeffs == nullptr && thin_prism_coeffs == nullptr) {
                PerfectPinholeCameraModel::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = rs_type;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                PerfectPinholeCameraModel camera_model(cm_params);
                ray = camera_model.image_point_to_world_ray_shutter_pose(vec2(px, py), rs_params);
            } else {
                OpenCVPinholeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = rs_type;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 6>(radial_coeffs + cid * 6);
                }
                if (tangential_coeffs != nullptr) {
                    cm_params.tangential_coeffs = make_array<float, 2>(tangential_coeffs + cid * 2);
                }
                if (thin_prism_coeffs != nullptr) {
                    cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                }
                OpenCVPinholeCameraModel camera_model(cm_params);
                ray = camera_model.image_point_to_world_ray_shutter_pose(vec2(px, py), rs_params);
            }
        } else if (camera_model_type == CameraModelType::FISHEYE) {
            OpenCVFisheyeCameraModel<>::Parameters cm_params = {};
            cm_params.resolution = {image_width, image_height};
            cm_params.shutter_type = rs_type;
            cm_params.principal_point = {principal_point.x, principal_point.y};
            cm_params.focal_length = {focal_length.x, focal_length.y};
            if (radial_coeffs != nullptr) {
                cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
            }
            OpenCVFisheyeCameraModel camera_model(cm_params);
            ray = camera_model.image_point_to_world_ray_shutter_pose(vec2(px, py), rs_params);
        } else if (camera_model_type == CameraModelType::EQUIRECTANGULAR) {
            const uint32_t full_image_width = static_cast<uint32_t>(focal_length.x);
            const uint32_t full_image_height = static_cast<uint32_t>(focal_length.y);
            const float tile_x_offset = principal_point.x;
            const float tile_y_offset = principal_point.y;

            EquirectangularCameraModel::Parameters cm_params = {};
            cm_params.resolution = {full_image_width, full_image_height};
            cm_params.shutter_type = rs_type;
            EquirectangularCameraModel camera_model(cm_params);

            const float px_full = px + tile_x_offset;
            const float py_full = py + tile_y_offset;
            ray = camera_model.image_point_to_world_ray_shutter_pose(vec2(px_full, py_full), rs_params);
        } else if (camera_model_type == CameraModelType::THIN_PRISM_FISHEYE) {
            ThinPrismFisheyeCameraModel<>::Parameters cm_params = {};
            cm_params.resolution = {image_width, image_height};
            cm_params.shutter_type = rs_type;
            cm_params.principal_point = {principal_point.x, principal_point.y};
            cm_params.focal_length = {focal_length.x, focal_length.y};
            if (radial_coeffs != nullptr) {
                cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
            }
            if (thin_prism_coeffs != nullptr) {
                cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
            }
            ThinPrismFisheyeCameraModel camera_model(cm_params);
            ray = camera_model.image_point_to_world_ray_shutter_pose(vec2(px, py), rs_params);
        } else {
            assert(false);
            ray = {vec3{}, vec3{}, false};
        }
        return ray;
    }

    // Block layout of one raster launch.
    struct RasterGrid {
        uint32_t tile_width;
        uint32_t tile_height;
        uint32_t block_tile_size;
        uint32_t block_width;

        explicit RasterGrid(const RasterView& v) {
            LFS_ASSERT_MSG(v.C == 1u, "gsplat from-world rasterization requires C == 1");
            LFS_ASSERT_MSG(v.tile_size > 0u && (v.tile_size <= 16u || (v.tile_size % 16u) == 0u),
                           "gsplat tile_size must be in 1..16 or a positive multiple of 16");
            LFS_ASSERT_MSG(static_cast<uint64_t>(v.image_width) * v.image_height <= static_cast<uint64_t>(INT32_MAX),
                           "gsplat image pixel count exceeds INT32_MAX");
            tile_width = (v.image_width + v.tile_size - 1u) / v.tile_size;
            tile_height = (v.image_height + v.tile_size - 1u) / v.tile_size;
            block_tile_size = v.tile_size >= 16u ? 16u : v.tile_size;
            block_width = (v.image_width + block_tile_size - 1u) / block_tile_size;
        }
    };

    // Pixel rows of one launch and the rays for them. ray_d is null when the kernel computes its own or reads rays_oct,
    // the cached camera rays of the whole image; ray_o is null whenever the whole image shares one origin.
    struct RowBand {
        uint32_t y_begin;
        uint32_t y_end;
        const float4* ray_d;
        const float4* ray_o;
        const float2* rays_oct = nullptr;
    };

    // Precomputes world rays in bands that fit the ray workspace and calls render(band) for each.
    template <typename Render>
    void for_each_ray_band(Workspace& saved, const RasterView& v, const RasterGrid& grid, const cudaStream_t stream,
                           Render&& render) {
        const bool per_pixel_origin = !v.global_shutter();
        const RayBandPlan plan =
            plan_ray_bands(v.image_width, v.image_height, grid.block_tile_size, per_pixel_origin);
        auto* const ray_d = static_cast<float4*>(ensure_gsplat_ray_workspace(saved, plan.bytes, stream));
        float4* const ray_o = per_pixel_origin ? ray_d + plan.pixels : nullptr;
        for (uint32_t y_begin = 0; y_begin < v.image_height; y_begin += plan.rows) {
            const uint32_t y_end = std::min(y_begin + plan.rows, v.image_height);
            if (!tile_range_touches_rows(v.tiles, grid.tile_width, v.tile_size, y_begin, y_end))
                continue;
            launch_precompute_world_rays_band(
                v.viewmats0, v.viewmats1, v.Ks, v.camera_model, v.rs_type, v.radial_coeffs, v.tangential_coeffs,
                v.thin_prism_coeffs, v.image_width, v.image_height, v.tile_size, y_begin, y_end, v.masks,
                ray_d, ray_o, stream, v.tiles);
            render(RowBand{y_begin, y_end, ray_d, ray_o});
        }
    }

    // Calls fn.operator()<CDIM>() for a supported channel count.
    template <typename Fn>
    void dispatch_channels(const uint32_t channels, Fn&& fn) {
        switch (channels) {
        case 1: return fn.template operator()<1>();
        case 3: return fn.template operator()<3>();
        case 4: return fn.template operator()<4>();
        case 8: return fn.template operator()<8>();
        default: throw std::invalid_argument("gsplat: unsupported channel count " + std::to_string(channels));
        }
    }

} // namespace gsplat_lfs
