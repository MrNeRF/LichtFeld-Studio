/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// One fused unscented-transform projection kernel per camera model. Every
// model inlines its whole projection several times (sigma points, rolling
// shutter, mip Jacobian), so each instantiation is a large PTX module of its
// own; the camera model is uniform across a launch, and keeping the models
// in separate translation units lets PTX-only builds JIT them in parallel.

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <new>
#include <type_traits>

#include "Cameras.cuh"
#include "Common.h"
#include "Footprint3DGS.cuh"
#include "Utils.cuh"

namespace gsplat_lfs {

    // PINHOLE splits on whether any distortion coefficients are bound; ORTHO is not
    // supported by this kernel and keeps its historical no-op projection.
    enum class UtCamera {
        PerfectPinhole,
        OpenCVPinhole,
        OpenCVFisheye,
        Equirectangular,
        ThinPrismFisheye,
        Unsupported,
    };

    struct ProjectionUTLaunch {
        Workspace& workspace;
        const float* means;     // [N, 3]
        const float* quats;     // [N, 4]
        const float* scales;    // [N, 3]
        const float* opacities; // [N] optional
        const float* viewmats0; // [C, 4, 4]
        const float* viewmats1; // [C, 4, 4] optional for rolling shutter
        const float* Ks;        // [C, 3, 3]
        uint32_t N;
        uint32_t C;
        uint32_t image_width;
        uint32_t image_height;
        float eps2d;
        float near_plane;
        float far_plane;
        float radius_clip;
        UnscentedTransformParameters ut_params;
        ShutterType rs_type;
        const float* radial_coeffs;     // [C, 6] or [C, 4] optional
        const float* tangential_coeffs; // [C, 2] optional
        const float* thin_prism_coeffs; // [C, 2] optional
        int32_t* radii;                 // [C, N, 2]
        float* means2d;                 // [C, N, 2]
        float* depths;                  // [C, N]
        float* conics;                  // [C, N, 3]
        float* compensations;           // [C, N] optional
        float* dilations;               // [C, N] optional
        cudaStream_t stream;
    };

    // Defined in ProjectionUT3DGSFused.cu (pinhole), ProjectionUT3DGSFusedFisheye.cu and
    // ProjectionUT3DGSFusedEquirect.cu.
    void launch_projection_ut_pinhole(const ProjectionUTLaunch& launch, bool distorted);
    void launch_projection_ut_fisheye(const ProjectionUTLaunch& launch, bool thin_prism);
    void launch_projection_ut_equirect(const ProjectionUTLaunch& launch);

#ifdef GSPLAT_DEFINE_PROJECTION_UT_KERNEL

    namespace cg = cooperative_groups;

    // Exact closed-form camera-space area Jacobian |det(d(px,py)/d(world_perp))| in double precision
    // for global-shutter mip dilation. Eliminates world-translation cancellation, finite-difference
    // truncation near lens folds/poles, and FP32 determinant cancellation near rational singularities.
    template <class CameraModel>
    inline __device__ double view_plane_area_jacobian_camera_space(
        CameraModel const& camera_model, const glm::fvec3& mean_c) {
        const double X = static_cast<double>(mean_c.x);
        const double Y = static_cast<double>(mean_c.y);
        const double Z = static_cast<double>(mean_c.z);
        const double dist = hypot(hypot(X, Y), Z);
        if (!(dist > 1e-12) || !isfinite(dist))
            return 0.0;

        if constexpr (std::is_same_v<CameraModel, PerfectPinholeCameraModel>) {
            if (!(Z > 0.0))
                return 0.0;
            const double fx = fabs(static_cast<double>(camera_model.parameters.focal_length[0]));
            const double fy = fabs(static_cast<double>(camera_model.parameters.focal_length[1]));
            return (fx / Z) * (fy / Z) * (dist / Z);
        } else if constexpr (std::is_same_v<CameraModel, OpenCVPinholeCameraModel<>>) {
            if (!(Z > 0.0))
                return 0.0;
            const double inv_z = 1.0 / Z;
            const double u = X * inv_z;
            const double v = Y * inv_z;
            const double r2 = u * u + v * v;
            const double r4 = r2 * r2;
            const double r6 = r4 * r2;
            const auto& k = camera_model.parameters.radial_coeffs;
            const auto& p = camera_model.parameters.tangential_coeffs;
            const auto& s = camera_model.parameters.thin_prism_coeffs;
            const double k0 = static_cast<double>(k[0]);
            const double k1 = static_cast<double>(k[1]);
            const double k2 = static_cast<double>(k[2]);
            const double k3 = static_cast<double>(k[3]);
            const double k4 = static_cast<double>(k[4]);
            const double k5 = static_cast<double>(k[5]);
            const double num = 1.0 + k0 * r2 + k1 * r4 + k2 * r6;
            const double den = 1.0 + k3 * r2 + k4 * r4 + k5 * r6;
            if (!(fabs(den) > 0.0) || !isfinite(den))
                return 0.0;
            const double icD = num / den;
            if (!(icD > 0.0) || !isfinite(icD))
                return 0.0;
            const double dnum = k0 + 2.0 * k1 * r2 + 3.0 * k2 * r4;
            const double dden = k3 + 2.0 * k4 * r2 + 3.0 * k5 * r4;
            const double dicD = (dnum * den - num * dden) / (den * den);
            const double p0d = static_cast<double>(p[0]);
            const double p1d = static_cast<double>(p[1]);
            const double sx_r = static_cast<double>(s[0]) + 2.0 * static_cast<double>(s[1]) * r2;
            const double sy_r = static_cast<double>(s[2]) + 2.0 * static_cast<double>(s[3]) * r2;
            const double e00 = 2.0 * p0d * v + 6.0 * p1d * u + 2.0 * u * sx_r;
            const double e01 = 2.0 * p0d * u + 2.0 * p1d * v + 2.0 * v * sx_r;
            const double e10 = 2.0 * p0d * u + 2.0 * p1d * v + 2.0 * u * sy_r;
            const double e11 = 6.0 * p0d * v + 2.0 * p1d * u + 2.0 * v * sy_r;
            // Factored det(M_rad + E) avoids squaring dicD near rational singularities.
            const double det_q =
                icD * (icD + 2.0 * r2 * dicD) +
                icD * (e00 + e11) +
                2.0 * dicD * (v * v * e00 + u * u * e11 - u * v * (e01 + e10)) +
                (e00 * e11 - e01 * e10);
            if (!isfinite(det_q) || !(fabs(det_q) > 0.0))
                return 0.0;
            const double fx = fabs(static_cast<double>(camera_model.parameters.focal_length[0]));
            const double fy = fabs(static_cast<double>(camera_model.parameters.focal_length[1]));
            return (fx * inv_z) * (fy * inv_z) * (dist * inv_z) * fabs(det_q);
        } else if constexpr (std::is_same_v<CameraModel, OpenCVFisheyeCameraModel<>> ||
                             std::is_same_v<CameraModel, ThinPrismFisheyeCameraModel<>>) {
            const double r_xy = hypot(X, Y);
            if (Z <= 0.0 && r_xy == 0.0)
                return 0.0;
            const double theta = atan2(r_xy, Z);
            if (!(theta < camera_model.lens_max_angle_d))
                return 0.0;
            const double t2 = theta * theta;
            const auto& k = camera_model.parameters.radial_coeffs;
            const double k1 = static_cast<double>(k[0]);
            const double k2 = static_cast<double>(k[1]);
            const double k3 = static_cast<double>(k[2]);
            const double k4 = static_cast<double>(k[3]);
            const double s = 1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)));
            const double df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * (9.0 * k4))));
            if (!(s > 0.0) || !(df > 0.0) || !isfinite(s) || !isfinite(df))
                return 0.0;
            const double theta_over_sin =
                theta < 1e-4 ? (1.0 + t2 / 6.0) : (r_xy > 0.0 ? (theta / (r_xy / dist)) : 0.0);
            if (!(theta_over_sin > 0.0) || !isfinite(theta_over_sin))
                return 0.0;
            double det_q = s * df;
            if constexpr (std::is_same_v<CameraModel, ThinPrismFisheyeCameraModel<>>) {
                const double c = 2.0 * k1 + t2 * (4.0 * k2 + t2 * (6.0 * k3 + t2 * (8.0 * k4)));
                const double scale_t = theta < 1e-4 ? (theta_over_sin / dist) : (theta / r_xy);
                const double tx = scale_t * X;
                const double ty = scale_t * Y;
                const auto& tp = camera_model.parameters.thin_prism_coeffs;
                const double p1 = static_cast<double>(tp[0]);
                const double p2 = static_cast<double>(tp[1]);
                const double sx1 = static_cast<double>(tp[2]);
                const double sy1 = static_cast<double>(tp[3]);
                const double e00 = 2.0 * p1 * ty + (6.0 * p2 + 2.0 * sx1) * tx;
                const double e01 = 2.0 * p1 * tx + (2.0 * p2 + 2.0 * sx1) * ty;
                const double e10 = (2.0 * p1 + 2.0 * sy1) * tx + 2.0 * p2 * ty;
                const double e11 = (6.0 * p1 + 2.0 * sy1) * ty + 2.0 * p2 * tx;
                det_q = s * df +
                        s * (e00 + e11) +
                        c * (ty * ty * e00 + tx * tx * e11 - tx * ty * (e01 + e10)) +
                        (e00 * e11 - e01 * e10);
                if (!isfinite(det_q) || !(fabs(det_q) > 0.0))
                    return 0.0;
            }
            const double fx = fabs(static_cast<double>(camera_model.parameters.focal_length[0]));
            const double fy = fabs(static_cast<double>(camera_model.parameters.focal_length[1]));
            return (fx / dist) * (fy / dist) * theta_over_sin * fabs(det_q);
        } else if constexpr (std::is_same_v<CameraModel, EquirectangularCameraModel>) {
            const double r_xz = hypot(X, Z);
            if (!(r_xz > 0.0))
                return 0.0;
            constexpr double kTwoPiSq = 2.0 * 3.14159265358979323846 * 3.14159265358979323846;
            const double fw = static_cast<double>(camera_model.parameters.resolution[0]);
            const double fh = static_cast<double>(camera_model.parameters.resolution[1]);
            return (fw * fh) / (kTwoPiSq * dist * r_xz);
        } else {
            return 0.0;
        }
    }

    // Pixels per world unit along two directions perpendicular to the view ray through the splat centre, from the
    // camera model's own projection: forward differences with a step of 1e-3 of the distance. Zero if a point fails.
    template <class CameraModel>
    inline __device__ glm::fmat2 view_plane_jacobian(
        CameraModel const& camera_model, RollingShutterParameters const& rs_params, const float margin,
        const glm::fvec3& mean, const glm::fvec3& mean_c, const glm::fquat& world_to_camera) {
        const float dist = glm::length(mean_c);
        if (!(dist > 1e-12f) || !isfinite(dist))
            return glm::fmat2(0.f);
        const glm::fvec3 dir = mean_c / dist;
        const glm::fvec3 u_c = glm::normalize(glm::cross(dir, fabsf(dir.x) < 0.9f ? glm::fvec3(1.f, 0.f, 0.f) : glm::fvec3(0.f, 1.f, 0.f)));
        const glm::fquat camera_to_world = glm::inverse(world_to_camera);
        const float h = 1e-3f * dist;
        auto project = [&](const glm::fvec3& point) {
            return camera_model.template world_point_to_image_point_shutter_pose<>(point, rs_params, margin);
        };
        const auto p0 = project(mean);
        const auto pu = project(mean + h * glm::rotate(camera_to_world, u_c));
        const auto pv = project(mean + h * glm::rotate(camera_to_world, glm::cross(dir, u_c)));
        if (!p0.valid_flag || !pu.valid_flag || !pv.valid_flag)
            return glm::fmat2(0.f);
        glm::fvec2 du = pu.imagePoint - p0.imagePoint;
        glm::fvec2 dv = pv.imagePoint - p0.imagePoint;
        if constexpr (std::is_same_v<CameraModel, EquirectangularCameraModel>) {
            const float fw = static_cast<float>(camera_model.parameters.resolution[0]);
            if (fw > 0.0f) {
                du.x -= fw * roundf(du.x / fw);
                dv.x -= fw * roundf(dv.x / fw);
            }
        }
        return glm::fmat2(du / h, dv / h);
    }

    // sqrt(N(s) / N(s')): N is the determinant of the splat's covariance marginalised perpendicular to the view
    // direction d (splat frame), so the factor keeps the splat's integrated contribution when every squared scale
    // grows by sigma2. Evaluated in normalized double precision via FTZ-proof bit decoding so tiny scales never
    // flush N to zero under --use_fast_math.
    inline __device__ float mip_compensation_rot(
        const vec3 scale, const mat3& R_splat, const vec3 view_dir, const double sigma2) {
        const vec3 d = glm::transpose(R_splat) * view_dir;
        const double dx2 = static_cast<double>(d.x) * static_cast<double>(d.x);
        const double dy2 = static_cast<double>(d.y) * static_cast<double>(d.y);
        const double dz2 = static_cast<double>(d.z) * static_cast<double>(d.z);
        const double sx = decode_exact_f64(__float_as_uint(scale.x));
        const double sy = decode_exact_f64(__float_as_uint(scale.y));
        const double sz = decode_exact_f64(__float_as_uint(scale.z));
        const double ax = sx * sx;
        const double ay = sy * sy;
        const double az = sz * sz;
        const double s2 = fmax(0.0, sigma2);
        const double m = fmax(fmax(ax, ay), fmax(az, s2));
        if (!(m > 0.0) || !isfinite(m))
            return 1.0f;
        const double inv_m = 1.0 / m;
        const double an_x = ax * inv_m, an_y = ay * inv_m, an_z = az * inv_m;
        const double s2n = s2 * inv_m;
        const double bn_x = an_x + s2n, bn_y = an_y + s2n, bn_z = an_z + s2n;
        const double n = dx2 * an_y * an_z + dy2 * an_x * an_z + dz2 * an_x * an_y;
        const double n_dilated = dx2 * bn_y * bn_z + dy2 * bn_x * bn_z + dz2 * bn_x * bn_y;
        return (n_dilated > 0.0 && isfinite(n_dilated))
                   ? static_cast<float>(sqrt(fmax(0.0, n / n_dilated)))
                   : 1.0f;
    }

    inline __device__ float mip_compensation(const vec3 scale, const vec4 quat, const vec3 view_dir, const double sigma2) {
        return mip_compensation_rot(scale, quat_to_rotmat(quat), view_dir, sigma2);
    }

    // One row of the FP64 matrix (row + tail) times v, rounded to FP32. Error-free products and sums keep the
    // result within one ulp of the FP64 product, so depth order and bounds do not depend on FP32 cancellation.
    // The _rn intrinsics are never contracted or reassociated.
    inline __device__ float dot3_compensated(const glm::fvec3& row, const glm::fvec3& tail, const glm::fvec3& v) {
        const float p0 = __fmul_rn(row.x, v.x);
        const float p1 = __fmul_rn(row.y, v.y);
        const float p2 = __fmul_rn(row.z, v.z);
        const float e0 = __fmaf_rn(row.x, v.x, -p0);
        const float e1 = __fmaf_rn(row.y, v.y, -p1);
        const float e2 = __fmaf_rn(row.z, v.z, -p2);
        const auto two_sum_error = [](const float a, const float b, const float sum) {
            const float b_part = __fsub_rn(sum, a);
            return __fadd_rn(__fsub_rn(a, __fsub_rn(sum, b_part)), __fsub_rn(b, b_part));
        };
        const float s01 = __fadd_rn(p0, p1);
        const float s = __fadd_rn(s01, p2);
        const float sum_error = two_sum_error(p0, p1, s01) + two_sum_error(s01, p2, s);
        return __fadd_rn(s, (e0 + e1 + e2) + sum_error + glm::dot(tail, v));
    }

    inline __device__ glm::fvec3 rotate_compensated(
        const glm::fmat3& R, const glm::fmat3& R_tail, const glm::fvec3& v) {
        const auto row = [&](const int r) {
            return dot3_compensated(glm::fvec3(R[0][r], R[1][r], R[2][r]),
                                    glm::fvec3(R_tail[0][r], R_tail[1][r], R_tail[2][r]), v);
        };
        return glm::fvec3(row(0), row(1), row(2));
    }

    struct UnsupportedCameraModel {};

    template <UtCamera CAMERA>
    struct UtCameraModel {
        using type = UnsupportedCameraModel;
    };
    template <>
    struct UtCameraModel<UtCamera::PerfectPinhole> {
        using type = PerfectPinholeCameraModel;
    };
    template <>
    struct UtCameraModel<UtCamera::OpenCVPinhole> {
        using type = OpenCVPinholeCameraModel<>;
    };
    template <>
    struct UtCameraModel<UtCamera::OpenCVFisheye> {
        using type = OpenCVFisheyeCameraModel<>;
    };
    template <>
    struct UtCameraModel<UtCamera::Equirectangular> {
        using type = EquirectangularCameraModel;
    };
    template <>
    struct UtCameraModel<UtCamera::ThinPrismFisheye> {
        using type = ThinPrismFisheyeCameraModel<>;
    };

    // Camera model of camera cid. The fisheye constructors search for the first radial fold in double
    // precision, so they are far too expensive to run once per Gaussian.
    template <UtCamera CAMERA>
    inline __device__ typename UtCameraModel<CAMERA>::type make_ut_camera_model(
        const uint32_t cid,
        const uint32_t image_width,
        const uint32_t image_height,
        const ShutterType rs_type,
        const vec2& focal_length,
        const vec2& principal_point,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs) {
        using CameraModel = typename UtCameraModel<CAMERA>::type;
        if constexpr (CAMERA == UtCamera::Unsupported) {
            return CameraModel{};
        } else if constexpr (CAMERA == UtCamera::Equirectangular) {
            // For equirectangular cameras in tile mode, the K matrix encodes tile information:
            //   K[0][0] (focal_length.x) = full_image_width
            //   K[1][1] (focal_length.y) = full_image_height
            //   K[0][2] (principal_point.x) = tile_x_offset
            //   K[1][2] (principal_point.y) = tile_y_offset
            // This avoids changing all function interfaces for a camera-specific fix.
            // For non-tiled rendering, full_image_width/height == image_width/height and offsets are 0.
            [[maybe_unused]] const uint32_t full_image_width = static_cast<uint32_t>(focal_length.x);
            [[maybe_unused]] const uint32_t full_image_height = static_cast<uint32_t>(focal_length.y);
            assert(full_image_width >= image_width && "full_image_width must be >= image_width");
            assert(full_image_height >= image_height && "full_image_height must be >= image_height");
            typename CameraModel::Parameters cm_params = {};
            cm_params.resolution = {full_image_width, full_image_height};
            cm_params.shutter_type = rs_type;
            return CameraModel(cm_params);
        } else {
            typename CameraModel::Parameters cm_params = {};
            cm_params.resolution = {image_width, image_height};
            cm_params.shutter_type = rs_type;
            cm_params.principal_point = {principal_point.x, principal_point.y};
            cm_params.focal_length = {focal_length.x, focal_length.y};
            if constexpr (CAMERA == UtCamera::OpenCVPinhole) {
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 6>(radial_coeffs + cid * 6);
                }
                if (tangential_coeffs != nullptr) {
                    cm_params.tangential_coeffs = make_array<float, 2>(tangential_coeffs + cid * 2);
                }
                if (thin_prism_coeffs != nullptr) {
                    cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                }
            } else if constexpr (CAMERA == UtCamera::OpenCVFisheye || CAMERA == UtCamera::ThinPrismFisheye) {
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                }
                if constexpr (CAMERA == UtCamera::ThinPrismFisheye) {
                    if (thin_prism_coeffs != nullptr) {
                        cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                    }
                }
            }
            return CameraModel(cm_params);
        }
    }

    // Everything the global-shutter projection needs from a camera, independent of the Gaussian.
    // Built once per camera by prepare_global_shutter_camera_kernel into ~360 B scratch so the
    // per-Gaussian kernel never runs the FP64 fisheye fold solver or visible-max-angle bisection.
    template <class CameraModel>
    struct GlobalShutterCamera {
        glm::fmat3 R_inv;
        glm::dmat3 R_w2c_d;
        glm::fmat3 R_w2c;
        glm::fmat3 R_w2c_tail; // R_w2c_d - R_w2c, for rotate_compensated
        glm::fvec3 cam_o;
        vec2 focal_length;
        vec2 principal_point;
        float reach2;
        float theta_vis_max;
        CameraModel model;
    };

    template <UtCamera CAMERA>
    inline __device__ GlobalShutterCamera<typename UtCameraModel<CAMERA>::type> make_global_shutter_camera(
        const uint32_t cid,
        const float* viewmats,
        const float* Ks,
        const uint32_t image_width,
        const uint32_t image_height,
        const ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs) {
        const vec2 focal_length = {Ks[cid * 9 + 0], Ks[cid * 9 + 4]};
        const vec2 principal_point = {Ks[cid * 9 + 2], Ks[cid * 9 + 5]};

        // Use the exact pose evaluation and world-space ray origin (-R_inv * t) of the rasterizer so
        // global-shutter poses and large world translations agree identically with (ray_o - xyz)
        // before rotation.
        const auto rs_params = RollingShutterParameters(viewmats + cid * 16, nullptr);
        const auto shutter_pose = interpolate_shutter_pose(0.0f, rs_params);
        const glm::fmat3 R_inv = glm::mat3_cast(glm::inverse(shutter_pose.q));
        const glm::fvec3 cam_o = -R_inv * shutter_pose.t;
        const glm::dmat3 R_inv_d(R_inv);
        const double det_R = glm::determinant(R_inv_d);
        const glm::dmat3 R_w2c_d = fabs(det_R) > 1e-6 ? glm::inverse(R_inv_d) : glm::transpose(R_inv_d);
        const glm::fmat3 R_w2c(R_w2c_d);
        const glm::fmat3 R_w2c_tail(R_w2c_d - glm::dmat3(R_w2c));
        auto model = make_ut_camera_model<CAMERA>(
            cid, image_width, image_height, rs_type, focal_length, principal_point,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        float reach2 = 0.0f;
        float theta_vis_max = 0.0f;
        if constexpr (CAMERA == UtCamera::OpenCVFisheye || CAMERA == UtCamera::ThinPrismFisheye) {
            const glm::fvec2 corner(
                fmaxf(principal_point.x, static_cast<float>(image_width) - principal_point.x) /
                    fabsf(focal_length.x),
                fmaxf(principal_point.y, static_cast<float>(image_height) - principal_point.y) /
                    fabsf(focal_length.y));
            const float r_corner = numerically_stable_norm2(corner.x, corner.y);
            reach2 = 1.1f * glm::dot(corner, corner);
            theta_vis_max = detail::fisheye_visible_max_angle(model, r_corner);
        }
        return {
            R_inv, R_w2c_d, R_w2c, R_w2c_tail, cam_o, focal_length, principal_point,
            reach2, theta_vis_max, model};
    }

    template <UtCamera CAMERA>
    __global__ void prepare_global_shutter_camera_kernel(
        const uint32_t C,
        const float* __restrict__ viewmats,
        const float* __restrict__ Ks,
        const uint32_t image_width,
        const uint32_t image_height,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        GlobalShutterCamera<typename UtCameraModel<CAMERA>::type>* __restrict__ out_cameras) {
        const uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
        if (cid >= C) {
            return;
        }
        using GlobalCamera = GlobalShutterCamera<typename UtCameraModel<CAMERA>::type>;
        new (&out_cameras[cid]) GlobalCamera(make_global_shutter_camera<CAMERA>(
            cid, viewmats, Ks, image_width, image_height, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs));
    }

    // kMipFilter = false drops the FP64 mip filter from the kernel; the caller must pass dilations_out = nullptr.
    template <UtCamera CAMERA, bool kGlobalShutter, bool kMipFilter, typename scalar_t>
    __global__ void projection_ut_3dgs_fused_kernel(
        const uint32_t C,
        const uint32_t N,
        const scalar_t* __restrict__ means,     // [N, 3]
        const scalar_t* __restrict__ quats,     // [N, 4]
        const scalar_t* __restrict__ scales,    // [N, 3]
        const scalar_t* __restrict__ opacities, // [N] optional
        const scalar_t* __restrict__ viewmats0, // [C, 4, 4]
        const scalar_t* __restrict__ viewmats1, // [C, 4, 4] optional for rolling shutter
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const uint32_t image_width,
        const uint32_t image_height,
        const float eps2d,
        const float near_plane,
        const float far_plane,
        const float radius_clip,
        // uncented transform
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,     // [C, 6] or [C, 4] optional
        const scalar_t* __restrict__ tangential_coeffs, // [C, 2] optional
        const scalar_t* __restrict__ thin_prism_coeffs, // [C, 2] optional
        // precomputed global-shutter cameras [C] (used only when kGlobalShutter)
        const GlobalShutterCamera<typename UtCameraModel<CAMERA>::type>* __restrict__ prepared_cameras,
        // outputs
        int32_t* __restrict__ radii,          // [C, N, 2]
        scalar_t* __restrict__ means2d,       // [C, N, 2]
        scalar_t* __restrict__ depths,        // [C, N]
        scalar_t* __restrict__ conics,        // [C, N, 3]
        scalar_t* __restrict__ compensations, // [C, N] optional
        scalar_t* __restrict__ dilations_out  // [C, N] optional: mip filter on, world variance added to s^2
    ) {
        scalar_t* __restrict__ const dilations = kMipFilter ? dilations_out : nullptr;
        // parallelize over C * N.
        const uint32_t n_elements = C * N;
        const uint32_t idx = cg::this_grid().thread_rank();
        if (idx >= n_elements) {
            return;
        }
        const uint32_t cid = C == 1u ? 0u : idx / N; // camera id
        const uint32_t gid = idx - cid * N;          // gaussian id

        const glm::fvec3 mean = glm::make_vec3(means + gid * 3);
        if (!isfinite(mean.x) || !isfinite(mean.y) || !isfinite(mean.z)) {
            radii[idx * 2] = 0;
            radii[idx * 2 + 1] = 0;
            return;
        }

        constexpr bool pinhole = CAMERA == UtCamera::PerfectPinhole || CAMERA == UtCamera::OpenCVPinhole;

        // projection: exact 3D tangent-cone footprint bounds for global shutter;
        // rolling shutter retains the unscented transform.
        if constexpr (kGlobalShutter) {
            using GlobalCamera = GlobalShutterCamera<typename UtCameraModel<CAMERA>::type>;
            static_assert(std::is_trivially_destructible_v<GlobalCamera> && alignof(GlobalCamera) <= 16);
            const GlobalCamera& camera = prepared_cameras[cid];

            // 1. Cheap depth cull before touching opacities, scales, quats, or mip Jacobian.
            vec3 mean_c;
            if constexpr (CAMERA == UtCamera::PerfectPinhole)
                mean_c = rotate_compensated(camera.R_w2c, camera.R_w2c_tail, mean - camera.cam_o);
            else
                mean_c = glm::fvec3(camera.R_w2c_d * glm::dvec3(mean - camera.cam_o));
            const float depth = pinhole ? mean_c.z : glm::length(mean_c);
            if (!isfinite(mean_c.x) || !isfinite(mean_c.y) || !isfinite(mean_c.z) ||
                !(depth >= near_plane && depth <= far_plane)) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }
            if constexpr (CAMERA == UtCamera::Unsupported) {
                assert(false);
                return;
            }

            // 2. Cheap raw-opacity cull before loading scales/quats or evaluating mip (compensation <= 1).
            const float raw_opacity = opacities != nullptr ? activated_opacity(opacities[gid]) : 1.0f;
            if (!(raw_opacity >= ALPHA_THRESHOLD) || !isfinite(raw_opacity)) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }

            // 3. Load scales & quats only for depth- and raw-opacity-surviving Gaussians; build R_splat once.
            const glm::fvec3 scale_raw = glm::make_vec3(scales + gid * 3);
            const glm::fvec3 scale = glm::fvec3(
                expf(scale_raw.x), expf(scale_raw.y), expf(scale_raw.z));
            const glm::fvec4 quat_raw(
                quats[gid * 4 + 0],
                quats[gid * 4 + 1],
                quats[gid * 4 + 2],
                quats[gid * 4 + 3]); // w,x,y,z quaternion
            vec4 quat_unit;
            if (!isfinite(scale.x) || !isfinite(scale.y) || !isfinite(scale.z) ||
                !normalize_quat_safe(quat_raw, quat_unit)) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }
            const glm::fmat3 R_splat = quat_to_rotmat_unit(quat_unit);

            float sigma2 = 0.f;
            float compensation = 1.f;
            auto compute_mip = [&](auto const& camera_model) {
                if (dilations == nullptr)
                    return;
                const vec3 view_dir = camera.R_inv * glm::normalize(mean_c);
                double sigma2_d = 0.0;
                const double det_J = view_plane_area_jacobian_camera_space(camera_model, mean_c);
                if (det_J > 0.0 && isfinite(det_J)) {
                    const double variance = static_cast<double>(eps2d) / det_J;
                    if (isfinite(variance) && variance >= 0.0) {
                        sigma2_d = variance;
                        sigma2 = static_cast<float>(variance);
                    }
                }
                compensation = mip_compensation_rot(scale, R_splat, view_dir, sigma2_d);
            };

            auto run_exact = [&](auto const& camera_model, auto&& compute_bounds) {
                compute_mip(camera_model);
                if (compensations != nullptr) {
                    compensations[idx] = compensation;
                }
                if (dilations != nullptr) {
                    dilations[idx] = sigma2;
                }
                float opacity = raw_opacity;
                if (dilations != nullptr)
                    opacity *= compensation;
                if (!(opacity >= ALPHA_THRESHOLD) || !isfinite(opacity)) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }
                const float r2 = 2.0f * logf(opacity / ALPHA_THRESHOLD) * 1.002f + 1e-4f;
                const glm::fvec3 eff_scale = (dilations != nullptr) ? dilated_scale(scale, sigma2) : scale;
                if (!(eff_scale.x > 0.0f && eff_scale.y > 0.0f && eff_scale.z > 0.0f) ||
                    !isfinite(eff_scale.x) || !isfinite(eff_scale.y) || !isfinite(eff_scale.z)) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }
                const glm::fmat3 R_c = camera.R_w2c * R_splat;
                const FootprintDisc disc = compute_footprint_disc(mean_c, R_c, eff_scale, r2);
                if (!disc.valid) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }

                glm::fvec4 aabb;
                glm::fvec3 slab;
                if (!compute_bounds(disc, aabb, slab)) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }

                // Pixel (j, i) is sampled at (j + 0.5, i + 0.5).
                if (!(aabb.z >= 0.5f && aabb.x <= static_cast<float>(image_width) - 0.5f &&
                      aabb.w >= 0.5f && aabb.y <= static_cast<float>(image_height) - 0.5f)) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }

                const float raw_rx = 0.5f * (aabb.z - aabb.x);
                const float raw_ry = 0.5f * (aabb.w - aabb.y);
                if (radius_clip > 0.0f && raw_rx <= radius_clip && raw_ry <= radius_clip) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }

                const float lo_x = fmaxf(0.0f, aabb.x);
                const float lo_y = fmaxf(0.0f, aabb.y);
                const float hi_x = fminf(static_cast<float>(image_width), aabb.z);
                const float hi_y = fminf(static_cast<float>(image_height), aabb.w);
                const float cx = 0.5f * (lo_x + hi_x);
                const float cy = 0.5f * (lo_y + hi_y);
                const int32_t rx = max(1, static_cast<int32_t>(ceilf(0.5f * (hi_x - lo_x))));
                const int32_t ry = max(1, static_cast<int32_t>(ceilf(0.5f * (hi_y - lo_y))));

                radii[idx * 2] = rx;
                radii[idx * 2 + 1] = ry;
                means2d[idx * 2] = cx;
                means2d[idx * 2 + 1] = cy;
                depths[idx] = depth;
                conics[idx * 3] = slab.x;
                conics[idx * 3 + 1] = slab.y;
                conics[idx * 3 + 2] = slab.z;
            };

            const auto& camera_model = camera.model;
            if constexpr (CAMERA == UtCamera::PerfectPinhole) {
                run_exact(camera_model, [&](const FootprintDisc& disc, glm::fvec4& aabb, glm::fvec3& slab) {
                    return footprint_bounds_perfect_pinhole(
                        disc, camera.focal_length, camera.principal_point, image_width, image_height, aabb, slab);
                });
            } else if constexpr (CAMERA == UtCamera::OpenCVPinhole) {
                run_exact(camera_model, [&](const FootprintDisc& disc, glm::fvec4& aabb, glm::fvec3& slab) {
                    return footprint_bounds_opencv_pinhole(disc, camera_model, image_width, image_height, aabb, slab);
                });
            } else if constexpr (CAMERA == UtCamera::OpenCVFisheye || CAMERA == UtCamera::ThinPrismFisheye) {
                run_exact(camera_model, [&](const FootprintDisc& disc, glm::fvec4& aabb, glm::fvec3& slab) {
                    return footprint_bounds_fisheye_precomp(
                        disc, camera_model, image_width, image_height, camera.reach2, camera.theta_vis_max,
                        aabb, slab);
                });
            } else if constexpr (CAMERA == UtCamera::Equirectangular) {
                const uint32_t full_image_width = static_cast<uint32_t>(camera.focal_length.x);
                const uint32_t full_image_height = static_cast<uint32_t>(camera.focal_length.y);
                run_exact(camera_model, [&](const FootprintDisc& disc, glm::fvec4& aabb, glm::fvec3& slab) {
                    return footprint_bounds_equirect(
                        disc, full_image_width, full_image_height, camera.principal_point.x, camera.principal_point.y,
                        image_width, image_height, aabb, slab);
                });
            }
        } else {
            const glm::fvec3 scale_raw = glm::make_vec3(scales + gid * 3);
            const glm::fvec3 scale = glm::fvec3(
                expf(scale_raw.x), expf(scale_raw.y), expf(scale_raw.z));
            const glm::fvec4 quat_raw(
                quats[gid * 4 + 0],
                quats[gid * 4 + 1],
                quats[gid * 4 + 2],
                quats[gid * 4 + 3]); // w,x,y,z quaternion
            vec4 quat_unit;
            if (!isfinite(scale.x) || !isfinite(scale.y) || !isfinite(scale.z) ||
                !normalize_quat_safe(quat_raw, quat_unit)) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }
            const glm::fquat quat{quat_unit[0], quat_unit[1], quat_unit[2], quat_unit[3]};

            // shift pointers to the current camera. note that glm is colume-major.
            const vec2 focal_length = {Ks[cid * 9 + 0], Ks[cid * 9 + 4]};
            const vec2 principal_point = {Ks[cid * 9 + 2], Ks[cid * 9 + 5]};

            // Create rolling shutter parameter
            auto rs_params = RollingShutterParameters(
                viewmats0 + cid * 16,
                viewmats1 == nullptr ? nullptr : viewmats1 + cid * 16);

            // Transform Gaussian center to camera space with the pose at the middle of the exposure.
            const auto shutter_pose = interpolate_shutter_pose(0.5f, rs_params);
            const glm::fmat3 R_inv = glm::mat3_cast(glm::inverse(shutter_pose.q));
            const glm::fvec3 cam_o = -R_inv * shutter_pose.t;
            const glm::dmat3 R_inv_d(R_inv);
            const double det_R = glm::determinant(R_inv_d);
            const glm::dmat3 R_w2c_d = fabs(det_R) > 1e-6 ? glm::inverse(R_inv_d) : glm::transpose(R_inv_d);
            const vec3 mean_c = glm::fvec3(R_w2c_d * glm::dvec3(mean - cam_o));
            const float depth = pinhole ? mean_c.z : glm::length(mean_c);
            if (!isfinite(mean_c.x) || !isfinite(mean_c.y) || !isfinite(mean_c.z) ||
                !(depth >= near_plane && depth <= far_plane)) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }
            if constexpr (CAMERA == UtCamera::Unsupported) {
                // should never reach here
                assert(false);
                return;
            }

            // projection using uncented transform (rolling shutter)
            ImageGaussianReturn image_gaussian_return{};
            glm::fmat2 J(0.f); // mip filter: pixels per world unit at the splat
            auto project = [&](auto const& camera_model) {
                if (dilations != nullptr)
                    J = view_plane_jacobian(camera_model, rs_params, 1e6f, mean, mean_c, shutter_pose.q);
                return world_gaussian_to_image_gaussian_unscented_transform_shutter_pose(
                    camera_model, rs_params, ut_params, mean, scale, quat);
            };
            if constexpr (CAMERA != UtCamera::Unsupported) {
                const auto camera_model = make_ut_camera_model<CAMERA>(
                    cid, image_width, image_height, rs_type, focal_length, principal_point,
                    radial_coeffs, tangential_coeffs, thin_prism_coeffs);
                image_gaussian_return = project(camera_model);
                if constexpr (CAMERA == UtCamera::Equirectangular) {
                    // Convert from full image coordinates to tile-local coordinates
                    image_gaussian_return.mean.x -= principal_point.x;
                    image_gaussian_return.mean.y -= principal_point.y;
                }
            }

            const glm::fvec2 mean2d = image_gaussian_return.mean;
            glm::fmat2 covar2d = image_gaussian_return.covariance;
            const bool valid_ut = image_gaussian_return.valid;
            if (!valid_ut) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }

            // Mip filter: eps2d px^2 in the image is the isotropic world variance sigma2 = eps2d / |det J| at the
            // splat. The ray kernels add it to every squared scale; the bounds take its largest image eigenvalue.
            float sigma2 = 0.f;
            float blur = eps2d;
            if (dilations != nullptr) {
                const float det_J = J[0][0] * J[1][1] - J[1][0] * J[0][1];
                const float variance = eps2d / fabsf(det_J);
                if (isfinite(variance)) {
                    const glm::fmat2 JJt = J * glm::transpose(J);
                    const float half_trace = 0.5f * (JJt[0][0] + JJt[1][1]);
                    sigma2 = variance;
                    blur = max(eps2d, variance * (half_trace + sqrtf(max(0.f, half_trace * half_trace - det_J * det_J))));
                }
            }

            float compensation;
            float det = add_blur(blur, covar2d, compensation);
            if (det <= 0.f) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }

            // compute the inverse of the 2d covariance
            mat2 covar2d_inv = glm::inverse(covar2d);

            if (dilations != nullptr) {
                const vec3 view_dir = glm::rotate(glm::inverse(shutter_pose.q), glm::normalize(mean_c));
                compensation = mip_compensation(scale, vec4(quat.w, quat.x, quat.y, quat.z), view_dir, sigma2);
            }

            float extend = 3.33f;
            if (opacities != nullptr) {
                float opacity = activated_opacity(opacities[gid]);
                if (dilations != nullptr)
                    opacity *= compensation;
                if (opacity < ALPHA_THRESHOLD) {
                    radii[idx * 2] = 0;
                    radii[idx * 2 + 1] = 0;
                    return;
                }
                // Compute opacity-aware bounding box.
                // https://arxiv.org/pdf/2402.00525 Section B.2
                extend = min(extend, sqrt(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
            }

            // compute tight rectangular bounding box (non differentiable)
            // https://arxiv.org/pdf/2402.00525
            float b = 0.5f * (covar2d[0][0] + covar2d[1][1]);
            float tmp = sqrtf(max(0.01f, b * b - det));
            float v1 = b + tmp; // larger eigenvalue
            float r1 = extend * sqrtf(v1);
            float radius_x = ceilf(min(extend * sqrtf(covar2d[0][0]), r1));
            float radius_y = ceilf(min(extend * sqrtf(covar2d[1][1]), r1));

            if (radius_x <= radius_clip && radius_y <= radius_clip) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }

            // mask out gaussians outside the image region
            if (mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= image_width ||
                mean2d.y + radius_y <= 0 || mean2d.y - radius_y >= image_height) {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
                return;
            }

            // write to outputs
            radii[idx * 2] = (int32_t)radius_x;
            radii[idx * 2 + 1] = (int32_t)radius_y;
            means2d[idx * 2] = mean2d.x;
            means2d[idx * 2 + 1] = mean2d.y;
            depths[idx] = depth;
            conics[idx * 3] = covar2d_inv[0][0];
            conics[idx * 3 + 1] = covar2d_inv[0][1];
            conics[idx * 3 + 2] = covar2d_inv[1][1];
            if (compensations != nullptr) {
                compensations[idx] = compensation;
            }
            if (dilations != nullptr) {
                dilations[idx] = sigma2;
            }
        }
    }

    template <UtCamera CAMERA, bool kGlobalShutter, bool kMipFilter = true>
    void launch_projection_ut_shutter(
        const ProjectionUTLaunch& a,
        const dim3 grid,
        const dim3 threads,
        const GlobalShutterCamera<typename UtCameraModel<CAMERA>::type>* prepared_cameras) {
        projection_ut_3dgs_fused_kernel<CAMERA, kGlobalShutter, kMipFilter, float><<<grid, threads, 0, a.stream>>>(
            a.C, a.N, a.means, a.quats, a.scales, a.opacities, a.viewmats0, a.viewmats1, a.Ks, a.image_width,
            a.image_height, a.eps2d, a.near_plane, a.far_plane, a.radius_clip, a.ut_params, a.rs_type,
            a.radial_coeffs, a.tangential_coeffs, a.thin_prism_coeffs, prepared_cameras, a.radii, a.means2d,
            a.depths, a.conics, a.compensations, a.dilations);
        LFS_CUDA_LAUNCH_CHECK(a.stream, "gsplat.projection_ut_3dgs_fused");
    }

    template <UtCamera CAMERA>
    void launch_projection_ut_camera(const ProjectionUTLaunch& a) {
        const int64_t n_elements = a.C * a.N;
        if (n_elements == 0) {
            // skip the kernel launch if there are no elements
            return;
        }
        const dim3 threads(256);
        const dim3 grid((n_elements + threads.x - 1) / threads.x);
        const bool global_shutter = (a.rs_type == ShutterType::GLOBAL && a.viewmats1 == nullptr);
        if (global_shutter) {
            using GlobalCamera = GlobalShutterCamera<typename UtCameraModel<CAMERA>::type>;
            const size_t cam_bytes = checked_bytes(
                static_cast<size_t>(a.C), sizeof(GlobalCamera), "gsplat projection camera scratch");
            auto* const prepared =
                static_cast<GlobalCamera*>(ensure_gsplat_ray_workspace(a.workspace, cam_bytes, a.stream));
            const uint32_t prep_threads = a.C < 32u ? a.C : 32u;
            const uint32_t prep_blocks = (a.C + prep_threads - 1u) / prep_threads;
            prepare_global_shutter_camera_kernel<CAMERA><<<prep_blocks, prep_threads, 0, a.stream>>>(
                a.C, a.viewmats0, a.Ks, a.image_width, a.image_height, a.rs_type,
                a.radial_coeffs, a.tangential_coeffs, a.thin_prism_coeffs, prepared);
            LFS_CUDA_LAUNCH_CHECK(a.stream, "gsplat.prepare_global_shutter_camera");
            if constexpr (CAMERA == UtCamera::PerfectPinhole) {
                if (a.dilations == nullptr) {
                    launch_projection_ut_shutter<CAMERA, true, false>(a, grid, threads, prepared);
                    return;
                }
            }
            launch_projection_ut_shutter<CAMERA, true>(a, grid, threads, prepared);
        } else {
            launch_projection_ut_shutter<CAMERA, false>(a, grid, threads, nullptr);
        }
    }

#endif // GSPLAT_DEFINE_PROJECTION_UT_KERNEL

} // namespace gsplat_lfs
