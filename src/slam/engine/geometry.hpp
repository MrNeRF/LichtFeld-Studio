/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/camera_model.hpp"
#include "engine/imu.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace lfs::slam::engine {

    // Project a near-orthogonal 3x3 matrix back onto SO(3) (det = +1, R^T R = I to 1e-15).
    // Prevents exponential floating-point drift under repeated pose composition/inversion.
    [[nodiscard]] inline Eigen::Matrix3d orthonormalizeSO3(const Eigen::Matrix3d& R) {
        Eigen::Quaterniond q(R);
        const double n = q.norm();
        if (std::isfinite(n) && n > 1e-12) {
            q.coeffs() /= n;
            return q.toRotationMatrix();
        }
        return Eigen::Matrix3d::Identity();
    }

    // Rigid camera/rig pose T_cw mapping world points to rig/camera frame:
    //   p_cam = R * p_world + t
    struct SE3 {
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t = Eigen::Vector3d::Zero();

        [[nodiscard]] Eigen::Vector3d operator*(const Eigen::Vector3d& p) const { return R * p + t; }
        [[nodiscard]] SE3 operator*(const SE3& rhs) const {
            return {orthonormalizeSO3(R * rhs.R), R * rhs.t + t};
        }
        [[nodiscard]] SE3 inverse() const {
            const Eigen::Matrix3d Rt = R.transpose();
            return {Rt, -(Rt * t)};
        }
        [[nodiscard]] SE3 normalized() const { return {orthonormalizeSO3(R), t}; }
        [[nodiscard]] Eigen::Vector3d center() const { return -(R.transpose() * t); }
        [[nodiscard]] bool finite() const { return R.allFinite() && t.allFinite(); }
    };

    // Similarity transform mapping p -> s * R * p + t.
    struct Sim3 {
        double s = 1.0;
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t = Eigen::Vector3d::Zero();

        [[nodiscard]] Eigen::Vector3d operator*(const Eigen::Vector3d& p) const { return s * (R * p) + t; }
        [[nodiscard]] Sim3 operator*(const Sim3& rhs) const {
            return {s * rhs.s, orthonormalizeSO3(R * rhs.R), s * (R * rhs.t) + t};
        }
        [[nodiscard]] Sim3 inverse() const {
            const double inv_s = 1.0 / s;
            const Eigen::Matrix3d Rt = R.transpose();
            return {inv_s, Rt, -(inv_s * (Rt * t))};
        }
        [[nodiscard]] Sim3 normalized() const { return {s, orthonormalizeSO3(R), t}; }
        [[nodiscard]] bool finite() const { return std::isfinite(s) && s > 0.0 && R.allFinite() && t.allFinite(); }
    };

    [[nodiscard]] inline Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
        Eigen::Matrix3d m;
        m << 0.0, -v.z(), v.y(),
            v.z(), 0.0, -v.x(),
            -v.y(), v.x(), 0.0;
        return m;
    }

    [[nodiscard]] SE3 expSE3(const Eigen::Matrix<double, 6, 1>& xi);
    [[nodiscard]] Eigen::Matrix<double, 6, 1> logSE3(const SE3& T);
    [[nodiscard]] Sim3 expSim3(const Eigen::Matrix<double, 7, 1>& xi);
    [[nodiscard]] Eigen::Matrix<double, 7, 1> logSim3(const Sim3& S);

    // 5-point Essential Matrix minimal solver (Stewenius/Nister) on unit bearing vectors.
    // Returns up to 10 candidate Essential matrices E satisfying b2^T * E * b1 = 0.
    [[nodiscard]] std::vector<Eigen::Matrix3d> solveEssential5Point(
        const std::array<Eigen::Vector3d, 5>& b1,
        const std::array<Eigen::Vector3d, 5>& b2);

    // Decompose Essential matrix E into the 4 (R, t) candidate poses T_21.
    [[nodiscard]] std::array<SE3, 4> decomposeEssential(const Eigen::Matrix3d& E);

    // Compute normalized 4-point Homography H mapping x1 -> x2 (2D normalized rays)
    // and decompose into up to 4 (R, t) candidate poses T_21.
    [[nodiscard]] std::optional<Eigen::Matrix3d> solveHomography4Point(
        const std::array<Eigen::Vector2d, 4>& p1,
        const std::array<Eigen::Vector2d, 4>& p2);
    [[nodiscard]] std::vector<SE3> decomposeHomography(const Eigen::Matrix3d& H);

    // Lambda-Twist P3P minimal solver on unit bearing vectors y_i and 3D world points X_i.
    // Returns up to 4 candidate camera poses T_cw satisfying lambda_i * y_i = R * X_i + t.
    [[nodiscard]] std::vector<SE3> solveP3P(
        const std::array<Eigen::Vector3d, 3>& bearings,
        const std::array<Eigen::Vector3d, 3>& world_points);

    // Exact midpoint ray triangulation of two 3D rays (o1 + d1*t1, o2 + d2*t2) in world frame.
    // Returns triangulated point plus parallax cosine (dot(d1, d2)) if depths are positive.
    struct TriangulatedPoint {
        Eigen::Vector3d position = Eigen::Vector3d::Zero();
        double depth1 = 0.0;
        double depth2 = 0.0;
        double cos_parallax = 1.0;
        bool valid = false;
    };

    [[nodiscard]] TriangulatedPoint triangulateRays(
        const Eigen::Vector3d& origin1, const Eigen::Vector3d& dir1_unit,
        const Eigen::Vector3d& origin2, const Eigen::Vector3d& dir2_unit);

    // Exact physical rolling-shutter row-pose transformation preserving sensor lever arm T_sr during body rotation:
    //   p_s(t0 + dt) = R_sr * (exp(-dt * [omega_rig]_x) * ((R_rw * X_w + t_rw) - dt * v_rig)) + t_sr
    // Notice the lever arm c_s = -R_sr^T * t_sr rotates rigidly with the rig body rather than rotating
    // around the sensor's optical center.
    [[nodiscard]] inline Eigen::Vector3d transformPointRigRowPose(
        const SE3& T_rw_mid,
        const Eigen::Matrix3d& R_sr,
        const Eigen::Vector3d& t_sr,
        const Eigen::Vector3d& omega_rig,
        const Eigen::Vector3d& v_rig,
        const double dt,
        const Eigen::Vector3d& X_w) {
        const Eigen::Vector3d p_rig_mid = T_rw_mid * X_w;
        const Eigen::Vector3d p_rig_t = expSO3(-omega_rig * dt) * (p_rig_mid - dt * v_rig);
        return R_sr * p_rig_t + t_sr;
    }

    // Convenience: triangulate from two rig poses T1_cw, T2_cw and rig-frame ray origins/directions.
    [[nodiscard]] TriangulatedPoint triangulateRigObservations(
        const SE3& T1_cw, const Eigen::Vector3d& rig_origin1, const Eigen::Vector3d& rig_dir1,
        const SE3& T2_cw, const Eigen::Vector3d& rig_origin2, const Eigen::Vector3d& rig_dir2);

    // Closed-form Umeyama alignment: finds S minimizing sum || S * src[i] - dst[i] ||^2.
    [[nodiscard]] std::optional<Sim3> solveUmeyamaSim3(
        std::span<const Eigen::Vector3d> src,
        std::span<const Eigen::Vector3d> dst,
        bool fix_scale = false);

    // RANSAC P3P over correspondences (world_point, sensor_index, rig_ray_dir, pixel).
    struct PnpObservation {
        Eigen::Vector3d world = Eigen::Vector3d::Zero();
        Eigen::Vector3d rig_dir = Eigen::Vector3d::Zero();
        Eigen::Vector2d pixel = Eigen::Vector2d::Zero();
        unsigned sensor = 0;
        int obs_index = -1;
    };

    struct PnpRansacResult {
        bool success = false;
        SE3 pose_cw;
        std::vector<uint8_t> inliers;
        size_t inlier_count = 0;
    };

    [[nodiscard]] PnpRansacResult solvePnpRansac(
        const CameraModel& camera,
        std::span<const PnpObservation> observations,
        double reprojection_threshold_px = 4.0,
        int max_iterations = 250,
        uint64_t seed = 0x503350ULL);

    // RANSAC Sim(3) / SE(3) loop-closure verification with bidirectional pixel reprojection scoring.
    struct Sim3Observation {
        Eigen::Vector3d point_a = Eigen::Vector3d::Zero(); // world coords in KF A's current map
        Eigen::Vector3d point_b = Eigen::Vector3d::Zero(); // world coords in KF B's current map
        Eigen::Vector2d pixel_a = Eigen::Vector2d::Zero();
        Eigen::Vector2d pixel_b = Eigen::Vector2d::Zero();
        unsigned sensor_a = 0;
        unsigned sensor_b = 0;
    };

    struct Sim3RansacResult {
        bool success = false;
        Sim3 S_a_from_b; // maps point in B's camera frame to A's camera frame
        std::vector<uint8_t> inliers;
        size_t inlier_count = 0;
    };

    [[nodiscard]] Sim3RansacResult solveSim3Ransac(
        const CameraModel& camera,
        const SE3& T_a_cw,
        const SE3& T_b_cw,
        std::span<const Sim3Observation> observations,
        bool fix_scale = false,
        double reprojection_threshold_px = 5.0,
        int max_iterations = 300,
        uint64_t seed = 0x53494D33ULL);

} // namespace lfs::slam::engine
