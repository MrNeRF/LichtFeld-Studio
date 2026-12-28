/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/geometry.hpp"
#include "engine/imu.hpp"
#include "rig_camera.hpp"
#include "sift_matcher.hpp"
#include "tersus_mvp_s1.hpp"
#include <io/mcap_reader.hpp>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <optional>
#include <vector>

namespace lfs::slam::lidar {

    using io::LivoxLidarScan;
    using io::Ros1ImuSample;

    // Centralized LiDAR-Inertial-Visual parameters and explicit host memory budgets.
    struct LioParams {
        double gravity_mag = 9.80665;
        double min_range_m = 0.5;
        double max_range_m = 65.0;
        double surfel_max_range_m = 45.0;
        double reg_voxel_m = 0.25;
        double surfel_voxel_m = 0.40;
        size_t surfel_max_pts_per_voxel = 20;
        double surfel_planarity_thresh = 0.06;
        double live_voxel_m = 0.08;
        double keyframe_dense_voxel_m = 0.04;
        double keyframe_icp_voxel_m = 0.20;
        double final_cloud_voxel_m = 0.035;
        double far_cloud_voxel_m = 0.08;
        double keyframe_dist_m = 1.5;
        double keyframe_rot_rad = 0.35;
        double imu_init_max_gyro_std_rad_s = 0.12;
        size_t imu_init_min_samples = 80;
        size_t imu_init_max_samples = 4000;
        uint64_t camera_pair_max_skew_ns = 30'000'000ULL;
        uint64_t camera_pair_lookahead_ns = 350'000'000ULL;
        uint64_t pose_interp_tolerance_ns = 50'000'000ULL;

        // Explicit host RAM caps (max_live_dense_voxels triggers adaptive coarsening instead of stopping).
        int preview_max_dim = 364;
        size_t max_surfel_voxels = 400'000;
        size_t max_live_dense_voxels = 4'000'000;
        size_t max_final_dense_voxels = 6'000'000;
        size_t max_pending_cam_frames = 128;
        size_t max_pending_cam_bytes = 128ULL * 1024ULL * 1024ULL;
        size_t max_keyframe_dense_pts = 48'000;
        size_t max_active_kf_voxels = 120'000;
        double far_preserve_range_m = 8.0;
        size_t max_sync_queued_scans = 64;
    };

    struct TimedPose {
        uint64_t t_ns = 0;
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity(); // world_from_imu
        Eigen::Vector3d p = Eigen::Vector3d::Zero();
    };

    // Dataset frame conversion from Z-up world (X forward, Y left, Z up) to LichtFeld
    // Y-down dataset coordinates (+X right, +Y down, +Z forward), det = +1.
    [[nodiscard]] inline Eigen::Matrix3d datasetFromWorldRotation() noexcept {
        Eigen::Matrix3d R_DW;
        R_DW << 0.0, -1.0, 0.0,
            0.0, 0.0, -1.0,
            1.0, 0.0, 0.0;
        return R_DW;
    }

    [[nodiscard]] inline glm::dmat3 toGlmMat3(const Eigen::Matrix3d& R) noexcept {
        glm::dmat3 m(1.0);
        for (int c = 0; c < 3; ++c)
            for (int r = 0; r < 3; ++r)
                m[c][r] = R(r, c);
        return m;
    }

    [[nodiscard]] inline glm::dvec3 toGlmVec3(const Eigen::Vector3d& v) noexcept {
        return glm::dvec3(v.x(), v.y(), v.z());
    }

    // Interpolates continuous pose timeline; returns false outside [front - tol, back + tol].
    [[nodiscard]] inline bool interpolatePose(
        const std::vector<TimedPose>& poses,
        const uint64_t t_ns,
        Eigen::Matrix3d& R_out,
        Eigen::Vector3d& p_out,
        const uint64_t tolerance_ns = 50'000'000ULL) noexcept {
        if (poses.empty())
            return false;
        if (t_ns < poses.front().t_ns) {
            if (poses.front().t_ns - t_ns > tolerance_ns)
                return false;
            R_out = poses.front().R;
            p_out = poses.front().p;
            return true;
        }
        if (t_ns > poses.back().t_ns) {
            if (t_ns - poses.back().t_ns > tolerance_ns)
                return false;
            R_out = poses.back().R;
            p_out = poses.back().p;
            return true;
        }
        const auto it = std::lower_bound(poses.begin(), poses.end(), t_ns,
                                         [](const TimedPose& tp, uint64_t t) { return tp.t_ns < t; });
        if (it == poses.begin()) {
            R_out = poses.front().R;
            p_out = poses.front().p;
            return true;
        }
        if (it == poses.end()) {
            R_out = poses.back().R;
            p_out = poses.back().p;
            return true;
        }
        const auto& a = *(it - 1);
        const auto& b = *it;
        if (b.t_ns <= a.t_ns) {
            R_out = a.R;
            p_out = a.p;
            return true;
        }
        const double alpha = std::clamp(double(t_ns - a.t_ns) / double(b.t_ns - a.t_ns), 0.0, 1.0);
        const Eigen::Quaterniond qa(a.R);
        const Eigen::Quaterniond qb(b.R);
        R_out = engine::orthonormalizeSO3(qa.slerp(alpha, qb).toRotationMatrix());
        p_out = (1.0 - alpha) * a.p + alpha * b.p;
        return true;
    }

    // Projects a 3D camera-frame point using rig::LensCalibration (ThetaPolynomial4, valid past 90 deg)
    // and optionally computes the exact 2x3 analytical pixel Jacobian d(u,v)/d(p_cam).
    [[nodiscard]] inline bool projectFisheyeWithJacobian(
        const TersusCameraCalibration& cam,
        const Eigen::Vector3d& p_cam,
        double& u,
        double& v,
        Eigen::Matrix<double, 2, 3>* J_out = nullptr,
        Eigen::Matrix<double, 2, 8>* J_intr_out = nullptr) {
        const double x = p_cam.x();
        const double y = p_cam.y();
        const double z = p_cam.z();
        const double r2 = x * x + y * y;
        const double d2 = r2 + z * z;
        if (!(d2 > 1e-12))
            return false;
        const double r = std::sqrt(r2);
        const double theta = std::atan2(r, z);
        if (theta > cam.theta_max)
            return false;

        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double theta_d = theta * (1.0 + cam.k[0] * t2 + cam.k[1] * t4 + cam.k[2] * t6 + cam.k[3] * t8);
        const double scale = r > 1e-8 ? (theta_d / r) : (z > 1e-6 ? 1.0 / z : 0.0);
        if (r <= 1e-8 && z <= 1e-6)
            return false;
        const double xd = r > 1e-8 ? (x * scale) : (x / z);
        const double yd = r > 1e-8 ? (y * scale) : (y / z);
        u = cam.fx * xd + cam.cx;
        v = cam.fy * yd + cam.cy;
        if (u < 0.0 || u >= double(cam.width) || v < 0.0 || v >= double(cam.height))
            return false;

        if (J_out) {
            Eigen::Matrix<double, 2, 3>& J = *J_out;
            if (r > 1e-7) {
                const double d_td = 1.0 + 3.0 * cam.k[0] * t2 + 5.0 * cam.k[1] * t4 +
                                    7.0 * cam.k[2] * t6 + 9.0 * cam.k[3] * t8;
                const double dth_dx = (z * x) / (r * d2);
                const double dth_dy = (z * y) / (r * d2);
                const double dth_dz = -r / d2;
                const double inv_r = 1.0 / r;
                const double inv_r3 = inv_r / r2;
                const double dsc_dx = d_td * dth_dx * inv_r - theta_d * x * inv_r3;
                const double dsc_dy = d_td * dth_dy * inv_r - theta_d * y * inv_r3;
                const double dsc_dz = d_td * dth_dz * inv_r;

                J(0, 0) = cam.fx * (scale + x * dsc_dx);
                J(0, 1) = cam.fx * (x * dsc_dy);
                J(0, 2) = cam.fx * (x * dsc_dz);
                J(1, 0) = cam.fy * (y * dsc_dx);
                J(1, 1) = cam.fy * (scale + y * dsc_dy);
                J(1, 2) = cam.fy * (y * dsc_dz);
            } else {
                const double iz = 1.0 / z;
                const double iz2 = iz * iz;
                J(0, 0) = cam.fx * iz;
                J(0, 1) = 0.0;
                J(0, 2) = -cam.fx * x * iz2;
                J(1, 0) = 0.0;
                J(1, 1) = cam.fy * iz;
                J(1, 2) = -cam.fy * y * iz2;
            }
        }
        if (J_intr_out) {
            Eigen::Matrix<double, 2, 8>& Ji = *J_intr_out;
            Ji.setZero();
            Ji(0, 0) = xd;
            Ji(1, 1) = yd;
            Ji(0, 2) = 1.0;
            Ji(1, 3) = 1.0;
            if (r > 1e-8) {
                const double inv_r = 1.0 / r;
                const double ax = cam.fx * x * inv_r;
                const double ay = cam.fy * y * inv_r;
                const double t3 = theta * t2;
                const double t5 = t3 * t2;
                const double t7 = t5 * t2;
                const double t9 = t7 * t2;
                Ji(0, 4) = ax * t3;
                Ji(0, 5) = ax * t5;
                Ji(0, 6) = ax * t7;
                Ji(0, 7) = ax * t9;
                Ji(1, 4) = ay * t3;
                Ji(1, 5) = ay * t5;
                Ji(1, 6) = ay * t7;
                Ji(1, 7) = ay * t9;
            }
        }
        return true;
    }

    // Delegates unprojection to rig::unproject (ThetaPolynomial4, validated up to theta_max).
    [[nodiscard]] inline bool unprojectFisheyeRay(
        const rig::LensCalibration& rig_cal,
        const double u,
        const double v,
        Eigen::Vector3d& ray_out) {
        const auto ray = rig::unproject(rig_cal, Eigen::Vector2d(u, v));
        if (!ray.has_value())
            return false;
        ray_out = *ray;
        return true;
    }

    // Linear midpoint triangulation for N >= 2 bearing rays (origin_i, dir_i_unit).
    [[nodiscard]] inline bool triangulateMultiView(
        const std::vector<Eigen::Vector3d>& origins,
        const std::vector<Eigen::Vector3d>& dirs_unit,
        Eigen::Vector3d& p_out) {
        if (origins.size() < 2 || origins.size() != dirs_unit.size())
            return false;
        if (origins.size() == 2) {
            const auto tri = engine::triangulateRays(origins[0], dirs_unit[0], origins[1], dirs_unit[1]);
            if (!tri.valid)
                return false;
            p_out = tri.position;
            return true;
        }
        Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
        Eigen::Vector3d b = Eigen::Vector3d::Zero();
        const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
        for (size_t i = 0; i < origins.size(); ++i) {
            const Eigen::Matrix3d P = I3 - dirs_unit[i] * dirs_unit[i].transpose();
            A += P;
            b += P * origins[i];
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(A);
        if (eig.info() != Eigen::Success || eig.eigenvalues()(0) < 1e-4)
            return false;
        p_out = A.ldlt().solve(b);
        return p_out.allFinite();
    }

    struct PreviewImageBuffer {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb; // H*W*3 uint8
        float sharpness = -1.0f;  // Precomputed preview optical sharpness (< 0 = unset)
        Eigen::Matrix3d R_WC = Eigen::Matrix3d::Identity();
        Eigen::Vector3d C_W = Eigen::Vector3d::Zero();
    };

    struct CapturedCameraFrame {
        size_t pair_index = 0;
        uint64_t source_frame_index = 0;
        size_t lens_index = 0;
        uint64_t timestamp_ns = 0;
        std::filesystem::path staged_jpg_path;
        PreviewImageBuffer preview;

        // Per-frame unified low-resolution validity mask (fisheye + rim + static paint + per-frame paint/SAM2).
        std::vector<uint8_t> unified_lowres_mask;
        int unified_mask_w = 0;
        int unified_mask_h = 0;

        // Visual-LiDAR BA feature storage (cleared immediately after BA completes).
        std::vector<Eigen::Vector2d> kp_xy;
        std::vector<std::array<uint8_t, 3>> kp_rgb;
        DescriptorMatrix descriptors;
    };

    struct CapturedRigPair {
        size_t pair_index = 0;
        uint64_t timestamp_ns = 0;
        Eigen::Matrix3d R_WI_lidar = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_WI_lidar = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_WI = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_WI = Eigen::Vector3d::Zero();
        // Relative IMU motion from pair timestamp to each lens's individual exposure timestamp:
        // R_WI_frame = R_WI * frame_dR[l],  p_WI_frame = p_WI + R_WI * frame_dp[l].
        std::array<Eigen::Matrix3d, 2> frame_dR{Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
        std::array<Eigen::Vector3d, 2> frame_dp{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        std::array<std::optional<size_t>, 2> cam_frame_idx;
    };

    inline void computeLensPoseWorld(
        const CapturedRigPair& rp,
        const size_t lens,
        const TersusCameraCalibration& cam,
        Eigen::Matrix3d& R_wc_out,
        Eigen::Vector3d& C_w_out) noexcept {
        const Eigen::Matrix3d R_wi_f = lens < 2 ? (rp.R_WI * rp.frame_dR[lens]) : rp.R_WI;
        const Eigen::Vector3d p_wi_f = lens < 2 ? (rp.p_WI + rp.R_WI * rp.frame_dp[lens]) : rp.p_WI;
        R_wc_out = R_wi_f * cam.R_cam_imu.transpose();
        C_w_out = p_wi_f - R_wc_out * cam.t_cam_imu;
    }

    inline void updateRigPairFrameOffsets(
        std::vector<CapturedRigPair>& rig_pairs,
        const std::vector<CapturedCameraFrame>& cam_frames,
        const std::vector<TimedPose>& continuous_poses,
        const int64_t opt_dt_ns,
        const uint64_t tolerance_ns) noexcept {
        for (auto& rp : rig_pairs) {
            uint64_t tp_shifted = 0;
            Eigen::Matrix3d R_p = rp.R_WI_lidar;
            Eigen::Vector3d p_p = rp.p_WI_lidar;
            const bool have_pair = checkedAddSignedNs(rp.timestamp_ns, opt_dt_ns, tp_shifted) &&
                                   interpolatePose(continuous_poses, tp_shifted, R_p, p_p, tolerance_ns);
            for (size_t l = 0; l < 2; ++l) {
                rp.frame_dR[l] = Eigen::Matrix3d::Identity();
                rp.frame_dp[l] = Eigen::Vector3d::Zero();
                if (!have_pair || !rp.cam_frame_idx[l] || *rp.cam_frame_idx[l] >= cam_frames.size())
                    continue;
                const auto& cf = cam_frames[*rp.cam_frame_idx[l]];
                if (cf.timestamp_ns == rp.timestamp_ns)
                    continue;
                uint64_t tf_shifted = 0;
                Eigen::Matrix3d R_f;
                Eigen::Vector3d p_f;
                if (checkedAddSignedNs(cf.timestamp_ns, opt_dt_ns, tf_shifted) &&
                    interpolatePose(continuous_poses, tf_shifted, R_f, p_f, tolerance_ns)) {
                    rp.frame_dR[l] = engine::orthonormalizeSO3(R_p.transpose() * R_f);
                    rp.frame_dp[l] = R_p.transpose() * (p_f - p_p);
                }
            }
        }
    }

} // namespace lfs::slam::lidar
