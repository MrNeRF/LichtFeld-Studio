/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "lidar/lio_types.hpp"
#include "lidar/voxel_surfel_map.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace lfs::slam::lidar {

    struct LidarKeyframe {
        size_t id = 0;
        uint64_t t_ns = 0;
        Eigen::Matrix3d R_WI = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_WI = Eigen::Vector3d::Zero();
        Eigen::Vector3d gravity_body_down = Eigen::Vector3d(0.0, 0.0, -1.0);
        std::vector<Eigen::Vector3d> scan_imu_icp;   // 0.20 m downsampled for ICP
        std::vector<Eigen::Vector3f> scan_imu_dense; // Bounded dense points for final cloud
        std::vector<Eigen::Vector3f> scan_imu_nrm;   // IMU-frame normals for final cloud
    };

    struct IcpResult {
        bool accepted = false;
        Eigen::Matrix3d R_target_from_src = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_target_from_src = Eigen::Vector3d::Zero();
        double median_res = 0.0;
        double inlier_ratio = 0.0;
        size_t inliers = 0;
    };

    struct PoseGraphEdge {
        size_t from = 0;
        size_t to = 0;
        Eigen::Matrix3d R_from_to = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_from_to = Eigen::Vector3d::Zero();
        double info_r = 1.0 / (0.005 * 0.005);
        double info_t = 1.0 / (0.015 * 0.015);
        bool is_loop = false;
    };

    // Multi-scale point-to-plane ICP with strict planarity, conditioning, and displacement gates.
    [[nodiscard]] IcpResult runPointToPlaneIcp(
        const VoxelSurfelMap& target_map,
        const std::vector<Eigen::Vector3d>& src_pts,
        const Eigen::Matrix3d& init_R,
        const Eigen::Vector3d& init_t);

    // Unified loop-closure check for keyframe cur_id against revisiting earlier keyframes.
    // Returns a verified PoseGraphEdge if a revisiting submap aligns cleanly.
    [[nodiscard]] std::optional<PoseGraphEdge> tryLoopClosure(
        const std::vector<LidarKeyframe>& lidar_kfs,
        size_t cur_id,
        size_t min_kf_gap,
        double max_xy_radius_m,
        IcpResult* icp_out = nullptr,
        bool* had_candidate_out = nullptr);

    // Global 6-DOF SE(3) pose graph optimization with gravity tilt preservation (Eigen SparseLDLT).
    void optimizePoseGraph(
        std::vector<Eigen::Matrix3d>& R_list,
        std::vector<Eigen::Vector3d>& p_list,
        const std::vector<PoseGraphEdge>& edges,
        const std::vector<Eigen::Vector3d>& gravity_body_down);

    // Smoothly warps any timestamped pose using left-SE(3) corrections interpolated between keyframes.
    void warpPoseWithKeyframeCorrections(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<Eigen::Matrix3d>& R_orig,
        const std::vector<Eigen::Vector3d>& p_orig,
        const std::vector<Eigen::Matrix3d>& R_opt,
        const std::vector<Eigen::Vector3d>& p_opt,
        uint64_t t_ns,
        Eigen::Matrix3d& R_io,
        Eigen::Vector3d& p_io);

} // namespace lfs::slam::lidar
