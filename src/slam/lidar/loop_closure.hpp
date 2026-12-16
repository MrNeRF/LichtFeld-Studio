/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "lidar/lio_types.hpp"
#include "lidar/voxel_surfel_map.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lfs::slam::lidar {

    struct LidarKeyframe {
        size_t id = 0;
        uint64_t t_ns = 0;
        uint64_t end_t_ns = 0;
        Eigen::Matrix3d R_WI = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_WI = Eigen::Vector3d::Zero();
        Eigen::Vector3d gravity_body_down = Eigen::Vector3d(0.0, 0.0, -1.0);
        bool has_gravity_obs = false;
        std::vector<Eigen::Vector3d> scan_imu_icp;   // 0.20 m downsampled for ICP
        std::vector<uint8_t> scan_imu_icp_refl;      // Aligned Livox reflectivity for ICP (optional)
        std::vector<Eigen::Vector3f> scan_imu_dense; // Bounded dense points for final cloud
        std::vector<Eigen::Vector3f> scan_imu_nrm;   // IMU-frame normals for final cloud
        std::vector<uint8_t> scan_imu_is_far;        // 1 if measured only at >= far_preserve_range_m
        std::vector<uint8_t> scan_imu_dense_refl;    // Aligned Livox reflectivity for dense cloud (optional)
    };

    // Single active-keyframe two-tier local voxel accumulator for sub-millisecond streaming
    // accumulation of all intermediate 10 Hz LiDAR scans into the active keyframe's local IMU
    // frame: fine voxel resolution (4 cm) for near geometry (< far_preserve_range_m) and coarse
    // resolution (8 cm) for far geometry (>= far_preserve_range_m) so neither tier starves the
    // other. All accumulated points rigidly warp with kf.R_WI / kf.p_WI after loop closure + PGO.
    class KeyframeDenseAccumulator {
    public:
        struct LocalVoxel {
            Eigen::Vector3f pos_sum = Eigen::Vector3f::Zero();
            Eigen::Vector3f view_sum = Eigen::Vector3f::Zero();
            float min_range = 1e9f;
            float refl_sum = 0.0f;
            uint32_t refl_count = 0;
            uint32_t count = 0;
        };

        KeyframeDenseAccumulator(double near_voxel_m,
                                 double far_voxel_m,
                                 size_t max_active_voxels,
                                 size_t max_flushed_pts,
                                 double far_preserve_range_m);

        void reset(const Eigen::Matrix3d& kf_R_WI, const Eigen::Vector3d& kf_p_WI);

        void accumulate(const std::vector<Eigen::Vector3d>& scan_imu,
                        const Eigen::Matrix3d& scan_R_WI,
                        const Eigen::Vector3d& scan_p_WI,
                        uint64_t scan_t_ns = 0,
                        const std::vector<uint8_t>* scan_reflectivity = nullptr);

        void flushTo(LidarKeyframe& kf, const VoxelSurfelMap* surfel_map = nullptr);

        void release();

        [[nodiscard]] size_t voxelCount() const noexcept { return near_voxels_.size() + far_voxels_.size(); }
        [[nodiscard]] bool active() const noexcept { return active_; }

    private:
        double inv_near_voxel_ = 25.0;
        double inv_far_voxel_ = 12.5;
        size_t max_near_active_ = 84'000;
        size_t max_far_active_ = 36'000;
        size_t max_flushed_pts_ = 48'000;
        double far_preserve_range_m_ = 8.0;
        bool active_ = false;
        uint64_t last_scan_t_ns_ = 0;
        Eigen::Matrix3d kf_R_WI_ = Eigen::Matrix3d::Identity();
        Eigen::Vector3d kf_p_WI_ = Eigen::Vector3d::Zero();
        FlatVoxelIndex near_index_;
        FlatVoxelIndex far_index_;
        std::vector<LocalVoxel> near_voxels_;
        std::vector<LocalVoxel> far_voxels_;
    };

    struct IcpResult {
        bool accepted = false;
        Eigen::Matrix3d R_target_from_src = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_target_from_src = Eigen::Vector3d::Zero();
        double median_res = 0.0;
        double inlier_ratio = 0.0;
        size_t inliers = 0;
        size_t reflectivity_inliers = 0;
        double reflectivity_mad = 0.0;
        double reflectivity_corr = 0.0;
        bool rejected_by_reflectivity = false;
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

    struct GnssPriorFactor {
        size_t kf_id = 0;
        Eigen::Vector3d p_world_target = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_enu_from_world = Eigen::Matrix3d::Identity();
        double sigma_h_m = 0.05;
        double sigma_v_m = 0.10;
        bool use_vertical = true;
    };

    // Multi-scale point-to-plane ICP with strict planarity, conditioning, reflectivity, and displacement gates.
    [[nodiscard]] IcpResult runPointToPlaneIcp(
        const VoxelSurfelMap& target_map,
        const std::vector<Eigen::Vector3d>& src_pts,
        const Eigen::Matrix3d& init_R,
        const Eigen::Vector3d& init_t,
        double max_trans_corr_m = 3.5,
        double max_rot_corr_rad = 0.28,
        const std::vector<uint8_t>* src_reflectivity = nullptr);

    // Unified loop-closure check for keyframe cur_id against revisiting earlier keyframes.
    // Returns a verified PoseGraphEdge if a revisiting submap aligns cleanly.
    [[nodiscard]] std::optional<PoseGraphEdge> tryLoopClosure(
        const std::vector<LidarKeyframe>& lidar_kfs,
        size_t cur_id,
        size_t min_kf_gap,
        double max_xy_radius_m,
        IcpResult* icp_out = nullptr,
        bool* had_candidate_out = nullptr,
        double max_dz_m = 5.0,
        double max_trans_corr_m = 3.5,
        const std::vector<std::pair<size_t, size_t>>* existing_loops = nullptr,
        const std::vector<uint8_t>* query_reflectivity = nullptr);

    // Removes loop edges whose solved pose-graph residual exceeds max_trans_err_m or max_rot_err_rad.
    size_t pruneInconsistentLoopEdges(
        const std::vector<Eigen::Matrix3d>& R_list,
        const std::vector<Eigen::Vector3d>& p_list,
        std::vector<PoseGraphEdge>& edges,
        double max_trans_err_m = 0.35,
        double max_rot_err_rad = 0.08);

    // Global 6-DOF SE(3) pose graph optimization with gravity tilt preservation and optional RTK GNSS priors.
    void optimizePoseGraph(
        std::vector<Eigen::Matrix3d>& R_list,
        std::vector<Eigen::Vector3d>& p_list,
        const std::vector<PoseGraphEdge>& edges,
        const std::vector<Eigen::Vector3d>& gravity_body_down,
        const std::vector<uint8_t>* has_gravity_obs = nullptr,
        const std::vector<GnssPriorFactor>* gnss_priors = nullptr);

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

    struct CalmImuGravitySample {
        uint64_t t_ns = 0;
        Eigen::Vector3d body_up = Eigen::Vector3d::UnitZ();
    };

    struct GravityLevelingResult {
        bool applied = false;
        double tilt_deg = 0.0;
        size_t samples_used = 0;
    };

    // Estimates trajectory-wide pitch/roll tilt from calm IMU windows and applies a single
    // global SO(3) leveling rotation to continuous poses, LiDAR keyframes, and rig pairs.
    GravityLevelingResult applyGlobalGravityLeveling(
        const std::vector<CalmImuGravitySample>& calm_samples,
        std::vector<TimedPose>& continuous_poses,
        std::vector<LidarKeyframe>& lidar_kfs,
        std::vector<CapturedRigPair>& rig_pairs,
        uint64_t pose_interp_tolerance_ns);

} // namespace lfs::slam::lidar
