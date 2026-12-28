/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "lidar/lio_types.hpp"
#include "lidar/voxel_surfel_map.hpp"
#include "slam/capture_mask.hpp"

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <stop_token>
#include <vector>

namespace lfs::slam::lidar {

    struct VisualTrackObs {
        size_t pair_idx = 0;
        size_t lens_idx = 0;
        Eigen::Vector2d uv = Eigen::Vector2d::Zero();
    };

    struct VisualTrack {
        Eigen::Vector3d X = Eigen::Vector3d::Zero();
        std::vector<VisualTrackObs> obs;
        std::array<uint8_t, 3> rgb{128, 128, 128};
        bool active = true;
        bool has_lidar_plane = false;
        Eigen::Vector3d lidar_c = Eigen::Vector3d::Zero();
        Eigen::Vector3d lidar_n = Eigen::Vector3d::UnitZ();
    };

    struct VisualRefinementStats {
        double optimal_dt_ms = 0.0;
        double reproj_before_median_px = 0.0;
        double reproj_after_median_px = 0.0;
        double reproj_after_p95_px = 0.0;
        double reproj_after_rmse_px = 0.0;
        size_t num_tracks = 0;
        size_t num_observations = 0;
        size_t lidar_surfel_priors = 0;
        bool intrinsics_refined = false;
        double max_rig_shift_mm = 0.0;
        std::array<double, 2> extrinsic_shift_mm{};
        std::array<double, 2> extrinsic_rot_deg{};
        std::array<double, 2> intrinsics_dfx_pct{};
        std::array<double, 2> intrinsics_dcx_px{};
        std::array<double, 2> intrinsics_dcy_px{};
        std::array<TersusCameraCalibration, 2> refined_cameras{};
        std::array<Eigen::Matrix3d, 2> refined_R_cam_imu{Eigen::Matrix3d::Identity(), Eigen::Matrix3d::Identity()};
        std::array<Eigen::Vector3d, 2> refined_t_cam_imu{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
        size_t masked_keypoints_rejected = 0;
        size_t masked_keypoints_in_mask = 0;
        // BA-refined far-field visual landmarks (world Z-up frame) for optional Zone-B sidecar export.
        std::vector<Eigen::Vector3f> visual_points;
        std::vector<std::array<uint8_t, 3>> visual_colors;
    };

    // Filters candidate track observations against each lens's exact exposure pose (R_WI * frame_dR, p_WI + R_WI * frame_dp).
    [[nodiscard]] std::vector<VisualTrackObs> filterTrackObservationsAtExposure(
        const std::vector<VisualTrackObs>& obs,
        const Eigen::Vector3d& X,
        const std::vector<CapturedRigPair>& rig_pairs,
        const std::vector<TersusCameraCalibration>& cameras,
        double max_reproj_px = 8.0);

    // Selects well-conditioned BA-refined visual landmarks (>= 3 valid exposure-pose observations,
    // distance 6..250 m, parallax >= 1.5 deg mid-field / >= 0.5 deg far-field) for Zone-B export.
    void collectRefinedVisualLandmarks(
        const std::vector<VisualTrack>& tracks,
        const std::vector<CapturedRigPair>& rig_pairs,
        const std::array<TersusCameraCalibration, 2>& cameras,
        std::vector<Eigen::Vector3f>& visual_points_out,
        std::vector<std::array<uint8_t, 3>>& visual_colors_out);

    // Pure CPU deterministic split-Schur fisheye bundle adjuster for a stereo camera rig.
    // Jointly refines rig poses (anchored to LiDAR poses), per-lens camera-to-IMU extrinsics
    // and factory-regularized OPENCV_FISHEYE intrinsics, and 3D landmarks constrained by
    // optional LiDAR surfel plane priors with monotone Huber cost acceptance.
    [[nodiscard]] VisualRefinementStats optimizeVisualLidarBa(
        std::vector<CapturedRigPair>& rig_pairs,
        const std::vector<TersusCameraCalibration>& factory_cameras,
        std::vector<VisualTrack>& tracks,
        std::stop_token stop = {},
        const VoxelSurfelMap* global_surfel_map = nullptr);

    // End-to-end visual-LiDAR calibration and refinement: GPU PopSIFT extraction, spatial-temporal
    // pair matching, camera-to-LiDAR time-offset calibration, track triangulation, and anchored BA.
    // Returns refined extrinsics and intrinsics in stats without mutating factory calibration directly.
    [[nodiscard]] VisualRefinementStats runVisualLidarRefinement(
        std::vector<CapturedRigPair>& rig_pairs,
        std::vector<CapturedCameraFrame>& cam_frames,
        const TersusMvpS1Capture& cap,
        const std::vector<TimedPose>& continuous_poses,
        const std::array<std::vector<uint8_t>, 2>& lowres_masks,
        const std::array<int, 2>& mask_w,
        const std::array<int, 2>& mask_h,
        const LioParams& params,
        std::stop_token stop = {},
        const CaptureMaskSpec* capture_masks = nullptr,
        const VoxelSurfelMap* global_surfel_map = nullptr);

} // namespace lfs::slam::lidar
