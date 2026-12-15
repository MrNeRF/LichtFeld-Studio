/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "vi_mcap.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace lfs::slam {

    struct ViKeyframePose {
        uint64_t timestamp_ns = 0;
        std::array<double, 9> R_w_c0{1, 0, 0, 0, 1, 0, 0, 0, 1}; // cam0 -> world (row-major)
        std::array<double, 3> p_w_c0{};                          // cam0 center in world
    };

    struct ViMetricAlignOptions {
        double gravity_magnitude = 9.80665;
        double initial_timeshift_s = 0.0;
        double timeshift_search_radius_s = 0.030;
        bool refine_timeshift = true;
        int irls_iterations = 8;
        double accel_bias_prior_sigma = 0.15;
    };

    struct ViMetricAlignResult {
        bool valid = false;
        double metres_per_unit = 1.0;
        double timeshift_cam_imu_s = 0.0;
        std::array<double, 3> gyro_bias_radps{};
        std::array<double, 3> accel_bias_mps2{};
        std::array<double, 3> gravity_world{};
        std::array<double, 9> R_zup_world{1, 0, 0, 0, 1, 0, 0, 0, 1};
        std::array<double, 9> R_cam0_imu_refined{1, 0, 0, 0, 1, 0, 0, 0, 1};
        bool has_refined_extrinsic = false;
        double gyro_median_error_deg = 0.0;
        double pos_residual_rms_m = 0.0;
        double vel_residual_rms_mps = 0.0;
        double eiv_spread = 1.0;
        double scale_std_rel = 1.0;
        size_t intervals_used = 0;
        std::vector<std::array<double, 3>> velocities_zup;
    };

    struct TumPose {
        double timestamp_s = 0.0;
        std::array<double, 3> position{};
        std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
    };

    struct FloorplanLocalizationOptions {
        double resolution_m_per_px = 0.01;
        bool walls_are_dark = true;
        int min_landmark_track_length = 3;
        double wall_cell_size_m = 0.10;
        double min_vertical_span_m = 0.70;
        double init_pos_prior_sigma_m = 0.25;
        double init_yaw_prior_sigma_rad = 0.06;
        double scale_prior_sigma = 0.015;
        double wall_sigma_m = 0.06;
        bool optimize_scale = true;
    };

    struct FloorplanLocalizationResult {
        bool valid = false;
        bool refinement_applied = false;
        bool clamp_hit = false;
        double scale = 1.0;
        double yaw_rad = 0.0;
        std::array<double, 3> translation{};
        double initial_wall_median_m = 0.0;
        double final_wall_median_m = 0.0;
        double init_pose_shift_m = 0.0;
        double wall_standoff_m = 0.0;
        size_t wall_cells_used = 0;
        size_t surfels_used = 0;
        std::vector<TumPose> localized_poses;
    };

    [[nodiscard]] ViMetricAlignResult alignVisualInertialMetric(
        std::span<const ViKeyframePose> keyframes,
        std::span<const ViImuSample> imu,
        const std::array<double, 9>& R_cam0_imu,
        const std::array<double, 3>& t_cam0_imu,
        const ViMetricAlignOptions& options = {});

    [[nodiscard]] std::vector<TumPose> bridgeTrajectoryImu(
        std::span<const ViKeyframePose> keyframes_raw,
        const ViMetricAlignResult& align,
        std::span<const ViImuSample> imu,
        const std::array<double, 9>& R_cam0_imu,
        const std::array<double, 3>& t_cam0_imu,
        std::span<const uint64_t> target_cam0_timestamps_ns);

    bool writeTumTrajectory(const std::filesystem::path& path, std::span<const TumPose> poses);

    [[nodiscard]] FloorplanLocalizationResult localizeToFloorplan(
        const std::filesystem::path& floorplan_png,
        std::span<const TumPose> metric_zup_poses,
        std::span<const std::array<double, 3>> landmarks_zup,
        std::span<const int> landmark_track_lengths,
        const ViPoseStamped& floorplan_init_pose,
        const FloorplanLocalizationOptions& options = {},
        std::span<const std::array<double, 2>> landmark_view_dirs_zup = {});

} // namespace lfs::slam
