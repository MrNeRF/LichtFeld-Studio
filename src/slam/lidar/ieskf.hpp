/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "lidar/lio_types.hpp"
#include "lidar/voxel_surfel_map.hpp"

#include <Eigen/Core>
#include <deque>
#include <vector>

namespace lfs::slam::lidar {

    // 18-DOF Error-State IMU/LiDAR navigation state:
    // [d_theta(0..2), d_p(3..5), d_v(6..8), d_bg(9..11), d_ba(12..14), d_g(15..17)].
    struct NavState {
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity(); // world_from_imu
        Eigen::Vector3d p = Eigen::Vector3d::Zero();
        Eigen::Vector3d v = Eigen::Vector3d::Zero();
        Eigen::Vector3d bg = Eigen::Vector3d::Zero();
        Eigen::Vector3d ba = Eigen::Vector3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d(0.0, 0.0, -9.80665); // Z-up world gravity
        Eigen::Matrix<double, 18, 18> P = Eigen::Matrix<double, 18, 18>::Identity() * 1e-4;
        bool gravity_locked = false;
    };

    struct ImuInitResult {
        bool initialized = false;
        bool static_verified = false;
        double accel_scale = 1.0;
        double raw_accel_norm = 0.0;
        double gyro_std = 0.0;
    };

    // Initializes gravity leveling, accelerometer unit scale (g vs m/s^2), and static gyro bias.
    // Returns initialized=false when samples < min_samples or when gyro motion exceeds the
    // stillness threshold (unless allow_moving_fallback is set when init buffer reaches cap).
    [[nodiscard]] ImuInitResult initImuFromStatic(
        const std::vector<Ros1ImuSample>& samples,
        const LioParams& params,
        NavState& nav_out,
        bool allow_moving_fallback = false);

    // Propagates NavState and 18x18 covariance across [t_prev, t_curr] using one IMU sample.
    void propagateImuStep(
        NavState& nav,
        const Ros1ImuSample& imu,
        double accel_scale,
        double dt);

    struct ScanUpdateResult {
        bool accepted = false;
        bool degenerate_translation = false;
        bool innovation_rejected = false;
        size_t inliers = 0;
        double rmse_m = 0.0;
        size_t extrapolated_imu_steps = 0;
        Eigen::Vector3d calm_accel_body_sum = Eigen::Vector3d::Zero();
        size_t calm_accel_count = 0;
        std::vector<Eigen::Vector3d> deskewed_imu;
        std::vector<uint8_t> deskewed_reflectivity;
        std::vector<Eigen::Vector3d> scan_reg;
        std::vector<uint8_t> scan_reg_reflectivity;
        std::vector<TimedPose> scan_imu_poses;
    };

    // Synchronizes interleaved IMU and LiDAR scan streams so each scan is released only once
    // IMU coverage reaches scan_end_ns (or at EOF flush).
    class ImuLidarSyncBuffer {
    public:
        explicit ImuLidarSyncBuffer(size_t max_queued_scans = 64) : max_queued_scans_(max_queued_scans) {}

        void pushImu(const Ros1ImuSample& s);
        void pushScan(LivoxLidarScan&& scan);

        [[nodiscard]] bool hasReadyScan(bool flush_eof = false) const noexcept;
        [[nodiscard]] LivoxLidarScan popReadyScan();
        [[nodiscard]] std::deque<Ros1ImuSample>& imuQueue() noexcept { return imu_queue_; }
        [[nodiscard]] const std::deque<Ros1ImuSample>& imuQueue() const noexcept { return imu_queue_; }

        [[nodiscard]] size_t droppedOutOfOrderScans() const noexcept { return dropped_out_of_order_scans_; }
        [[nodiscard]] size_t droppedOverflowScans() const noexcept { return dropped_overflow_scans_; }
        [[nodiscard]] static uint64_t scanEndNs(const LivoxLidarScan& scan) noexcept;

    private:
        size_t max_queued_scans_ = 64;
        uint64_t last_pushed_scan_end_ns_ = 0;
        size_t dropped_out_of_order_scans_ = 0;
        size_t dropped_overflow_scans_ = 0;
        std::deque<Ros1ImuSample> imu_queue_;
        std::deque<LivoxLidarScan> scan_queue_;
    };

    // Filters Livox CustomMsg points for valid confidence tags, range bounds, and per-scanline
    // flying-pixel / isolated sky-return spikes. Returns a 1/0 mask aligned with scan.points.
    [[nodiscard]] std::vector<uint8_t> filterLivoxScanInliers(
        const LivoxLidarScan& scan,
        double min_range_m,
        double max_range_m);

    // Propagates IMU across one LiDAR scan, deskews Livox per-point offsets into scan-end IMU frame,
    // and runs Iterated Extended Kalman Filter (IESKF) point-to-plane registration against surfel_map.
    [[nodiscard]] ScanUpdateResult propagateDeskewAndUpdateIeskf(
        const LivoxLidarScan& scan,
        std::deque<Ros1ImuSample>& imu_buffer,
        uint64_t& last_scan_end_ns,
        double accel_scale,
        const Eigen::Matrix3d& R_imu_lidar,
        const Eigen::Vector3d& t_imu_lidar,
        const LioParams& params,
        const VoxelSurfelMap& surfel_map,
        NavState& nav);

} // namespace lfs::slam::lidar
