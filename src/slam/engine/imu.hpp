/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace lfs::slam::engine {

    struct ImuSample {
        double time = 0.0;
        Eigen::Vector3d angular_velocity = Eigen::Vector3d::Zero(); // rad/s in IMU frame
        Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();     // m/s^2 in IMU frame
    };

    struct ImuBias {
        Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
        Eigen::Vector3d accel = Eigen::Vector3d::Zero();
    };

    struct RelativeRotationInterval {
        Eigen::Matrix3d current_from_previous = Eigen::Matrix3d::Identity();
        double dt = 0.0;
        double sigma_rad = 0.02; // conservative integrated angular std dev
    };

    struct ImuMeasurements {
        std::vector<ImuSample> samples;
        Eigen::Matrix3d rig_from_imu = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_rig_imu = Eigen::Vector3d::Zero(); // IMU origin in rig frame (meters)
        double gyro_noise = 0.005;
        double accel_noise = 0.05;
        double max_gap = 0.02;
        double nominal_dt = 0.005;
        bool has_calibrated_accel = false; // true when accelerometer is calibrated metric m/s^2
        std::string provenance;

        ImuMeasurements() = default;
        ImuMeasurements(std::vector<ImuSample> s, Eigen::Matrix3d r_fi,
                        double g_noise, double a_noise, double gap, std::string prov,
                        Eigen::Vector3d t_ri = Eigen::Vector3d::Zero(),
                        bool calibrated_accel = false);

        [[nodiscard]] size_t sampleCountThrough(double time) const;
    };

    struct ImuPreintInterval {
        bool valid = false;
        double dt = 0.0;
        Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
        Eigen::Vector3d dp = Eigen::Vector3d::Zero();
        Eigen::Vector3d dv = Eigen::Vector3d::Zero();
    };

    struct GpsEnuSample {
        double time = 0.0;
        Eigen::Vector3d position_enu = Eigen::Vector3d::Zero();
    };

    struct GpsTrack {
        std::vector<GpsEnuSample> samples; // strictly increasing time, finite ENU (meters)
        double max_gap = 3.5;              // max interpolation gap (seconds)
        double max_extrapolation = 1.5;    // max endpoint clamp (seconds)

        [[nodiscard]] std::optional<Eigen::Vector3d> positionAt(double time,
                                                                bool allow_extrapolation = true) const;
    };

    struct FrameMotion {
        double timestamp = 0.0;
        std::shared_ptr<const ImuMeasurements> source;
        bool rotation_enabled = false;
        std::optional<Eigen::Matrix3d> world_from_camera_attitude;
        bool tracking_rotation_prior = false;
        std::optional<Eigen::Vector3d> position_enu;
        std::shared_ptr<const GpsTrack> gps_track;
        bool attitude_is_gimbal = false;
        bool attitude_is_stabilized = false;
    };

    [[nodiscard]] inline std::optional<Eigen::Vector3d> framePositionEnu(
        const FrameMotion& motion, const double time_offset_s = 0.0,
        const bool allow_extrapolation = true) {
        if (motion.gps_track && std::isfinite(motion.timestamp) && std::isfinite(time_offset_s)) {
            return motion.gps_track->positionAt(motion.timestamp + time_offset_s, allow_extrapolation);
        }
        if (std::abs(time_offset_s) < 1e-6)
            return motion.position_enu;
        return std::nullopt;
    }

    // Integrate relative rotation R_{curr <- prev} in rig/camera frame from
    // either raw IMU gyroscope samples or qualified per-frame camera attitude.
    [[nodiscard]] std::optional<RelativeRotationInterval> integrateRelativeRotation(
        const FrameMotion& previous,
        const FrameMotion& current,
        const Eigen::Vector3d& gyro_bias = Eigen::Vector3d::Zero(),
        double max_dt = 2.0,
        double time_offset_s = 0.0);

    // Sample smoothed IMU angular velocity (rad/s in IMU frame) around t_s.
    [[nodiscard]] std::optional<Eigen::Vector3d> sampleAngularVelocity(
        const ImuMeasurements& imu,
        double t_s,
        const Eigen::Vector3d& gyro_bias = Eigen::Vector3d::Zero(),
        double window_half_s = 0.008);

    // Midpoint SO(3)+R^3 IMU preintegration over [t0_s, t1_s] with calibrated biases.
    [[nodiscard]] ImuPreintInterval preintegrateImuInterval(
        const ImuMeasurements& imu,
        double t0_s,
        double t1_s,
        const Eigen::Vector3d& gyro_bias = Eigen::Vector3d::Zero(),
        const Eigen::Vector3d& accel_bias = Eigen::Vector3d::Zero());

    // Exact SO(3) exponential map (Rodrigues formula).
    [[nodiscard]] Eigen::Matrix3d expSO3(const Eigen::Vector3d& omega);
    // Exact SO(3) logarithm map.
    [[nodiscard]] Eigen::Vector3d logSO3(const Eigen::Matrix3d& R);

} // namespace lfs::slam::engine
