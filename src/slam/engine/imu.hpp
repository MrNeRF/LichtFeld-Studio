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
        bool has_calibrated_accel = false; // true when accelerometer is calibrated metric m/s^2
        std::string provenance;

        ImuMeasurements() = default;
        ImuMeasurements(std::vector<ImuSample> s, Eigen::Matrix3d r_fi,
                        double g_noise, double a_noise, double gap, std::string prov,
                        Eigen::Vector3d t_ri = Eigen::Vector3d::Zero(),
                        bool calibrated_accel = false)
            : samples(std::move(s)),
              rig_from_imu(std::move(r_fi)),
              t_rig_imu(std::move(t_ri)),
              gyro_noise(g_noise),
              accel_noise(a_noise),
              max_gap(gap),
              has_calibrated_accel(calibrated_accel),
              provenance(std::move(prov)) {}

        [[nodiscard]] size_t sampleCountThrough(double time) const;
    };

    struct ImuPreintInterval {
        bool valid = false;
        double dt = 0.0;
        Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
        Eigen::Vector3d dp = Eigen::Vector3d::Zero();
        Eigen::Vector3d dv = Eigen::Vector3d::Zero();
    };

    struct FrameMotion {
        double timestamp = 0.0;
        std::shared_ptr<const ImuMeasurements> source;
        bool rotation_enabled = false;
        std::optional<Eigen::Matrix3d> world_from_camera_attitude;
        bool tracking_rotation_prior = false;
        std::optional<Eigen::Vector3d> position_enu;
        bool attitude_is_gimbal = false;
        bool attitude_is_stabilized = false;
    };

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
