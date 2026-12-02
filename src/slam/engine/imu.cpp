/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "engine/imu.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace lfs::slam::engine {

    Eigen::Matrix3d expSO3(const Eigen::Vector3d& omega) {
        const double theta2 = omega.squaredNorm();
        Eigen::Matrix3d K;
        K << 0.0, -omega.z(), omega.y(),
            omega.z(), 0.0, -omega.x(),
            -omega.y(), omega.x(), 0.0;
        if (theta2 < 1e-12) {
            return Eigen::Matrix3d::Identity() + K + 0.5 * (K * K);
        }
        const double theta = std::sqrt(theta2);
        const double s = std::sin(theta) / theta;
        const double c = (1.0 - std::cos(theta)) / theta2;
        return Eigen::Matrix3d::Identity() + s * K + c * (K * K);
    }

    Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
        const double cos_theta = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
        const double theta = std::acos(cos_theta);
        Eigen::Vector3d v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
        if (theta < 1e-6) {
            return 0.5 * v;
        }
        const double sin_theta = std::sin(theta);
        if (std::abs(sin_theta) > 1e-6) {
            return (0.5 * theta / sin_theta) * v;
        }
        // Near pi: extract rotation axis from symmetric part (R + I) / 2.
        const Eigen::Matrix3d sym = 0.5 * (R + Eigen::Matrix3d::Identity());
        Eigen::Vector3d axis(
            std::sqrt(std::max(0.0, sym(0, 0))),
            std::sqrt(std::max(0.0, sym(1, 1))),
            std::sqrt(std::max(0.0, sym(2, 2))));
        int pivot = 0;
        axis.maxCoeff(&pivot);
        for (int i = 0; i < 3; ++i) {
            if (i != pivot && sym(pivot, i) < 0.0)
                axis[i] = -axis[i];
        }
        const double n = axis.norm();
        return n > 1e-12 ? Eigen::Vector3d((theta / n) * axis) : Eigen::Vector3d::Zero();
    }

    size_t ImuMeasurements::sampleCountThrough(const double time) const {
        if (!std::isfinite(time))
            return 0;
        const auto it = std::upper_bound(samples.begin(), samples.end(), time,
                                         [](double t, const ImuSample& s) { return t < s.time; });
        return static_cast<size_t>(it - samples.begin());
    }

    std::optional<RelativeRotationInterval> integrateRelativeRotation(
        const FrameMotion& previous,
        const FrameMotion& current,
        const Eigen::Vector3d& gyro_bias,
        const double max_dt) {
        const double dt_total = current.timestamp - previous.timestamp;
        if (!std::isfinite(dt_total) || dt_total <= 1e-6 || dt_total > max_dt)
            return std::nullopt;

        // Attitude-based rotation (e.g., DJI per-frame optical attitude).
        if (!current.source) {
            if (!previous.world_from_camera_attitude || !current.world_from_camera_attitude)
                return std::nullopt;
            // R_cw = R_wc^T, so R_{curr <- prev} = R_{curr_w} * R_{w_prev} = R_wc_curr^T * R_wc_prev.
            const Eigen::Matrix3d R_cp =
                current.world_from_camera_attitude->transpose() * (*previous.world_from_camera_attitude);
            if (!R_cp.allFinite())
                return std::nullopt;
            RelativeRotationInterval out;
            out.current_from_previous = R_cp;
            out.dt = dt_total;
            out.sigma_rad = current.attitude_is_gimbal
                                ? std::max(0.015, 0.012 * std::sqrt(dt_total))
                                : std::max(0.003, 0.005 * std::sqrt(dt_total));
            return out;
        }

        const auto& src = *current.source;
        if (src.samples.size() < 2)
            return std::nullopt;
        const auto& samples = src.samples;
        const double t0 = previous.timestamp;
        const double t1 = current.timestamp;

        auto it = std::lower_bound(samples.begin(), samples.end(), t0,
                                   [](const ImuSample& s, double t) { return s.time < t; });
        if (it == samples.end() || it->time - t0 > src.max_gap)
            return std::nullopt;

        // Midpoint SO(3) integration of body angular velocity in IMU frame.
        // R_prev_from_curr evolves via dR/dt = R * [omega]_x, so R_{curr <- prev} = R_prev_from_curr^T.
        Eigen::Matrix3d R_prev_from_curr = Eigen::Matrix3d::Identity();
        double t_cur = t0;
        Eigen::Vector3d w_prev = (it != samples.begin() ? std::prev(it)->angular_velocity : it->angular_velocity) - gyro_bias;
        double var_acc = 0.0;

        for (; it != samples.end() && it->time <= t1; ++it) {
            const double dt = it->time - t_cur;
            if (dt < 0.0 || dt > src.max_gap)
                return std::nullopt;
            const Eigen::Vector3d w_now = it->angular_velocity - gyro_bias;
            if (dt > 0.0) {
                const Eigen::Vector3d w_mid = 0.5 * (w_prev + w_now);
                R_prev_from_curr = R_prev_from_curr * expSO3(w_mid * dt);
                var_acc += src.gyro_noise * src.gyro_noise * dt;
            }
            t_cur = it->time;
            w_prev = w_now;
        }

        if (t1 > t_cur) {
            const double dt = t1 - t_cur;
            if (dt > src.max_gap)
                return std::nullopt;
            const Eigen::Vector3d w_end = (it != samples.end() ? (it->angular_velocity - gyro_bias) : w_prev);
            const Eigen::Vector3d w_mid = 0.5 * (w_prev + w_end);
            R_prev_from_curr = R_prev_from_curr * expSO3(w_mid * dt);
            var_acc += src.gyro_noise * src.gyro_noise * dt;
        }

        // Convert to rig/camera frame: R_rig_curr_from_prev = R_ri * R_imu_curr_from_prev * R_ri^T.
        const Eigen::Matrix3d R_imu_curr_from_prev = R_prev_from_curr.transpose();
        const Eigen::Matrix3d R_rig_curr_from_prev =
            src.rig_from_imu * R_imu_curr_from_prev * src.rig_from_imu.transpose();
        if (!R_rig_curr_from_prev.allFinite())
            return std::nullopt;

        RelativeRotationInterval out;
        out.current_from_previous = R_rig_curr_from_prev;
        out.dt = dt_total;
        out.sigma_rad = std::max(0.002, std::sqrt(var_acc) + 0.002 * dt_total);
        return out;
    }

} // namespace lfs::slam::engine
