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

    ImuMeasurements::ImuMeasurements(std::vector<ImuSample> s, Eigen::Matrix3d r_fi,
                                     const double g_noise, const double a_noise, const double gap,
                                     std::string prov, Eigen::Vector3d t_ri, const bool calibrated_accel)
        : samples(std::move(s)),
          rig_from_imu(std::move(r_fi)),
          t_rig_imu(std::move(t_ri)),
          gyro_noise(g_noise),
          accel_noise(a_noise),
          max_gap(gap),
          has_calibrated_accel(calibrated_accel),
          provenance(std::move(prov)) {
        if (samples.size() >= 2) {
            std::vector<double> dts;
            const size_t stride = std::max<size_t>(1, (samples.size() - 1) / 512);
            dts.reserve(std::min<size_t>(samples.size() - 1, 512));
            for (size_t i = 1; i < samples.size(); i += stride) {
                const double dt = samples[i].time - samples[i - 1].time;
                if (std::isfinite(dt) && dt > 1e-6 && dt < 0.25)
                    dts.push_back(dt);
            }
            if (!dts.empty()) {
                const size_t mid = dts.size() / 2;
                std::nth_element(dts.begin(), dts.begin() + ptrdiff_t(mid), dts.end());
                nominal_dt = dts[mid];
            }
        }
    }

    size_t ImuMeasurements::sampleCountThrough(const double time) const {
        if (!std::isfinite(time))
            return 0;
        const auto it = std::upper_bound(samples.begin(), samples.end(), time,
                                         [](double t, const ImuSample& s) { return t < s.time; });
        return static_cast<size_t>(it - samples.begin());
    }

    std::optional<Eigen::Vector3d> GpsTrack::positionAt(const double time,
                                                        const bool allow_extrapolation) const {
        if (samples.empty() || !std::isfinite(time))
            return std::nullopt;
        const double extrap = allow_extrapolation ? max_extrapolation : 0.0;
        if (samples.size() == 1) {
            if (std::abs(time - samples.front().time) <= extrap)
                return samples.front().position_enu;
            return std::nullopt;
        }
        if (time < samples.front().time) {
            if (samples.front().time - time <= extrap)
                return samples.front().position_enu;
            return std::nullopt;
        }
        if (time > samples.back().time) {
            if (time - samples.back().time <= extrap)
                return samples.back().position_enu;
            return std::nullopt;
        }
        const auto it = std::lower_bound(
            samples.begin(), samples.end(), time,
            [](const GpsEnuSample& s, const double t) { return s.time < t; });
        if (it == samples.end())
            return std::nullopt;
        if (it == samples.begin() || std::abs(it->time - time) <= 1e-9)
            return it->position_enu;
        const auto& a = *(it - 1);
        const auto& b = *it;
        const double dt = b.time - a.time;
        if (!(dt > 0.0) || dt > max_gap) {
            if (time - a.time <= extrap && time - a.time <= b.time - time)
                return a.position_enu;
            if (b.time - time <= extrap)
                return b.position_enu;
            return std::nullopt;
        }
        const double alpha = (time - a.time) / dt;
        return (1.0 - alpha) * a.position_enu + alpha * b.position_enu;
    }

    std::optional<RelativeRotationInterval> integrateRelativeRotation(
        const FrameMotion& previous,
        const FrameMotion& current,
        const Eigen::Vector3d& gyro_bias,
        const double max_dt,
        const double time_offset_s) {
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
        const double t0 = previous.timestamp + time_offset_s;
        const double t1 = current.timestamp + time_offset_s;

        const double effective_max_gap = std::max(src.max_gap, std::clamp(2.5 * src.nominal_dt, 0.02, 0.05));
        const double gap_inflate_thresh = std::max(0.012, 1.5 * src.nominal_dt);
        double var_acc = 0.0;
        auto add_step_var = [&](const double dt) {
            var_acc += src.gyro_noise * src.gyro_noise * dt;
            if (dt > gap_inflate_thresh) {
                // Inflate uncertainty over dropped IMU samples instead of trusting linear interpolation.
                const double excess = dt - gap_inflate_thresh;
                var_acc += (0.35 * excess) * (0.35 * excess);
            }
        };

        auto it = std::lower_bound(samples.begin(), samples.end(), t0,
                                   [](const ImuSample& s, double t) { return s.time < t; });
        if (it == samples.end() || it->time - t0 > effective_max_gap)
            return std::nullopt;

        // Midpoint SO(3) integration of body angular velocity in IMU frame.
        // R_prev_from_curr evolves via dR/dt = R * [omega]_x, so R_{curr <- prev} = R_prev_from_curr^T.
        Eigen::Matrix3d R_prev_from_curr = Eigen::Matrix3d::Identity();
        double t_cur = t0;
        Eigen::Vector3d w_prev = (it != samples.begin() ? std::prev(it)->angular_velocity : it->angular_velocity) - gyro_bias;

        for (; it != samples.end() && it->time <= t1; ++it) {
            const double dt = it->time - t_cur;
            if (dt < 0.0 || dt > effective_max_gap)
                return std::nullopt;
            const Eigen::Vector3d w_now = it->angular_velocity - gyro_bias;
            if (dt > 0.0) {
                const Eigen::Vector3d w_mid = 0.5 * (w_prev + w_now);
                R_prev_from_curr = R_prev_from_curr * expSO3(w_mid * dt);
                add_step_var(dt);
            }
            t_cur = it->time;
            w_prev = w_now;
        }

        if (t1 > t_cur) {
            const double dt = t1 - t_cur;
            if (dt > effective_max_gap)
                return std::nullopt;
            const Eigen::Vector3d w_end = (it != samples.end() ? (it->angular_velocity - gyro_bias) : w_prev);
            const Eigen::Vector3d w_mid = 0.5 * (w_prev + w_end);
            R_prev_from_curr = R_prev_from_curr * expSO3(w_mid * dt);
            add_step_var(dt);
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

    std::optional<Eigen::Vector3d> sampleAngularVelocity(
        const ImuMeasurements& imu,
        const double t_s,
        const Eigen::Vector3d& gyro_bias,
        const double window_half_s) {
        const auto& samples = imu.samples;
        if (samples.size() < 2 || !std::isfinite(t_s))
            return std::nullopt;
        if (t_s < samples.front().time - imu.max_gap || t_s > samples.back().time + imu.max_gap)
            return std::nullopt;
        const double t_lo = t_s - std::max(0.0, window_half_s);
        const double t_hi = t_s + std::max(0.0, window_half_s);
        auto it = std::lower_bound(samples.begin(), samples.end(), t_lo,
                                   [](const ImuSample& s, double t) { return s.time < t; });
        Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
        double weight_sum = 0.0;
        const double inv_half = window_half_s > 1e-6 ? (1.0 / window_half_s) : 0.0;
        for (; it != samples.end() && it->time <= t_hi; ++it) {
            const double u = std::abs(it->time - t_s) * inv_half;
            const double w = std::max(0.1, 1.0 - 0.5 * u);
            w_sum += w * (it->angular_velocity - gyro_bias);
            weight_sum += w;
        }
        if (weight_sum > 0.0) {
            const Eigen::Vector3d avg = w_sum / weight_sum;
            return avg.allFinite() ? std::optional<Eigen::Vector3d>(avg) : std::nullopt;
        }
        auto nearest = std::lower_bound(samples.begin(), samples.end(), t_s,
                                        [](const ImuSample& s, double t) { return s.time < t; });
        if (nearest == samples.end())
            --nearest;
        else if (nearest != samples.begin() &&
                 std::abs(std::prev(nearest)->time - t_s) < std::abs(nearest->time - t_s))
            --nearest;
        if (std::abs(nearest->time - t_s) > imu.max_gap)
            return std::nullopt;
        const Eigen::Vector3d w = nearest->angular_velocity - gyro_bias;
        return w.allFinite() ? std::optional<Eigen::Vector3d>(w) : std::nullopt;
    }

    ImuPreintInterval preintegrateImuInterval(
        const ImuMeasurements& imu,
        const double t0_s,
        const double t1_s,
        const Eigen::Vector3d& gyro_bias,
        const Eigen::Vector3d& accel_bias) {
        ImuPreintInterval out;
        const auto& samples = imu.samples;
        if (samples.size() < 2 || !std::isfinite(t0_s) || !std::isfinite(t1_s) || !(t1_s > t0_s) ||
            (t1_s - t0_s) > 4.0)
            return out;
        if (t0_s < samples.front().time - imu.max_gap || t1_s > samples.back().time + imu.max_gap)
            return out;
        const double ta = std::max(t0_s, samples.front().time);
        const double tb = std::min(t1_s, samples.back().time);
        if (!(tb > ta))
            return out;

        auto it = std::lower_bound(samples.begin(), samples.end(), ta,
                                   [](const ImuSample& s, double t) { return s.time < t; });
        if (it == samples.begin())
            ++it;
        if (it == samples.end())
            return out;

        const double gap_limit = std::max(0.05, imu.max_gap);
        double t_cur = ta;
        while (t_cur < tb && it != samples.end()) {
            const auto& l = *(it - 1);
            const auto& r = *it;
            const double t_end = std::min(r.time, tb);
            const double dt = t_end - t_cur;
            if (dt > 0.0 && r.time > l.time) {
                if ((r.time - l.time) > gap_limit)
                    return ImuPreintInterval{};
                const double u = std::clamp((0.5 * (t_cur + t_end) - l.time) / (r.time - l.time), 0.0, 1.0);
                const Eigen::Vector3d w = (1.0 - u) * l.angular_velocity + u * r.angular_velocity - gyro_bias;
                const Eigen::Vector3d a = (1.0 - u) * l.acceleration + u * r.acceleration - accel_bias;
                const Eigen::Matrix3d dR_half = expSO3(0.5 * w * dt);
                const Eigen::Matrix3d dR_mid = out.dR * dR_half;
                out.dp += out.dv * dt + 0.5 * (dR_mid * a) * dt * dt;
                out.dv += (dR_mid * a) * dt;
                out.dR = out.dR * (dR_half * dR_half);
                out.dt += dt;
            }
            t_cur = t_end;
            if (t_end >= r.time - 1e-12)
                ++it;
        }
        out.valid = (out.dt >= 0.95 * (tb - ta) && out.dt > 1e-4 && out.dp.allFinite() && out.dv.allFinite());
        return out;
    }

} // namespace lfs::slam::engine
