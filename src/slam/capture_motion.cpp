/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "capture_motion.hpp"
#include "engine/map.hpp"
#include "gpmf_metadata.hpp"
#include "recording_metadata.hpp"
#include "rig_frontend.hpp"
#include "srt_metadata.hpp"
#include "vi_mcap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <core/logger.hpp>
#include <iterator>
#include <map>
#include <numbers>
#include <set>
#include <span>

namespace lfs::slam {
    namespace {
        constexpr double kDegToRad = std::numbers::pi / 180.0;

        double quantile(std::vector<double> values, double fraction) {
            const size_t index = std::min(values.size() - 1, static_cast<size_t>(fraction * (values.size() - 1)));
            std::nth_element(values.begin(), values.begin() + index, values.end());
            return values[index];
        }

        // Integrate the reported 3D speed on the exact video interval. Never
        // extrapolate through the ends of the clip, a missing cue or a hover.
        std::optional<double> flightDistance(const std::vector<DjiFlightSample>& track, double start, double end) {
            auto next = std::upper_bound(track.begin(), track.end(), start,
                                         [](double t, const auto& sample) { return t < sample.time_s; });
            if (next == track.begin() || end > track.back().time_s)
                return std::nullopt;
            auto speed = [](const DjiFlightSample& sample) {
                if (!sample.horizontal_speed_mps || !sample.vertical_speed_mps ||
                    !(*sample.horizontal_speed_mps >= 0.0))
                    return 0.0;
                return std::hypot(*sample.horizontal_speed_mps, *sample.vertical_speed_mps);
            };
            double distance = 0.0;
            double v0 = speed(*std::prev(next));
            for (; next != track.end() && start < end; ++next) {
                const double t0 = std::prev(next)->time_s;
                const double dt = next->time_s - t0;
                const double v1 = speed(*next);
                if (!(dt > 0.0 && dt <= 1.5 && v0 >= 1.0 && v0 <= 60.0 && v1 >= 1.0 && v1 <= 60.0))
                    return std::nullopt;
                const double t1 = std::min(end, next->time_s);
                distance += (t1 - start) * std::lerp(v0, v1, (0.5 * (start + t1) - t0) / dt);
                start = t1;
                v0 = v1;
            }
            return distance;
        }

        Eigen::Vector3d estimateStationaryGyroBias(const std::vector<ViImuSample>& imu) {
            // Require genuine stationary windows (low gyro & accel variance and specific-force norm
            // near standard gravity) so slow continuous motion is never absorbed into startup bias.
            constexpr size_t kWindow = 25;
            constexpr double kGravity = 9.80665;
            if (imu.size() < 50)
                return Eigen::Vector3d::Zero();
            Eigen::Vector3d bg_sum = Eigen::Vector3d::Zero();
            size_t stationary_count = 0;
            for (size_t start = 0; start + kWindow <= imu.size(); start += kWindow) {
                Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
                Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
                bool ok = true;
                for (size_t i = 0; i < kWindow; ++i) {
                    const auto& raw = imu[start + i];
                    if (i > 0) {
                        const double dt = double(raw.timestamp_ns - imu[start + i - 1].timestamp_ns) * 1e-9;
                        if (!(dt > 0.0 && dt <= 0.05)) {
                            ok = false;
                            break;
                        }
                    }
                    const Eigen::Vector3d w(raw.gyro_radps[0], raw.gyro_radps[1], raw.gyro_radps[2]);
                    const Eigen::Vector3d a(raw.accel_mps2[0], raw.accel_mps2[1], raw.accel_mps2[2]);
                    if (!w.allFinite() || !a.allFinite()) {
                        ok = false;
                        break;
                    }
                    w_sum += w;
                    a_sum += a;
                }
                if (!ok)
                    continue;
                const Eigen::Vector3d w_mean = w_sum / double(kWindow);
                const Eigen::Vector3d a_mean = a_sum / double(kWindow);
                if (w_mean.norm() >= 0.05 || std::abs(a_mean.norm() - kGravity) >= 0.35)
                    continue;
                double w_var = 0.0;
                double a_var = 0.0;
                for (size_t i = 0; i < kWindow; ++i) {
                    const auto& raw = imu[start + i];
                    const Eigen::Vector3d w(raw.gyro_radps[0], raw.gyro_radps[1], raw.gyro_radps[2]);
                    const Eigen::Vector3d a(raw.accel_mps2[0], raw.accel_mps2[1], raw.accel_mps2[2]);
                    w_var += (w - w_mean).squaredNorm();
                    a_var += (a - a_mean).squaredNorm();
                }
                const double w_std = std::sqrt(w_var / double(kWindow));
                const double a_std = std::sqrt(a_var / double(kWindow));
                if (w_std < 0.015 && a_std < 0.25) {
                    bg_sum += w_sum;
                    stationary_count += kWindow;
                }
            }
            return stationary_count >= 50 ? Eigen::Vector3d(bg_sum / double(stationary_count))
                                          : Eigen::Vector3d::Zero();
        }

        std::shared_ptr<const engine::ImuMeasurements> buildViMcapImuMeasurements(
            const ViMcapMetadata& vi,
            const rig::RigFrontendOptions& rig,
            const double time_offset) {
            if (!vi.cameras[0].has_extrinsics || vi.imu.size() < 20)
                return nullptr;
            const Eigen::Vector3d bg = estimateStationaryGyroBias(vi.imu);

            const double origin_s = double(vi.start_time_ns) * 1e-9;
            std::vector<engine::ImuSample> samples;
            samples.reserve(vi.imu.size());
            std::vector<double> dts, gyro_diffs, accel_diffs;
            dts.reserve(vi.imu.size());
            for (const auto& raw : vi.imu) {
                engine::ImuSample s;
                s.time = (double(raw.timestamp_ns) * 1e-9 - origin_s) + time_offset;
                s.angular_velocity = Eigen::Vector3d(raw.gyro_radps[0], raw.gyro_radps[1], raw.gyro_radps[2]) - bg;
                s.acceleration = Eigen::Vector3d(raw.accel_mps2[0], raw.accel_mps2[1], raw.accel_mps2[2]);
                if (!std::isfinite(s.time) || !s.angular_velocity.allFinite() || !s.acceleration.allFinite())
                    continue;
                if (!samples.empty() && s.time <= samples.back().time)
                    continue;
                if (!samples.empty()) {
                    const double dt = s.time - samples.back().time;
                    if (dt > 1e-6 && dt < 0.25)
                        dts.push_back(dt);
                    if (dt < 0.025) {
                        for (int axis = 0; axis < 3; ++axis) {
                            gyro_diffs.push_back(std::abs(s.angular_velocity[axis] - samples.back().angular_velocity[axis]));
                            accel_diffs.push_back(std::abs(s.acceleration[axis] - samples.back().acceleration[axis]));
                        }
                    }
                }
                samples.push_back(s);
            }
            if (samples.size() < 20 || gyro_diffs.empty())
                return nullptr;
            const double median_dt = dts.empty() ? 0.01 : quantile(std::move(dts), 0.5);
            const double max_gap = std::clamp(2.5 * median_dt, 0.025, 0.049);
            const double gyro_noise = std::max(0.01 * kDegToRad, quantile(std::move(gyro_diffs), 0.5) / 0.9538725524);
            const double accel_noise = std::max(0.01, quantile(std::move(accel_diffs), 0.5) / 0.9538725524);
            Eigen::Matrix3d R_c0_imu;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_c0_imu(r, c) = vi.cameras[0].R_cam_imu[size_t(3 * r + c)];
            const Eigen::Vector3d t_c0_imu(
                vi.cameras[0].t_cam_imu[0], vi.cameras[0].t_cam_imu[1], vi.cameras[0].t_cam_imu[2]);
            const Eigen::Vector3d t_rig_imu = rig.cameras[0].R_sr.transpose() * (t_c0_imu - rig.cameras[0].t_sr);
            return std::make_shared<engine::ImuMeasurements>(
                std::move(samples),
                rig.cameras[0].R_sr.transpose() * R_c0_imu,
                gyro_noise, accel_noise, max_gap,
                "Calibrated visual-inertial MCAP IMU",
                t_rig_imu,
                true);
        }

        std::shared_ptr<const engine::ImuMeasurements> buildViMcapMonoImuMeasurements(
            const ViMcapMetadata& vi,
            const double time_offset) {
            if (vi.imu.size() < 20)
                return nullptr;
            const Eigen::Vector3d bg = estimateStationaryGyroBias(vi.imu);
            const double origin_s = double(vi.start_time_ns) * 1e-9;
            std::vector<engine::ImuSample> samples;
            samples.reserve(vi.imu.size());
            std::vector<double> dts, gyro_diffs, accel_diffs;
            dts.reserve(vi.imu.size());
            for (const auto& raw : vi.imu) {
                engine::ImuSample s;
                s.time = (double(raw.timestamp_ns) * 1e-9 - origin_s) + time_offset;
                s.angular_velocity = Eigen::Vector3d(raw.gyro_radps[0], raw.gyro_radps[1], raw.gyro_radps[2]) - bg;
                s.acceleration = Eigen::Vector3d(raw.accel_mps2[0], raw.accel_mps2[1], raw.accel_mps2[2]);
                if (!std::isfinite(s.time) || !s.angular_velocity.allFinite() || !s.acceleration.allFinite())
                    continue;
                if (!samples.empty() && s.time <= samples.back().time)
                    continue;
                if (!samples.empty()) {
                    const double dt = s.time - samples.back().time;
                    if (dt > 1e-6 && dt < 0.25)
                        dts.push_back(dt);
                    if (dt < 0.025) {
                        for (int axis = 0; axis < 3; ++axis) {
                            gyro_diffs.push_back(std::abs(s.angular_velocity[axis] - samples.back().angular_velocity[axis]));
                            accel_diffs.push_back(std::abs(s.acceleration[axis] - samples.back().acceleration[axis]));
                        }
                    }
                }
                samples.push_back(s);
            }
            if (samples.size() < 20 || gyro_diffs.empty())
                return nullptr;
            const double median_dt = dts.empty() ? 0.01 : quantile(std::move(dts), 0.5);
            const double max_gap = std::clamp(2.5 * median_dt, 0.025, 0.049);
            const double gyro_noise = std::max(0.01 * kDegToRad, quantile(std::move(gyro_diffs), 0.5) / 0.9538725524);
            const double accel_noise = std::max(0.01, quantile(std::move(accel_diffs), 0.5) / 0.9538725524);
            Eigen::Matrix3d R_c0_imu = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_c0_imu = Eigen::Vector3d::Zero();
            if (vi.cameras[0].has_extrinsics) {
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        R_c0_imu(r, c) = vi.cameras[0].R_cam_imu[size_t(3 * r + c)];
                t_c0_imu = Eigen::Vector3d(vi.cameras[0].t_cam_imu[0], vi.cameras[0].t_cam_imu[1], vi.cameras[0].t_cam_imu[2]);
            }
            return std::make_shared<engine::ImuMeasurements>(
                std::move(samples),
                R_c0_imu,
                gyro_noise, accel_noise, max_gap,
                vi.cameras[0].has_extrinsics ? "Calibrated monocular VI container IMU"
                                             : "Monocular VI container IMU (unverified extrinsics)",
                t_c0_imu,
                vi.cameras[0].has_extrinsics);
        }

        std::shared_ptr<const engine::GpsTrack> buildViMcapOdometryTrack(
            const ViMcapMetadata& vi,
            const double time_offset) {
            if (vi.odometry.size() < 2)
                return nullptr;
            auto track = std::make_shared<engine::GpsTrack>();
            track->samples.reserve(vi.odometry.size());
            std::vector<double> dts;
            dts.reserve(vi.odometry.size());
            const Eigen::Vector3d origin(vi.odometry.front().position[0],
                                         vi.odometry.front().position[1],
                                         vi.odometry.front().position[2]);
            if (!origin.allFinite())
                return nullptr;
            for (const auto& s : vi.odometry) {
                const double t = s.timestamp_s + time_offset;
                const Eigen::Vector3d p(s.position[0] - origin.x(),
                                        s.position[1] - origin.y(),
                                        s.position[2] - origin.z());
                if (!std::isfinite(t) || !p.allFinite() || p.norm() > 1e6)
                    continue;
                if (!track->samples.empty()) {
                    const double dt = t - track->samples.back().time;
                    if (!(dt > 1e-6))
                        continue;
                    if (dt < 5.0)
                        dts.push_back(dt);
                }
                track->samples.push_back({t, p});
            }
            if (track->samples.size() < 2)
                return nullptr;
            const double median_dt = dts.empty() ? 0.05 : quantile(std::move(dts), 0.5);
            track->max_gap = std::clamp(3.0 * median_dt, 0.5, 5.0);
            track->max_extrapolation = std::clamp(median_dt, 0.1, 1.0);
            return track;
        }

        std::shared_ptr<const engine::ImuMeasurements> buildInsta360ImuMeasurements(
            const InsvMetadata& capture,
            const rig::RigFrontendOptions& rig,
            const double time_offset) {
            if (!capture.maker || capture.maker->camera_type != "Antigravity A1" ||
                capture.maker->is_raw_gyro != true || !capture.maker->first_frame_timestamp_raw ||
                !capture.imu.timestamp_units_verified_by_public_parser || !capture.imu.scale_units_verified_by_public_parser ||
                !capture.imu.accelerometer_range_g || !capture.imu.gyroscope_range_deg_per_second ||
                capture.imu.samples.size() < 2)
                return nullptr;

            std::vector<engine::ImuSample> samples;
            samples.reserve(capture.imu.samples.size());
            const double first_frame = *capture.maker->first_frame_timestamp_raw * 1e-6;
            std::vector<double> dts, gyro_differences, acceleration_differences;
            for (const auto& raw : capture.imu.samples) {
                engine::ImuSample sample;
                sample.time = (raw.timestamp_seconds - first_frame) + time_offset;
                for (int axis = 0; axis < 3; ++axis) {
                    sample.angular_velocity[axis] = raw.gyroscope_deg_per_second[axis] * kDegToRad;
                    sample.acceleration[axis] = raw.accelerometer_g[axis] * 9.80665;
                }
                if (!samples.empty()) {
                    const double dt = sample.time - samples.back().time;
                    if (dt > 1e-6 && dt < 0.25)
                        dts.push_back(dt);
                    if (dt < 0.002) {
                        for (int axis = 0; axis < 3; ++axis) {
                            gyro_differences.push_back(std::abs(sample.angular_velocity[axis] - samples.back().angular_velocity[axis]));
                            acceleration_differences.push_back(std::abs(sample.acceleration[axis] - samples.back().acceleration[axis]));
                        }
                    }
                }
                samples.push_back(sample);
            }
            if (gyro_differences.empty())
                return nullptr;
            const double median_dt = dts.empty() ? 0.001 : quantile(std::move(dts), 0.5);
            const double max_gap = std::clamp(2.5 * median_dt, 0.01, 0.049);
            const double gyro_noise = std::max(0.01 * kDegToRad, quantile(std::move(gyro_differences), 0.5) / 0.9538725524);
            const double acceleration_noise = std::max(0.01, quantile(std::move(acceleration_differences), 0.5) / 0.9538725524);
            Eigen::Matrix3d lens_from_imu;
            lens_from_imu << 1, 0, 0,
                0, 0, 1,
                0, -1, 0;
            return std::make_shared<engine::ImuMeasurements>(
                std::move(samples),
                rig.cameras[0].R_sr.transpose() * lens_from_imu,
                gyro_noise, acceleration_noise, max_gap,
                "A1 raw IMU; first_frame_timestamp_us; lens0=[X,Z,-Y]");
        }

        Eigen::Vector3d interpGpmfVec(const std::vector<GpmfVecSample>& samples, const double t) {
            if (samples.empty())
                return Eigen::Vector3d::Zero();
            if (t <= samples.front().time_s)
                return samples.front().value;
            if (t >= samples.back().time_s)
                return samples.back().value;
            const auto it = std::lower_bound(samples.begin(), samples.end(), t,
                                             [](const GpmfVecSample& s, double v) { return s.time_s < v; });
            if (it == samples.begin())
                return it->value;
            const auto prev = std::prev(it);
            const double span = it->time_s - prev->time_s;
            if (!(span > 1e-9))
                return it->value;
            const double u = std::clamp((t - prev->time_s) / span, 0.0, 1.0);
            return (1.0 - u) * prev->value + u * it->value;
        }

        Eigen::Vector3d estimateGpmfStationaryGyroBias(const std::vector<engine::ImuSample>& samples) {
            constexpr size_t kWindow = 25;
            constexpr double kGravity = 9.80665;
            if (samples.size() < 50)
                return Eigen::Vector3d::Zero();
            Eigen::Vector3d bg_sum = Eigen::Vector3d::Zero();
            size_t stationary_count = 0;
            for (size_t start = 0; start + kWindow <= samples.size(); start += kWindow) {
                Eigen::Vector3d w_sum = Eigen::Vector3d::Zero();
                Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
                bool ok = true;
                for (size_t i = 0; i < kWindow; ++i) {
                    const auto& s = samples[start + i];
                    if (i > 0) {
                        const double dt = s.time - samples[start + i - 1].time;
                        if (!(dt > 0.0 && dt <= 0.05)) {
                            ok = false;
                            break;
                        }
                    }
                    if (!s.angular_velocity.allFinite() || !s.acceleration.allFinite()) {
                        ok = false;
                        break;
                    }
                    w_sum += s.angular_velocity;
                    a_sum += s.acceleration;
                }
                if (!ok)
                    continue;
                const Eigen::Vector3d w_mean = w_sum / double(kWindow);
                const Eigen::Vector3d a_mean = a_sum / double(kWindow);
                if (w_mean.norm() >= 0.05 || std::abs(a_mean.norm() - kGravity) >= 0.35)
                    continue;
                double w_var = 0.0;
                double a_var = 0.0;
                for (size_t i = 0; i < kWindow; ++i) {
                    w_var += (samples[start + i].angular_velocity - w_mean).squaredNorm();
                    a_var += (samples[start + i].acceleration - a_mean).squaredNorm();
                }
                if (std::sqrt(w_var / double(kWindow)) < 0.015 &&
                    std::sqrt(a_var / double(kWindow)) < 0.25) {
                    bg_sum += w_sum;
                    stationary_count += kWindow;
                }
            }
            return stationary_count >= 50 ? Eigen::Vector3d(bg_sum / double(stationary_count))
                                          : Eigen::Vector3d::Zero();
        }

        std::shared_ptr<const engine::ImuMeasurements> buildGpmfImuMeasurements(
            const GpmfMetadata& gpmf,
            const Eigen::Matrix3d& rig_from_cam0,
            const double time_offset) {
            if (!gpmf.usableGyro())
                return nullptr;
            const bool have_accel = gpmf.accelerometer.size() >= 20;
            std::vector<engine::ImuSample> samples;
            samples.reserve(gpmf.gyroscope.size());
            std::vector<double> dts, gyro_diffs, accel_diffs;
            dts.reserve(gpmf.gyroscope.size());
            for (const auto& g : gpmf.gyroscope) {
                engine::ImuSample s;
                s.time = g.time_s + time_offset;
                s.angular_velocity = g.value;
                s.acceleration = have_accel ? interpGpmfVec(gpmf.accelerometer, g.time_s) : Eigen::Vector3d::Zero();
                if (!std::isfinite(s.time) || !s.angular_velocity.allFinite() || !s.acceleration.allFinite())
                    continue;
                if (!samples.empty() && s.time <= samples.back().time)
                    continue;
                if (!samples.empty()) {
                    const double dt = s.time - samples.back().time;
                    if (dt > 1e-6 && dt < 0.25)
                        dts.push_back(dt);
                    if (dt < 0.025) {
                        for (int axis = 0; axis < 3; ++axis) {
                            gyro_diffs.push_back(std::abs(s.angular_velocity[axis] - samples.back().angular_velocity[axis]));
                            if (have_accel)
                                accel_diffs.push_back(std::abs(s.acceleration[axis] - samples.back().acceleration[axis]));
                        }
                    }
                }
                samples.push_back(s);
            }
            if (samples.size() < 20 || gyro_diffs.empty())
                return nullptr;
            if (have_accel) {
                const Eigen::Vector3d bg = estimateGpmfStationaryGyroBias(samples);
                if (bg.squaredNorm() > 0.0) {
                    for (auto& s : samples)
                        s.angular_velocity -= bg;
                }
            }
            const double median_dt = dts.empty() ? 0.005 : quantile(std::move(dts), 0.5);
            const double max_gap = std::clamp(2.5 * median_dt, 0.025, 0.049);
            const double gyro_noise = std::max(0.01 * kDegToRad, quantile(std::move(gyro_diffs), 0.5) / 0.9538725524);
            const double accel_noise = accel_diffs.empty()
                                           ? 0.05
                                           : std::max(0.01, quantile(std::move(accel_diffs), 0.5) / 0.9538725524);
            return std::make_shared<engine::ImuMeasurements>(
                std::move(samples),
                rig_from_cam0,
                gyro_noise, accel_noise, max_gap,
                "Embedded GPMF telemetry IMU (ORIN-mapped OpenCV camera frame)",
                Eigen::Vector3d::Zero(),
                false);
        }

        std::shared_ptr<const engine::GpsTrack> buildGpmfGpsTrack(
            const GpmfMetadata& gpmf,
            const double time_offset,
            std::optional<std::array<double, 3>>& origin_lla) {
            if (gpmf.gps.size() < 2)
                return nullptr;
            struct Fix {
                double t_s = 0.0;
                double lat = 0.0;
                double lon = 0.0;
                double alt = 0.0;
            };
            std::vector<Fix> valid;
            valid.reserve(gpmf.gps.size());
            for (const auto& s : gpmf.gps) {
                if (s.fix < 2 || s.dop > 15.0)
                    continue;
                if (!std::isfinite(s.time_s) || !std::isfinite(s.lat_deg) ||
                    !std::isfinite(s.lon_deg) || !std::isfinite(s.alt_m))
                    continue;
                if (std::abs(s.lat_deg) > 90.0 || std::abs(s.lon_deg) > 180.0)
                    continue;
                if (std::abs(s.lat_deg) <= 1e-6 && std::abs(s.lon_deg) <= 1e-6)
                    continue;
                valid.push_back({s.time_s + time_offset, s.lat_deg, s.lon_deg, s.alt_m});
            }
            if (valid.size() < 2)
                return nullptr;
            std::stable_sort(valid.begin(), valid.end(),
                             [](const Fix& a, const Fix& b) { return a.t_s < b.t_s; });
            if (!origin_lla)
                origin_lla = std::array<double, 3>{valid.front().lat, valid.front().lon, valid.front().alt};

            constexpr double kWgs84A = 6378137.0;
            constexpr double kWgs84F = 1.0 / 298.257223563;
            constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
            const double lat0_rad = (*origin_lla)[0] * kDegToRad;
            const double s_lat = std::sin(lat0_rad);
            const double c_lat = std::cos(lat0_rad);
            const double denom = std::sqrt(1.0 - kWgs84E2 * s_lat * s_lat);
            const double rn = kWgs84A / denom;
            const double rm = rn * (1.0 - kWgs84E2) / (1.0 - kWgs84E2 * s_lat * s_lat);

            auto track = std::make_shared<engine::GpsTrack>();
            track->samples.reserve(valid.size());
            std::vector<double> dts;
            dts.reserve(valid.size());
            for (const auto& f : valid) {
                const double east = (f.lon - (*origin_lla)[1]) * kDegToRad * rn * c_lat;
                const double north = (f.lat - (*origin_lla)[0]) * kDegToRad * rm;
                const double up = f.alt - (*origin_lla)[2];
                const Eigen::Vector3d enu(east, north, up);
                if (!enu.allFinite() || enu.norm() > 1e6)
                    continue;
                if (!track->samples.empty()) {
                    const double dt = f.t_s - track->samples.back().time;
                    if (!(dt > 1e-6))
                        continue;
                    if (dt < 30.0)
                        dts.push_back(dt);
                }
                track->samples.push_back({f.t_s, enu});
            }
            if (track->samples.size() < 2)
                return nullptr;
            const double median_dt = dts.empty() ? 1.0 : quantile(std::move(dts), 0.5);
            track->max_gap = std::clamp(2.5 * median_dt, 2.0, 6.0);
            track->max_extrapolation = std::clamp(median_dt, 1.0, 2.0);
            return track;
        }

        struct RawGpsFix {
            double unix_s = 0.0;
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            double alt_m = 0.0;
        };

        std::shared_ptr<const engine::GpsTrack> buildInsta360GpsTrack(
            const InsvMetadata& capture,
            const double time_offset,
            std::optional<std::array<double, 3>>& origin_lla) {
            if (!capture.gps.usable_fix_present || capture.gps.samples.empty())
                return nullptr;

            std::vector<RawGpsFix> valid;
            valid.reserve(capture.gps.samples.size());
            for (const auto& s : capture.gps.samples) {
                if (s.fix != 'A')
                    continue;
                if (!std::isfinite(s.unix_timestamp) || !std::isfinite(s.latitude_degrees) ||
                    !std::isfinite(s.longitude_degrees) || !std::isfinite(s.altitude_m))
                    continue;
                if (std::abs(s.latitude_degrees) > 90.0 || std::abs(s.longitude_degrees) > 180.0)
                    continue;
                if (std::abs(s.latitude_degrees) <= 1e-6 && std::abs(s.longitude_degrees) <= 1e-6)
                    continue;
                valid.push_back({s.unix_timestamp, s.latitude_degrees, s.longitude_degrees, s.altitude_m});
            }
            if (valid.size() < 2)
                return nullptr;

            std::stable_sort(valid.begin(), valid.end(),
                             [](const RawGpsFix& a, const RawGpsFix& b) { return a.unix_s < b.unix_s; });

            // Merge duplicate / sample-and-hold timestamps so interpolation always sees strictly increasing times.
            std::vector<RawGpsFix> dedup;
            dedup.reserve(valid.size());
            for (size_t i = 0; i < valid.size();) {
                size_t j = i + 1;
                double lat_sum = valid[i].lat_deg;
                double lon_sum = valid[i].lon_deg;
                double alt_sum = valid[i].alt_m;
                while (j < valid.size() && valid[j].unix_s - valid[i].unix_s <= 1e-6) {
                    lat_sum += valid[j].lat_deg;
                    lon_sum += valid[j].lon_deg;
                    alt_sum += valid[j].alt_m;
                    ++j;
                }
                const double inv_n = 1.0 / double(j - i);
                dedup.push_back({valid[i].unix_s, lat_sum * inv_n, lon_sum * inv_n, alt_sum * inv_n});
                i = j;
            }
            if (dedup.size() < 2)
                return nullptr;

            const double first_ts = dedup.front().unix_s;
            const double last_ts = dedup.back().unix_s;
            double unix_origin_s = first_ts;
            bool anchored_by_header = false;
            if (capture.maker && capture.maker->first_gps_timestamp_raw) {
                const uint64_t raw = *capture.maker->first_gps_timestamp_raw;
                double cand = double(raw);
                if (raw >= 100000000000000ull)
                    cand *= 1e-6;
                else if (raw >= 100000000000ull)
                    cand *= 1e-3;
                if (std::isfinite(cand) && cand >= first_ts - 600.0 && cand <= first_ts + 15.0) {
                    unix_origin_s = cand;
                    anchored_by_header = true;
                }
            }
            if ((!anchored_by_header || std::abs(unix_origin_s - first_ts) < 1.0) &&
                capture.maker && capture.maker->total_time_raw &&
                *capture.maker->total_time_raw >= 10) {
                const double gps_span_s = last_ts - first_ts;
                if (gps_span_s < 0.75 * double(*capture.maker->total_time_raw))
                    return nullptr;
            }

            if (!origin_lla)
                origin_lla = std::array<double, 3>{dedup.front().lat_deg, dedup.front().lon_deg, dedup.front().alt_m};

            constexpr double kWgs84A = 6378137.0;
            constexpr double kWgs84F = 1.0 / 298.257223563;
            constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
            const double lat0_rad = (*origin_lla)[0] * kDegToRad;
            const double s_lat = std::sin(lat0_rad);
            const double c_lat = std::cos(lat0_rad);
            const double denom = std::sqrt(1.0 - kWgs84E2 * s_lat * s_lat);
            const double rn = kWgs84A / denom;
            const double rm = rn * (1.0 - kWgs84E2) / (1.0 - kWgs84E2 * s_lat * s_lat);

            auto track = std::make_shared<engine::GpsTrack>();
            track->samples.reserve(dedup.size());
            std::vector<double> dts;
            dts.reserve(dedup.size());
            for (const auto& f : dedup) {
                const double east = (f.lon_deg - (*origin_lla)[1]) * kDegToRad * rn * c_lat;
                const double north = (f.lat_deg - (*origin_lla)[0]) * kDegToRad * rm;
                const double up = f.alt_m - (*origin_lla)[2];
                const double t_s = (f.unix_s - unix_origin_s) + time_offset;
                if (!std::isfinite(t_s) || !std::isfinite(east) || !std::isfinite(north) || !std::isfinite(up))
                    continue;
                const Eigen::Vector3d enu(east, north, up);
                if (enu.norm() > 1e6)
                    continue;
                if (!track->samples.empty()) {
                    const double dt = t_s - track->samples.back().time;
                    if (!(dt > 1e-6))
                        continue;
                    if (dt < 30.0)
                        dts.push_back(dt);
                }
                track->samples.push_back({t_s, enu});
            }
            if (track->samples.size() < 2)
                return nullptr;

            const double median_dt = dts.empty() ? 1.0 : quantile(std::move(dts), 0.5);
            track->max_gap = std::clamp(2.5 * median_dt, 2.0, 6.0);
            track->max_extrapolation = std::clamp(median_dt, 1.0, 2.0);
            return track;
        }

        double wrapLongitudeDiffDeg(const double dlon) {
            if (dlon > 180.0)
                return dlon - 360.0;
            if (dlon < -180.0)
                return dlon + 360.0;
            return dlon;
        }

        std::shared_ptr<const engine::GpsTrack> buildSrtGpsTrack(
            const SrtMetadata& srt,
            const double time_offset,
            std::optional<std::array<double, 3>>& origin_lla) {
            if (!srt.recognized || srt.gps.size() < 2)
                return nullptr;
            struct Fix {
                double t_s = 0.0;
                double lat = 0.0;
                double lon = 0.0;
                double alt = 0.0;
            };
            std::vector<Fix> valid;
            valid.reserve(srt.gps.size());
            for (const auto& s : srt.gps) {
                if (!std::isfinite(s.time_s) || !std::isfinite(s.lat_deg) ||
                    !std::isfinite(s.lon_deg) || !std::isfinite(s.alt_m))
                    continue;
                if (std::abs(s.lat_deg) > 90.0 || std::abs(s.lon_deg) > 180.0)
                    continue;
                if (std::abs(s.lat_deg) <= 1e-6 && std::abs(s.lon_deg) <= 1e-6)
                    continue;
                valid.push_back({s.time_s + time_offset, s.lat_deg, s.lon_deg, s.alt_m});
            }
            if (valid.size() < 2)
                return nullptr;
            std::stable_sort(valid.begin(), valid.end(),
                             [](const Fix& a, const Fix& b) { return a.t_s < b.t_s; });
            if (!origin_lla)
                origin_lla = std::array<double, 3>{valid.front().lat, valid.front().lon, valid.front().alt};

            constexpr double kWgs84A = 6378137.0;
            constexpr double kWgs84F = 1.0 / 298.257223563;
            constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
            const double lat0_rad = (*origin_lla)[0] * kDegToRad;
            const double s_lat = std::sin(lat0_rad);
            const double c_lat = std::cos(lat0_rad);
            const double denom = std::sqrt(1.0 - kWgs84E2 * s_lat * s_lat);
            const double rn = kWgs84A / denom;
            const double rm = rn * (1.0 - kWgs84E2) / (1.0 - kWgs84E2 * s_lat * s_lat);

            auto track = std::make_shared<engine::GpsTrack>();
            track->samples.reserve(valid.size());
            std::vector<double> dts;
            dts.reserve(valid.size());
            for (const auto& f : valid) {
                const double east = wrapLongitudeDiffDeg(f.lon - (*origin_lla)[1]) * kDegToRad * rn * c_lat;
                const double north = (f.lat - (*origin_lla)[0]) * kDegToRad * rm;
                const double up = f.alt - (*origin_lla)[2];
                const Eigen::Vector3d enu(east, north, up);
                if (!enu.allFinite() || enu.norm() > 1e6)
                    continue;
                if (!track->samples.empty()) {
                    const double dt = f.t_s - track->samples.back().time;
                    if (!(dt > 1e-6))
                        continue;
                    if (dt < 30.0)
                        dts.push_back(dt);
                }
                track->samples.push_back({f.t_s, enu});
            }
            if (track->samples.size() < 2)
                return nullptr;
            const double median_dt = dts.empty() ? 1.0 : quantile(std::move(dts), 0.5);
            track->max_gap = std::clamp(3.0 * median_dt, 3.0, 10.0);
            track->max_extrapolation = std::clamp(2.0 * median_dt, 2.0, 4.0);
            return track;
        }
        Eigen::Matrix3d osmoCam0FromImu(const osmo::OsmoTelemetry& tel) {
            // Applies factory-calibrated cam_imu_extri_q (cam_imu_cali_enable == 1) when present
            // and within physical bounds, falling back to the verified schema axis permutation:
            //   dvtm_oq101.proto stream 0: +X_cam = -Y_imu, +Y_cam = +Z_imu (down), +Z_cam = -X_imu
            //   dvtm_OQ102.proto stream 0: +X_cam = +Y_imu, +Y_cam = +Z_imu (down), +Z_cam = +X_imu
            const auto flat = osmo::calibrated_stream0_from_imu(tel);
            Eigen::Matrix3d R;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R(r, c) = flat[size_t(3 * r + c)];
            return R;
        }

        std::shared_ptr<const engine::ImuMeasurements> buildOsmoImuMeasurements(
            const osmo::OsmoTelemetry& tel,
            const rig::RigFrontendOptions* rig,
            const double time_offset) {
            if (!tel.usableImu())
                return nullptr;
            std::vector<engine::ImuSample> samples;
            samples.reserve(tel.imu.size());
            std::vector<double> dts, gyro_diffs, accel_diffs;
            dts.reserve(tel.imu.size());
            for (const auto& raw : tel.imu) {
                engine::ImuSample s;
                s.time = raw.time_s + time_offset;
                s.angular_velocity = Eigen::Vector3d(raw.gyro_radps[0], raw.gyro_radps[1], raw.gyro_radps[2]);
                s.acceleration = Eigen::Vector3d(raw.accel_mps2[0], raw.accel_mps2[1], raw.accel_mps2[2]);
                if (!std::isfinite(s.time) || !s.angular_velocity.allFinite() || !s.acceleration.allFinite())
                    continue;
                if (!samples.empty() && s.time <= samples.back().time)
                    continue;
                if (!samples.empty()) {
                    const double dt = s.time - samples.back().time;
                    if (dt > 1e-6 && dt < 0.25)
                        dts.push_back(dt);
                    if (dt < 0.025) {
                        for (int axis = 0; axis < 3; ++axis) {
                            gyro_diffs.push_back(std::abs(s.angular_velocity[axis] - samples.back().angular_velocity[axis]));
                            accel_diffs.push_back(std::abs(s.acceleration[axis] - samples.back().acceleration[axis]));
                        }
                    }
                }
                samples.push_back(s);
            }
            if (samples.size() < 100 || gyro_diffs.empty())
                return nullptr;
            if (tel.has_raw_imu) {
                const Eigen::Vector3d bg = estimateGpmfStationaryGyroBias(samples);
                if (bg.squaredNorm() > 0.0) {
                    for (auto& s : samples)
                        s.angular_velocity -= bg;
                }
            }
            const double median_dt = dts.empty() ? 0.001 : quantile(std::move(dts), 0.5);
            const double max_gap = std::clamp(2.5 * median_dt, 0.025, 0.049);
            const double gyro_noise = std::max(0.01 * kDegToRad, quantile(std::move(gyro_diffs), 0.5) / 0.9538725524);
            const double accel_noise = accel_diffs.empty()
                                           ? 0.05
                                           : std::max(0.01, quantile(std::move(accel_diffs), 0.5) / 0.9538725524);
            const Eigen::Matrix3d R_s0_imu = osmoCam0FromImu(tel);
            size_t stream0_cam = 0;
            if (rig &&
                rig->cameras[0].video_stream_index >= 0 &&
                rig->cameras[1].video_stream_index >= 0 &&
                rig->cameras[1].video_stream_index < rig->cameras[0].video_stream_index) {
                stream0_cam = 1;
            }
            const Eigen::Matrix3d R_rig_imu =
                rig ? Eigen::Matrix3d(rig->cameras[stream0_cam].R_sr.transpose() * R_s0_imu)
                    : R_s0_imu;
            const std::string provenance =
                tel.has_raw_imu
                    ? ("DJI " + (tel.product.empty() ? std::string("Osmo 360 II") : tel.product) + " 1000 Hz raw IMU")
                    : ("DJI " + (tel.product.empty() ? std::string("Osmo 360") : tel.product) +
                       " 1000 Hz attitude-derived gyro + accelerometer");
            return std::make_shared<engine::ImuMeasurements>(
                std::move(samples),
                R_rig_imu,
                gyro_noise, accel_noise, max_gap,
                provenance,
                Eigen::Vector3d::Zero(),
                true);
        }

        std::shared_ptr<const engine::GpsTrack> buildOsmoGpsTrack(
            const osmo::OsmoTelemetry& tel,
            const double time_offset,
            std::optional<std::array<double, 3>>& origin_lla) {
            if (!tel.usableGps())
                return nullptr;
            struct Fix {
                double t_s = 0.0;
                double lat = 0.0;
                double lon = 0.0;
                double alt = 0.0;
            };
            std::vector<Fix> valid;
            valid.reserve(tel.gps.size());
            for (const auto& s : tel.gps) {
                if (!std::isfinite(s.time_s) || !std::isfinite(s.lat_deg) ||
                    !std::isfinite(s.lon_deg) || !std::isfinite(s.alt_m))
                    continue;
                if (std::abs(s.lat_deg) > 90.0 || std::abs(s.lon_deg) > 180.0)
                    continue;
                if (std::abs(s.lat_deg) <= 1e-6 && std::abs(s.lon_deg) <= 1e-6)
                    continue;
                valid.push_back({s.time_s + time_offset, s.lat_deg, s.lon_deg, s.alt_m});
            }
            if (valid.size() < 2)
                return nullptr;
            std::stable_sort(valid.begin(), valid.end(),
                             [](const Fix& a, const Fix& b) { return a.t_s < b.t_s; });
            if (!origin_lla)
                origin_lla = std::array<double, 3>{valid.front().lat, valid.front().lon, valid.front().alt};

            constexpr double kWgs84A = 6378137.0;
            constexpr double kWgs84F = 1.0 / 298.257223563;
            constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
            const double lat0_rad = (*origin_lla)[0] * kDegToRad;
            const double s_lat = std::sin(lat0_rad);
            const double c_lat = std::cos(lat0_rad);
            const double denom = std::sqrt(1.0 - kWgs84E2 * s_lat * s_lat);
            const double rn = kWgs84A / denom;
            const double rm = rn * (1.0 - kWgs84E2) / (1.0 - kWgs84E2 * s_lat * s_lat);

            auto track = std::make_shared<engine::GpsTrack>();
            track->samples.reserve(valid.size());
            std::vector<double> dts;
            dts.reserve(valid.size());
            for (const auto& f : valid) {
                const double east = wrapLongitudeDiffDeg(f.lon - (*origin_lla)[1]) * kDegToRad * rn * c_lat;
                const double north = (f.lat - (*origin_lla)[0]) * kDegToRad * rm;
                const double up = f.alt - (*origin_lla)[2];
                const Eigen::Vector3d enu(east, north, up);
                if (!enu.allFinite() || enu.norm() > 1e6)
                    continue;
                if (!track->samples.empty()) {
                    const double dt = f.t_s - track->samples.back().time;
                    if (!(dt > 1e-6))
                        continue;
                    if (dt < 30.0)
                        dts.push_back(dt);
                }
                track->samples.push_back({f.t_s, enu});
            }
            if (track->samples.size() < 2)
                return nullptr;
            const double median_dt = dts.empty() ? 1.0 : quantile(std::move(dts), 0.5);
            track->max_gap = std::clamp(2.5 * median_dt, 2.0, 6.0);
            track->max_extrapolation = std::clamp(median_dt, 1.0, 2.0);
            return track;
        }
    } // namespace

    CaptureMotion::CaptureMotion(bool enabled, const RecordingMetadata* metadata, const rig::RigFrontendOptions* rig)
        : requested_(enabled) {
        if (!enabled) {
            source_status_ = "Capture motion disabled";
            return;
        }
        if (metadata && metadata->insta360) {
            std::optional<std::array<double, 3>> origin_lla;
            gps_track_ = buildInsta360GpsTrack(*metadata->insta360, 0.0, origin_lla);
            if (origin_lla)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        } else if (metadata && metadata->gpmf) {
            std::optional<std::array<double, 3>> origin_lla;
            gps_track_ = buildGpmfGpsTrack(*metadata->gpmf, 0.0, origin_lla);
            if (origin_lla)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        } else if (metadata && metadata->dji_osmo_telemetry) {
            std::optional<std::array<double, 3>> origin_lla;
            gps_track_ = buildOsmoGpsTrack(*metadata->dji_osmo_telemetry, 0.0, origin_lla);
            if (origin_lla)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        }
        if (!gps_track_ && metadata && metadata->srt) {
            std::optional<std::array<double, 3>> origin_lla;
            gps_track_ = buildSrtGpsTrack(*metadata->srt, 0.0, origin_lla);
            if (origin_lla)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        }
        if (metadata && metadata->vi_mcap && !metadata->vi_mcap->odometry.empty()) {
            odom_track_ = buildViMcapOdometryTrack(*metadata->vi_mcap, 0.0);
        }
        if (!rig) {
            if (metadata && metadata->vi_mcap) {
                if (auto imu = buildViMcapMonoImuMeasurements(*metadata->vi_mcap, 0.0)) {
                    const bool cal = metadata->vi_mcap->cameras[0].has_extrinsics;
                    source_ = std::move(imu);
                    calibrated_vi_ = cal;
                    qualified_ = cal;
                    qualified_at_ = cal ? 0.0 : -1.0;
                    gpmf_imu_ = !cal;
                    source_status_ = cal ? "Calibrated visual-inertial gyroscope active"
                                         : "Checking monocular container gyro axes and timing against visual motion";
                    return;
                }
            }
            if (metadata && metadata->gpmf) {
                if (auto imu = buildGpmfImuMeasurements(*metadata->gpmf, Eigen::Matrix3d::Identity(), 0.0)) {
                    source_ = std::move(imu);
                    gpmf_imu_ = true;
                    source_status_ = "Checking embedded GPMF gyro axes and timing against visual motion";
                    return;
                }
            }
            if (metadata && metadata->dji_osmo_telemetry) {
                if (auto imu = buildOsmoImuMeasurements(*metadata->dji_osmo_telemetry, nullptr, 0.0)) {
                    source_ = std::move(imu);
                    gpmf_imu_ = true;
                    source_status_ = "Checking DJI Osmo 360 IMU axes and timing against visual motion";
                    return;
                }
            }
            source_status_ = odom_track_
                                 ? "Container metric odometry position prior active"
                                 : (gps_track_ ? "Companion SRT GPS telemetry active" : "Waiting for supported DJI attitude");
            return;
        }
        source_status_ = "No qualified raw IMU profile for this camera";
        if (metadata && metadata->vi_mcap) {
            if (auto imu = buildViMcapImuMeasurements(*metadata->vi_mcap, *rig, 0.0)) {
                source_ = std::move(imu);
                calibrated_vi_ = true;
                qualified_ = true;
                qualified_at_ = 0.0;
                source_status_ = "Calibrated visual-inertial gyroscope active";
                return;
            }
        }
        if (metadata && metadata->insta360) {
            if (auto imu = buildInsta360ImuMeasurements(*metadata->insta360, *rig, 0.0)) {
                source_ = std::move(imu);
                source_status_ = "Checking raw gyro axes and timing against visual motion";
                return;
            }
        }
        if (metadata && metadata->dji_osmo_telemetry) {
            if (auto imu = buildOsmoImuMeasurements(*metadata->dji_osmo_telemetry, rig, 0.0)) {
                source_ = std::move(imu);
                gpmf_imu_ = true;
                source_status_ = "Checking DJI Osmo 360 IMU axes and timing against visual motion";
                return;
            }
        }
        if (metadata && metadata->gpmf) {
            if (auto imu = buildGpmfImuMeasurements(*metadata->gpmf, rig->cameras[0].R_sr.transpose(), 0.0)) {
                source_ = std::move(imu);
                gpmf_imu_ = true;
                source_status_ = "Checking embedded GPMF gyro axes and timing against visual motion";
            }
        }
    }

    void CaptureMotion::setGpmfSource(const std::shared_ptr<const GpmfMetadata>& gpmf,
                                      const Eigen::Matrix3d& rig_from_cam0,
                                      const double time_offset) {
        anchor_.reset();
        anchor_rotation_ = Eigen::Matrix3d::Identity();
        if (!requested_)
            return;
        source_.reset();
        gps_track_.reset();
        odom_track_.reset();
        qualified_ = false;
        calibrated_vi_ = false;
        gpmf_imu_ = false;
        errors_.clear();
        duration_ = 0.0;
        rotation_ = 0.0;
        rotation_square_ = 0.0;
        error_square_ = 0.0;
        median_error_ = 0.0;
        p95_error_ = 0.0;
        qualified_at_ = -1.0;
        rejected_intervals_ = 0;
        source_status_ = "No qualified raw IMU profile for this camera";
        if (!gpmf)
            return;
        std::optional<std::array<double, 3>> origin_lla;
        if (gps_origin_)
            origin_lla = std::array<double, 3>{gps_origin_->lat_deg, gps_origin_->lon_deg, gps_origin_->alt_m};
        gps_track_ = buildGpmfGpsTrack(*gpmf, time_offset, origin_lla);
        if (origin_lla && !gps_origin_)
            gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        if (auto imu = buildGpmfImuMeasurements(*gpmf, rig_from_cam0, time_offset)) {
            source_ = std::move(imu);
            gpmf_imu_ = true;
            source_status_ = "Checking embedded GPMF gyro axes and timing against visual motion";
        }
    }

    void CaptureMotion::setGpsOrigin(double lat_deg, double lon_deg, double alt_m) {
        if (std::isfinite(lat_deg) && std::isfinite(lon_deg) && std::isfinite(alt_m))
            gps_origin_ = GpsOrigin{lat_deg, lon_deg, alt_m};
    }

    void CaptureMotion::setSrtSource(const std::shared_ptr<const SrtMetadata>& srt, const double time_offset) {
        if (!requested_ || !srt)
            return;
        std::optional<std::array<double, 3>> origin_lla;
        if (gps_origin_)
            origin_lla = std::array<double, 3>{gps_origin_->lat_deg, gps_origin_->lon_deg, gps_origin_->alt_m};
        auto track = buildSrtGpsTrack(*srt, time_offset, origin_lla);
        if (track) {
            gps_track_ = std::move(track);
            if (origin_lla && !gps_origin_)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
            if (!source_)
                source_status_ = "Companion SRT GPS telemetry active";
        }
    }

    void CaptureMotion::resetForClip(double time_offset, const RecordingMetadata* metadata,
                                     const rig::RigFrontendOptions* rig) {
        anchor_.reset();
        anchor_rotation_ = Eigen::Matrix3d::Identity();
        if (!requested_)
            return;
        gps_track_.reset();
        odom_track_.reset();
        if (metadata && metadata->vi_mcap && !metadata->vi_mcap->odometry.empty()) {
            odom_track_ = buildViMcapOdometryTrack(*metadata->vi_mcap, time_offset);
        }
        if (metadata && metadata->insta360) {
            std::optional<std::array<double, 3>> origin_lla;
            if (gps_origin_)
                origin_lla = std::array<double, 3>{gps_origin_->lat_deg, gps_origin_->lon_deg, gps_origin_->alt_m};
            gps_track_ = buildInsta360GpsTrack(*metadata->insta360, time_offset, origin_lla);
            if (origin_lla && !gps_origin_)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        } else if (metadata && metadata->gpmf) {
            std::optional<std::array<double, 3>> origin_lla;
            if (gps_origin_)
                origin_lla = std::array<double, 3>{gps_origin_->lat_deg, gps_origin_->lon_deg, gps_origin_->alt_m};
            gps_track_ = buildGpmfGpsTrack(*metadata->gpmf, time_offset, origin_lla);
            if (origin_lla && !gps_origin_)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        } else if (metadata && metadata->dji_osmo_telemetry) {
            std::optional<std::array<double, 3>> origin_lla;
            if (gps_origin_)
                origin_lla = std::array<double, 3>{gps_origin_->lat_deg, gps_origin_->lon_deg, gps_origin_->alt_m};
            gps_track_ = buildOsmoGpsTrack(*metadata->dji_osmo_telemetry, time_offset, origin_lla);
            if (origin_lla && !gps_origin_)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        }
        if (!gps_track_ && metadata && metadata->srt) {
            std::optional<std::array<double, 3>> origin_lla;
            if (gps_origin_)
                origin_lla = std::array<double, 3>{gps_origin_->lat_deg, gps_origin_->lon_deg, gps_origin_->alt_m};
            gps_track_ = buildSrtGpsTrack(*metadata->srt, time_offset, origin_lla);
            if (origin_lla && !gps_origin_)
                gps_origin_ = GpsOrigin{(*origin_lla)[0], (*origin_lla)[1], (*origin_lla)[2]};
        }
        if (!rig && !gpmf_imu_ && !(metadata && metadata->gpmf) && !(metadata && metadata->vi_mcap) &&
            !(metadata && metadata->dji_osmo_telemetry)) {
            if (odom_track_)
                source_status_ = "Container metric odometry position prior active";
            else if (gps_track_)
                source_status_ = "Companion SRT GPS telemetry active";
            return;
        }
        source_.reset();
        qualified_ = false;
        errors_.clear();
        duration_ = 0.0;
        rotation_ = 0.0;
        rotation_square_ = 0.0;
        error_square_ = 0.0;
        median_error_ = 0.0;
        p95_error_ = 0.0;
        qualified_at_ = -1.0;
        rejected_intervals_ = 0;
        calibrated_vi_ = false;
        gpmf_imu_ = false;
        if (!rig) {
            if (metadata && metadata->vi_mcap) {
                if (auto imu = buildViMcapMonoImuMeasurements(*metadata->vi_mcap, time_offset)) {
                    const bool cal = metadata->vi_mcap->cameras[0].has_extrinsics;
                    source_ = std::move(imu);
                    calibrated_vi_ = cal;
                    qualified_ = cal;
                    qualified_at_ = cal ? time_offset : -1.0;
                    gpmf_imu_ = !cal;
                    source_status_ = cal ? "Calibrated visual-inertial gyroscope active"
                                         : "Checking monocular container gyro axes and timing against visual motion";
                    return;
                }
            }
            if (metadata && metadata->gpmf) {
                if (auto imu = buildGpmfImuMeasurements(*metadata->gpmf, Eigen::Matrix3d::Identity(), time_offset)) {
                    source_ = std::move(imu);
                    gpmf_imu_ = true;
                    source_status_ = "Checking embedded GPMF gyro axes and timing against visual motion";
                    return;
                }
            }
            if (metadata && metadata->dji_osmo_telemetry) {
                if (auto imu = buildOsmoImuMeasurements(*metadata->dji_osmo_telemetry, nullptr, time_offset)) {
                    source_ = std::move(imu);
                    gpmf_imu_ = true;
                    source_status_ = "Checking DJI Osmo 360 IMU axes and timing against visual motion";
                    return;
                }
            }
            source_status_ = odom_track_ ? "Container metric odometry position prior active"
                                         : "Waiting for supported DJI attitude";
            return;
        }
        source_status_ = "No qualified raw IMU profile for this camera";
        if (metadata && metadata->vi_mcap) {
            if (auto imu = buildViMcapImuMeasurements(*metadata->vi_mcap, *rig, time_offset)) {
                source_ = std::move(imu);
                calibrated_vi_ = true;
                qualified_ = true;
                qualified_at_ = time_offset;
                source_status_ = "Calibrated visual-inertial gyroscope active";
                return;
            }
        }
        if (metadata && metadata->insta360) {
            if (auto imu = buildInsta360ImuMeasurements(*metadata->insta360, *rig, time_offset)) {
                source_ = std::move(imu);
                source_status_ = "Checking raw gyro axes and timing against visual motion";
                return;
            }
        }
        if (metadata && metadata->dji_osmo_telemetry) {
            if (auto imu = buildOsmoImuMeasurements(*metadata->dji_osmo_telemetry, rig, time_offset)) {
                source_ = std::move(imu);
                gpmf_imu_ = true;
                source_status_ = "Checking DJI Osmo 360 IMU axes and timing against visual motion";
                return;
            }
        }
        if (metadata && metadata->gpmf) {
            if (auto imu = buildGpmfImuMeasurements(*metadata->gpmf, rig->cameras[0].R_sr.transpose(), time_offset)) {
                source_ = std::move(imu);
                gpmf_imu_ = true;
                source_status_ = "Checking embedded GPMF gyro axes and timing against visual motion";
            }
        }
    }

    engine::FrameMotion CaptureMotion::frame(double time, const std::optional<glm::dquat>& attitude,
                                             const std::optional<glm::dvec3>& position_enu,
                                             bool attitude_is_gimbal,
                                             bool attitude_is_stabilized) const {
        engine::FrameMotion motion;
        motion.timestamp = time;
        if (!requested_)
            return motion;
        motion.source = source_;
        motion.rotation_enabled = qualified_ && !attitude_is_stabilized;
        motion.attitude_is_gimbal = attitude_is_gimbal;
        motion.attitude_is_stabilized = attitude_is_stabilized;
        if (!source_ && attitude) {
            const auto& q = *attitude;
            const Eigen::Quaterniond rotation(q.w, q.x, q.y, q.z);
            if (rotation.coeffs().allFinite() && std::abs(rotation.norm() - 1.0) < 1e-3)
                motion.world_from_camera_attitude = rotation.toRotationMatrix();
        }
        if (position_enu && std::isfinite(position_enu->x) &&
            std::isfinite(position_enu->y) && std::isfinite(position_enu->z)) {
            motion.position_enu = Eigen::Vector3d(position_enu->x, position_enu->y, position_enu->z);
        } else if (odom_track_) {
            motion.gps_track = odom_track_;
            motion.position_enu = odom_track_->positionAt(time);
        } else if (gps_track_) {
            motion.gps_track = gps_track_;
            motion.position_enu = gps_track_->positionAt(time);
        }
        return motion;
    }

    void CaptureMotion::observe(const engine::FrameMotion& motion,
                                const Eigen::Matrix3d& visual, bool tracked) {
        if (!requested_ || qualified_)
            return;
        if (motion.attitude_is_stabilized) {
            source_status_ = "DJI stabilization active; attitude used for coarse calibration only";
            anchor_.reset();
            return;
        }
        if (!tracked || (!motion.source && !motion.world_from_camera_attitude)) {
            anchor_.reset();
            return;
        }
        if (!anchor_) {
            anchor_ = motion;
            anchor_rotation_ = visual;
            return;
        }
        const double dt = motion.timestamp - anchor_->timestamp;
        if (dt < 0.2)
            return;
        const auto interval = engine::integrateRelativeRotation(*anchor_, motion);
        if (interval && dt <= 1.0) {
            const Eigen::Matrix3d observed = visual * anchor_rotation_.transpose();
            const double error = Eigen::AngleAxisd(interval->current_from_previous.transpose() * observed).angle();
            const double angle = Eigen::AngleAxisd(interval->current_from_previous).angle();
            errors_.push_back(error);
            duration_ += dt;
            rotation_ += angle;
            rotation_square_ += angle * angle;
            error_square_ += error * error;
            const bool relaxed_gate = motion.attitude_is_gimbal || gpmf_imu_;
            const size_t min_intervals = relaxed_gate ? 15u : 25u;
            const double min_duration = relaxed_gate ? 3.0 : 5.0;
            const double min_rotation = (relaxed_gate ? 8.0 : 10.0) * kDegToRad;
            const double max_median =
                (motion.attitude_is_gimbal ? 0.75 : (gpmf_imu_ ? 0.50 : 0.15)) * kDegToRad;
            const double max_p95 =
                (motion.attitude_is_gimbal ? 2.0 : (gpmf_imu_ ? 1.50 : 0.5)) * kDegToRad;
            const double max_ratio_sq = motion.attitude_is_gimbal ? 0.20 : (gpmf_imu_ ? 0.15 : 0.1225);
            if (errors_.size() >= min_intervals && duration_ >= min_duration && rotation_ >= min_rotation) {
                median_error_ = quantile(errors_, 0.5);
                p95_error_ = quantile(errors_, 0.95);
                qualified_ = median_error_ < max_median && p95_error_ < max_p95 &&
                             error_square_ < max_ratio_sq * rotation_square_;
                if (qualified_)
                    qualified_at_ = motion.timestamp;
                else
                    source_status_ = "Sensor rotation disagrees with visual motion; fusion remains disabled";
            }
        } else {
            ++rejected_intervals_;
        }
        anchor_ = motion;
        anchor_rotation_ = visual;
    }

    size_t CaptureMotion::samplesThrough(double time) const {
        return source_ ? source_->sampleCountThrough(time) : 0;
    }

    std::optional<Eigen::Vector3d> CaptureMotion::imageUp(double time) const {
        if (!source_ || !std::isfinite(time))
            return {};
        const auto& samples = source_->samples;
        const auto end = std::upper_bound(samples.begin(), samples.end(), time,
                                          [](double t, const auto& sample) { return t < sample.time; });
        const auto begin = std::lower_bound(samples.begin(), end, time - 1.0,
                                            [](const auto& sample, double t) { return sample.time < t; });
        if (end - begin < 20 || time - (end - 1)->time > source_->max_gap)
            return {};
        std::array<std::vector<double>, 3> force;
        for (auto& axis : force)
            axis.reserve(static_cast<size_t>(end - begin));
        Eigen::Matrix3d current_from_sample = Eigen::Matrix3d::Identity();
        auto next = end;
        for (auto it = end; it != begin;) {
            --it;
            const double dt = next == end ? time - it->time : next->time - it->time;
            if (dt < 0.0 || dt > source_->max_gap)
                return {};
            const Eigen::Vector3d omega =
                next == end ? it->angular_velocity : Eigen::Vector3d(0.5 * (it->angular_velocity + next->angular_velocity));
            const double angle = omega.norm() * dt;
            if (angle > 0.0)
                current_from_sample = current_from_sample * Eigen::AngleAxisd(-angle, omega.normalized()).toRotationMatrix();
            const Eigen::Vector3d value = current_from_sample * it->acceleration;
            for (int j = 0; j < 3; ++j)
                force[j].push_back(value[j]);
            next = it;
        }
        Eigen::Vector3d up;
        for (int j = 0; j < 3; ++j) {
            auto& values = force[j];
            const auto half = values.size() / 2;
            std::nth_element(values.begin(), values.begin() + half, values.end());
            up[j] = values[half];
            if (values.size() % 2 == 0)
                up[j] = 0.5 * (up[j] + *std::max_element(values.begin(), values.begin() + half));
        }
        const double magnitude = up.norm();
        if (!up.allFinite() || magnitude < 0.5 * 9.80665 || magnitude > 1.5 * 9.80665)
            return {};
        return Eigen::Vector3d(source_->rig_from_imu * (up / magnitude));
    }

    std::string CaptureMotion::status() const {
        if (!qualified_)
            return source_status_;
        if (source_)
            return "Gyroscope rotation prior active";
        return "DJI attitude rotation active; translation remains visual";
    }

    nlohmann::json CaptureMotion::diagnostics() const {
        nlohmann::json result{
            {"requested", requested_},
            {"rotation_qualified", qualified_},
            {"qualified_at_seconds", qualified_at_},
            {"status", status()},
            {"qualification_source", "unfused visual rotations from this capture"},
            {"qualification_intervals", errors_.size()},
            {"qualification_seconds", duration_},
            {"qualification_rotation_degrees", rotation_ / kDegToRad},
            {"qualification_median_error_degrees", median_error_ / kDegToRad},
            {"qualification_p95_error_degrees", p95_error_ / kDegToRad},
            {"rejected_intervals", rejected_intervals_},
            {"accelerometer_position_fusion", false},
            {"metric_scale_verified", false},
            {"imu_camera_translation_verified", false},
            {"unknown_quaternion_block_used", false}};
        if (source_) {
            result["provenance"] = source_->provenance;
            result["raw_imu_samples"] = source_->samples.size();
            result["video_clock_seconds"] = {source_->samples.front().time, source_->samples.back().time};
            result["gyro_sample_noise_rad_s"] = source_->gyro_noise;
            result["acceleration_sample_noise_m_s2"] = source_->accel_noise;
        }
        if (gps_track_) {
            result["gps_samples"] = gps_track_->samples.size();
            result["gps_clock_seconds"] = {gps_track_->samples.front().time, gps_track_->samples.back().time};
        }
        if (odom_track_) {
            result["odometry_samples"] = odom_track_->samples.size();
            result["odometry_clock_seconds"] = {odom_track_->samples.front().time, odom_track_->samples.back().time};
            result["metric_position_prior"] = true;
        }
        return result;
    }

    namespace {
        struct HeightFix {
            double time;
            glm::dvec3 center;
            double height;
            double rise;
            double expected_rise;
        };

        // Fit h = dot(up, center) + offset in meters. A plane or line of
        // camera centers cannot distinguish gravity from an inclined route.
        std::optional<glm::dvec3> flightUp(std::span<const HeightFix> fixes) {
            if (fixes.size() < 12)
                return std::nullopt;
            const double n = double(fixes.size());
            glm::dvec3 mean(0.0);
            double height = 0.0;
            double rise_error = 0.0, rise_energy = 0.0;
            for (const auto& f : fixes) {
                mean += f.center / n;
                height += f.height / n;
                const double error = f.rise - f.expected_rise;
                rise_error += error * error;
                rise_energy += f.expected_rise * f.expected_rise;
            }
            // Speed magnitude alone cannot distinguish up from down.
            if (!(rise_error < 0.25 * rise_energy))
                return std::nullopt;
            double scatter[3][3]{}, values[3]{}, axes[3][3]{};
            glm::dvec3 rhs(0.0);
            double variance = 0.0;
            for (const auto& f : fixes) {
                const auto x = f.center - mean;
                const double h = f.height - height;
                rhs += x * h;
                variance += h * h;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        scatter[i][j] += x[i] * x[j];
            }
            detail::symmetricEigen3x3(scatter, values, axes);
            // Require measurable relief, at least 0.5 m RMS on the weakest
            // axis and a well-conditioned fit independent of flight length.
            if (variance < 4.0 * n || values[0] < std::max(0.25 * n, 0.001 * values[2]))
                return std::nullopt;
            glm::dvec3 up(0.0);
            for (int i = 0; i < 3; ++i) {
                const glm::dvec3 axis(axes[0][i], axes[1][i], axes[2][i]);
                up += axis * (glm::dot(axis, rhs) / values[i]);
            }
            // Height must agree with the speed-derived units. Even a small
            // residual can overwhelm the weakest axis of a near-planar flight.
            const double residual = variance - glm::dot(up, rhs);
            if (!gravityDirectionValid(up) || std::abs(glm::length(up) - 1.0) > 0.15 ||
                !(residual <= std::min({n, 0.01 * variance, 0.1 * values[0]})))
                return std::nullopt;
            return glm::normalize(up);
        }

        GravityAlignment flightGravity(const engine::SlamMap& map, const RecordingMetadata& metadata, double scale) {
            std::vector<std::vector<HeightFix>> clips(metadata.flight_tracks.size());
            for (const auto& [id, kf] : map.keyframes) {
                if (!kf || kf->erased)
                    continue;
                const auto& track = metadata.flight_tracks[kf->clip_id];
                const auto time = kf->source_local_timestamp;
                const auto b = std::ranges::lower_bound(track, time, {}, &DjiFlightSample::time_s);
                if (b == track.begin() || b == track.end())
                    continue;
                const auto& a = *std::prev(b);
                const double dt = b->time_s - a.time_s;
                if (!a.relative_height_m || !b->relative_height_m || !a.vertical_speed_mps || !b->vertical_speed_mps || dt > 1.5)
                    continue;
                const double h = std::lerp(*a.relative_height_m, *b->relative_height_m, (time - a.time_s) / dt);
                const Eigen::Vector3d center = scale * kf->pose_cw.center();
                if (!center.allFinite() || !std::isfinite(h))
                    return {};
                const double rise = *b->relative_height_m - *a.relative_height_m;
                const double expected = 0.5 * dt * (*a.vertical_speed_mps + *b->vertical_speed_mps);
                clips[kf->clip_id].push_back({time, {center.x(), center.y(), center.z()}, h, rise, expected});
            }
            // Each clip has its own altitude datum. Require independent halves
            // and all clips to agree before replacing the visual estimate.
            GravityAlignment result;
            glm::dvec3 sum(0.0);
            for (auto& clip : clips) {
                std::ranges::sort(clip, {}, &HeightFix::time);
                const std::span<const HeightFix> fixes(clip);
                const auto mid = fixes.size() / 2;
                for (auto part : {fixes.first(mid), fixes.subspan(mid)}) {
                    const auto up = flightUp(part);
                    if (!up || (result.samples && glm::dot(glm::normalize(sum), *up) < std::cos(5.0 * kDegToRad)))
                        return {};
                    sum += *up * double(part.size());
                    result.samples += part.size();
                }
            }
            result.down_map = -glm::normalize(sum);
            result.rotation = gravityShortestArc(result.down_map);
            result.source = GravitySource::FlightHeight;
            result.available = true;
            return result;
        }
    } // namespace

    std::optional<FlightAlignment> estimateFlightAlignment(const engine::SlamMap& map, const engine::CameraModel& camera,
                                                           const RecordingMetadata& metadata, const std::stop_token stop) {
        const auto& tracks = metadata.flight_tracks;
        if (tracks.empty() || camera.isRig() || stop.stop_requested())
            return std::nullopt;

        std::lock_guard lock(map.mutex);
        struct Segment {
            std::vector<const engine::Keyframe*> views;
            std::vector<double> ratios;
        };
        std::map<std::pair<uint32_t, uint32_t>, Segment> groups;
        for (const auto& [id, kf] : map.keyframes) {
            if (!kf || kf->erased)
                continue;
            if (kf->clip_id >= tracks.size() || kf->motion.position_enu || kf->motion.gps_track ||
                kf->motion.source || !std::isfinite(kf->source_local_timestamp))
                return std::nullopt;
            groups[{kf->clip_id, kf->spanning_root}].views.push_back(kf.get());
        }

        // A speed integral measures path length, not displacement. Use disjoint,
        // nearly straight stretches with at least one intermediate visual check.
        // Never fit across clip boundaries, relocalizations or long tracking gaps.
        std::vector<double> votes;
        for (auto& [key, segment] : groups) {
            auto& [views, ratios] = segment;
            const auto& track = tracks[key.first];
            if (track.size() < 2 || stop.stop_requested())
                return std::nullopt;
            for (size_t i = 1; i < track.size(); ++i)
                if (!(track[i].time_s > track[i - 1].time_s))
                    return std::nullopt;
            std::ranges::sort(views, {}, &engine::Keyframe::source_local_timestamp);
            size_t start = 0;
            double path = 0.0;
            for (size_t i = 1; i < views.size(); ++i) {
                const auto& a = *views[start];
                const auto& b = *views[i];
                const auto& prev = *views[i - 1];
                const double dt = b.source_local_timestamp - prev.source_local_timestamp;
                if (dt > 0.0 && dt <= 3.0) {
                    path += (b.pose_cw.center() - prev.pose_cw.center()).norm();
                    const double duration = b.source_local_timestamp - a.source_local_timestamp;
                    if (i == start + 1 || duration < 2.0)
                        continue;
                    const double chord = (b.pose_cw.center() - a.pose_cw.center()).norm();
                    if (duration <= 6.0 && chord > 1e-6 && chord >= 0.97 * path) {
                        if (const auto meters = flightDistance(track, a.source_local_timestamp, b.source_local_timestamp))
                            ratios.push_back(*meters / chord);
                    }
                }
                start = i;
                path = 0.0;
            }
            if (ratios.size() < 2)
                return std::nullopt;
            if (ratios.size() >= 3)
                votes.insert(votes.end(), ratios.begin(), ratios.end());
        }
        if (votes.size() < 8)
            return std::nullopt;
        const double scale = quantile(votes, 0.5);
        if (!(scale >= 1e-3 && scale <= 1e3) || std::abs(scale - 1.0) <= 1e-3)
            return std::nullopt;
        // A long segment must not outvote another segment with incompatible units.
        for (const auto& [key, segment] : groups) {
            const auto& [views, ratios] = segment;
            const auto inliers = std::ranges::count_if(ratios, [scale](double r) { return std::abs(r / scale - 1.0) <= 0.15; });
            if (3 * size_t(inliers) < 2 * ratios.size())
                return std::nullopt;
            if (ratios.size() >= 3)
                continue;
            // A reconnected segment keeps its original spanning root. Two
            // agreeing windows may confirm (never vote for) the scale only if
            // distinct views on both sides share strong, direct visual links.
            std::set<uint32_t> local, external;
            for (const auto* view : views) {
                for (auto [id, weight] : view->covisibility) {
                    if (weight < 12)
                        continue;
                    const auto other = map.getKeyframe(id);
                    if (!other || other->clip_id != key.first || other->spanning_root == key.second)
                        continue;
                    const auto anchor = groups.find({key.first, other->spanning_root});
                    if (anchor != groups.end() && anchor->second.ratios.size() >= 3) {
                        local.insert(view->id);
                        external.insert(id);
                    }
                }
            }
            if (local.size() < 2 || external.size() < 2)
                return std::nullopt;
        }
        if (stop.stop_requested())
            return std::nullopt;
        auto gravity = flightGravity(map, metadata, scale);
        if (stop.stop_requested())
            return std::nullopt;
        LOG_INFO("Flight speed map rescaling: {:.5f} m/unit across {} intervals in {} segments",
                 scale, votes.size(), groups.size());
        return FlightAlignment{scale, std::move(gravity)};
    }

} // namespace lfs::slam
