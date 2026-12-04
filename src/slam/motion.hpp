/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "dji_wire.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <glm/gtc/quaternion.hpp>
#include <numbers>
#include <optional>
#include <vector>

namespace lfs::slam {
    // DJI embedded metadata parser supporting both high-rate action-camera
    // attitude batches (dvtm_ac203.proto / dvtm_ac204.proto) and generic drone
    // per-frame gimbal quaternion + GPS/barometric ENU telemetry (dvtm_*.proto).
    // Axis alignment and timing are always verified visually before fusion.
    class Motion {
    public:
        void ingest(std::string_view packet, std::optional<double> packet_time = std::nullopt) {
            using namespace dji;
            const auto clip = field(packet, 1).bytes;
            if (!clip.empty()) {
                const auto header = field(clip, 1).bytes;
                const auto schema = field(header, 1).bytes;
                const auto product = field(header, 10).bytes;
                const bool encrypted_or_compressed = field(header, 7).integer || field(header, 8).integer;
                mode_ = Mode::Unsupported;
                if (encrypted_or_compressed)
                    return;

                const bool is_action_cam =
                    (schema == "dvtm_ac203.proto" && product == "DJI OsmoAction4") ||
                    (schema == "dvtm_ac204.proto" && product == "DJI OsmoAction5 Pro");
                if (is_action_cam) {
                    const auto eis = field(clip, 9);
                    const bool eis_on = eis.number && field(eis.bytes, 1).integer != 0;
                    const auto sensor = field(field(clip, 11).bytes, 1).bytes;
                    const auto stream = field(field(packet, 2).bytes, 3).bytes;
                    const auto video = field(stream, 3).bytes;
                    if (!eis_on && sensor.size() == 4 && video.size() == 4) {
                        sensor_fps_ = readFloat(sensor);
                        video_fps_ = readFloat(video);
                        if (std::isfinite(sensor_fps_) && std::isfinite(video_fps_) && sensor_fps_ >= 1 && video_fps_ >= 1)
                            mode_ = Mode::ActionCamera;
                    } else if (eis_on || sensor.size() != 4) {
                        // Stabilized (EIS/RockSteady) or per-frame-only action-camera recording:
                        // ingest per-frame fused q9 attitude/gravity rather than unstabilized
                        // high-rate IMU batches.
                        mode_ = Mode::ActionCameraStabilized;
                    }
                    if (mode_ == Mode::Unsupported)
                        return;
                } else if (schema.starts_with("dvtm_")) {
                    mode_ = Mode::DroneGimbal;
                } else {
                    return;
                }
            }
            if (mode_ == Mode::Unsupported)
                return;

            const auto frame = field(packet, 3).bytes;
            const auto stamp = field(field(frame, 1).bytes, 2);
            if (!stamp.number)
                return;
            if (!first_timestamp_)
                first_timestamp_ = stamp.integer;

            if (mode_ == Mode::DroneGimbal) {
                ingestDroneFrame(frame, stamp.integer, packet_time);
                return;
            }
            if (mode_ == Mode::ActionCameraStabilized) {
                ingestActionCameraStabilizedFrame(frame, stamp.integer, packet_time);
                return;
            }

            // Action camera mode (dvtm_ac203.proto).
            const auto attitude = field(field(frame, 3).bytes, 2).bytes;
            try {
                // Frame q9 has reference down +Z; high-rate attitude has a different gauge.
                const auto q9_bytes = field(field(frame, 2).bytes, 9).bytes;
                glm::dquat q9(0, 0, 0, 0);
                unsigned present = 0;
                for (const auto& component : fields(q9_bytes)) {
                    if (component.number >= 1 && component.number <= 4 && component.wire == 5) {
                        const double v = readFloat(component.bytes);
                        if (component.number == 1)
                            q9.w = v;
                        else
                            q9[int(component.number) - 2] = v;
                        present |= 1u << (component.number - 1);
                    }
                }
                const double q9_time = (double(stamp.integer) - double(*first_timestamp_)) * 1e-6 * sensor_fps_ / video_fps_;
                const double q9_norm = glm::length(q9);
                if (present != 0 && std::isfinite(q9_norm) && q9_norm > 0 &&
                    (gravity_samples_.empty() || q9_time > gravity_samples_.back().time))
                    gravity_samples_.push_back({q9_time, glm::normalize(q9)});
                while (gravity_samples_.size() > 4000)
                    gravity_samples_.pop_front();
            } catch (const std::runtime_error&) {
                // Malformed optional gravity telemetry must not stop video tracking.
            }
            if (attitude.empty())
                return;
            const auto offset_field = field(attitude, 4);
            const double offset = offset_field.number ? readFloat(offset_field.bytes) : 0;
            std::vector<glm::dquat> quaternions;
            for (const auto& entry : fields(attitude)) {
                if (entry.number != 3)
                    continue;
                glm::dquat q(0, 0, 0, 0);
                for (const auto& component : fields(entry.bytes)) {
                    if (component.number >= 1 && component.number <= 4 && component.wire == 5) {
                        const double value = readFloat(component.bytes);
                        if (component.number == 1)
                            q.w = value;
                        else
                            q[int(component.number) - 2] = value;
                    }
                }
                quaternions.push_back(q);
            }
            if (quaternions.empty() || quaternions.size() > 4096 || !std::isfinite(offset))
                return;
            const double frame_time = (double(stamp.integer) - double(*first_timestamp_)) * 1e-6;
            const double ratio = video_fps_ / sensor_fps_;
            for (size_t i = 0; i < quaternions.size(); ++i) {
                auto q = quaternions[i];
                const double norm = glm::length(q);
                const double time = (frame_time + (double(i) - offset) / (quaternions.size() * sensor_fps_)) / ratio;
                if (!std::isfinite(norm) || norm < 0.5 || norm > 1.5 || (!samples_.empty() && time <= samples_.back().time))
                    continue;
                q = glm::normalize(q);
                if (!samples_.empty() && glm::dot(q, samples_.back().quaternion) < 0)
                    q = -q;
                samples_.push_back({time, q});
                ++sample_count_;
            }
            while (samples_.size() > 4000)
                samples_.pop_front();
        }

        std::optional<glm::dquat> orientation(double time) const {
            if (samples_.empty() || !std::isfinite(time))
                return std::nullopt;
            const bool frame_rate_samples = mode_ == Mode::DroneGimbal || mode_ == Mode::ActionCameraStabilized;
            const double max_gap = frame_rate_samples ? 0.15 : 0.02;
            const auto it = std::lower_bound(samples_.begin(), samples_.end(), time,
                                             [](const auto& sample, double t) { return sample.time < t; });
            glm::dquat native;
            if (it != samples_.end() && std::abs(it->time - time) <= 1e-4) {
                native = it->quaternion;
            } else if (it == samples_.begin()) {
                if (frame_rate_samples && std::abs(it->time - time) <= 0.05)
                    native = it->quaternion;
                else
                    return std::nullopt;
            } else if (it == samples_.end()) {
                const auto& last = samples_.back();
                if (frame_rate_samples && std::abs(last.time - time) <= 0.05)
                    native = last.quaternion;
                else
                    return std::nullopt;
            } else {
                const auto& before = *std::prev(it);
                const double gap = it->time - before.time;
                if (gap <= 0 || gap > max_gap)
                    return std::nullopt;
                native = glm::slerp(before.quaternion, it->quaternion, (time - before.time) / gap);
            }
            // Native NED body axes (forward, right, down) to optical camera axes
            // (right, down, forward): R_ned_opt = [[0,0,1],[1,0,0],[0,1,0]].
            const glm::dquat q_ned_opt(0.5, 0.5, 0.5, 0.5);
            if (mode_ == Mode::DroneGimbal) {
                // World ENU from NED: R_enu_ned = [[0,1,0],[1,0,0],[0,0,-1]].
                const glm::dquat q_enu_ned(0.0, std::sqrt(0.5), std::sqrt(0.5), 0.0);
                return glm::normalize(q_enu_ned * native * q_ned_opt);
            }
            return glm::normalize(native * q_ned_opt);
        }

        std::optional<glm::dvec3> downOptical(double time) const {
            if (gravity_samples_.empty() || !std::isfinite(time))
                return {};
            const bool frame_rate_samples = mode_ == Mode::DroneGimbal || mode_ == Mode::ActionCameraStabilized;
            auto it = std::lower_bound(gravity_samples_.begin(), gravity_samples_.end(), time,
                                       [](const auto& sample, double t) { return sample.time < t; });
            glm::dquat q;
            if (it != gravity_samples_.end() && std::abs(it->time - time) <= 1e-4) {
                q = it->quaternion;
            } else if (it == gravity_samples_.end()) {
                if (frame_rate_samples && std::abs(gravity_samples_.back().time - time) <= 0.05)
                    q = gravity_samples_.back().quaternion;
                else
                    return {};
            } else if (it == gravity_samples_.begin()) {
                if (frame_rate_samples && std::abs(it->time - time) <= 0.05)
                    q = it->quaternion;
                else
                    return {};
            } else {
                const auto before = std::prev(it);
                const double gap = it->time - before->time;
                if (gap <= 0 || (frame_rate_samples && gap > 0.25))
                    return {};
                q = glm::slerp(before->quaternion, it->quaternion, (time - before->time) / gap);
            }
            return glm::inverse(glm::dquat(.5, .5, .5, .5)) * (glm::inverse(q) * glm::dvec3(0, 0, 1));
        }

        std::optional<glm::dvec3> positionEnu(double time) const {
            if (gps_samples_.empty() || !std::isfinite(time))
                return std::nullopt;
            const auto it = std::lower_bound(gps_samples_.begin(), gps_samples_.end(), time,
                                             [](const auto& sample, double t) { return sample.time < t; });
            if (it != gps_samples_.end() && std::abs(it->time - time) <= 1e-4)
                return it->enu;
            if (it == gps_samples_.begin())
                return std::abs(it->time - time) <= 0.05 ? std::optional<glm::dvec3>(it->enu) : std::nullopt;
            if (it == gps_samples_.end()) {
                const auto& last = gps_samples_.back();
                return std::abs(last.time - time) <= 0.05 ? std::optional<glm::dvec3>(last.enu) : std::nullopt;
            }
            const auto& before = *std::prev(it);
            const double gap = it->time - before.time;
            if (gap <= 0 || gap > 0.25)
                return std::nullopt;
            const double alpha = (time - before.time) / gap;
            return before.enu * (1.0 - alpha) + it->enu * alpha;
        }

        size_t sampleCount() const { return sample_count_; }
        size_t gpsSampleCount() const { return gps_sample_count_; }
        bool isGimbalAttitude() const { return mode_ == Mode::DroneGimbal; }
        bool isStabilizedAttitude() const { return mode_ == Mode::ActionCameraStabilized; }

    private:
        enum class Mode : uint8_t {
            Unsupported,
            ActionCamera,
            ActionCameraStabilized,
            DroneGimbal,
        };

        struct Sample {
            double time;
            glm::dquat quaternion;
        };

        struct GpsSample {
            double time;
            glm::dvec3 enu;
        };

        struct GpsOrigin {
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            double alt_m = 0.0;
            double rel_alt_m = 0.0;
            bool has_rel_alt = false;
        };

        void ingestActionCameraStabilizedFrame(std::string_view frame, uint64_t stamp_us, std::optional<double> packet_time) {
            using namespace dji;
            const double sample_time = (packet_time && std::isfinite(*packet_time) && *packet_time >= 0.0)
                                           ? *packet_time
                                           : (double(stamp_us) - double(*first_timestamp_)) * 1e-6;
            if (!std::isfinite(sample_time))
                return;
            try {
                const auto q9_bytes = field(field(frame, 2).bytes, 9).bytes;
                if (q9_bytes.empty())
                    return;
                glm::dquat q9(0, 0, 0, 0);
                unsigned present = 0;
                for (const auto& component : fields(q9_bytes)) {
                    if (component.number >= 1 && component.number <= 4 && component.wire == 5) {
                        const double v = readFloat(component.bytes);
                        if (component.number == 1)
                            q9.w = v;
                        else
                            q9[int(component.number) - 2] = v;
                        present |= 1u << (component.number - 1);
                    }
                }
                const double norm = glm::length(q9);
                if (present != 0 && std::isfinite(norm) && norm > 0.5 && norm < 1.5 &&
                    (samples_.empty() || sample_time > samples_.back().time)) {
                    q9 = glm::normalize(q9);
                    if (!samples_.empty() && glm::dot(q9, samples_.back().quaternion) < 0.0)
                        q9 = -q9;
                    samples_.push_back({sample_time, q9});
                    gravity_samples_.push_back({sample_time, q9});
                    ++sample_count_;
                    while (samples_.size() > 4000)
                        samples_.pop_front();
                    while (gravity_samples_.size() > 4000)
                        gravity_samples_.pop_front();
                }
            } catch (const std::runtime_error&) {
                // Malformed optional attitude telemetry must not stop video tracking.
            }
        }

        void ingestDroneFrame(std::string_view frame, uint64_t stamp_us, std::optional<double> packet_time) {
            using namespace dji;
            const double sample_time = (packet_time && std::isfinite(*packet_time) && *packet_time >= 0.0)
                                           ? *packet_time
                                           : (double(stamp_us) - double(*first_timestamp_)) * 1e-6;
            if (!std::isfinite(sample_time))
                return;

            // 1. Per-frame gimbal NED quaternion (frame.4.4).
            try {
                const auto gimbal = field(frame, 4).bytes;
                const auto qmsg = field(gimbal, 4).bytes;
                if (!qmsg.empty()) {
                    glm::dquat q(0, 0, 0, 0);
                    unsigned present = 0;
                    for (const auto& component : fields(qmsg)) {
                        if (component.number >= 1 && component.number <= 4 && component.wire == 5) {
                            const double v = readFloat(component.bytes);
                            if (component.number == 1)
                                q.w = v;
                            else
                                q[int(component.number) - 2] = v;
                            present |= 1u << (component.number - 1);
                        }
                    }
                    const double norm = glm::length(q);
                    if (present == 0xFu && std::isfinite(norm) && norm > 0.5 && norm < 1.5 &&
                        (samples_.empty() || sample_time > samples_.back().time)) {
                        q = glm::normalize(q);
                        if (!samples_.empty() && glm::dot(q, samples_.back().quaternion) < 0.0)
                            q = -q;
                        samples_.push_back({sample_time, q});
                        gravity_samples_.push_back({sample_time, q});
                        ++sample_count_;
                        while (samples_.size() > 4000)
                            samples_.pop_front();
                        while (gravity_samples_.size() > 4000)
                            gravity_samples_.pop_front();
                    }
                }
            } catch (const std::runtime_error&) {
                // Malformed optional gimbal quaternion must not stop video tracking.
            }

            // 2. Per-frame GPS lat/lon/altitude (frame.3.4) + barometric relative altitude (frame.3.5).
            try {
                const auto drone = field(frame, 3).bytes;
                const auto gps = field(drone, 4).bytes;
                if (!gps.empty()) {
                    const auto lat_lon = field(gps, 1).bytes;
                    const auto lat_f = field(lat_lon, 2);
                    const auto lon_f = field(lat_lon, 3);
                    if (lat_f.number == 2 && lat_f.wire == 1 && lon_f.number == 3 && lon_f.wire == 1) {
                        const double lat_deg = readDouble(lat_f.bytes);
                        const double lon_deg = readDouble(lon_f.bytes);
                        if (std::isfinite(lat_deg) && std::isfinite(lon_deg) &&
                            std::abs(lat_deg) <= 90.0 && std::abs(lon_deg) <= 180.0 &&
                            (std::abs(lat_deg) > 1e-6 || std::abs(lon_deg) > 1e-6)) {
                            const auto alt_f = field(gps, 2);
                            const double gps_alt_m = alt_f.number == 2 ? double(readSigned64(alt_f.integer)) * 1e-3 : 0.0;
                            double rel_alt_m = 0.0;
                            bool has_rel_alt = false;
                            const auto rel_msg = field(drone, 5).bytes;
                            if (!rel_msg.empty()) {
                                const auto rel_f = field(rel_msg, 1);
                                if (rel_f.number == 1 && rel_f.wire == 5) {
                                    const double rv = readFloat(rel_f.bytes) * 1e-3;
                                    if (std::isfinite(rv)) {
                                        rel_alt_m = rv;
                                        has_rel_alt = true;
                                    }
                                }
                            }
                            if (!gps_origin_) {
                                gps_origin_ = GpsOrigin{lat_deg, lon_deg, gps_alt_m, rel_alt_m, has_rel_alt};
                            }
                            constexpr double kDegToRad = std::numbers::pi / 180.0;
                            constexpr double kWgs84A = 6378137.0;
                            constexpr double kWgs84F = 1.0 / 298.257223563;
                            constexpr double kWgs84E2 = kWgs84F * (2.0 - kWgs84F);
                            const double lat0 = gps_origin_->lat_deg * kDegToRad;
                            const double s_lat = std::sin(lat0);
                            const double c_lat = std::cos(lat0);
                            const double denom = std::sqrt(1.0 - kWgs84E2 * s_lat * s_lat);
                            const double rn = kWgs84A / denom;
                            const double rm = rn * (1.0 - kWgs84E2) / (1.0 - kWgs84E2 * s_lat * s_lat);
                            const double east = (lon_deg - gps_origin_->lon_deg) * kDegToRad * rn * c_lat;
                            const double north = (lat_deg - gps_origin_->lat_deg) * kDegToRad * rm;
                            const double up = (has_rel_alt && gps_origin_->has_rel_alt)
                                                  ? (rel_alt_m - gps_origin_->rel_alt_m)
                                                  : (gps_alt_m - gps_origin_->alt_m);
                            if (std::isfinite(east) && std::isfinite(north) && std::isfinite(up) &&
                                (gps_samples_.empty() || sample_time > gps_samples_.back().time)) {
                                gps_samples_.push_back({sample_time, glm::dvec3(east, north, up)});
                                ++gps_sample_count_;
                                while (gps_samples_.size() > 4000)
                                    gps_samples_.pop_front();
                            }
                        }
                    }
                }
            } catch (const std::runtime_error&) {
                // Malformed optional GPS telemetry must not stop video tracking.
            }
        }

        std::deque<Sample> samples_, gravity_samples_;
        std::deque<GpsSample> gps_samples_;
        std::optional<GpsOrigin> gps_origin_;
        std::optional<uint64_t> first_timestamp_;
        size_t sample_count_ = 0;
        size_t gps_sample_count_ = 0;
        double sensor_fps_ = 0, video_fps_ = 0;
        Mode mode_ = Mode::Unsupported;
    };
} // namespace lfs::slam
