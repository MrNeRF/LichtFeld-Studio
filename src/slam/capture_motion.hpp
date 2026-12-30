/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "engine/imu.hpp"

#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>
#include <optional>
#include <slam/gravity_alignment.hpp>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {
    struct GpmfMetadata;
    struct RecordingMetadata;
    struct SrtMetadata;
    namespace engine {
        class SlamMap;
        class CameraModel;
    } // namespace engine

    struct FlightAlignment {
        double meters_per_unit;
        GravityAlignment gravity;
    };
    [[nodiscard]] std::optional<FlightAlignment> estimateFlightAlignment(const engine::SlamMap& map, const engine::CameraModel& camera,
                                                                         const RecordingMetadata& metadata, std::stop_token stop);

    namespace rig {
        struct RigFrontendOptions;
    }

    // Capture decoding and online visual-vs-IMU qualification.
    class CaptureMotion {
    public:
        struct GpsOrigin {
            double lat_deg = 0.0;
            double lon_deg = 0.0;
            double alt_m = 0.0;
        };

        CaptureMotion(bool enabled, const RecordingMetadata* metadata = nullptr,
                      const rig::RigFrontendOptions* rig = nullptr);
        void resetForClip(double time_offset, const RecordingMetadata* metadata = nullptr,
                          const rig::RigFrontendOptions* rig = nullptr);
        void setGpmfSource(const std::shared_ptr<const GpmfMetadata>& gpmf,
                           const Eigen::Matrix3d& rig_from_cam0 = Eigen::Matrix3d::Identity(),
                           double time_offset = 0.0);
        void setSrtSource(const std::shared_ptr<const SrtMetadata>& srt, double time_offset = 0.0);
        void setGpsOrigin(double lat_deg, double lon_deg, double alt_m);
        [[nodiscard]] std::optional<GpsOrigin> gpsOrigin() const { return gps_origin_; }
        [[nodiscard]] bool hasGpsTrack() const { return gps_track_ && gps_track_->samples.size() >= 2; }
        [[nodiscard]] bool hasOdometryTrack() const { return odom_track_ && odom_track_->samples.size() >= 2; }
        engine::FrameMotion frame(double time, const std::optional<glm::dquat>& attitude = {},
                                  const std::optional<glm::dvec3>& position_enu = {},
                                  bool attitude_is_gimbal = false,
                                  bool attitude_is_stabilized = false) const;
        void observe(const engine::FrameMotion& motion,
                     const Eigen::Matrix3d& visual_rotation_cw, bool tracked);
        size_t samplesThrough(double time) const;
        // Coarse upright-image hint from past samples only (specific force).
        std::optional<Eigen::Vector3d> imageUp(double time) const;
        std::string status() const;
        nlohmann::json diagnostics() const;

    private:
        bool requested_ = false, qualified_ = false, calibrated_vi_ = false, gpmf_imu_ = false;
        std::shared_ptr<const engine::ImuMeasurements> source_;
        std::shared_ptr<const engine::GpsTrack> gps_track_;
        std::shared_ptr<const engine::GpsTrack> odom_track_;
        std::optional<GpsOrigin> gps_origin_;
        std::string source_status_;
        std::optional<engine::FrameMotion> anchor_;
        Eigen::Matrix3d anchor_rotation_ = Eigen::Matrix3d::Identity();
        std::vector<double> errors_;
        double duration_ = 0.0, rotation_ = 0.0, rotation_square_ = 0.0, error_square_ = 0.0;
        double median_error_ = 0.0, p95_error_ = 0.0, qualified_at_ = -1.0;
        size_t rejected_intervals_ = 0;
    };
} // namespace lfs::slam
