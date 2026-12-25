/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "lidar/loop_closure.hpp"

#include <Eigen/Core>
#include <nlohmann/json.hpp>
#include <slam/session.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam::lidar {

    // Exact WGS84 ellipsoid parameters.
    inline constexpr double kWgs84SemiMajorM = 6378137.0;
    inline constexpr double kWgs84InvFlattening = 298.257223563;
    inline constexpr double kWgs84Flattening = 1.0 / kWgs84InvFlattening;
    inline constexpr double kWgs84EccentricitySq = kWgs84Flattening * (2.0 - kWgs84Flattening);

    struct GnssEpoch {
        uint64_t timestamp_ns = 0;         // Aligned to MCAP monotonic clock (or log_time_ns fallback).
        uint64_t log_time_ns = 0;          // Raw MCAP log_time_ns.
        int64_t utc_ms_of_day = -1;        // Milliseconds since 00:00:00 UTC.
        double latitude_deg = 0.0;         // WGS84 latitude (+N, -S).
        double longitude_deg = 0.0;        // WGS84 longitude (+E, -W).
        double altitude_ellipsoid_m = 0.0; // Orthometric MSL + geoid separation (m).
        double geoid_sep_m = 0.0;
        bool has_geoid_sep = false;
        bool has_altitude = false;
        int fix_quality = 0; // 0=invalid, 1=GPS/SPS, 2=DGPS, 4=RTK Fixed, 5=RTK Float.
        int num_sats = 0;
        double hdop = 0.0;
        double pdop = 0.0;
        double vdop = 0.0;
        bool has_gsa_dop = false;
        double sigma_lat_m = 0.0; // 1-sigma north (m).
        double sigma_lon_m = 0.0; // 1-sigma east (m).
        double sigma_alt_m = 0.0; // 1-sigma up (m).
        bool has_gst = false;
        bool has_rmc = false;
        int utc_year = 0;
        int utc_month = 0;
        int utc_day = 0;
        double speed_mps = 0.0;
        double course_deg = 0.0;
    };

    struct GnssParserStats {
        size_t nmea_messages = 0;
        size_t rtk_time_messages = 0;
        size_t checksum_valid_sentences = 0;
        size_t checksum_failed_sentences = 0;
        size_t gga_parsed = 0;
        size_t gst_paired = 0;
        size_t rmc_parsed = 0;
        size_t gsa_parsed = 0;
        size_t valid_time_syncs = 0;
        bool time_sync_applied = false;
        int64_t median_local_minus_utc_day_ns = 0;
    };

    // Parses ROS 1 std_msgs/String telemetry from /rtk/nmea and /rtk/time into aligned GNSS epochs.
    class TersusGnssParser {
    public:
        [[nodiscard]] static bool verifyNmeaChecksum(std::string_view line) noexcept;

        void feedNmea(std::string_view text, uint64_t log_time_ns);
        void feedRtkTime(std::string_view json_text, uint64_t log_time_ns);

        [[nodiscard]] std::vector<GnssEpoch> finalize(GnssParserStats* stats_out = nullptr) const;
        [[nodiscard]] const GnssParserStats& rawStats() const noexcept { return stats_; }

    private:
        struct RawGst {
            uint64_t log_time_ns = 0;
            int64_t utc_ms = -1;
            double sigma_lat_m = 0.0;
            double sigma_lon_m = 0.0;
            double sigma_alt_m = 0.0;
            bool has_alt = false;
        };

        struct RawRmc {
            uint64_t log_time_ns = 0;
            int64_t utc_ms = -1;
            int year = 0;
            int month = 0;
            int day = 0;
            bool has_date = false;
            double speed_mps = 0.0;
            double course_deg = 0.0;
            bool has_speed = false;
            bool has_course = false;
        };

        struct RawGsa {
            uint64_t log_time_ns = 0;
            double pdop = 0.0;
            double hdop = 0.0;
            double vdop = 0.0;
        };

        struct TimeSyncSample {
            int64_t local_minus_utc_day_ns = 0;
            uint64_t local_time_ns = 0;
        };

        std::vector<GnssEpoch> ggas_;
        std::vector<RawGst> pending_gsts_;
        std::vector<RawRmc> rmcs_;
        std::vector<RawGsa> gsas_;
        std::vector<TimeSyncSample> time_syncs_;
        GnssParserStats stats_;
    };

    // Exact WGS84 geodetic <-> ECEF <-> local ENU conversions.
    [[nodiscard]] Eigen::Vector3d geodeticToEcef(
        double lat_deg,
        double lon_deg,
        double alt_ellipsoid_m) noexcept;

    void ecefToGeodetic(
        const Eigen::Vector3d& ecef,
        double& lat_deg_out,
        double& lon_deg_out,
        double& alt_ellipsoid_m_out) noexcept;

    struct LocalEnuFrame {
        double origin_lat_deg = 0.0;
        double origin_lon_deg = 0.0;
        double origin_alt_m = 0.0;
        Eigen::Vector3d origin_ecef = Eigen::Vector3d::Zero();
        Eigen::Matrix3d R_enu_from_ecef = Eigen::Matrix3d::Identity();

        [[nodiscard]] static LocalEnuFrame fromOrigin(
            double lat_deg,
            double lon_deg,
            double alt_ellipsoid_m) noexcept;

        [[nodiscard]] Eigen::Vector3d geodeticToEnu(
            double lat_deg,
            double lon_deg,
            double alt_ellipsoid_m) const noexcept;

        void enuToGeodetic(
            const Eigen::Vector3d& enu,
            double& lat_deg_out,
            double& lon_deg_out,
            double& alt_ellipsoid_m_out) const noexcept;
    };

    struct EnuAlignmentConfig {
        uint64_t max_time_diff_ns = 250'000'000ULL;
        bool rtk_only = false;
        size_t min_matches = 6;
        double min_baseline_m = 10.0;
        double max_median_residual_m = 25.0;
        Eigen::Vector3d lever_arm_imu = Eigen::Vector3d::Zero();
        const std::vector<TimedPose>* continuous_poses = nullptr;
    };

    struct EnuAlignmentMatch {
        size_t kf_id = 0;
        uint64_t t_ns = 0;
        Eigen::Vector3d p_world = Eigen::Vector3d::Zero(); // Antenna position in SLAM world frame
        Eigen::Vector3d eff_lever_arm_imu = Eigen::Vector3d::Zero();
        Eigen::Vector3d p_enu = Eigen::Vector3d::Zero();
        double sigma_h_m = 0.0;
        double sigma_e_m = 0.0;
        double sigma_n_m = 0.0;
        double sigma_v_m = 0.0;
        double horiz_residual_m = 0.0;
        bool has_altitude = false;
    };

    struct EnuAlignmentResult {
        bool valid = false;
        LocalEnuFrame enu_frame;
        Eigen::Matrix3d R_enu_from_world = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_enu_from_world = Eigen::Vector3d::Zero();
        double yaw_rad = 0.0;
        size_t matched_keyframes = 0;
        size_t inlier_count = 0;
        double baseline_m = 0.0;
        double median_residual_m = 0.0;
        double inlier_median_residual_m = 0.0;
        double p90_residual_m = 0.0;
        bool step_consistent = false;
        std::vector<EnuAlignmentMatch> matches;
    };

    // Aligns gravity-leveled SLAM keyframes to local ENU via deterministic 2-point RANSAC
    // followed by robust IRLS and optional bounded small-tilt 3D Kabsch refinement.
    [[nodiscard]] EnuAlignmentResult alignTrajectoryToEnu(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<GnssEpoch>& gnss_epochs,
        const EnuAlignmentConfig& config = {});

    // Builds strictly gated cm/dm RTK pose graph factors in SLAM world frame.
    // Rejects meter-level single-point GPS while retaining valid post-dropout RTK re-entry segments
    // when local kinematic step consistency and a drift-free RTK inlier segment are verified.
    [[nodiscard]] std::vector<GnssPriorFactor> buildRtkPoseGraphFactors(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<GnssEpoch>& gnss_epochs,
        EnuAlignmentResult* alignment_out = nullptr,
        const Eigen::Vector3d& lever_arm_imu = Eigen::Vector3d::Zero(),
        const std::vector<TimedPose>* continuous_poses = nullptr);

    // Builds georeferencing anchor metadata for Snapshot (valid even for single-point GNSS
    // with quality >= 1 when >= 6 matches span >= 10 m baseline and converge cleanly).
    [[nodiscard]] GeoReferenceInfo buildGeoReferenceInfo(
        const std::vector<LidarKeyframe>& lidar_kfs,
        const std::vector<GnssEpoch>& gnss_epochs,
        bool rtk_pgo_applied = false,
        size_t rtk_factors_used = 0,
        const Eigen::Vector3d& lever_arm_imu = Eigen::Vector3d::Zero(),
        const EnuAlignmentResult* rtk_alignment = nullptr,
        const std::vector<TimedPose>* continuous_poses = nullptr);

    // Parses 10 Hz /system_info JSON telemetry messages into RigSystemTelemetry diagnostics.
    class TersusSystemInfoParser {
    public:
        void feedJson(std::string_view json_text, uint64_t log_time_ns);
        [[nodiscard]] RigSystemTelemetry summary() const;

    private:
        RigSystemTelemetry state_;
    };

    // Formats RigSystemTelemetry into a JSON summary object for capture metadata reports.
    [[nodiscard]] nlohmann::json systemTelemetryToJson(const RigSystemTelemetry& telemetry);

} // namespace lfs::slam::lidar
