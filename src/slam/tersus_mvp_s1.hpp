/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "recording_metadata.hpp"
#include "rig_camera.hpp"
#include "slam/session.hpp"
#include <io/mcap_reader.hpp>
#include <io/rosbag_reader.hpp>
#include <io/tersus_capture_io.hpp>

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

    enum class LidarRigVendor : uint8_t {
        TersusMvpS1 = 0,
        ShareC1 = 1,
    };

    enum class LidarContainerKind : uint8_t {
        Mcap = 0,
        Ros1Bag = 1,
    };

    // Overflow-checked signed timestamp helpers (no UB, MSVC-safe, no __int128 dependency).
    [[nodiscard]] inline bool checkedAddSignedNs(const uint64_t ts_ns,
                                                 const int64_t offset_ns,
                                                 uint64_t& out) noexcept {
        if (offset_ns >= 0) {
            const uint64_t add = static_cast<uint64_t>(offset_ns);
            if (ts_ns > std::numeric_limits<uint64_t>::max() - add)
                return false;
            out = ts_ns + add;
            return true;
        }
        const uint64_t sub = static_cast<uint64_t>(-(offset_ns + 1)) + 1ULL;
        if (ts_ns < sub)
            return false;
        out = ts_ns - sub;
        return true;
    }

    [[nodiscard]] inline bool checkedSubNs(const uint64_t a,
                                           const uint64_t b,
                                           int64_t& out) noexcept {
        if (a >= b) {
            const uint64_t diff = a - b;
            if (diff > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                return false;
            out = static_cast<int64_t>(diff);
            return true;
        }
        const uint64_t diff = b - a;
        if (diff > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            return false;
        out = -static_cast<int64_t>(diff);
        return true;
    }

    struct ClockAnchor {
        uint64_t sensor_ns = 0; // MCU / sensor header clock
        uint64_t host_ns = 0;   // Host bag / PPS wall clock
    };

    // Unifies host bag log_time_ns and sensor MCU header timestamps onto one capture-relative timeline.
    // For single-clock rigs (Tersus), logSeconds() and sensorSeconds() use the same origin (first_log_ns).
    // For split-clock rigs (SHARE C1), piecewise-linear PPS anchors map sensor MCU time <-> host time.
    struct LidarRigClock {
        uint64_t first_log_ns = 0;
        uint64_t first_sensor_ns = 0;
        int64_t imu_offset_ns = 0;
        bool has_split_clock = false;
        bool using_fallback_anchor = false;
        std::vector<ClockAnchor> pps_anchors;
        std::vector<int64_t> fallback_imu_offsets_;

        [[nodiscard]] double logSeconds(uint64_t log_ns) const noexcept;
        [[nodiscard]] std::optional<uint64_t> sensorToHostNs(uint64_t sensor_ns) const noexcept;
        [[nodiscard]] std::optional<uint64_t> hostToSensorNs(uint64_t host_ns) const noexcept;
        [[nodiscard]] double sensorSeconds(uint64_t sensor_ns) const noexcept;
        void setFallbackAnchorIfEmpty(uint64_t sensor_ns, uint64_t host_ns) noexcept;
        void recordFallbackImuSample(uint64_t sensor_ns, uint64_t host_ns) noexcept;
    };

    struct ShareInfoBagTelemetry {
        RigSystemTelemetry telemetry;
        std::vector<ClockAnchor> pps_anchors;
        size_t sys_info_messages = 0;
        size_t sync_time_messages = 0;
        size_t shot_trigger_messages = 0;
        size_t lidar_base_info_messages = 0;
    };

    struct TersusCameraCalibration {
        std::string name;
        std::string topic;
        std::string provenance = "tersus_factory_calibration";
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        std::array<double, 4> k{}; // OPENCV_FISHEYE k1..k4
        double theta_max = 1.65;

        // Per-lens valid circular aperture relative to min(width, height).
        // Tersus square circular fisheye uses 0.455; cropped rectangular fisheyes (e.g. SHARE C1 1920x1200)
        // compute their actual barrel radius fraction (~0.805) so only the dark corners are masked.
        double circle_radius_fraction = 0.455;
        // Immutable native monotonic angular limit (never exceeded during BA intrinsics updates).
        double native_theta_max = 1.95;
        bool cropped_rectangular_fisheye = false;
        double poly_fit_rms_px = 0.0;
        double poly_fit_max_px = 0.0;

        // OpenCV camera frame (+X right, +Y down, +Z forward) from LiDAR frame:
        // p_cam = R_cam_lidar * p_lidar + t_cam_lidar.
        Eigen::Matrix3d R_cam_lidar = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_cam_lidar = Eigen::Vector3d::Zero();

        // Derived camera frame from IMU frame:
        // p_cam = R_cam_imu * p_imu + t_cam_imu.
        Eigen::Matrix3d R_cam_imu = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_cam_imu = Eigen::Vector3d::Zero();

        [[nodiscard]] double validCircleRadiusPx() const noexcept {
            const int min_dim = std::min(width, height);
            return min_dim > 0 ? (circle_radius_fraction * double(min_dim)) : 0.0;
        }
        // Returns 0.0 when the candidate polynomial violates monotonicity or domain bounds.
        [[nodiscard]] double computeDomainThetaMax(const std::array<double, 4>& k_cand, double f_min) const noexcept;
        [[nodiscard]] rig::LensCalibration toRigLensCalibration() const;
    };

    struct TersusMvpS1Capture {
        LidarRigVendor vendor = LidarRigVendor::TersusMvpS1;
        LidarContainerKind container_kind = LidarContainerKind::Mcap;

        std::filesystem::path root_dir;
        std::filesystem::path mcap_path; // Main MCAP (Tersus) or ROS 1 .bag (SHARE C1)
        std::filesystem::path info_bag_path;
        std::filesystem::path calibration_path;
        std::filesystem::path device_info_path;
        std::filesystem::path metadata_yaml_path;
        std::filesystem::path preview_cloud_path;
        std::filesystem::path preview_image_path;
        std::filesystem::path odometry_path;
        std::string model = "MVP-S1";
        std::string serial_number;
        std::string firmware;
        std::string calibration_time;
        std::string project_name;
        std::string lidar_model;
        std::string create_time;
        bool imu_calibrated = false;

        // Signed IMU timestamp correction applied once immediately after IMU decode:
        // corrected_imu_ts_ns = raw_imu_ts_ns + imu_time_offset_ns.
        int64_t imu_time_offset_ns = 0;

        // LiDAR-to-IMU transform: p_imu = R_imu_lidar * p_lidar + t_imu_lidar.
        Eigen::Matrix3d R_imu_lidar = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_imu_lidar = Eigen::Vector3d::Zero();

        // Optional GNSS antenna phase-center lever arm expressed in IMU body frame.
        Eigen::Vector3d t_imu_gnss = Eigen::Vector3d::Zero();
        bool has_gnss_lever_arm = false;

        // Raw vendor offsets from calibration.yaml (kept for metadata/diagnostics only).
        Eigen::Vector3d rtk_offset_raw = Eigen::Vector3d::Zero();
        Eigen::Vector3d lidar_base_offset_raw = Eigen::Vector3d::Zero();

        std::vector<TersusCameraCalibration> cameras; // Ordered [left, right]
        std::string imu_topic = "/livox/imu";
        std::string lidar_topic = "/livox/lidar";
        std::string rtk_nmea_topic = "/rtk/nmea";
        std::string rtk_time_topic = "/rtk/time";
        std::string system_info_topic = "/system_info";

        [[nodiscard]] bool isShareC1() const noexcept { return vendor == LidarRigVendor::ShareC1; }
        [[nodiscard]] bool isRos1Bag() const noexcept { return container_kind == LidarContainerKind::Ros1Bag; }
    };

    // Unified, type-validated channel layout resolved once per capture summary.
    struct ResolvedLidarChannels {
        std::optional<uint32_t> imu;
        std::optional<uint32_t> lidar;
        std::optional<uint32_t> rtk_nmea;
        std::optional<uint32_t> rtk_time;
        std::optional<uint32_t> system_info;
        std::vector<std::optional<uint32_t>> cameras;
        std::vector<std::string> camera_topics;
        std::vector<uint64_t> camera_counts;
        std::vector<bool> camera_foxglove;
        uint64_t imu_count = 0;
        uint64_t lidar_count = 0;
        uint64_t rtk_nmea_count = 0;
        uint64_t rtk_time_count = 0;
        uint64_t system_info_count = 0;
        bool has_stats = false;
    };

    [[nodiscard]] ResolvedLidarChannels resolveLidarRigChannels(const TersusMvpS1Capture& cap,
                                                                const io::McapSummary& summary);
    [[nodiscard]] ResolvedLidarChannels resolveLidarRigChannels(const TersusMvpS1Capture& cap,
                                                                const io::RosbagSummary& summary);

    // Computes the monotonic angular limit for a 4-term equidistant fisheye polynomial.
    [[nodiscard]] double computeFisheyeThetaMax(const std::array<double, 4>& k, double f_min, int min_dim) noexcept;

    // Converts a CamOdoCal POLYFISHEYE lens (r(theta) = theta + sum_{m=2..7} k_m theta^m, optional p1/p2)
    // to OPENCV_FISHEYE (ThetaPolynomial4) via QR least-squares over the safe monotonic domain.
    [[nodiscard]] bool fitPolyFisheyeToOpenCvFisheye(
        const std::array<double, 6>& k2_to_k7,
        double a11,
        double a12,
        double a22,
        double u0,
        double v0,
        int width,
        int height,
        double max_incident_deg,
        TersusCameraCalibration& cam_out,
        double p1 = 0.0,
        double p2 = 0.0);

    // Parses auxiliary SHARE C1 info/info_*.bag telemetry and PPS synchronization anchors.
    [[nodiscard]] ShareInfoBagTelemetry readShareInfoBag(
        const std::filesystem::path& info_bag_path,
        const std::string& lidar_model_hint = {},
        const std::string& project_name_hint = {},
        std::stop_token stop = {});

    // Validates whether PPS anchor host timestamps overlap a recording's [rec_start_ns, rec_end_ns] span.
    [[nodiscard]] bool validateSharePpsOverlap(const std::vector<ClockAnchor>& anchors,
                                               uint64_t rec_start_ns,
                                               uint64_t rec_end_ns) noexcept;

    // Fast non-throwing checks for supported LiDAR-Inertial-Visual rig captures.
    [[nodiscard]] bool isTersusMvpS1Capture(const std::filesystem::path& path) noexcept;
    [[nodiscard]] bool isShareC1Capture(const std::filesystem::path& path) noexcept;
    [[nodiscard]] bool isLidarRigCapture(const std::filesystem::path& path) noexcept;

    // Resolves paths and loads factory camera/LiDAR/IMU calibration.
    [[nodiscard]] TersusMvpS1Capture loadTersusMvpS1Capture(const std::filesystem::path& path);
    [[nodiscard]] TersusMvpS1Capture loadShareC1Capture(const std::filesystem::path& path);
    [[nodiscard]] TersusMvpS1Capture loadLidarRigCapture(const std::filesystem::path& path);

    // Builds RecordingMetadata from already-loaded capture artifacts (avoids redundant disk reads).
    [[nodiscard]] RecordingMetadata buildTersusMvpS1Metadata(const TersusMvpS1Capture& cap,
                                                             const io::McapSummary& summary,
                                                             const ResolvedLidarChannels& channels,
                                                             const io::TersusOdometry& odom,
                                                             CameraVendor vendor,
                                                             std::stop_token stop = {});
    [[nodiscard]] RecordingMetadata buildShareC1Metadata(const TersusMvpS1Capture& cap,
                                                         const io::RosbagSummary& summary,
                                                         const ResolvedLidarChannels& channels,
                                                         const io::TersusOdometry& odom,
                                                         CameraVendor vendor,
                                                         std::stop_token stop = {});

    // Inspects a LiDAR rig capture and builds RecordingMetadata for the UI and Session.
    [[nodiscard]] RecordingMetadata readTersusMvpS1Metadata(const std::filesystem::path& path,
                                                            CameraVendor vendor,
                                                            std::stop_token stop = {});
    [[nodiscard]] RecordingMetadata readLidarRigMetadata(const std::filesystem::path& path,
                                                         CameraVendor vendor,
                                                         std::stop_token stop = {});

} // namespace lfs::slam
