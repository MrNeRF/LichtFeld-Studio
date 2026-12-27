/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam::osmo {
    struct Quaternion {
        float w = 0, x = 0, y = 0, z = 0;
        bool present = false;
        std::string direction = "unknown";
    };
    struct OsmoCamImuExtrinsics {
        bool master_valid = false;
        Quaternion master_q{};
        bool slave_valid = false;
        Quaternion slave_q{};
    };
    struct OsmoFrameExposure {
        double time_s = 0.0;
        int64_t pts = std::numeric_limits<int64_t>::min();
        uint32_t exposure_num = 0;
        uint32_t exposure_den = 0;
        double exposure_time_s = 0.0;
        double iso = 0.0;          // continuous sensor gain * 100 when available, else discrete ISO
        double discrete_iso = 0.0; // raw cam.f3.f1 ISO
        double sensor_gain = 0.0;  // raw cam.f19.f3.f5 continuous gain
        uint32_t f_number_num = 0;
        uint32_t f_number_den = 0;
        double f_number = 0.0;
        double exposure_bias_ev = 0.0;
        bool has_exposure_bias = false;
        uint32_t color_temp_k = 0;
        std::array<float, 2> per_lens_lv{};
        std::array<bool, 2> has_per_lens_lv{};
        std::array<float, 2> per_lens_ev_delta{};
        std::array<bool, 2> has_per_lens_ev_delta{};

        [[nodiscard]] bool hasExposure() const {
            return (exposure_num > 0 && exposure_den > 0) || iso > 0.0 || f_number > 0.0;
        }
    };
    struct OsmoDbgiFrame {
        uint64_t frame_timestamp_us = 0;
        float metered_lv = 0.0f;
        bool has_metered_lv = false;
        float exposure_ratio = 0.0f;
        bool has_exposure_ratio = false;
    };
    struct OsmoImuSample {
        double time_s = 0.0;
        std::array<double, 3> gyro_radps{};
        std::array<double, 3> accel_mps2{};
    };
    struct OsmoGpsSample {
        double time_s = 0.0;
        double lat_deg = 0.0;
        double lon_deg = 0.0;
        double alt_m = 0.0;
    };
    struct OsmoTelemetry {
        std::string schema;
        std::string product;
        int metadata_stream_index = -1;
        bool has_raw_imu = false;
        bool has_attitude_imu = false;
        double imu_rate_hz = 0.0;
        double frame_accel_rate_hz = 0.0;
        double sensor_readout_seconds = 0.0;
        unsigned sensor_read_direction = 0;
        OsmoCamImuExtrinsics cam_imu_extrinsics{};
        std::vector<OsmoImuSample> imu;
        std::vector<OsmoGpsSample> gps;
        std::vector<OsmoFrameExposure> exposure;

        [[nodiscard]] bool usableImu() const { return imu.size() >= 100; }
        [[nodiscard]] bool usableGps() const { return gps.size() >= 2; }
        [[nodiscard]] bool usableExposure() const { return !exposure.empty(); }
    };
    struct DewarpProfile {
        unsigned schema_slot = 0;
        std::string kind;
        bool present = false, has_intrinsics = false, has_distortion = false, has_cam_extri_q = false, has_cam_imu_extri_q = false;
        float fx = 0, fy = 0, cx = 0, cy = 0, k1 = 0, k2 = 0, k3 = 0, k4 = 0, xi = 0, width = 0, height = 0;
        float k5 = 0, k6 = 0, k7 = 0, k8 = 0, k9 = 0;
        std::array<bool, 9> distortion_present{};
        float yaw = 0, pitch = 0, roll = 0, lens_model = 0, temperature = 0;
        std::vector<float> p, q, occlusion_pt_x, occlusion_pt_y, tangent_coeff;
        Quaternion cam_imu_extri_q{}, cam_extri_q{};
        bool cam_imu_cali_enable = false;
    };
    struct OsmoMetadata {
        int metadata_stream_index = -1; // container provenance; schema does not establish video-track association
        std::string schema, library_version, product_version, product, serial, firmware;
        uint64_t clip_timestamp_us = 0, frame_sequence = 0, frame_timestamp_us = 0;
        bool has_clip_timestamp = false, has_frame_sequence = false, has_frame_timestamp = false, has_sensor_readout = false, has_sensor_read_direction = false, has_sensor_line_time = false, has_sensor_timestamp_offset = false, has_sensor_readout_seconds = false, has_sensor_fps = false, has_focal_length = false, has_clip_distortion = false, has_camera_attitude = false, has_camera_acc = false;
        unsigned stream_id = 0, sensor_width = 0, sensor_height = 0, imu_sampling_rate_hz = 0;
        unsigned sensor_read_direction = 0;
        float sensor_fps = 0, digital_focal_length = 0;
        uint64_t sensor_readout_time = 0;
        uint64_t sensor_line_time_ns = 0;
        int64_t sensor_timestamp_offset_us = 0;
        double sensor_readout_seconds = 0.0;
        unsigned eis_status = 0;
        std::array<float, 4> clip_distortion{};
        Quaternion camera_attitude{};
        std::array<float, 3> camera_acc{};
        std::optional<OsmoFrameExposure> frame_exposure;
        std::vector<DewarpProfile> dewarp_profiles;
        std::vector<unsigned> unknown_top_fields;
    };
    struct OsmoTelemetryPacket {
        double pts_s = 0.0;
        std::string_view bytes;
        int64_t raw_pts = std::numeric_limits<int64_t>::min();
    };
    [[nodiscard]] bool is_supported_schema(std::string_view schema);
    // Compact diagnostic intentionally omits serial/firmware data.
    std::string diagnostic_json(const OsmoMetadata&);
    // Full calibration values and field presence; does not assign a projection
    // equation, physical lens, quaternion convention or metric baseline.
    std::string calibration_json(const OsmoMetadata&);
    // Parses one ProductMeta packet from a dvtm_oq101 or dvtm_OQ102 CAM stream. stream_index is provenance only.
    OsmoMetadata parse(std::string_view packet, int stream_index = -1, const OsmoMetadata* validated_context = nullptr);
    // Parses one per-lens dbginfo_oq102 packet from a CAM dbgi stream.
    [[nodiscard]] std::optional<OsmoDbgiFrame> parse_dbgi_packet(std::string_view packet);
    // Extracts factory-calibrated cam_imu_extri_q (cam_imu_cali_enable == 1) from parsed Osmo dewarp profiles.
    [[nodiscard]] OsmoCamImuExtrinsics extract_cam_imu_extrinsics(std::span<const DewarpProfile> profiles);
    // Computes row-major 3x3 R_stream0_from_imu applying factory cam_imu_extri_q when calibrated and valid,
    // falling back to the nominal schema axis permutation when absent or outside physical bounds.
    [[nodiscard]] std::array<double, 9> calibrated_stream0_from_imu(const OsmoTelemetry& telemetry);
    // Parses a chronological sequence of raw djmd packets from one Osmo metadata stream into IMU, GPS, and exposure tracks.
    [[nodiscard]] std::optional<OsmoTelemetry> parse_telemetry_packets(std::span<const OsmoTelemetryPacket> packets,
                                                                       int metadata_stream_index = -1);
    // Fast demux pass over the Osmo djmd metadata stream extracting high-rate IMU, optional GPS, and per-frame exposure.
    [[nodiscard]] std::optional<OsmoTelemetry> read_telemetry(const std::filesystem::path& video,
                                                              int metadata_stream_index = -1,
                                                              std::stop_token stop = {});
    // Fast demux pass extracting per-frame exposure from the richest Osmo djmd stream (plus optional targeted dbgi LV).
    [[nodiscard]] std::vector<OsmoFrameExposure> read_exposure_track(const std::filesystem::path& video,
                                                                     int djmd_stream_index = -1,
                                                                     std::stop_token stop = {});
    // Enriches an exposure track with per-lens dbgi metered LV for the requested container PTS values via index seeks.
    void enrich_exposure_with_dbgi(const std::filesystem::path& video,
                                   std::span<const int64_t> target_pts,
                                   std::vector<OsmoFrameExposure>& exposures,
                                   std::stop_token stop = {});
    // Looks up the closest exposure sample by exact container PTS first, then nearest timestamp within max_dt_s.
    [[nodiscard]] std::optional<OsmoFrameExposure> lookup_exposure(std::span<const OsmoFrameExposure> track,
                                                                   double time_s,
                                                                   int64_t pts = std::numeric_limits<int64_t>::min(),
                                                                   double max_dt_s = 0.15);
    // Builds a spec-compliant little-endian JPEG APP1 Exif segment (ExposureTime, FNumber, ISOSpeedRatings, ExposureBiasValue).
    [[nodiscard]] std::vector<uint8_t> build_exif_app1_segment(const OsmoFrameExposure& exposure, int lens_index = -1);
    // Injects (or replaces) an APP1 Exif segment in an existing JPEG file without re-encoding image data.
    [[nodiscard]] bool inject_jpeg_exif_app1(const std::filesystem::path& jpeg_path,
                                             std::span<const uint8_t> app1_segment);
} // namespace lfs::slam::osmo
