/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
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
        std::vector<OsmoImuSample> imu;
        std::vector<OsmoGpsSample> gps;

        [[nodiscard]] bool usableImu() const { return imu.size() >= 100; }
        [[nodiscard]] bool usableGps() const { return gps.size() >= 2; }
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
        bool has_clip_timestamp = false, has_frame_sequence = false, has_frame_timestamp = false, has_sensor_readout = false, has_sensor_fps = false, has_focal_length = false, has_clip_distortion = false, has_camera_attitude = false, has_camera_acc = false;
        unsigned stream_id = 0, sensor_width = 0, sensor_height = 0, imu_sampling_rate_hz = 0;
        float sensor_fps = 0, digital_focal_length = 0;
        uint64_t sensor_readout_time = 0;
        unsigned eis_status = 0;
        std::array<float, 4> clip_distortion{};
        Quaternion camera_attitude{};
        std::array<float, 3> camera_acc{};
        std::vector<DewarpProfile> dewarp_profiles;
        std::vector<unsigned> unknown_top_fields;
    };
    struct OsmoTelemetryPacket {
        double pts_s = 0.0;
        std::string_view bytes;
    };
    [[nodiscard]] bool is_supported_schema(std::string_view schema);
    // Compact diagnostic intentionally omits serial/firmware data.
    std::string diagnostic_json(const OsmoMetadata&);
    // Full calibration values and field presence; does not assign a projection
    // equation, physical lens, quaternion convention or metric baseline.
    std::string calibration_json(const OsmoMetadata&);
    // Parses one ProductMeta packet from a dvtm_oq101 or dvtm_OQ102 CAM stream. stream_index is provenance only.
    OsmoMetadata parse(std::string_view packet, int stream_index = -1, const OsmoMetadata* validated_context = nullptr);
    // Parses a chronological sequence of raw djmd packets from one Osmo metadata stream into IMU and GPS tracks.
    [[nodiscard]] std::optional<OsmoTelemetry> parse_telemetry_packets(std::span<const OsmoTelemetryPacket> packets,
                                                                       int metadata_stream_index = -1);
    // Fast demux pass over the Osmo djmd metadata stream extracting high-rate IMU and optional GPS telemetry.
    [[nodiscard]] std::optional<OsmoTelemetry> read_telemetry(const std::filesystem::path& video,
                                                              int metadata_stream_index = -1,
                                                              std::stop_token stop = {});
} // namespace lfs::slam::osmo
