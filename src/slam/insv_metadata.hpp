/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace lfs::slam {

    struct InsvReadOptions {
        // The current A1 trailer is about 17 MiB.  A generous bound prevents
        // an arbitrary media file from turning this reader into a full-file
        // allocation while allowing future trailer growth.
        uint64_t max_trailer_bytes = 256ull * 1024ull * 1024ull;
        uint64_t max_directory_bytes = 4ull * 1024ull * 1024ull;
        uint64_t max_record_bytes = 256ull * 1024ull * 1024ull;
        std::stop_token stop{};
        bool maker_only = false;
    };

    struct InsvRawProtobufField {
        uint32_t number = 0;
        uint8_t wire = 0;
        uint64_t varint = 0;
        std::vector<uint8_t> bytes;
    };

    struct InsvLensCalibration {
        double xi = 0.0, fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;
        double yaw = 0.0, pitch = 0.0, roll = 0.0;
        double tx = 0.0, ty = 0.0, tz = 0.0;
        double k1 = 0.0, k2 = 0.0, k3 = 0.0, p1 = 0.0, p2 = 0.0;
        int width = 0, height = 0, lens_type = 0;
        // V6 uses a different distortion model. Preserve the native coefficient order.
        std::optional<std::array<double, 13>> distortion_v6;
    };

    struct InsvCalibrationProfile {
        uint32_t protobuf_field = 0;
        std::string field_name;
        std::string raw;
        std::vector<InsvLensCalibration> lenses;
        std::string parse_error;
    };

    struct InsvMakerMetadata {
        // Serial data is deliberately represented only as presence.  The
        // reader never emits serial numbers or credentials.
        bool serial_number_present = false;
        // In-process 64-bit hash identifying the physical camera body, derived
        // from serial bytes (hashed and discarded) plus camera type and
        // embedded calibration profiles. Never serialized or logged.
        std::optional<uint64_t> body_fingerprint;
        std::string camera_type;
        std::string firmware_version;
        std::optional<uint64_t> creation_time_raw;
        std::optional<uint64_t> file_size_raw;
        std::optional<uint64_t> total_time_raw;
        std::optional<uint64_t> frame_rate_raw;
        std::optional<uint64_t> first_frame_timestamp_raw;
        std::optional<double> rolling_shutter_time_raw;
        std::map<uint32_t, std::vector<uint64_t>> dimensions;
        std::map<uint32_t, std::vector<uint64_t>> window_crop_info;
        std::optional<double> gyro_timestamp_raw;
        std::optional<bool> has_gyro_timestamp;
        std::vector<uint8_t> gyro_calibration_raw;
        std::optional<uint64_t> first_gps_timestamp_raw;
        std::optional<bool> is_raw_gyro;
        std::optional<uint64_t> pts_type_raw;
        std::map<uint32_t, std::vector<uint64_t>> gyro_config;
        std::vector<InsvCalibrationProfile> calibration_profiles;
        // All non-sensitive protobuf fields are retained, including unknown
        // fields, so callers can preserve provenance without guessing schema.
        std::map<uint32_t, std::vector<InsvRawProtobufField>> raw_fields;
    };

    struct InsvImuSample {
        uint64_t timestamp_raw = 0;
        double timestamp_seconds = 0.0;
        std::array<uint16_t, 3> accelerometer_raw{};
        std::array<uint16_t, 3> gyroscope_raw{};
        std::array<double, 3> accelerometer_g{};
        std::array<double, 3> gyroscope_deg_per_second{};
    };

    struct InsvImuData {
        std::vector<InsvImuSample> samples;
        std::string timestamp_units = "microseconds (parser-derived)";
        std::string accelerometer_units = "g (scaled using declared range)";
        std::string gyroscope_units = "degrees/second (scaled using declared range)";
        std::string channel_order = "accelPitch, accelYaw, accelRoll, gyroPitch, gyroYaw, gyroRoll";
        bool timestamp_units_verified_by_public_parser = true;
        bool scale_units_verified_by_public_parser = true;
        std::optional<double> accelerometer_range_g;
        std::optional<double> gyroscope_range_deg_per_second;
    };

    struct InsvExposureSample {
        uint64_t timestamp_raw = 0;
        double timestamp_seconds = 0.0;
        double value = 0.0;
    };

    struct InsvExposureData {
        std::vector<InsvExposureSample> samples;
        std::string timestamp_units = "microseconds (parser-derived)";
        std::string value_units = "unspecified by public record schema";
        bool value_units_verified = false;
    };

    struct InsvGpsSample {
        double unix_timestamp = 0.0;
        char fix = '\0';
        double latitude_degrees = 0.0;
        double longitude_degrees = 0.0;
        double speed_m_per_second = 0.0;
        double track_degrees = 0.0;
        double altitude_m = 0.0;
    };

    struct InsvGpsData {
        std::vector<InsvGpsSample> samples;
        uint64_t acquired_count = 0;
        std::string units = "Unix seconds, degrees, metres/second, degrees, metres";
        bool usable_fix_present = false;
    };

    struct InsvRecordDescriptor {
        uint16_t id = 0;
        std::string name;
        uint32_t size = 0;
        uint32_t trailer_offset = 0;
        bool known_layout = false;
        bool decoded = false;
        // Known records are represented by their typed arrays. Unknown record
        // payloads are retained under the bounded trailer/record limits so a
        // later schema addition can decode them without another media scan.
        bool payload_retained = false;
        std::vector<uint8_t> opaque_payload;
        std::string first_bytes_hex;
        std::string interpretation;
    };

    struct InsvMetadata {
        std::filesystem::path input;
        uint64_t file_size = 0;
        std::string terminal_magic;
        uint32_t trailer_version = 0;
        uint32_t trailer_length = 0;
        uint64_t trailer_start = 0;
        uint32_t directory_length = 0;
        std::vector<InsvRecordDescriptor> records;
        std::optional<InsvMakerMetadata> maker;
        InsvImuData imu;
        InsvExposureData exposure;
        InsvGpsData gps;
        bool has_imu_record = false;
        bool has_exposure_record = false;
        bool has_gps_record = false;
        bool has_rig_extrinsics = false;
        std::string rig_extrinsics_status =
            "Raw per-lens geometry is retained when provided; its conversion to a fixed rig transform is not yet validated.";
        std::string video_clock_status =
            "Container video PTS and trailer sensor clock relationship is unresolved.";
        std::string provenance_trailer = "ExifTool QuickTimeStream.pl ProcessInsta360 directory-table path";
        std::string provenance_records =
            "AdrianEddy telemetry-parser src/insta360/record.rs and extra_info.rs";
        std::string provenance_trailer_url =
            "https://github.com/exiftool/exiftool/blob/2200871d9cef988051d2a99d67df3bda6cbb30a8/lib/Image/ExifTool/QuickTimeStream.pl";
        std::string provenance_record_url =
            "https://github.com/AdrianEddy/telemetry-parser/blob/d45ebf2afce85fa691838fd32b3da8ae2fcac773/src/insta360/record.rs";
        std::string provenance_maker_url =
            "https://github.com/AdrianEddy/telemetry-parser/blob/d45ebf2afce85fa691838fd32b3da8ae2fcac773/src/insta360/extra_info.rs";
    };

    // Reads only the bounded terminal trailer and its records.  It does not
    // hash, decode, stitch, or scan the media payload.
    InsvMetadata readInsvMetadata(const std::filesystem::path& path,
                                  InsvReadOptions options = {});

    // Produces a compact diagnostic representation.  Large sensor arrays are
    // summarized by count and first/middle/last samples; the typed arrays stay
    // available in InsvMetadata for native consumers.
    nlohmann::json insvMetadataToJson(const InsvMetadata& metadata);

} // namespace lfs::slam
