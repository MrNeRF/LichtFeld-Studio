/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::io {

    struct McapSchema {
        uint16_t id = 0;
        std::string name;
        std::string encoding;
        std::string data;
    };

    struct McapChannel {
        uint16_t id = 0;
        uint16_t schema_id = 0;
        std::string topic;
        std::string message_encoding;
    };

    struct McapChunkIndex {
        uint64_t start_time_ns = 0;
        uint64_t end_time_ns = 0;
        uint64_t chunk_start_offset = 0;
        uint64_t chunk_length = 0;
        std::map<uint16_t, uint64_t> message_index_offsets;
        uint64_t message_index_length = 0;
        std::string compression;
        uint64_t compressed_size = 0;
        uint64_t uncompressed_size = 0;
    };

    struct McapSummary {
        uint64_t message_count = 0;
        uint32_t chunk_count = 0;
        uint64_t start_time_ns = 0;
        uint64_t end_time_ns = 0;
        std::map<uint16_t, McapSchema> schemas;
        std::map<uint16_t, McapChannel> channels;
        std::map<uint16_t, uint64_t> channel_message_counts;
        std::vector<McapChunkIndex> chunks;

        [[nodiscard]] double durationSeconds() const noexcept {
            return end_time_ns > start_time_ns ? double(end_time_ns - start_time_ns) * 1e-9 : 0.0;
        }
        [[nodiscard]] std::optional<uint16_t> findChannelByTopic(const std::string& topic) const noexcept;
        [[nodiscard]] std::optional<uint16_t> findChannelBySchemaSuffix(const std::string& schema_suffix) const noexcept;
        [[nodiscard]] uint64_t channelMessageCount(uint16_t channel_id) const noexcept;
        [[nodiscard]] std::string channelSchemaName(uint16_t channel_id) const;
    };

    struct McapMessageView {
        uint16_t channel_id = 0;
        uint32_t sequence = 0;
        uint64_t log_time_ns = 0;
        uint64_t publish_time_ns = 0;
        std::span<const uint8_t> data;
    };

    struct Ros1ImuSample {
        uint64_t timestamp_ns = 0;
        std::array<double, 3> gyro{};  // rad/s
        std::array<double, 3> accel{}; // m/s^2 or g (caller normalizes)
    };

    struct LivoxPoint {
        uint32_t offset_time_ns = 0;
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        uint8_t reflectivity = 0;
        uint8_t tag = 0;
        uint8_t line = 0;
    };

    struct LivoxLidarScan {
        uint64_t header_timestamp_ns = 0;
        uint64_t timebase_ns = 0;
        bool timebase_fell_back_to_header = false;
        std::vector<LivoxPoint> points;
    };

    struct Ros1CompressedImage {
        uint64_t timestamp_ns = 0;
        std::string format;
        std::vector<uint8_t> data;
    };

    struct RosRawImage {
        uint64_t timestamp_ns = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t step = 0;
        std::string encoding;
        std::span<const uint8_t> data;
    };

    struct RosOdometrySample {
        uint64_t timestamp_ns = 0;
        std::string frame_id;
        std::string child_frame_id;
        std::array<double, 3> position{};
        std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
        std::array<double, 3> linear_vel{};
        std::array<double, 3> angular_vel{};
    };

    struct RosCameraInfo {
        uint64_t timestamp_ns = 0;
        std::string frame_id;
        uint32_t width = 0;
        uint32_t height = 0;
        std::string distortion_model;
        std::vector<double> D;
        std::array<double, 9> K{};
    };

    struct RosTransformStamped {
        uint64_t timestamp_ns = 0;
        std::string parent_frame;
        std::string child_frame;
        std::array<double, 3> translation{};
        std::array<double, 4> quat_xyzw{0.0, 0.0, 0.0, 1.0};
    };

    // Fast non-throwing check for an MCAP v0 file magic header.
    [[nodiscard]] bool isMcapFile(const std::filesystem::path& path) noexcept;

    // Reads the MCAP summary section (schemas, channels, statistics, chunk indices) in O(summary) time.
    [[nodiscard]] McapSummary readMcapSummary(const std::filesystem::path& path);

    struct McapMessageLocation {
        uint64_t log_time_ns = 0;
        size_t chunk_index = 0;
        uint64_t offset_in_chunk_records = 0;
    };

    struct McapChannelIndex {
        uint16_t channel_id = 0;
        uint64_t start_time_ns = 0;
        bool is_foxglove_schema = false;
        std::vector<McapMessageLocation> entries;

        [[nodiscard]] size_t size() const noexcept { return entries.size(); }
        [[nodiscard]] double entryTimeSeconds(const size_t i) const noexcept {
            if (i >= entries.size())
                return 0.0;
            const uint64_t t = entries[i].log_time_ns;
            return t > start_time_ns ? double(t - start_time_ns) * 1e-9 : 0.0;
        }
    };

    // Builds a random-access index for one channel using MCAP MessageIndex records (no chunk payload reads
    // when message indices are present; falls back to scanning chunks if message indices are omitted).
    [[nodiscard]] McapChannelIndex buildMcapChannelIndex(
        const std::filesystem::path& path,
        const McapSummary& summary,
        uint16_t channel_id);

    // Random-access reader for indexed MCAP messages. Supports uncompressed (single seek per frame)
    // and zstd-compressed chunks (bounded 2-chunk LRU cache). Thread-safe.
    class McapRandomReader {
    public:
        McapRandomReader(std::filesystem::path path, McapSummary summary);
        ~McapRandomReader();
        McapRandomReader(const McapRandomReader&) = delete;
        McapRandomReader& operator=(const McapRandomReader&) = delete;

        [[nodiscard]] const McapSummary& summary() const noexcept { return summary_; }
        [[nodiscard]] bool readMessagePayload(const McapMessageLocation& loc,
                                              std::vector<uint8_t>& payload_out,
                                              uint64_t* log_time_ns_out = nullptr) const;
        [[nodiscard]] bool readCompressedImage(const McapChannelIndex& index,
                                               size_t frame_index,
                                               Ros1CompressedImage& out) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        McapSummary summary_;
    };

    // Streams chunks in non-decreasing log_time order, merging overlapping chunks and sorting
    // intra-chunk records before invoking callback for wanted channels (all channels if empty).
    // Supports uncompressed and zstd chunks with strict bounds validation.
    void streamMcapMessages(
        const std::filesystem::path& path,
        const McapSummary& summary,
        const std::vector<uint16_t>& wanted_channels,
        const std::function<bool(const McapMessageView&)>& callback,
        std::stop_token stop = {});

    // ROS 1 binary message decoders.
    [[nodiscard]] bool decodeRos1Imu(std::span<const uint8_t> payload, Ros1ImuSample& out,
                                     std::string* frame_id_out = nullptr) noexcept;
    [[nodiscard]] bool decodeRos1LivoxCustomMsg(std::span<const uint8_t> payload, LivoxLidarScan& out);
    [[nodiscard]] bool decodeRos1CompressedImage(std::span<const uint8_t> payload, bool is_foxglove_schema,
                                                 Ros1CompressedImage& out);
    [[nodiscard]] bool decodeRos1RawImage(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                          RosRawImage& out) noexcept;
    [[nodiscard]] bool decodeRos1String(std::span<const uint8_t> payload, std::string& out);
    [[nodiscard]] bool decodeRos1Odometry(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                          RosOdometrySample& out);
    [[nodiscard]] bool decodeRos1CameraInfo(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                            RosCameraInfo& out);
    [[nodiscard]] bool decodeRos1TfMessage(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                           std::vector<RosTransformStamped>& out);

    // ROS 2 CDR (little-endian) message decoders.
    [[nodiscard]] bool decodeRos2RawImageCdr(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                             RosRawImage& out) noexcept;
    [[nodiscard]] bool decodeRos2OdometryCdr(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                             RosOdometrySample& out);
    [[nodiscard]] bool decodeRos2CameraInfoCdr(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                               RosCameraInfo& out);
    [[nodiscard]] bool decodeRos2TfMessageCdr(std::span<const uint8_t> payload, uint64_t fallback_log_ns,
                                              std::vector<RosTransformStamped>& out);

} // namespace lfs::io
