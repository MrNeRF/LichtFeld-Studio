/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace lfs::slam {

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

    // Fast non-throwing check for an MCAP v0 file magic header.
    [[nodiscard]] bool isMcapFile(const std::filesystem::path& path) noexcept;

    // Reads the MCAP summary section (schemas, channels, statistics, chunk indices) in O(summary) time.
    [[nodiscard]] McapSummary readMcapSummary(const std::filesystem::path& path);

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
    [[nodiscard]] bool decodeRos1Imu(std::span<const uint8_t> payload, Ros1ImuSample& out) noexcept;
    [[nodiscard]] bool decodeRos1LivoxCustomMsg(std::span<const uint8_t> payload, LivoxLidarScan& out);
    [[nodiscard]] bool decodeRos1CompressedImage(std::span<const uint8_t> payload, bool is_foxglove_schema,
                                                 Ros1CompressedImage& out);

} // namespace lfs::slam
