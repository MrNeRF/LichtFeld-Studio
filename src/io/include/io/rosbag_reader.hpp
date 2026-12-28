/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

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

    struct Ros1CompressedImage;

    struct RosbagConnection {
        uint32_t id = 0;
        std::string topic;
        std::string type;
        std::string md5sum;
    };

    struct RosbagChunkInfo {
        uint64_t chunk_pos = 0;
        uint64_t start_time_ns = 0;
        uint64_t end_time_ns = 0;
        bool has_time_bounds = false;
        std::string compression;
        uint32_t compressed_size = 0;
        uint32_t uncompressed_size = 0;
        std::map<uint32_t, uint32_t> conn_counts;
    };

    struct RosbagSummary {
        uint64_t index_pos = 0;
        uint64_t message_count = 0;
        uint64_t start_time_ns = 0;
        uint64_t end_time_ns = 0;
        std::map<uint32_t, RosbagConnection> connections;
        std::map<uint32_t, uint64_t> connection_message_counts;
        std::vector<RosbagChunkInfo> chunks;
        bool unchunked = false;

        [[nodiscard]] double durationSeconds() const noexcept {
            return end_time_ns > start_time_ns ? double(end_time_ns - start_time_ns) * 1e-9 : 0.0;
        }
        [[nodiscard]] std::optional<uint32_t> findConnectionByTopic(const std::string& topic) const noexcept;
        [[nodiscard]] std::optional<uint32_t> findConnectionByTypeSuffix(const std::string& suffix) const noexcept;
        [[nodiscard]] uint64_t connectionMessageCount(uint32_t conn_id) const noexcept;
        [[nodiscard]] std::string connectionType(uint32_t conn_id) const;
    };

    struct RosbagMessageLocation {
        uint64_t log_time_ns = 0;
        size_t chunk_index = 0;
        uint64_t offset_in_chunk = 0;
    };

    struct RosbagChannelIndex {
        uint32_t conn_id = 0;
        uint64_t start_time_ns = 0;
        std::vector<RosbagMessageLocation> entries;

        [[nodiscard]] size_t size() const noexcept { return entries.size(); }
        [[nodiscard]] double entryTimeSeconds(size_t i) const noexcept {
            if (i >= entries.size())
                return 0.0;
            const uint64_t t = entries[i].log_time_ns;
            return t > start_time_ns ? double(t - start_time_ns) * 1e-9 : 0.0;
        }
    };

    struct RosbagMessageView {
        uint32_t conn_id = 0;
        uint64_t log_time_ns = 0;
        std::span<const uint8_t> data;
    };

    // Fast non-throwing check for the ROS1 bag v2.0 magic header ("#ROSBAG V2.0\n").
    [[nodiscard]] bool isRosbagFile(const std::filesystem::path& path) noexcept;

    // Reads ROS1 bag v2.0 connection headers, chunk table, and time bounds.
    [[nodiscard]] RosbagSummary readRosbagSummary(const std::filesystem::path& path);

    // Builds a time-sorted random-access message index for one connection ID.
    [[nodiscard]] RosbagChannelIndex buildRosbagChannelIndex(
        const std::filesystem::path& path,
        const RosbagSummary& summary,
        uint32_t conn_id);

    // Thread-safe random-access reader supporting uncompressed ("none") and bzip2 ("bz2") chunks
    // with a bounded LRU cache.
    class RosbagRandomReader {
    public:
        RosbagRandomReader(std::filesystem::path path, RosbagSummary summary);
        ~RosbagRandomReader();
        RosbagRandomReader(const RosbagRandomReader&) = delete;
        RosbagRandomReader& operator=(const RosbagRandomReader&) = delete;

        [[nodiscard]] const RosbagSummary& summary() const noexcept { return summary_; }
        [[nodiscard]] bool readMessagePayload(const RosbagMessageLocation& loc,
                                              std::vector<uint8_t>& payload_out,
                                              uint64_t* log_time_ns_out = nullptr) const;
        [[nodiscard]] bool readCompressedImage(const RosbagChannelIndex& index,
                                               size_t frame_index,
                                               Ros1CompressedImage& out) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        RosbagSummary summary_;
    };

    inline constexpr uint64_t kDefaultRosbagMaxActiveMergeBytes = 384ULL * 1024ULL * 1024ULL;

    // Streams messages for wanted_connections (all if empty) in chunk/timestamp order.
    void streamRosbagMessages(
        const std::filesystem::path& path,
        const RosbagSummary& summary,
        const std::vector<uint32_t>& wanted_connections,
        const std::function<bool(const RosbagMessageView&)>& callback,
        std::stop_token stop = {},
        uint64_t max_active_bytes = kDefaultRosbagMaxActiveMergeBytes);

} // namespace lfs::io
