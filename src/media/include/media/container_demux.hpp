/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "media/hdr_tonemap.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace lfs::media {

    struct ContainerTrackPtsOptions {
        bool probe_stream_info = false;
        bool use_header_start_pts = false;
        bool reject_attached_pic = false;
        size_t max_packets = 0;
    };

    struct ContainerTrackPts {
        std::optional<int64_t> start_pts;
        int32_t time_base_num = 0;
        int32_t time_base_den = 1;
        std::vector<int64_t> pts;
    };

    struct ContainerGpmfStreamInfo {
        int display_rotation_degrees = 0;
        double video_fps = 0.0;
        double duration_seconds = 0.0;
        bool exceeded_packet_limit = false;
        bool io_error = false;
        size_t packet_count = 0;
    };

    struct ContainerVideoStreamInfo {
        int stream_index = -1;
        bool camera_image = false;
        bool is_hdr = false;
        io::HdrFormat hdr_format = io::HdrFormat::SDR;
        bool color_known = false;
        int width = 0;
        int height = 0;
        int32_t time_base_num = 0;
        int32_t time_base_den = 1;
        int32_t avg_frame_rate_num = 0;
        int32_t avg_frame_rate_den = 1;
        double duration_seconds = 0.0;
        std::optional<int64_t> start_pts;
        int display_rotation = 0;
    };

    struct ContainerRecordingProbe {
        std::string log_profile;
        std::string spherical_projection;
        bool spherical_stereo = false;
        bool spherical_cropped = false;
        std::vector<std::string> creation_times;
        std::vector<ContainerVideoStreamInfo> video_streams;
        std::vector<int> dji_tracks;
        bool has_gpmd_track = false;
    };

    // Rescales a presentation timestamp in numerator/denominator ticks into nanoseconds
    // with FFmpeg's nearest-ties-away-from-zero rounding. Returns INT64_MIN on overflow.
    [[nodiscard]] LFS_MEDIA_API int64_t rescalePtsToNanoseconds(int64_t pts, int32_t numerator,
                                                                int32_t denominator) noexcept;

    // Reads all candidate "creation_time" tags in order: container metadata first, then each stream.
    [[nodiscard]] LFS_MEDIA_API std::vector<std::string> probeContainerCreationTimes(
        const std::filesystem::path& path);

    // Demuxes raw presentation timestamps for the requested video stream indices.
    [[nodiscard]] LFS_MEDIA_API bool readContainerVideoTrackPts(
        const std::filesystem::path& path,
        std::span<const int> stream_indices,
        const ContainerTrackPtsOptions& options,
        std::stop_token stop,
        std::vector<ContainerTrackPts>& out_tracks);

    using ContainerGpmfPacketCallback = bool (*)(double pts_s, double duration_s,
                                                 const uint8_t* data, size_t size, void* user_data);

    // Streams raw GPMF metadata packets incrementally without retaining payloads in memory.
    // Callback returns false to stop early.
    [[nodiscard]] LFS_MEDIA_API std::optional<ContainerGpmfStreamInfo> readContainerGpmfStreamRaw(
        const std::filesystem::path& path,
        size_t max_packets,
        size_t max_packet_bytes,
        std::stop_token stop,
        ContainerGpmfPacketCallback callback,
        void* user_data);

    template <typename Fn>
    [[nodiscard]] std::optional<ContainerGpmfStreamInfo> readContainerGpmfStream(
        const std::filesystem::path& path,
        const size_t max_packets,
        const size_t max_packet_bytes,
        const std::stop_token stop,
        Fn&& fn) {
        using Callable = std::remove_reference_t<Fn>;
        const auto trampoline = [](const double pts_s, const double duration_s,
                                   const uint8_t* const data, const size_t size,
                                   void* const opaque) -> bool {
            return (*static_cast<Callable*>(opaque))(pts_s, duration_s,
                                                     std::span<const uint8_t>(data, size));
        };
        return readContainerGpmfStreamRaw(path, max_packets, max_packet_bytes, stop, trampoline, &fn);
    }

    // Probes container video tracks, HDR/log metadata, spherical side data, and telemetry track indices.
    [[nodiscard]] LFS_MEDIA_API ContainerRecordingProbe inspectRecordingContainer(
        const std::filesystem::path& path,
        std::chrono::steady_clock::time_point deadline,
        std::stop_token stop);

    using ContainerPacketCallback = bool (*)(int stream_index, const uint8_t* data, size_t size, void* user_data);

    // Scans bounded packets from target_streams and invokes callback until it returns true or EOF.
    LFS_MEDIA_API void scanContainerTrackPacketsRaw(
        const std::filesystem::path& path,
        std::span<const int> target_streams,
        size_t max_packets,
        uint64_t max_scanned_bytes,
        size_t max_packet_bytes,
        std::string_view oversize_error_message,
        std::chrono::steady_clock::time_point deadline,
        std::stop_token stop,
        uint64_t& out_scanned_bytes,
        ContainerPacketCallback callback,
        void* user_data);

    template <typename Fn>
    void scanContainerTrackPackets(
        const std::filesystem::path& path,
        const std::span<const int> target_streams,
        const size_t max_packets,
        const uint64_t max_scanned_bytes,
        const size_t max_packet_bytes,
        const std::string_view oversize_error_message,
        const std::chrono::steady_clock::time_point deadline,
        const std::stop_token stop,
        uint64_t& out_scanned_bytes,
        Fn&& fn) {
        using Callable = std::remove_reference_t<Fn>;
        const auto trampoline = [](const int stream_index, const uint8_t* const data,
                                   const size_t size, void* const opaque) -> bool {
            return (*static_cast<Callable*>(opaque))(stream_index, std::span<const uint8_t>(data, size));
        };

        scanContainerTrackPacketsRaw(path, target_streams, max_packets, max_scanned_bytes, max_packet_bytes,
                                     oversize_error_message, deadline, stop, out_scanned_bytes, trampoline, &fn);
    }

} // namespace lfs::media
