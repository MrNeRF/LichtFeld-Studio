/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "calibration.hpp"
#include "gpmf_metadata.hpp"
#include "insv_metadata.hpp"
#include "osmo_metadata.hpp"
#include "srt_metadata.hpp"
#include <array>
#include <functional>
#include <io/video/video_color.hpp>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <slam/recording.hpp>
#include <span>
#include <vector>

namespace lfs::slam {
    struct ViMcapMetadata;
    struct RigVideoOptions;

    struct DjiRecordingIdentity {
        std::string serial;
        uint64_t clip_timestamp_us;
    };

    struct RecordingMetadata {
        std::filesystem::path source;
        CameraVendor detected_vendor = CameraVendor::Auto;
        std::optional<Calibration> tracking_calibration;
        std::shared_ptr<const InsvMetadata> insta360;
        std::shared_ptr<const GpmfMetadata> gpmf;
        std::shared_ptr<const SrtMetadata> srt;
        // Clip-local clocks. Only populated for recordings without a competing motion source.
        std::vector<std::vector<DjiFlightSample>> flight_tracks;
        std::shared_ptr<const ViMcapMetadata> vi_mcap;
        std::vector<osmo::OsmoMetadata> dji_osmo;
        std::shared_ptr<const osmo::OsmoTelemetry> dji_osmo_telemetry;
        std::optional<DjiRecordingIdentity> dji_identity;
        std::optional<PackedFisheyeSource> packed_fisheye;
        std::filesystem::path split_insv_companion;
        nlohmann::json report;
        std::vector<RecordingPreviewInfo> clip_previews;
        io::video::VideoStreamSourceColors stream_hdr_formats;

        [[nodiscard]] bool hasPairedSplitInsvTracks() const {
            if (split_insv_companion.empty())
                return false;
            const auto& tracks = report.at("video_tracks");
            return tracks.size() == 2 && tracks[1].contains("source_path");
        }
    };

    struct ClipTimelineEntry {
        std::filesystem::path path;
        double start_time = 0.0;
        double duration = 0.0;
        size_t start_frame = 0;
        size_t frame_count = 1;
        int width = 0;
        int height = 0;
        double fps = 30.0;
        std::vector<int> stream_indices;
        std::vector<double> frame_times; // Indexed presentation times when needed by the source.
        bool frame_times_unavailable = false;
    };

    // Single authoritative clip timeline & frame-index layout shared by CaptureSource,
    // monocular Session, and dual-fisheye RigSession so external masks stay frame-accurate
    // across clip boundaries.
    [[nodiscard]] std::vector<ClipTimelineEntry> resolveClipTimeline(
        const nlohmann::json& report,
        const std::vector<std::filesystem::path>& clip_paths,
        double fallback_fps = 30.0, std::stop_token stop = {},
        std::span<const double> panorama_frame_times = {}, bool index_variable_rate = false,
        const std::function<std::optional<std::vector<double>>(const std::filesystem::path&)>& cached_times = {});

    [[nodiscard]] std::vector<std::filesystem::path> resolveRecordingVideoPaths(
        const std::vector<std::filesystem::path>& paths, CameraVendor vendor, std::stop_token stop = {});

    [[nodiscard]] std::filesystem::path potentialSplitInsvCompanionPath(const std::filesystem::path& primary);

    [[nodiscard]] std::filesystem::path recordingTrackPath(const nlohmann::json& track,
                                                           const std::filesystem::path& default_path);

    [[nodiscard]] std::array<size_t, 2> recordingRigTrackIndices(
        const RecordingMetadata& metadata, const std::array<int, 2>& stream_indices);

    void configureRecordingRigInputs(RigVideoOptions& options, const RecordingMetadata& metadata,
                                     const std::filesystem::path& default_path,
                                     const std::array<size_t, 2>& track_indices = {0, 1});

    [[nodiscard]] RecordingPreviewInfo recordingPreviewInfo(const RecordingMetadata& metadata);

    RecordingMetadata readRecordingMetadata(const std::filesystem::path& video,
                                            CameraVendor vendor, std::stop_token stop = {});
    RecordingMetadata readRecordingMetadata(const std::filesystem::path& video,
                                            CameraVendor vendor, std::stop_token stop,
                                            std::optional<PackedFisheyeSource> packed, bool assume_equirectangular = false);
    RecordingMetadata readMultiVideoMetadata(
        const std::vector<std::filesystem::path>& videos, CameraVendor vendor, std::stop_token stop = {},
        const std::function<RecordingMetadata(const std::filesystem::path&)>& read_clip = {});
} // namespace lfs::slam
