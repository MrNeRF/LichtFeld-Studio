/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "insv_metadata.hpp"
#include "osmo_metadata.hpp"
#include "video.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <slam/recording.hpp>
#include <stop_token>
#include <vector>

namespace lfs::slam {

    // Both views share the decoded frame storage. The caller can materialize
    // contiguous images at the boundary that requires them.
    std::array<core::Tensor, 2> splitPackedFisheye(
        const core::Tensor& frame, PackedFisheyeLayout layout, bool reverse_lenses = false);

    enum class RigMetadataFormat { Auto,
                                   None,
                                   Insv,
                                   Osmo360 };

    struct RigVideoInput {
        std::filesystem::path path;
        int video_stream_index = -1;
        std::optional<int> attitude_stream_index;
        // Common rig clock = the original presentation clock plus this offset.
        // Separate files require explicit offsets, including an explicit zero.
        // Two tracks of the same container share its clock by default.
        std::optional<int64_t> source_to_rig_offset_ns;
        RigMetadataFormat metadata_format = RigMetadataFormat::Auto;
    };

    struct RigVideoOptions {
        std::array<RigVideoInput, 2> cameras;
        // Packed lenses share one physical track and its presentation clock.
        std::optional<PackedFisheyeLayout> packed_layout;
        bool reverse_packed_lenses = false;
        int processing_width_per_camera = 1920;
        VideoOptions decoding;
        // Exact nanosecond presentation-clock agreement is the default. A
        // nonzero tolerance is an explicit input contract, not frame dropping.
        int64_t maximum_pair_skew_ns = 0;
        // Normalized rig timestamps subtract this origin. By default, the
        // earliest declared, offset-corrected stream start supplies the origin.
        std::optional<int64_t> rig_time_origin_ns;
        size_t metadata_history_limit = 256;
        std::optional<double> common_end_time; // Exclusive end of a verified common source interval.
    };

    struct RigOsmoPacket {
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int32_t time_base_num = 0, time_base_den = 1;
        osmo::OsmoMetadata metadata;
    };

    struct RigOsmoStream {
        size_t input_camera_index = 0; // Identifies the container, not a physical lens.
        int metadata_stream_index = -1;
        uint64_t packets_seen = 0, history_evictions = 0;
        double parse_seconds = 0;
        osmo::OsmoMetadata first_packet;
        osmo::OsmoMetadata current_context;
        std::optional<osmo::OsmoMetadata> latest_calibration;
        std::deque<RigOsmoPacket> history;
    };

    struct RigRecordingMetadata {
        std::array<RigMetadataFormat, 2> formats{};
        // Shared-container inputs share one bounded, immutable trailer parse.
        std::array<std::shared_ptr<const InsvMetadata>, 2> insv;
        std::vector<RigOsmoStream> osmo_streams;
    };

    struct RigVideoFrame {
        std::array<VideoFrame, 2> cameras;
        std::array<int64_t, 2> source_in_rig_clock_ns{};
        uint64_t pair_index = 0;
        int64_t pair_skew_ns = 0; // Camera 1 minus camera 0.
        // The later presentation timestamp is the pair's availability time.
        // Original per-camera timestamps remain available for pose refinement.
        double timestamp = 0;
        // Multi-video provenance (populated when streaming N >= 1 dual-fisheye clips).
        uint32_t source_video_index = 0;
        uint64_t source_frame_index = 0; // Global CaptureSource frame index for mask alignment.
        std::optional<uint64_t> reader_source_frame_index;
        std::filesystem::path source_video_path;
        double source_local_timestamp = 0.0;
    };

    struct RigVideoDiagnostics {
        std::array<VideoDiagnostics, 2> cameras;
        std::array<int, 2> source_widths{}, source_heights{};
        std::array<int, 2> processing_widths{}, processing_heights{};
        std::array<int64_t, 2> source_to_rig_offsets_ns{};
        bool shared_container_clock = false;
        int64_t rig_time_origin_ns = 0;
        int64_t maximum_pair_skew_ns = 0;
        uint64_t emitted_pairs = 0;
        uint64_t timestamp_mismatches = 0;
        bool unequal_end_of_stream = false;
        bool failed = false;
        bool finished = false;
    };

    // A bounded native input for one fixed two-camera rig. The two images are
    // never stitched, packed or projected to a common image. The caller owns
    // one returned pair; no implicit buffering, resampling or stale-frame reuse
    // takes place here. A shared rig tracker must consume both observations.
    class RigVideo {
    public:
        RigVideo(RigVideoOptions options, std::stop_token stop = {});
        ~RigVideo();
        RigVideo(const RigVideo&) = delete;
        RigVideo& operator=(const RigVideo&) = delete;

        bool next(RigVideoFrame& output, double minimum_timestamp = 0,
                  std::chrono::steady_clock::time_point preview_deadline = std::chrono::steady_clock::time_point::max());
        // Offline target-timestamp stepping: after seek(), resynchronizes independent keyframe
        // streams by advancing only the lagging stream until a valid pair forms, then advances
        // synchronized pairs until the rig timestamp reaches target_timestamp.
        bool nextAtOrAfter(RigVideoFrame& output, double target_timestamp);
        void seek(double timestamp);
        // Independently advance indexed streams for offline sampling. Use nextAtOrAfter to resync.
        bool seekForTarget(double current_timestamp, double target_timestamp);
        // Selected camera's container index expressed in rig time.
        [[nodiscard]] std::vector<double> keyframeTimestamps(size_t camera = 0) const;
        void setSourceEpoch(std::chrono::steady_clock::time_point epoch);
        void shiftSourceEpoch(std::chrono::steady_clock::duration delta);
        RigVideoDiagnostics diagnostics() const;
        // Like next()/seek(), this borrowed view requires caller serialization.
        // Packet timestamps and sensor-clock timestamps are kept distinct.
        const RigRecordingMetadata& metadata() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Demuxes exact rig-clock local presentation timestamps (seconds, matching RigVideo::next()
    // ordering and common_end_time) without decoding frames. Returns empty for image sequences
    // or containers without strict presentation timestamps.
    [[nodiscard]] std::vector<double> readRigPresentationTimes(
        const RigVideoOptions& options, std::stop_token stop = {});

} // namespace lfs::slam
