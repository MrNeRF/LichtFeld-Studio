/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "io/video/cube_lut.cuh"
#include "io/video/video_color.hpp"
#include "media/decoded_video_frame.hpp"
#include "media/hdr_tonemap.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stop_token>

namespace lfs::media {

    enum class VideoColorMatrixMode : uint8_t {
        SoftwareDefault,
        BT601,
        BT709,
    };

    inline constexpr int64_t kVideoNoPts = std::numeric_limits<int64_t>::min();

    struct VideoDecodeOpenOptions {
        std::optional<int> video_stream_index;
        std::optional<int> attitude_stream_index;
        bool read_motion_metadata = true;
        bool has_metadata_callback = false;
        bool causal_replay = false;
        bool use_demux_timeline = false;
        bool request_hardware = true;
        bool require_hardware = false;
        bool allow_cpu_fallback = true;
        bool cuda_runtime_ready = false;
        int software_decode_threads = 0;
        io::video::VideoColorOptions color{};
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors;
        std::optional<io::video::ResolvedVideoColor> resolved_color_override;
    };

    struct VideoDecodeStreamInfo {
        int video_stream_index = -1;
        bool video_stream_explicit = false;
        int attitude_stream_index = -1;
        bool attitude_stream_explicit = false;
        uint64_t attitude_stream_candidates = 0;
        bool attitude_stream_ambiguous = false;
        bool using_hw_decode = false;
        bool hardware_active = false;
        bool cpu_fallback = false;
        int codec_width = 0;
        int codec_height = 0;
        int display_rotation = 0;
        int32_t time_base_num = 0;
        int32_t time_base_den = 1;
        double time_base = 0.0;
        int64_t start_pts = kVideoNoPts;
        double start_offset = 0.0;
        double duration = 0.0;
        double fps = 30.0;
        io::video::ResolvedVideoColor resolved_color{};
    };

    enum class VideoDecodeReceiveStatus : uint8_t {
        Frame,
        Again,
        Eof,
        Error,
    };

    struct VideoDecodeFrameInfo {
        VideoDecodeReceiveStatus status = VideoDecodeReceiveStatus::Error;
        int width = 0;
        int height = 0;
        int64_t pts = kVideoNoPts;
        int64_t best_effort_pts = kVideoNoPts;
        int64_t pkt_dts = kVideoNoPts;
        int frame_display_rotation = 0;
        bool is_cuda_hw = false;
        bool hw_is_nv12 = false;
        bool hw_is_p010 = false;
        bool sw_is_p010 = false;
        const uint8_t* hw_data[2] = {nullptr, nullptr};
        size_t hw_linesize[2] = {0, 0};

        int frame_color_space = 2;     // AVCOL_SPC_UNSPECIFIED
        int frame_color_primaries = 2; // AVCOL_PRI_UNSPECIFIED
        int frame_color_trc = 2;       // AVCOL_TRC_UNSPECIFIED
        int frame_color_range = 0;     // AVCOL_RANGE_UNSPECIFIED
        int frame_chroma_location = 0; // AVCHROMA_LOC_UNSPECIFIED
        int codec_color_space = 2;
        int codec_color_primaries = 2;
        int codec_color_trc = 2;
        int codec_color_range = 0;
        int codec_chroma_location = 0;
        int declared_color_space = 2;
        int declared_color_primaries = 2;
        int declared_color_trc = 2;
        int declared_color_range = 0;
        int declared_chroma_location = 0;
        bool full_range = false;
        const char* declared_color_space_name = "unknown";
        const char* declared_color_primaries_name = "unknown";
        const char* declared_color_trc_name = "unknown";
        const char* declared_color_range_name = "unknown";
        const char* declared_chroma_location_name = "unspecified";
    };

    enum class VideoDecodePacketKind : uint8_t {
        Video,
        Metadata,
        Eof,
        Error,
    };

    struct VideoDecodePacketInfo {
        VideoDecodePacketKind kind = VideoDecodePacketKind::Error;
        int stream_index = -1;
        bool is_attitude_stream = false;
        bool is_callback_stream = false;
        const uint8_t* data = nullptr;
        int size = 0;
        int64_t pts = kVideoNoPts;
        int64_t dts = kVideoNoPts;
        int64_t start_pts = kVideoNoPts;
        int32_t time_base_num = 0;
        int32_t time_base_den = 1;
        double time_base = 0.0;
    };

    struct VideoDecodeLutColorimetry {
        int matrix_code = 1; // 0=RGB, 1=BT601, 2=BT709, 3=BT2020
        const char* matrix_name = "unspecified";
        int chroma_location = 0;
        const char* chroma_name = "unspecified";
        bool full_range = false;
    };

    struct PreflightStreamProbe {
        int stream_index = -1;
        io::video::ResolvedVideoColor resolved{};
    };

    // Opens a container long enough to select its target video stream and resolve its color pipeline.
    [[nodiscard]] LFS_MEDIA_API PreflightStreamProbe probeVideoStreamForPreflight(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        const io::video::VideoColorOptions& color,
        const std::shared_ptr<const io::video::VideoStreamColorTable>& resolved_colors);

    // FFmpeg-backed demux/decode/scale session hosted inside lfs_media so downstream
    // static libraries (such as lfs_slam_gpu) never link FFmpeg archives directly.
    class LFS_MEDIA_API VideoDecodeSession {
    public:
        VideoDecodeSession();
        ~VideoDecodeSession();
        VideoDecodeSession(const VideoDecodeSession&) = delete;
        VideoDecodeSession& operator=(const VideoDecodeSession&) = delete;

        // Opens the video container and decoder. Sets `causal_probe_uncontrolled` to true if
        // causal replay rejected an incomplete header that would require stream probing.
        [[nodiscard]] VideoDecodeStreamInfo open(
            const std::filesystem::path& path,
            std::stop_token stop,
            const VideoDecodeOpenOptions& options,
            bool& causal_probe_uncontrolled);

        // Releases the hardware decoder context and re-opens the software decoder.
        void fallbackToSoftware();

        void seek(double timestamp);

        // Seeks to a preceding IDR keyframe when worthwhile; returns true and sets `out_seek_timestamp`.
        [[nodiscard]] bool seekForTarget(double current_timestamp, double target_timestamp,
                                         double& out_seek_timestamp);

        [[nodiscard]] VideoDecodeFrameInfo receiveFrame();

        // Reads until the next selected video packet, DJI metadata packet, EOF, or error.
        [[nodiscard]] VideoDecodePacketInfo readNextPacket();

        void submitCurrentVideoPacket(bool flush);

        // Downloads the current hardware frame to the internal CPU transfer frame and returns its info.
        [[nodiscard]] VideoDecodeFrameInfo transferHwFrameToCpu();

        [[nodiscard]] io::video::YuvSurface currentYuvSurface(
            bool use_transfer_frame, bool transformed, bool default_full_range) const;

        [[nodiscard]] Result<DecodedVideoFrame> describeCurrentFrameForHdr(
            bool use_transfer_frame, io::HdrFormat hdr_format);

        void convertCurrentFrameLutCpu(
            bool use_transfer_frame, const io::video::CubeLut& lut,
            bool default_full_range, uint8_t* rgb_out, int dst_w, int dst_h) const;

        [[nodiscard]] VideoDecodeLutColorimetry currentFrameLutColorimetry(
            bool use_transfer_frame, bool default_full_range) const;

        void scaleCurrentFrameToRgb24(
            bool use_transfer_frame, VideoColorMatrixMode choice,
            int chroma_location, int dst_w, int dst_h, uint8_t* rgb_out);

        [[nodiscard]] int codecWidth() const noexcept;
        [[nodiscard]] int codecHeight() const noexcept;

        [[nodiscard]] static const char* chromaLocationName(int chroma_location) noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::media
