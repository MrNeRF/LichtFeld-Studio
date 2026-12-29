/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "calibration.hpp"
#include <chrono>
#include <core/tensor.hpp>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <glm/gtc/quaternion.hpp>
#include <io/video/video_color.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <stop_token>
#include <string_view>
#include <vector>

namespace lfs::slam {
    enum class VideoDecoder : uint8_t {
        Auto,
        Software,
        NVDEC,
        CPU = Software, // Source-compatible spelling for callers that prefer it.
    };

    // SoftwareDefault is the compatibility recipe: swscale's default YUV
    // matrix (BT.601) and centred 4:2:0 chroma siting, even when the stream
    // declares BT.709 or LEFT.  BT.601 / BT.709 are explicit conversion
    // modes: they keep that matrix and respect frame chroma location, with
    // codec fallback.  Hardware must not silently replace SoftwareDefault
    // just because metadata disagrees with the historical CPU result.
    enum class VideoColorMatrix : uint8_t {
        SoftwareDefault,
        BT601,
        BT709,
    };

    struct VideoMetadataPacket {
        std::string_view bytes; // valid only for the synchronous callback call
        int container_stream_index = -1;
        int64_t pts = std::numeric_limits<int64_t>::min();
        int64_t dts = std::numeric_limits<int64_t>::min();
        int64_t start_pts = std::numeric_limits<int64_t>::min(); // Metadata stream time base.
        int64_t selected_video_start_pts = std::numeric_limits<int64_t>::min();
        int32_t time_base_num = 0;
        int32_t time_base_den = 1;
        int32_t selected_video_time_base_num = 0;
        int32_t selected_video_time_base_den = 1;
    };

    struct VideoOptions {
        VideoDecoder decoder = VideoDecoder::Auto;
        VideoColorMatrix color_matrix = VideoColorMatrix::SoftwareDefault;
        bool allow_cpu_fallback = true;
        bool retain_cpu_preview = true;
        io::video::VideoColorOptions color{};
        // Authoritative per-stream resolution table (or single-stream override).
        // When matched for the opened stream, Video applies this ResolvedVideoColor directly
        // rather than re-deriving HDR classification from container/codec headers.
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors;
        std::optional<io::video::ResolvedVideoColor> resolved_color_override;
        int preview_max_width = 640;
        // Software decoder thread count, also bounds sequence prefetch (0 uses defaults).
        int software_decode_threads = 0;
        // Optional high-resolution luma plane extraction width for post-capture
        // keyframe-only SIFT refinement (0 disables; only triggers when native > 1.25x tracking width).
        int native_luma_max_width = 0;
        // Synthetic frame rate used when opening an image-sequence directory.
        double sequence_fps = 30.0;
        // When enabled, packets are withheld until their source timestamp is
        // due.  A zero epoch means immediate replay (useful for diagnostics).
        bool causal_replay = false;
        // Match a packet timeline indexed without probing or decoding the stream.
        bool use_demux_timeline = false;
        std::chrono::steady_clock::time_point source_epoch{};
        // An unset selector preserves FFmpeg's best-stream selection. An
        // explicit index is strict and never falls back to another stream.
        std::optional<int> video_stream_index{};
        // An unset selector uses the sole DJI ``djmd`` stream. Multiple such
        // streams are ambiguous and disable attitude ingestion until one is
        // selected explicitly.
        std::optional<int> attitude_stream_index{};
        bool read_motion_metadata = true;
        std::function<void(const VideoMetadataPacket&)> metadata_callback{};
        // Offline extraction without a preview can download RGB on the conversion stream.
        bool download_rgb = false;
        // Sparse offline sampling can skip pictures leading an HEVC random access point.
        bool fast_keyframe_seek = false;
        // Submit only packets marked as keyframes by the demuxer.
        bool keyframes_only = false;
    };

    struct VideoDiagnostics {
        bool hardware_requested = false;
        bool hardware_active = false;
        bool cpu_fallback = false;
        bool software_decoder_available = false;
        bool source_is_p010 = false;
        bool source_full_range = false;
        // Declared colour metadata uses FFmpeg enumerators (libavutil/pixfmt.h).
        // AVColorSpace: 0 = RGB/GBR, 2 = unspecified. av_color_space_name(2) is
        // "unknown". AVColorPrimaries/Transfer: 0 = reserved, 2 = unspecified
        // ("unknown"). AVColorRange: 0 = unspecified ("unknown"); 1 = MPEG/tv;
        // 2 = JPEG/pc. AVChromaLocation: 0 = unspecified ("unspecified").
        // Frame values take precedence; codec values are the fallback.
        int declared_color_space = 2;     // AVCOL_SPC_UNSPECIFIED
        int declared_color_primaries = 2; // AVCOL_PRI_UNSPECIFIED
        int declared_color_trc = 2;       // AVCOL_TRC_UNSPECIFIED
        int declared_color_range = 0;     // AVCOL_RANGE_UNSPECIFIED
        int declared_chroma_location = 0; // AVCHROMA_LOC_UNSPECIFIED
        int codec_color_space = 2;
        int codec_color_range = 0;
        int codec_chroma_location = 0;
        int frame_color_space = 2;
        int frame_color_range = 0;
        int frame_chroma_location = 0;
        // selected_color_matrix: 0 = none (RGB source), 1 = BT.601, 2 = BT.709, 3 = BT.2020.
        int selected_color_matrix = 1;
        int selected_chroma_location = 2; // FFmpeg CENTER; legacy default.
        bool chroma_location_from_frame = false;
        bool chroma_location_unspecified = false;
        bool chroma_location_legacy_forced = false;
        const char* declared_color_space_name = "unknown";
        const char* declared_color_primaries_name = "unknown";
        const char* declared_color_trc_name = "unknown";
        const char* declared_color_range_name = "unknown";
        const char* declared_chroma_location_name = "unspecified";
        const char* selected_color_matrix_name = "bt601";
        // Conversion range actually applied: "full"/"limited" for NVDEC and
        // explicit software matrix modes.  SoftwareDefault CPU conversion
        // leaves swscale's built-in defaults and reports "swscale_default".
        const char* selected_color_range_name = "unspecified";
        const char* selected_chroma_location_name = "center";
        uint64_t decoded_frames = 0;
        uint64_t converted_frames = 0;
        uint64_t hardware_frames = 0;
        uint64_t cpu_frames = 0;
        uint64_t color_converted_frames = 0;
        uint64_t hw_to_cpu_transfers = 0;
        uint64_t preview_frames = 0;
        double decode_seconds = 0.0;
        double convert_seconds = 0.0;
        double hdr_tonemap_init_seconds = 0.0;
        double hdr_tonemap_seconds = 0.0;
        double hdr_tonemap_readback_seconds = 0.0;
        double preview_seconds = 0.0;
        const char* color_conversion_backend = "none";
        io::video::ResolvedVideoColor resolved_color{};
        uint64_t causal_packets_seen = 0;
        uint64_t causal_packets_with_pts = 0;
        uint64_t causal_future_pts_packets = 0;
        uint64_t causal_early_accesses = 0;
        int64_t causal_max_early_access_ns = 0;
        int64_t causal_max_future_pts_ns = 0;
        double causal_wait_seconds = 0.0;
        uint64_t metadata_packets = 0;
        uint64_t metadata_samples = 0;
        uint64_t metadata_future_batch_packets = 0;
        bool metadata_future_batch_unverified = false;
        // avformat_find_stream_info may inspect packets before the caller can
        // establish an epoch; no decoded pixels are exposed during that probe.
        bool causal_stream_probe_uncontrolled = false;
        int video_stream_index = -1;
        bool video_stream_explicit = false;
        int attitude_stream_index = -1;
        bool attitude_stream_explicit = false;
        uint64_t attitude_stream_candidates = 0;
        bool attitude_stream_ambiguous = false;
        uint64_t metadata_callback_packets = 0;
        double metadata_callback_wait_seconds = 0.0;
        bool metadata_callback_timing_missing = false;
        int32_t video_time_base_num = 0;
        int32_t video_time_base_den = 1;
        int64_t video_start_pts = std::numeric_limits<int64_t>::min();
        double video_start_offset = 0.0;
    };

    // Cumulative multi-clip decoder totals carried forward across clip switches.
    struct VideoCounterTotals {
        uint64_t decoded_frames = 0;
        uint64_t hardware_frames = 0;
        uint64_t cpu_frames = 0;
        uint64_t color_converted_frames = 0;
        uint64_t hw_to_cpu_transfers = 0;
        double hdr_tonemap_init_seconds = 0.0;
        double hdr_tonemap_seconds = 0.0;
        double hdr_tonemap_readback_seconds = 0.0;
        std::string color_conversion_backend = "none";

        void absorb(const VideoDiagnostics& diag) {
            decoded_frames += diag.decoded_frames;
            hardware_frames += diag.hardware_frames;
            cpu_frames += diag.cpu_frames;
            color_converted_frames += diag.color_converted_frames;
            hw_to_cpu_transfers += diag.hw_to_cpu_transfers;
            hdr_tonemap_init_seconds += diag.hdr_tonemap_init_seconds;
            hdr_tonemap_seconds += diag.hdr_tonemap_seconds;
            hdr_tonemap_readback_seconds += diag.hdr_tonemap_readback_seconds;
            if (diag.color_conversion_backend &&
                std::string_view(diag.color_conversion_backend) != "none" &&
                (color_conversion_backend == "none" ||
                 diag.resolved_color.operation != io::video::ResolvedVideoColor::Operation::Identity)) {
                color_conversion_backend = diag.color_conversion_backend;
            }
        }
    };

    // Records a decoder-opened stream's resolved color into an immutable table (no-op if unchanged).
    void recordResolvedVideoStream(
        std::shared_ptr<const io::video::VideoStreamColorTable>& table,
        const std::filesystem::path& source_path,
        int stream_index,
        const io::video::ResolvedVideoColor& resolved);

    struct VideoFrame {
        int display_rotation = 0;
        core::Tensor rgb;
        // Optional immutable CPU uint8 [H, W] binary validity mask (255 = valid, 0 = masked out).
        core::Tensor mask;
        // Optional opt-in dynamic/operator valid-pixel mask synthesized by AutoDynamicMasker.
        core::Tensor auto_dynamic_mask;
        // Original on-disk paths when decoded from an image sequence directory.
        std::filesystem::path source_image_path;
        std::filesystem::path source_mask_path;
        // Exact source frame ordinal within the reader (populated for image sequences).
        std::optional<uint64_t> reader_source_frame_index;
        // Multi-video provenance (populated when streaming N >= 1 video clips).
        uint32_t source_video_index = 0;
        int source_stream_index = -1;
        std::filesystem::path source_video_path;
        double source_local_timestamp = 0.0;
        int source_image_width = 0, source_image_height = 0;
        // A small pageable CPU image for preview/thumbnail consumers.  On a
        // hardware frame rgb remains CUDA-resident and only this image is
        // read back.
        core::Tensor preview_rgb;
        // Optional GPU-resident [H, W] uint8 high-res luma captured from native NVDEC surface.
        core::Tensor highres_luma;
        double timestamp = 0;
        // Raw timing from the selected video stream. ``timestamp`` remains
        // the normalized tracking clock; these fields preserve the source
        // clock and per-stream offset for later multi-camera pairing.
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        int64_t source_best_effort_pts = std::numeric_limits<int64_t>::min();
        int64_t source_dts = std::numeric_limits<int64_t>::min();
        int32_t source_time_base_num = 0;
        int32_t source_time_base_den = 1;
        int64_t source_start_pts = std::numeric_limits<int64_t>::min();
        double source_start_offset = 0.0;
        std::optional<glm::dquat> orientation;
        std::optional<glm::dvec3> gravity_down_optical;
        std::optional<glm::dvec3> gps_position_enu;
        bool attitude_is_gimbal = false;
        bool attitude_is_stabilized = false;
        size_t orientation_samples = 0;
        bool hardware = false;
        double decode_seconds = 0.0;
        double convert_seconds = 0.0;
        double preview_seconds = 0.0;
        VideoDiagnostics counters{};
    };
    void setVideoWorkerAffinity(bool enabled);
    bool videoWorkerAffinityEnabled();
    void pinVideoWorkerIfConfigured();
    void pinTrackerThreadIfConfigured();
    void applyTrackingExtractOptions(int feature_extract_width, int sift_octaves, int sift_filter_max_extrema,
                                     bool sift_pipeline_overlap, bool tracker_cpu_affinity);

    class Video {
    public:
        Video(const std::filesystem::path& path, int max_width, std::stop_token stop,
              VideoOptions options = {});
        ~Video();
        // With a finite preview deadline, the first available frame may precede
        // minimum_timestamp once that deadline expires. Exact callers omit it.
        bool next(VideoFrame& frame, double minimum_timestamp,
                  std::chrono::steady_clock::time_point preview_deadline = std::chrono::steady_clock::time_point::max());
        void seek(double timestamp);
        // Seek directly to the container's keyframe at or before `target_timestamp` when that
        // keyframe lies strictly ahead of `current_timestamp` (avoiding linear decode of wasted
        // intermediate GOPs) or when moving backward. Returns true if a seek was performed.
        bool seekForTarget(double current_timestamp, double target_timestamp); // Offline image sampling; resets attitude history.
        // Stream-local index times, which may be DTS for reordered video.
        [[nodiscard]] std::vector<double> keyframeTimestamps() const;
        int width() const;
        int height() const;
        int sourceWidth() const;
        int sourceHeight() const;
        double duration() const;
        bool isImageSequence() const;
        VideoDiagnostics diagnostics() const;

        // These are intended for a live source schedule that becomes known
        // after independent vocabulary startup.  They must be called while
        // no next()/seek() operation is active (the session worker normally
        // provides that serialization).
        void setSourceEpoch(std::chrono::steady_clock::time_point epoch);
        void shiftSourceEpoch(std::chrono::steady_clock::duration delta);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    struct NativeFrameRequest {
        uint64_t user_id = 0;
        double timestamp = 0.0;
        int64_t source_pts = std::numeric_limits<int64_t>::min();
        bool exact_timestamp = false;
    };

    // Preflights all transformed streams in `resolved_colors` (Vulkan/libplacebo availability
    // and representative-frame conversion, including Dolby Vision RPU validation).
    // No-op when every stream resolves to Identity (never initializes Vulkan for Original/SDR).
    void preflightVideoColorStreams(
        const io::video::VideoStreamColorTable& resolved_colors,
        std::stop_token stop = {},
        VideoDecoder decoder = VideoDecoder::Auto,
        bool allow_cpu_fallback = true);

    // Preflights a single stream prior to extraction, supporting negative/unspecified stream
    // indices and unresolved tables. No-op when the stream resolves to Identity.
    void preflightVideoColorStream(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        const io::video::VideoColorOptions& color,
        const std::shared_ptr<const io::video::VideoStreamColorTable>& resolved_colors = nullptr,
        std::stop_token stop = {},
        VideoDecoder decoder = VideoDecoder::Auto,
        bool allow_cpu_fallback = true);

    // Decode selected timestamps/PTS from a video at its exact native source resolution
    // (zero downscaling) using hardware NVDEC when available.
    // The callback receives CPU RGB by default, or RGB on the decoder's device
    // when keep_decoded_device is enabled. HDR tone mapping returns CPU RGB.
    void extractNativeVideoFrames(
        const std::filesystem::path& source,
        std::optional<int> video_stream_index,
        VideoColorMatrix color_matrix,
        std::vector<NativeFrameRequest> requests,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb)>& on_frame,
        std::stop_token stop = {},
        bool reuse_identical_requests = false,
        bool keep_decoded_device = false,
        const io::video::VideoColorOptions& color = {},
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors = nullptr);

    struct NativeVideoExtractBatch {
        std::filesystem::path source;
        std::optional<int> video_stream_index;
        std::vector<NativeFrameRequest> requests;
    };

    struct NativeVideoExtractWorkerPlan {
        static constexpr size_t kMaxHwDecodeWorkers = 4;
        static constexpr size_t cpuBudget(const size_t hw_cores, const size_t reserved = 0) {
            const size_t available = hw_cores > reserved ? hw_cores - reserved : 0;
            return available > 2 ? available - 2 : 1;
        }
        size_t num_hw_workers = 0;
        size_t num_cpu_helpers = 0;
        int cpu_threads_each = 4;
    };

    [[nodiscard]] NativeVideoExtractWorkerPlan planNativeVideoExtractWorkers(
        size_t num_groups,
        size_t total_chunks,
        size_t total_requests,
        size_t hw_cores,
        size_t reserved_cpu_threads);

    [[nodiscard]] size_t nativeVideoExtractStartGroup(
        size_t worker_index,
        size_t worker_count,
        size_t num_groups,
        size_t phase_offset = 0);

    // High-throughput multi-stream native frame extraction using chunked work-stealing
    // across NVDEC hardware workers plus software CPU helper workers when spare cores
    // and large frame counts are present. `on_frame` may be invoked concurrently from
    // multiple worker threads.
    void extractNativeVideoBatches(
        std::vector<NativeVideoExtractBatch> batches,
        VideoColorMatrix color_matrix,
        const std::function<void(uint64_t user_id, const core::Tensor& rgb)>& on_frame,
        std::stop_token stop = {},
        bool reuse_identical_requests = false,
        bool keep_decoded_device = false,
        size_t reserved_cpu_threads = 0,
        const io::video::VideoColorOptions& color = {},
        std::shared_ptr<const io::video::VideoStreamColorTable> resolved_colors = nullptr);

    struct AutoCircularFisheyeProbeResult {
        CircularFisheyeDetection detection;
        Calibration calibration;    // Native-resolution auto circular fisheye calibration.
        core::Tensor tracking_mask; // [tracking_h, tracking_w] uint8 CPU binary valid mask.
        core::Tensor native_mask;   // [native_h, native_w] uint8 CPU binary valid mask.
    };

    // Probes up to 3 low-resolution frames from a video/sequence when no explicit or metadata
    // calibration is present, returning an auto-estimated OPENCV_FISHEYE calibration plus tracking
    // and native circular aperture masks if a single-lens circular fisheye disk is detected.
    [[nodiscard]] std::optional<AutoCircularFisheyeProbeResult> probeVideoAutoCircularFisheye(
        const std::filesystem::path& path,
        const VideoOptions& video_options,
        const Calibration& fallback_cal,
        int tracking_width,
        int tracking_height,
        std::stop_token stop = {});
} // namespace lfs::slam
