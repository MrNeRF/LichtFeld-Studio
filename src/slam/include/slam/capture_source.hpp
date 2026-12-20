/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "io/capture_range.hpp"
#include "io/video/video_color.hpp"
#include "preprocessing/video_masking.hpp"
#include "slam/capture_mask.hpp"
#include "slam/recording.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace lfs::slam {

    enum class CaptureSourceKind : uint8_t {
        TersusMcap = 0,
        Video = 1,
        ImageFolder = 2,
    };

    const char* captureSourceKindName(CaptureSourceKind kind) noexcept;

    struct CaptureLensInfo {
        std::string name;
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        std::array<double, 4> k{};
        bool is_fisheye = false;
        double circle_radius_fraction = 0.455;
    };

    struct CaptureClipInfo {
        std::filesystem::path path;
        std::string display_name;
        double start_time = 0.0;
        double duration = 0.0;
        size_t start_frame = 0;
        size_t frame_count = 0;
        int width = 0;
        int height = 0;
        double fps = 30.0;
        uint64_t size_bytes = 0;
        std::vector<int> stream_indices;
        RecordingPreviewInfo preview;
        double creation_epoch_s = -1.0;
        int take_group_index = -1;
        std::string take_start_label;
        int eis_status = -1;
        bool has_attitude = false;
        bool has_gps = false;
        std::string tracking_calibration_kind;
        bool exact_video_times = false;
        bool frame_times_unavailable = false;
    };

    struct CaptureOdometryData {
        std::vector<double> times_s;
        std::vector<std::array<double, 3>> positions_world;
        std::vector<std::array<double, 3>> positions_dataset;
        std::vector<double> yaws_rad;
        std::vector<double> speeds_mps;
        double path_length_m = 0.0;
        std::vector<std::pair<double, double>> at_rest_spans;
    };

    struct CaptureExportResult {
        size_t written_frames = 0;
        std::filesystem::path output_dir;
    };

    struct CaptureMaskFrameCoverage {
        uint64_t source_frame = 0;
        double time_s = 0.0;
        bool found = false;
        float score = 0.0f;
        float masked_fraction = 0.0f;
    };

    struct CaptureMaskRangeRequest {
        size_t lens = 0;
        uint64_t seed_source_frame = 0;
        std::vector<std::array<float, 3>> points;
        std::optional<std::array<float, 4>> box;
        core::Tensor seed_mask;
        // Optional inclusive [first_src_idx, last_src_idx] cap on top of CaptureRange.
        std::optional<std::pair<uint64_t, uint64_t>> frame_window;
        std::filesystem::path weights;
        int dilation_radius = 12;
        std::optional<int> reviewed_border_offset;
        bool apply_lens_circle = true;
        std::optional<double> circle_radius_fraction;
        preprocessing::VideoMaskDirection direction = preprocessing::VideoMaskDirection::Both;
        bool keep_subject = false;
        int preview_mask_size = 364;
        std::filesystem::path cache_dir;
        std::optional<io::video::VideoColorOptions> color;
    };

    struct CaptureMaskJobStatus {
        bool running = false;
        bool done = false;
        bool cancelled = false;
        std::string stage = "idle";
        size_t completed = 0;
        size_t total = 0;
        double progress = 0.0;
        double wall_seconds = 0.0;
        std::string warning;
        std::string error;
    };

    struct CaptureOperatorMaskStatus {
        bool running = false;
        bool done = false;
        bool cancelled = false;
        std::string phase = "idle"; // idle | loading | locating | tracking | done | cancelled | error
        size_t completed = 0;
        size_t total = 0;
        size_t clip_index = 0;
        size_t clip_count = 0;
        unsigned lens = 0;
        uint64_t source_frame = 0;
        double progress = 0.0;
        double wall_seconds = 0.0;
        OperatorMaskStatus operator_status = OperatorMaskStatus::Off;
        std::string error;
    };

    struct CaptureOperatorLivePreview {
        core::Tensor left;
        core::Tensor right;
        core::Tensor mask_left;
        core::Tensor mask_right;
        uint64_t revision = 0;
    };

    class CaptureSource;

    // Async automatic operator-masking job for dual-fisheye video CaptureSources.
    // Runs before SLAM in Stage 3 (Mask) with live frame counts and masked dual-lens previews.
    class CaptureOperatorMaskJob {
    public:
        CaptureOperatorMaskJob();
        ~CaptureOperatorMaskJob();
        CaptureOperatorMaskJob(const CaptureOperatorMaskJob&) = delete;
        CaptureOperatorMaskJob& operator=(const CaptureOperatorMaskJob&) = delete;

        void start(std::shared_ptr<const CaptureSource> source,
                   io::CaptureRange range,
                   double target_fps = 30.0,
                   std::optional<io::video::VideoColorOptions> color = std::nullopt);
        void cancel();
        void wait();

        [[nodiscard]] CaptureOperatorMaskStatus status() const;
        [[nodiscard]] CaptureOperatorLivePreview livePreview() const;
        [[nodiscard]] core::Tensor previewMask(size_t lens, uint64_t source_frame, int width, int height) const;
        [[nodiscard]] double maskedFraction(size_t lens) const;
        [[nodiscard]] size_t frameCount(size_t lens) const;
        [[nodiscard]] size_t maskedPairCount() const;
        [[nodiscard]] std::vector<uint64_t> maskedFrameIndices(size_t lens) const;
        [[nodiscard]] std::vector<std::pair<uint64_t, bool>> coverage(size_t lens) const;
        void populateMaskSpec(CaptureMaskSpec& spec) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Async SAM 2 video-sequence masking job operating directly on a CaptureSource + CaptureRange.
    class CaptureMaskRangeJob {
    public:
        CaptureMaskRangeJob();
        ~CaptureMaskRangeJob();
        CaptureMaskRangeJob(const CaptureMaskRangeJob&) = delete;
        CaptureMaskRangeJob& operator=(const CaptureMaskRangeJob&) = delete;

        void start(std::shared_ptr<const CaptureSource> source,
                   io::CaptureRange range,
                   CaptureMaskRangeRequest request);
        void cancel();
        void wait();

        [[nodiscard]] CaptureMaskJobStatus status() const;
        [[nodiscard]] std::vector<CaptureMaskFrameCoverage> coverage() const;
        [[nodiscard]] size_t lens() const noexcept;
        [[nodiscard]] core::Tensor previewMask(uint64_t source_frame) const;
        [[nodiscard]] std::unordered_map<uint64_t, core::Tensor> allPreviewMasks() const;
        [[nodiscard]] std::unordered_map<uint64_t, std::filesystem::path> allMaskPaths() const;

        // Populates a CaptureMaskSpec for this lens with all tracked per-frame preview masks & native PNG paths.
        void populateMaskSpec(CaptureMaskSpec& spec) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Unified random-access media source over Tersus MCAP, mono/dual-fisheye video, and image folders.
    // All frame times and odometry times use a single canonical capture_time() clock (seconds from start).
    class CaptureSource : public std::enable_shared_from_this<CaptureSource> {
    public:
        static std::shared_ptr<CaptureSource> open(const std::filesystem::path& path,
                                                   CameraVendor vendor = CameraVendor::Auto, std::stop_token stop = {}, bool index_variable_rate = false);
        static std::shared_ptr<CaptureSource> open(const std::filesystem::path& path, PackedFisheyeSource packed);
        static std::shared_ptr<CaptureSource> openEquirectangular(const std::filesystem::path& path, std::stop_token stop = {});
        static std::shared_ptr<CaptureSource> open(const std::vector<std::filesystem::path>& paths,
                                                   CameraVendor vendor = CameraVendor::Auto, std::stop_token stop = {}, bool index_variable_rate = false);
        [[nodiscard]] std::shared_ptr<CaptureSource> withoutVideo(size_t index, std::stop_token stop = {}) const;
        [[nodiscard]] std::shared_ptr<CaptureSource> withVideos(const std::vector<std::filesystem::path>& paths, std::stop_token stop = {}) const;
        ~CaptureSource();
        CaptureSource(const CaptureSource&) = delete;
        CaptureSource& operator=(const CaptureSource&) = delete;

        [[nodiscard]] CaptureSourceKind kind() const noexcept;
        [[nodiscard]] const std::filesystem::path& path() const noexcept;
        [[nodiscard]] const std::string& metadataJson() const noexcept;
        void validatePackedCalibration(const std::filesystem::path& path) const;
        void validateSplitVideoSources() const;
        [[nodiscard]] double duration() const noexcept;
        [[nodiscard]] size_t lensCount() const noexcept;
        [[nodiscard]] const std::vector<CaptureLensInfo>& lenses() const noexcept;
        [[nodiscard]] size_t clipCount() const noexcept;
        [[nodiscard]] const std::vector<CaptureClipInfo>& clips() const noexcept;
        [[nodiscard]] std::vector<std::filesystem::path> videoPaths() const;
        [[nodiscard]] size_t clipIndexForFrame(size_t frame_index) const noexcept;
        [[nodiscard]] size_t clipIndexForTime(double time_s) const noexcept;

        [[nodiscard]] size_t frameCount(size_t lens = 0) const noexcept;
        [[nodiscard]] double frameTime(size_t lens, size_t frame_index) const noexcept;
        [[nodiscard]] const std::vector<double>& frameTimes(size_t lens = 0) const noexcept;
        [[nodiscard]] std::span<const double> panoramaFrameTimes(
            const std::filesystem::path& path, int stream_index) const;
        [[nodiscard]] size_t nearestFrame(size_t lens, double time_s) const noexcept;
        [[nodiscard]] double captureTime(uint64_t raw_timestamp_ns) const noexcept;
        [[nodiscard]] uint64_t startTimeNs() const noexcept;

        // Original path for an image-folder frame. Empty for other sources or invalid indices.
        [[nodiscard]] std::filesystem::path imageFramePath(size_t lens, size_t frame_index) const;

        // Returns encoded JPEG/image bytes for random-access MCAP and image-folder frames (empty for decoded-only video).
        [[nodiscard]] std::vector<uint8_t> readEncoded(size_t lens, size_t frame_index) const;

        // Video input color conversion policy used for previews, exports, and mask staging.
        void setColorOptions(io::video::VideoColorOptions color);
        [[nodiscard]] io::video::VideoColorOptions colorOptions() const;

        // Returns a CPU uint8 [H, W, 3] RGB preview tensor downscaled so max(H, W) <= max_dim.
        [[nodiscard]] core::Tensor readPreview(
            size_t lens, size_t frame_index, int max_dim = 364,
            std::optional<io::video::VideoColorOptions> color = std::nullopt) const;

        // Device odometry aligned to the canonical capture clock (empty when unavailable).
        [[nodiscard]] const std::optional<CaptureOdometryData>& odometry() const noexcept;

        // Device preview point cloud (Preview.pcd) in LichtFeld dataset frame (empty tensors if unavailable).
        [[nodiscard]] bool hasPreviewPointCloud() const noexcept;
        [[nodiscard]] std::filesystem::path previewPointCloudPath() const noexcept;
        [[nodiscard]] std::pair<core::Tensor, core::Tensor> loadPreviewPointCloud(int keep_every = 1) const;

        // Scores frames in [first, stop) at the given stride; unsampled entries in that slice are NaN.
        [[nodiscard]] std::vector<double> computeSharpness(size_t lens = 0, int max_dim = 364, int stride = 1,
                                                           size_t first = 0, size_t stop = SIZE_MAX) const;

        // Estimates persistent near-black fisheye rim occluder masks for up to 2 lenses in a single pass.
        [[nodiscard]] std::array<core::Tensor, 2> estimateRimOccluders(int max_dim = 364, int num_samples = 20) const;

        // Selects frames on the capture clock using the source's odometry when available.
        [[nodiscard]] std::vector<size_t> selectFrames(const io::CaptureRange& range,
                                                       size_t lens = 0) const;

        // Exports kept frames for the given CaptureRange into output_dir (zero re-encode for MCAP JPGs).
        [[nodiscard]] CaptureExportResult exportFrames(
            const io::CaptureRange& range,
            const std::filesystem::path& output_dir,
            const std::string& format = "jpg",
            int jpeg_quality = 95,
            const std::function<void(size_t, size_t)>& progress = {},
            const std::function<bool()>& cancel = {},
            std::optional<io::video::VideoColorOptions> color = std::nullopt,
                                         bool require_complete = false,
                                         const CaptureMaskSpec* masks = nullptr) const;

        // Starts bidirectional SAM 2 video-sequence masking across the kept frames of CaptureRange.
        [[nodiscard]] std::shared_ptr<CaptureMaskRangeJob> maskRange(
            const io::CaptureRange& range,
            CaptureMaskRangeRequest request) const;

        // Starts automatic camera-operator detection and tracking across kept dual-fisheye clips.
        [[nodiscard]] std::shared_ptr<CaptureOperatorMaskJob> findOperatorMasks(
            const io::CaptureRange& range,
            double target_fps = 30.0,
            std::optional<io::video::VideoColorOptions> color = std::nullopt) const;

    private:
        friend class CaptureMaskRangeJob;
        friend class CaptureOperatorMaskJob;
        struct Impl;
        explicit CaptureSource(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
    };

} // namespace lfs::slam
