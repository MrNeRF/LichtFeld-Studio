/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/extracted_frame.hpp"
#include "io/hdr_tonemap.hpp"
#include "io/sharpness_score.hpp"
#include "io/video/video_color.hpp"

namespace lfs::io {

    enum class FramePatternError { None,
                                   Placeholder,
                                   Filename };
    [[nodiscard]] FramePatternError resolveFramePattern(const std::filesystem::path& source_path, int preset, std::string_view custom, std::string& pattern);

    // Supports %d, %0Nd zero-padding, %% escaping, and legacy %000 zero-padding.
    [[nodiscard]] std::string formatFrameFilenameStem(std::string_view pattern, int frame_number);
    // True when the extractor writes `filename` (name only) for `pattern`: a frame stem with any
    // positive frame number and padding width, followed by .png or .jpg. Set `allow_zero` when
    // the extraction labels source frame 1 as frame 0.
    [[nodiscard]] bool isGeneratedFrameFilename(std::string_view pattern, std::string_view filename,
                                                bool allow_zero = false);
    [[nodiscard]] std::size_t calculateFpsSampleCount(double start_time, double end_time,
                                                      double target_fps);
    [[nodiscard]] double fpsSampleTime(double start_time, double end_time,
                                       double target_fps, std::size_t sample_index);
    [[nodiscard]] bool frameCoversSampleTime(double frame_time, double frame_duration,
                                             double sample_time);
    [[nodiscard]] bool shouldFillRetainedFpsTail(bool reached_eof, bool reached_end);
    // End time to request for a trim range edited against the preview player's duration. An end
    // at the player's (float) duration can mean "to the end of the video" (-1) for an automatic
    // interval range. Timed sampling and explicit user bounds retain their numeric endpoint.
    [[nodiscard]] inline double extractionEndTime(const float trim_end, const double player_duration,
                                                  const bool allow_stream_end = true) {
        return trim_end < 0.0f || (allow_stream_end && trim_end >= static_cast<float>(player_duration))
                   ? -1.0
                   : static_cast<double>(trim_end);
    }

    enum class ExtractionMode {
        FPS,     // Extract at specific FPS
        INTERVAL // Extract every N frames
    };

    [[nodiscard]] constexpr bool extractionEndReached(const ExtractionMode mode, const double frame_time,
                                                      const double end_time) noexcept {
        return mode == ExtractionMode::FPS ? frame_time >= end_time : frame_time > end_time;
    }

    enum class ImageFormat {
        PNG,
        JPG
    };

    enum class ResolutionMode {
        Original,
        Scale,
        Custom
    };

    enum class ExtractionOutcome {
        Completed,
        Cancelled,
        Failed,
    };

    struct SharpnessParams {
        bool enabled = false;
        SharpnessAlgorithm algorithm = SharpnessAlgorithm::COMBINED;
        double threshold = 0.0;            // 0 = disabled (no threshold filtering)
        int window_candidates_target = 10; // <0=auto, 0=all, >0=fixed candidates per interval
        bool window_mode = false;
    };

    class VideoFrameExtractor {
    public:
        VideoFrameExtractor();
        ~VideoFrameExtractor();

        // A kept stretch of the video in seconds; an end of -1 runs to the end of the video.
        struct Segment {
            double start = 0.0;
            double end = -1.0;
            // A single Capture cell selects the presentation time nearest its playhead.
            double sample_time = -1.0;
        };

        using WrittenFrame = core::ExtractedFrame;

        struct Params {
            std::filesystem::path video_path;
            std::filesystem::path output_dir;
            ExtractionMode mode = ExtractionMode::FPS;
            double fps = 1.0;
            int frame_interval = 1;
            ImageFormat format = ImageFormat::PNG;
            int jpg_quality = 95;
            SharpnessParams sharpness;
            std::function<void(int, int, int)> progress_callback; // (current, total, discarded)
            std::function<bool()> cancel_requested;
            std::function<void(const WrittenFrame&)> frame_written;

            // Trim range
            double start_time = 0.0;
            double end_time = -1.0; // -1 means end of video
            // Kept stretches in time order, touching ones extracted as one; when set they replace the trim range.
            // Frames keep their source frame numbers, so the stretches cut between them leave gaps in the names.
            std::vector<Segment> segments;
            // Optional source presentation times, owned by the caller for the extraction lifetime.
            std::span<const double> source_frame_times;

            // Resolution
            ResolutionMode resolution_mode = ResolutionMode::Original;
            float scale = 1.0f;
            int custom_width = 0;
            int custom_height = 0;

            // Output naming
            std::string filename_pattern = "frame_%d";
            // The output number assigned to source frame 1. Source frame gaps remain unchanged.
            int first_source_frame_number = 1;
            bool generate_metadata = false;
            int rotation = 0; // 0, 90, 180, 270
            bool convert_hdr_to_sdr = false;
            // Replaces convert_hdr_to_sdr when set.
            std::optional<video::VideoColorOptions> color;
        };

        struct ValidatedLayout {
            int width = 0;
            int height = 0;
            std::size_t rgb_bytes = 0;
        };

        // `segments` with those that touch, as a split leaves them, joined into one stretch.
        [[nodiscard]] static std::vector<Segment> joinTouching(std::vector<Segment> segments);
        [[nodiscard]] static bool validateParams(const Params& params, int source_width,
                                                 int source_height, double stream_time_base,
                                                 ValidatedLayout& layout, std::string& error);
        bool extract(const Params& params, std::string& error);
        [[nodiscard]] ExtractionOutcome lastOutcome() const;

    private:
        class Impl;
        Impl* impl_;
    };

} // namespace lfs::io
