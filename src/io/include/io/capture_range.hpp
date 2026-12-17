/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/export.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace lfs::io {

    // A half-open or closed time interval in canonical capture seconds (relative to capture start).
    // end < 0.0 represents the end of the capture stream.
    struct CaptureSpan {
        double start = 0.0;
        double end = -1.0;

        [[nodiscard]] bool operator==(const CaptureSpan& other) const noexcept = default;
    };

    enum class CaptureDensityMode : uint8_t {
        All = 0,
        EveryNth = 1,
        ByDistance = 2,
        Fps = 3,
        SharpestInWindow = 4,
    };

    [[nodiscard]] size_t nearestCaptureFrame(std::span<const double> times, double time_s) noexcept;

    const char* captureDensityModeName(CaptureDensityMode mode) noexcept;
    CaptureDensityMode captureDensityModeFromString(std::string_view value);

    // Canonical time-range and frame-selection model shared across frame extraction,
    // video/capture masking, SLAM sessions, and 3DGS training handoff.
    struct CaptureRange {
        double in_time = 0.0;
        double out_time = -1.0; // < 0 means end of capture.
        std::vector<CaptureSpan> excluded_spans;
        CaptureDensityMode density = CaptureDensityMode::All;
        int every_n = 1;
        double min_distance_m = 0.5;
        double min_angle_deg = 15.0;
        double target_fps = 2.0;

        // Overrides keyed by the source clip's first frame on the capture clock.
        std::vector<std::pair<size_t, CaptureDensityMode>> clip_density;
        // Optional per-clip numeric parameter (every_n for EveryNth, target_fps for Fps),
        // keyed by the same clip start frame; falls back to every_n / target_fps when omitted.
        std::vector<std::pair<size_t, double>> clip_density_param;

        [[nodiscard]] bool operator==(const CaptureRange& other) const noexcept = default;

        // Resolves the effective density mode and numeric parameter for a clip starting at `clip_start_frame`.
        [[nodiscard]] std::pair<CaptureDensityMode, double> resolvedClipDensity(
            size_t clip_start_frame) const noexcept;

        // Sorts, clamps to [in_time, effective_out], and merges overlapping/touching excluded spans.
        void normalize(double duration = -1.0);

        void setIn(double time_s, double duration = -1.0);
        void setOut(double time_s, double duration = -1.0);
        void reset(double duration = -1.0);

        // Adds an excluded span and re-normalizes.
        void excludeSpan(double start_s, double end_s, double duration = -1.0);
        // Removes any excluded portion overlapping [start_s, end_s].
        void restoreSpan(double start_s, double end_s);
        // Removes the excluded span at index if valid.
        bool removeExcludedSpan(size_t index);

        // Splits a kept stretch by inserting a small excluded cut around `time_s`,
        // or joins two adjacent stretches if `time_s` falls inside an excluded gap.
        void splitOrJoinAt(double time_s, double duration, double cut_half_width_s = 0.25);

        // Builds a CaptureRange from a list of kept segments (such as VideoFrameExtractor::Segment).
        [[nodiscard]] static CaptureRange fromKeptSegments(std::span<const CaptureSpan> kept,
                                                           double duration = -1.0);

        // Returns ordered non-overlapping kept stretches inside [in_time, out_time].
        [[nodiscard]] std::vector<CaptureSpan> keptSegments(double duration = -1.0) const;

        // True when time_s is inside [in_time, out_time] and not inside any excluded span.
        [[nodiscard]] bool isTimeKept(double time_s, double tolerance_s = 1e-6) const noexcept;

        // True when time_s falls strictly/inclusively inside an excluded span.
        [[nodiscard]] bool isTimeExcluded(double time_s, double tolerance_s = 1e-6) const noexcept;

        // True when range selects the full capture with no exclusions and All density.
        [[nodiscard]] bool isDefault(double duration = -1.0) const noexcept;

        // Selects kept frame indices from monotonically ordered capture timestamps,
        // applying [in_time, out_time], excluded_spans, and density rules.
        // Optional positions (meters) and yaws (radians) are used for ByDistance density.
        // Optional sharpness scores are used for SharpestInWindow density.
        [[nodiscard]] std::vector<size_t> selectFrameIndices(
            std::span<const double> frame_times,
            std::span<const std::array<double, 3>> positions = {},
            std::span<const double> yaws_rad = {},
            std::span<const double> sharpness = {}) const;
    };

} // namespace lfs::io
