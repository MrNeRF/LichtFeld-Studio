/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>

namespace lfs::app {

    enum class SlamCliPhase : uint8_t {
        Idle = 0,
        Opening = 1,
        Initializing = 2,
        Tracking = 3,
        LoopClosure = 4,
        Refining = 5,
        Colorizing = 6,
        Finished = 7,
        Stopped = 8,
        Error = 9,
    };

    struct SlamCliProgressSample {
        SlamCliPhase phase = SlamCliPhase::Idle;
        double startup_progress = 0.0;
        double timestamp = 0.0;
        double duration = 0.0;
        double progress_start_time = 0.0;
        double progress_end_time = -1.0;
        size_t frames = 0;
        size_t tracked_frames = 0;
        size_t keyframes = 0;
        size_t map_points = 0;
        size_t depth_point_count = 0;
        size_t depth_views = 0;
        size_t depth_total = 0;
        size_t loop_closures = 0;
        std::string_view state;
    };

    inline std::string formatCompactSlamCount(const size_t value) {
        if (value >= 1'000'000) {
            return std::format("{:.2f}M", static_cast<double>(value) / 1'000'000.0);
        }
        if (value >= 1'000) {
            return std::format("{:.1f}k", static_cast<double>(value) / 1'000.0);
        }
        return std::to_string(value);
    }

    inline bool slamLabelIndicatesCalibration(const std::string_view label) noexcept {
        constexpr std::string_view kNeedle = "calibrat";
        if (label.size() < kNeedle.size()) {
            return false;
        }
        for (size_t i = 0; i + kNeedle.size() <= label.size(); ++i) {
            bool match = true;
            for (size_t j = 0; j < kNeedle.size(); ++j) {
                const auto ch = static_cast<unsigned char>(label[i + j]);
                if (static_cast<char>(std::tolower(ch)) != kNeedle[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
        return false;
    }

    inline float computeSlamCliProgress(const SlamCliProgressSample& snap,
                                        const float previous_progress,
                                        const bool will_export_colmap = false) noexcept {
        constexpr float kStartupWeight = 0.05f;
        constexpr float kTrackingSpan = 0.85f;

        const float prev = std::isfinite(previous_progress) ? std::clamp(previous_progress, 0.0f, 1.0f) : 0.0f;
        const float startup = std::isfinite(snap.startup_progress)
                                  ? std::clamp(static_cast<float>(snap.startup_progress), 0.0f, 1.0f)
                                  : 0.0f;

        if (snap.phase == SlamCliPhase::Idle) {
            return 0.0f;
        }
        if (snap.phase == SlamCliPhase::Finished) {
            return will_export_colmap ? std::max(prev, 0.98f) : 1.0f;
        }
        if (snap.phase == SlamCliPhase::Stopped || snap.phase == SlamCliPhase::Error) {
            return prev;
        }

        float track_ratio = 0.0f;
        if (std::isfinite(snap.timestamp) && std::isfinite(snap.duration) && snap.duration > 0.0) {
            const double start_t =
                std::isfinite(snap.progress_start_time) ? std::clamp(snap.progress_start_time, 0.0, snap.duration) : 0.0;
            const double end_t = (std::isfinite(snap.progress_end_time) && snap.progress_end_time > start_t)
                                     ? std::min(snap.progress_end_time, snap.duration)
                                     : snap.duration;
            const double span = std::max(1e-3, end_t - start_t);
            track_ratio = std::clamp(static_cast<float>((snap.timestamp - start_t) / span), 0.0f, 1.0f);
        } else if (snap.frames > 0) {
            // Captures without known duration (e.g. image sequences) still advance smoothly.
            const float f = static_cast<float>(snap.frames);
            track_ratio = 0.90f * (1.0f - 1.0f / (1.0f + f / 250.0f));
        }

        float raw = prev;
        switch (snap.phase) {
        case SlamCliPhase::Opening:
            raw = kStartupWeight * startup;
            break;
        case SlamCliPhase::Initializing:
            raw = snap.frames == 0 ? kStartupWeight * startup : kStartupWeight + kTrackingSpan * track_ratio;
            break;
        case SlamCliPhase::Tracking:
            raw = kStartupWeight + kTrackingSpan * track_ratio;
            break;
        case SlamCliPhase::LoopClosure:
            raw = 0.91f;
            break;
        case SlamCliPhase::Refining:
            if (snap.depth_total > 0) {
                const float depth_ratio = std::clamp(
                    static_cast<float>(snap.depth_views) / static_cast<float>(snap.depth_total), 0.0f, 1.0f);
                raw = 0.92f + 0.05f * depth_ratio;
            } else {
                raw = 0.94f;
            }
            break;
        case SlamCliPhase::Colorizing:
            raw = 0.97f;
            break;
        case SlamCliPhase::Finished:
        case SlamCliPhase::Stopped:
        case SlamCliPhase::Error:
        case SlamCliPhase::Idle:
            break;
        }

        return std::clamp(std::max(prev, raw), 0.0f, will_export_colmap ? 0.98f : 1.0f);
    }

    inline std::string formatSlamCliStage(const SlamCliProgressSample& snap) {
        const size_t points = snap.depth_point_count > 0 ? snap.depth_point_count : snap.map_points;
        switch (snap.phase) {
        case SlamCliPhase::Opening:
            return slamLabelIndicatesCalibration(snap.state) ? "Calibrating..." : "Opening capture...";
        case SlamCliPhase::Initializing:
            return slamLabelIndicatesCalibration(snap.state) ? "Calibrating..." : "Initializing...";
        case SlamCliPhase::Tracking:
            return std::format("Tracking | {}f {}kf {} pts",
                               formatCompactSlamCount(snap.tracked_frames > 0 ? snap.tracked_frames : snap.frames),
                               formatCompactSlamCount(snap.keyframes),
                               formatCompactSlamCount(points));
        case SlamCliPhase::LoopClosure:
            return snap.loop_closures > 0
                       ? std::format("Loop closure | {}kf {} loops",
                                     formatCompactSlamCount(snap.keyframes), snap.loop_closures)
                       : std::format("Loop closure | {}kf", formatCompactSlamCount(snap.keyframes));
        case SlamCliPhase::Refining:
            if (snap.depth_total > 0) {
                return std::format("Refining | {}/{} depth", snap.depth_views, snap.depth_total);
            }
            return std::format("Refining | {}kf {} pts",
                               formatCompactSlamCount(snap.keyframes),
                               formatCompactSlamCount(points));
        case SlamCliPhase::Colorizing:
            return points > 0 ? std::format("Colorizing | {} pts", formatCompactSlamCount(points))
                              : "Colorizing...";
        case SlamCliPhase::Finished:
            return "Finished";
        case SlamCliPhase::Stopped:
            return "Stopped";
        case SlamCliPhase::Error:
            return "Error";
        case SlamCliPhase::Idle:
        default:
            return "Starting...";
        }
    }

} // namespace lfs::app
