/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "gui/string_keys.hpp"
#include "theme/theme.hpp"
#include "visualizer/app_store.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace lfs::vis::gui {

    struct SlamPhasePresentation {
        const char* label_key = lichtfeld::Strings::Status::READY;
        ThemeColor color{};
        bool show_progress_bar = false;
    };

    struct SlamProgressEstimate {
        float progress = 0.0f;
        float track_ratio = 0.0f;
    };

    inline bool slamStateLabelContainsCalibrating(const std::string_view label) noexcept {
        constexpr std::string_view kNeedle = "calibrat";
        if (label.size() < kNeedle.size())
            return false;
        for (size_t i = 0; i + kNeedle.size() <= label.size(); ++i) {
            bool match = true;
            for (size_t j = 0; j < kNeedle.size(); ++j) {
                const unsigned char ch = static_cast<unsigned char>(label[i + j]);
                if (static_cast<char>(std::tolower(ch)) != kNeedle[j]) {
                    match = false;
                    break;
                }
            }
            if (match)
                return true;
        }
        return false;
    }

    inline SlamPhasePresentation slamPhasePresentation(const AppStore::SlamStatusPhase phase,
                                                       const bool paused,
                                                       const std::string_view state_label,
                                                       const ThemePalette& palette) {
        using Phase = AppStore::SlamStatusPhase;
        if (paused && phase != Phase::Finished && phase != Phase::Stopped && phase != Phase::Error &&
            phase != Phase::Idle) {
            return {lichtfeld::Strings::Status::PAUSED, palette.text_dim, true};
        }
        switch (phase) {
        case Phase::Opening:
            return {slamStateLabelContainsCalibrating(state_label) ? "status_bar.slam_calibrating"
                                                                   : "status_bar.slam_opening",
                    palette.warning, true};
        case Phase::Initializing:
            return {slamStateLabelContainsCalibrating(state_label) ? "status_bar.slam_calibrating"
                                                                   : "status_bar.slam_initializing",
                    palette.warning, true};
        case Phase::Tracking:
            return {"status_bar.slam_tracking", palette.warning, true};
        case Phase::LoopClosure:
            return {"status_bar.slam_loop_closure", palette.warning, true};
        case Phase::Refining:
            return {"status_bar.slam_refining", palette.warning, true};
        case Phase::Colorizing:
            return {"status_bar.slam_colorizing", palette.warning, true};
        case Phase::Finished:
            return {lichtfeld::Strings::Status::COMPLETE, palette.success, true};
        case Phase::Stopped:
            return {lichtfeld::Strings::Status::STOPPED, palette.text_dim, false};
        case Phase::Error:
            return {lichtfeld::Strings::Status::ERROR_STATE, palette.error, false};
        case Phase::Idle:
        default:
            return {lichtfeld::Strings::Status::READY, palette.text_dim, false};
        }
    }

    inline SlamProgressEstimate computeSlamProgress(const AppStore::SlamStatusPhase phase,
                                                    const double startup_progress,
                                                    const double timestamp,
                                                    const double duration,
                                                    const double progress_start_time,
                                                    const double progress_end_time,
                                                    const size_t frames,
                                                    const size_t depth_views,
                                                    const size_t depth_total,
                                                    const float previous_progress) noexcept {
        using Phase = AppStore::SlamStatusPhase;
        constexpr float kStartupWeight = 0.05f;
        constexpr float kTrackingSpan = 0.85f;

        const float prev = std::isfinite(previous_progress) ? std::clamp(previous_progress, 0.0f, 1.0f) : 0.0f;
        const float startup = std::isfinite(startup_progress)
                                  ? std::clamp(static_cast<float>(startup_progress), 0.0f, 1.0f)
                                  : 0.0f;

        float track_ratio = 0.0f;
        if (std::isfinite(timestamp) && std::isfinite(duration) && duration > 0.0) {
            const double start_t =
                std::isfinite(progress_start_time) ? std::clamp(progress_start_time, 0.0, duration) : 0.0;
            const double end_t = (std::isfinite(progress_end_time) && progress_end_time > start_t)
                                     ? std::min(progress_end_time, duration)
                                     : duration;
            const double span = std::max(1e-3, end_t - start_t);
            track_ratio = std::clamp(static_cast<float>((timestamp - start_t) / span), 0.0f, 1.0f);
        }

        if (phase == Phase::Finished)
            return {1.0f, 1.0f};
        if (phase == Phase::Stopped || phase == Phase::Error)
            return {prev, track_ratio};
        if (phase == Phase::Idle)
            return {0.0f, 0.0f};

        float raw = prev;
        switch (phase) {
        case Phase::Opening:
            raw = kStartupWeight * startup;
            break;
        case Phase::Initializing:
            raw = frames == 0 ? kStartupWeight * startup : kStartupWeight + kTrackingSpan * track_ratio;
            break;
        case Phase::Tracking:
            raw = kStartupWeight + kTrackingSpan * track_ratio;
            break;
        case Phase::LoopClosure:
            raw = 0.91f;
            break;
        case Phase::Refining: {
            float refine = 0.94f;
            if (depth_total > 0) {
                const float depth_ratio = std::clamp(
                    static_cast<float>(depth_views) / static_cast<float>(depth_total), 0.0f, 1.0f);
                refine = 0.92f + 0.05f * depth_ratio;
            }
            raw = refine;
            break;
        }
        case Phase::Colorizing: {
            float colorize = 0.97f;
            if (depth_total > 0) {
                const float ratio = std::clamp(
                    static_cast<float>(depth_views) / static_cast<float>(depth_total), 0.0f, 1.0f);
                colorize = 0.97f + 0.025f * ratio;
            }
            raw = colorize;
            break;
        }
        case Phase::Finished:
        case Phase::Stopped:
        case Phase::Error:
        case Phase::Idle:
            break;
        }
        return {std::clamp(std::max(prev, raw), 0.0f, 1.0f), track_ratio};
    }

    inline float computeSlamEtaSeconds(const AppStore::SlamStatusPhase phase,
                                       const bool running,
                                       const float track_ratio,
                                       const float elapsed_seconds,
                                       const float tracking_start_elapsed,
                                       const float tracking_start_ratio) noexcept {
        using Phase = AppStore::SlamStatusPhase;
        if (phase == Phase::Finished)
            return 0.0f;
        if (!running || phase != Phase::Tracking)
            return -1.0f;
        if (!std::isfinite(track_ratio) || !std::isfinite(elapsed_seconds))
            return -1.0f;
        const float ratio = std::clamp(track_ratio, 0.0f, 1.0f);
        const float delta_ratio = ratio - std::clamp(tracking_start_ratio, 0.0f, 1.0f);
        const float delta_elapsed = elapsed_seconds - std::max(0.0f, tracking_start_elapsed);
        if (delta_ratio < 0.02f || delta_elapsed < 1.0f)
            return -1.0f;
        const float remaining = delta_elapsed * (1.0f - ratio) / delta_ratio;
        return std::isfinite(remaining) ? std::max(0.0f, remaining) : -1.0f;
    }

    inline float liveSlamElapsedSeconds(const AppStore::SlamProgressState& state,
                                        const std::int64_t now_ns) noexcept {
        float elapsed = std::isfinite(state.elapsed_seconds) ? std::max(0.0f, state.elapsed_seconds) : 0.0f;
        if (state.running && !state.paused && state.updated_at_ns > 0 && now_ns > state.updated_at_ns) {
            elapsed += static_cast<float>(now_ns - state.updated_at_ns) * 1e-9f;
        }
        return elapsed;
    }

} // namespace lfs::vis::gui
