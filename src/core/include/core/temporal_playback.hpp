/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::core {
    // Clip intervals are in global frames, with exclusive end points. Motion
    // centers in the model are in seconds on the same global clock.
    struct TemporalPlaybackClip {
        double active_start{}, active_end{}, core_start{}, core_end{};
        int64_t local_origin{}, fade_in{}, fade_out{};
        bool smooth_fade = true;

        [[nodiscard]] bool has_fractional_boundaries() const noexcept {
            return std::trunc(active_start) != active_start || std::trunc(active_end) != active_end ||
                   std::trunc(core_start) != core_start || std::trunc(core_end) != core_end;
        }

        [[nodiscard]] bool valid(int64_t frames) const noexcept {
            return active_start >= INT32_MIN && active_end <= INT32_MAX &&
                   active_start < active_end && active_start < frames && active_end > 0 &&
                   core_start >= active_start && core_end <= active_end && core_start <= core_end &&
                   fade_in >= 0 && fade_out >= 0;
        }

        [[nodiscard]] double opacity(double frame) const noexcept {
            if (frame < active_start || frame >= active_end)
                return 0.0;
            double f = 1.0;
            if (fade_in && frame < core_start)
                f = 1.0 - (core_start - frame) / fade_in;
            if (fade_out && frame >= core_end)
                f = 1.0 - (frame - core_end) / fade_out;
            f = std::clamp(f, 0.0, 1.0);
            return smooth_fade ? f * f * (3.0 - 2.0 * f) : f;
        }
    };

    struct TemporalPlaybackGroup {
        size_t rows{};
        int clip = -1; // Global static background.
    };

    struct TemporalPlaybackAudio {
        static constexpr size_t max_bytes = 60 * 1024 * 1024;
        std::string mime;
        std::vector<std::byte> bytes;

        [[nodiscard]] bool valid() const noexcept {
            const auto type = std::string_view(mime).substr(0, mime.find(';'));
            return type.starts_with("audio/") && type.size() > 6 && mime.size() <= 255 &&
                   std::ranges::all_of(type.substr(6), [](unsigned char ch) {
                       return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                              (ch >= '0' && ch <= '9') || ch == '-' || ch == '+' || ch == '.' || ch == '_';
                   }) &&
                   std::ranges::all_of(mime, [](unsigned char ch) { return ch >= 32 && ch < 127; }) && !bytes.empty() && bytes.size() <= max_bytes;
        }
    };

    struct TemporalPlaybackTimeline {
        double fps{};
        int64_t frames{};
        double opacity_cutoff{};
        std::vector<TemporalPlaybackClip> clips;
        std::vector<TemporalPlaybackGroup> groups;
        std::shared_ptr<const TemporalPlaybackAudio> audio;

        [[nodiscard]] bool requires_extended_clip_boundaries() const noexcept {
            return std::ranges::any_of(clips, [&](const auto& clip) {
                return clip.has_fractional_boundaries() || clip.active_start < 0 || clip.active_end > frames;
            });
        }

        [[nodiscard]] bool requires_clip_playback() const noexcept {
            return audio || opacity_cutoff != 0 ||
                   std::ranges::any_of(clips, [&](const auto& clip) {
                       return clip.active_start != 0 || clip.active_end != frames ||
                              clip.fade_in != 0 || clip.fade_out != 0;
                   });
        }

        [[nodiscard]] bool valid(size_t rows, double first, double last) const noexcept {
            if (!std::isfinite(fps) || fps <= 0 || frames < 2 || frames > INT32_MAX ||
                !std::isfinite(opacity_cutoff) || opacity_cutoff < 0 || opacity_cutoff >= 1 ||
                first != 0 || !std::isfinite(last) || std::abs(last * fps - (frames - 1)) > 1e-5 ||
                (audio && !audio->valid()) || clips.empty() ||
                !std::ranges::all_of(clips, [&](const auto& clip) { return clip.valid(frames); }))
                return false;
            for (const auto& group : groups) {
                if (!group.rows || group.rows > rows || group.clip < -1 ||
                    (group.clip >= 0 && static_cast<size_t>(group.clip) >= clips.size()))
                    return false;
                rows -= group.rows;
            }
            return rows == 0;
        }
    };
} // namespace lfs::core
