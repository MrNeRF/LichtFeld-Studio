/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/capture_range.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>

namespace lfs::io {
    namespace {
        constexpr double kMergeEpsilon = 1e-6;

        [[nodiscard]] double sanitizeTime(const double value, const double fallback) noexcept {
            return std::isfinite(value) ? value : fallback;
        }

        [[nodiscard]] double angleDeltaDeg(const double a_rad, const double b_rad) noexcept {
            double diff = std::fmod(a_rad - b_rad + std::numbers::pi, 2.0 * std::numbers::pi);
            if (diff < 0.0)
                diff += 2.0 * std::numbers::pi;
            diff -= std::numbers::pi;
            return std::abs(diff) * (180.0 / std::numbers::pi);
        }
    } // namespace

    const char* captureDensityModeName(const CaptureDensityMode mode) noexcept {
        switch (mode) {
        case CaptureDensityMode::All:
            return "all";
        case CaptureDensityMode::EveryNth:
            return "every_nth";
        case CaptureDensityMode::ByDistance:
            return "by_distance";
        case CaptureDensityMode::Fps:
            return "fps";
        case CaptureDensityMode::SharpestInWindow:
            return "sharpest";
        }
        return "all";
    }

    CaptureDensityMode captureDensityModeFromString(const std::string_view value) {
        if (value == "all" || value == "all_frames")
            return CaptureDensityMode::All;
        if (value == "every_nth" || value == "every_2nd" || value == "interval")
            return CaptureDensityMode::EveryNth;
        if (value == "by_distance" || value == "distance")
            return CaptureDensityMode::ByDistance;
        if (value == "fps")
            return CaptureDensityMode::Fps;
        if (value == "sharpest" || value == "sharpest_in_window")
            return CaptureDensityMode::SharpestInWindow;
        throw std::invalid_argument("Unknown capture density mode: " + std::string(value));
    }

    void CaptureRange::normalize(const double duration) {
        in_time = std::max(0.0, sanitizeTime(in_time, 0.0));
        if (duration > 0.0 && std::isfinite(duration)) {
            in_time = std::min(in_time, duration);
            if (out_time < 0.0 || !std::isfinite(out_time) || out_time > duration)
                out_time = duration;
        } else if (!std::isfinite(out_time)) {
            out_time = -1.0;
        }

        if (out_time >= 0.0 && out_time < in_time)
            out_time = in_time;

        every_n = std::max(1, every_n);
        if (!std::isfinite(min_distance_m) || min_distance_m <= 0.0)
            min_distance_m = 0.5;
        if (!std::isfinite(min_angle_deg) || min_angle_deg <= 0.0)
            min_angle_deg = 15.0;
        if (!std::isfinite(target_fps) || target_fps <= 0.0)
            target_fps = 2.0;

        std::vector<CaptureSpan> clean;
        clean.reserve(excluded_spans.size());
        for (auto span : excluded_spans) {
            if (!std::isfinite(span.start) || !std::isfinite(span.end))
                continue;
            if (span.end < span.start)
                std::swap(span.start, span.end);
            span.start = std::max(span.start, in_time);
            if (out_time >= 0.0)
                span.end = std::min(span.end, out_time);
            if (span.end - span.start > kMergeEpsilon)
                clean.push_back(span);
        }

        std::sort(clean.begin(), clean.end(), [](const CaptureSpan& a, const CaptureSpan& b) {
            return a.start != b.start ? a.start < b.start : a.end < b.end;
        });

        excluded_spans.clear();
        for (const auto& span : clean) {
            if (excluded_spans.empty() || span.start > excluded_spans.back().end + kMergeEpsilon) {
                excluded_spans.push_back(span);
            } else {
                excluded_spans.back().end = std::max(excluded_spans.back().end, span.end);
            }
        }
    }

    void CaptureRange::setIn(const double time_s, const double duration) {
        in_time = std::max(0.0, sanitizeTime(time_s, 0.0));
        if (out_time >= 0.0 && in_time > out_time)
            in_time = out_time;
        normalize(duration);
    }

    void CaptureRange::setOut(const double time_s, const double duration) {
        if (!std::isfinite(time_s) || time_s < 0.0) {
            out_time = (duration > 0.0 && std::isfinite(duration)) ? duration : -1.0;
        } else {
            out_time = std::max(in_time, time_s);
        }
        normalize(duration);
    }

    void CaptureRange::reset(const double duration) {
        in_time = 0.0;
        out_time = (duration > 0.0 && std::isfinite(duration)) ? duration : -1.0;
        excluded_spans.clear();
        density = CaptureDensityMode::All;
        clip_density.clear();
        clip_density_param.clear();
        every_n = 1;
        min_distance_m = 0.5;
        min_angle_deg = 15.0;
        target_fps = 2.0;
    }

    void CaptureRange::excludeSpan(double start_s, double end_s, const double duration) {
        if (!std::isfinite(start_s) || !std::isfinite(end_s))
            return;
        if (end_s < start_s)
            std::swap(start_s, end_s);
        excluded_spans.push_back({start_s, end_s});
        normalize(duration);
    }

    void CaptureRange::restoreSpan(double start_s, double end_s) {
        if (!std::isfinite(start_s) || !std::isfinite(end_s))
            return;
        if (end_s < start_s)
            std::swap(start_s, end_s);
        std::vector<CaptureSpan> next;
        next.reserve(excluded_spans.size() + 1);
        for (const auto& span : excluded_spans) {
            if (span.end <= start_s + kMergeEpsilon || span.start >= end_s - kMergeEpsilon) {
                next.push_back(span);
                continue;
            }
            if (span.start + kMergeEpsilon < start_s)
                next.push_back({span.start, start_s});
            if (end_s + kMergeEpsilon < span.end)
                next.push_back({end_s, span.end});
        }
        excluded_spans = std::move(next);
    }

    bool CaptureRange::removeExcludedSpan(const size_t index) {
        if (index >= excluded_spans.size())
            return false;
        excluded_spans.erase(excluded_spans.begin() + static_cast<ptrdiff_t>(index));
        return true;
    }

    void CaptureRange::splitOrJoinAt(const double time_s, const double duration, const double cut_half_width_s) {
        if (!std::isfinite(time_s) || duration <= 0.0)
            return;
        normalize(duration);
        for (size_t i = 0; i < excluded_spans.size(); ++i) {
            if (time_s >= excluded_spans[i].start - kMergeEpsilon &&
                time_s <= excluded_spans[i].end + kMergeEpsilon) {
                excluded_spans.erase(excluded_spans.begin() + static_cast<ptrdiff_t>(i));
                return;
            }
        }
        const double half = std::max(0.05, sanitizeTime(cut_half_width_s, 0.25));
        const double eff_out = out_time >= 0.0 ? out_time : duration;
        if (time_s <= in_time + half || time_s >= eff_out - half)
            return;
        excludeSpan(time_s - half, time_s + half, duration);
    }

    CaptureRange CaptureRange::fromKeptSegments(const std::span<const CaptureSpan> kept, const double duration) {
        CaptureRange range;
        if (kept.empty()) {
            range.reset(duration);
            return range;
        }
        std::vector<CaptureSpan> sorted(kept.begin(), kept.end());
        for (auto& seg : sorted) {
            seg.start = std::max(0.0, sanitizeTime(seg.start, 0.0));
            if (seg.end < 0.0 && duration > 0.0)
                seg.end = duration;
            if (seg.end >= 0.0 && seg.end < seg.start)
                std::swap(seg.start, seg.end);
        }
        std::sort(sorted.begin(), sorted.end(), [](const CaptureSpan& a, const CaptureSpan& b) {
            return a.start < b.start;
        });

        std::vector<CaptureSpan> merged;
        for (const auto& seg : sorted) {
            if (merged.empty()) {
                merged.push_back(seg);
            } else if (merged.back().end < 0.0 || seg.start <= merged.back().end + kMergeEpsilon) {
                if (seg.end < 0.0 || merged.back().end < 0.0)
                    merged.back().end = -1.0;
                else
                    merged.back().end = std::max(merged.back().end, seg.end);
            } else {
                merged.push_back(seg);
            }
        }

        range.in_time = merged.front().start;
        range.out_time = merged.back().end;
        for (size_t i = 0; i + 1 < merged.size(); ++i) {
            if (merged[i].end >= 0.0 && merged[i + 1].start > merged[i].end + kMergeEpsilon)
                range.excluded_spans.push_back({merged[i].end, merged[i + 1].start});
        }
        range.normalize(duration);
        return range;
    }

    std::vector<CaptureSpan> CaptureRange::keptSegments(const double duration) const {
        CaptureRange copy = *this;
        copy.normalize(duration);
        const double eff_out = copy.out_time >= 0.0 ? copy.out_time : duration;
        std::vector<CaptureSpan> out;
        double cursor = copy.in_time;
        for (const auto& ex : copy.excluded_spans) {
            if (ex.start > cursor + kMergeEpsilon)
                out.push_back({cursor, ex.start});
            cursor = std::max(cursor, ex.end);
        }
        if (eff_out < 0.0) {
            out.push_back({cursor, -1.0});
        } else if (eff_out > cursor + kMergeEpsilon || (out.empty() && eff_out >= cursor)) {
            out.push_back({cursor, eff_out});
        }
        return out;
    }

    bool CaptureRange::isTimeExcluded(const double time_s, const double tolerance_s) const noexcept {
        if (!std::isfinite(time_s))
            return true;
        for (const auto& span : excluded_spans) {
            if (time_s >= span.start - tolerance_s && time_s <= span.end + tolerance_s)
                return true;
        }
        return false;
    }

    bool CaptureRange::isTimeKept(const double time_s, const double tolerance_s) const noexcept {
        if (!std::isfinite(time_s))
            return false;
        if (time_s < in_time - tolerance_s)
            return false;
        if (out_time >= 0.0 && time_s > out_time + tolerance_s)
            return false;
        return !isTimeExcluded(time_s, tolerance_s);
    }

    bool CaptureRange::isDefault(const double duration) const noexcept {
        if (!excluded_spans.empty())
            return false;
        if (density != CaptureDensityMode::All || !clip_density.empty())
            return false;
        if (in_time > kMergeEpsilon)
            return false;
        if (out_time >= 0.0 && duration > 0.0 && out_time < duration - kMergeEpsilon)
            return false;
        return true;
    }

    std::pair<CaptureDensityMode, double> CaptureRange::resolvedClipDensity(
        const size_t clip_start_frame) const noexcept {
        CaptureDensityMode mode = density;
        for (const auto& [first, override_mode] : clip_density) {
            if (first == clip_start_frame) {
                mode = override_mode;
                break;
            }
        }
        for (const auto& [first, override_param] : clip_density_param) {
            if (first == clip_start_frame && std::isfinite(override_param) && override_param > 0.0)
                return {mode, override_param};
        }
        switch (mode) {
        case CaptureDensityMode::EveryNth:
            return {mode, static_cast<double>(std::max(1, every_n))};
        case CaptureDensityMode::ByDistance:
            return {mode, (std::isfinite(min_distance_m) && min_distance_m > 0.0) ? min_distance_m : 0.5};
        case CaptureDensityMode::Fps:
        case CaptureDensityMode::SharpestInWindow:
            return {mode, (std::isfinite(target_fps) && target_fps > 0.0) ? target_fps : 2.0};
        case CaptureDensityMode::All:
        default:
            return {mode, 0.0};
        }
    }

    size_t nearestCaptureFrame(const std::span<const double> times, const double time_s) noexcept {
        const auto it = std::lower_bound(times.begin(), times.end(), time_s);
        if (it == times.begin())
            return 0;
        if (it == times.end())
            return times.size() - 1;
        const size_t hi = static_cast<size_t>(it - times.begin());
        const size_t lo = hi - 1;
        return std::abs(times[hi] - time_s) < std::abs(times[lo] - time_s) ? hi : lo;
    }

    std::vector<size_t> CaptureRange::selectFrameIndices(
        const std::span<const double> frame_times,
        const std::span<const std::array<double, 3>> positions,
        const std::span<const double> yaws_rad,
        const std::span<const double> sharpness) const {
        if (!clip_density.empty())
            throw std::invalid_argument("Clip density requires a capture source");
        std::vector<size_t> candidates;
        candidates.reserve(frame_times.size());
        for (size_t i = 0; i < frame_times.size(); ++i) {
            if (isTimeKept(frame_times[i]))
                candidates.push_back(i);
        }
        if (candidates.empty() || density == CaptureDensityMode::All)
            return candidates;

        std::vector<size_t> selected;
        selected.reserve(candidates.size());

        if (density == CaptureDensityMode::EveryNth) {
            const size_t step = static_cast<size_t>(std::max(1, every_n));
            for (size_t k = 0; k < candidates.size(); k += step)
                selected.push_back(candidates[k]);
            return selected;
        }

        if (density == CaptureDensityMode::ByDistance) {
            const bool have_pos = positions.size() == frame_times.size();
            const bool have_yaw = yaws_rad.size() == frame_times.size();
            if (!have_pos)
                return candidates;
            const double min_dist_sq = min_distance_m * min_distance_m;
            size_t last = candidates.front();
            selected.push_back(last);
            for (size_t k = 1; k < candidates.size(); ++k) {
                const size_t idx = candidates[k];
                const auto& p0 = positions[last];
                const auto& p1 = positions[idx];
                const double dx = p1[0] - p0[0];
                const double dy = p1[1] - p0[1];
                const double dz = p1[2] - p0[2];
                const bool moved = (dx * dx + dy * dy + dz * dz) >= min_dist_sq;
                const bool turned = have_yaw && angleDeltaDeg(yaws_rad[idx], yaws_rad[last]) >= min_angle_deg;
                if (moved || turned) {
                    selected.push_back(idx);
                    last = idx;
                }
            }
            return selected;
        }

        if (density == CaptureDensityMode::Fps) {
            const double min_dt = 1.0 / std::max(1e-3, target_fps);
            double last_t = frame_times[candidates.front()];
            selected.push_back(candidates.front());
            for (size_t k = 1; k < candidates.size(); ++k) {
                const size_t idx = candidates[k];
                if (frame_times[idx] - last_t >= min_dt - 1e-6) {
                    selected.push_back(idx);
                    last_t = frame_times[idx];
                }
            }
            return selected;
        }

        if (density == CaptureDensityMode::SharpestInWindow) {
            const double window_s = 1.0 / std::max(1e-3, target_fps);
            const bool have_sharp = sharpness.size() == frame_times.size();
            size_t k = 0;
            while (k < candidates.size()) {
                const double win_start = frame_times[candidates[k]];
                size_t best_idx = candidates[k];
                double best_score = (have_sharp && std::isfinite(sharpness[best_idx])) ? sharpness[best_idx] : -1.0;
                ++k;
                while (k < candidates.size() && frame_times[candidates[k]] - win_start < window_s - 1e-6) {
                    const size_t idx = candidates[k];
                    const double score = (have_sharp && std::isfinite(sharpness[idx])) ? sharpness[idx] : -1.0;
                    if (score > best_score) {
                        best_score = score;
                        best_idx = idx;
                    }
                    ++k;
                }
                selected.push_back(best_idx);
            }
            return selected;
        }

        return candidates;
    }

} // namespace lfs::io
