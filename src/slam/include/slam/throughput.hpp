/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace lfs::slam {

    struct ThroughputSnapshot {
        double fps = 0.0;
        double avg_fps = 0.0;
        double rate_instant = 0.0;
        double realtime_factor = 0.0;
        double avg_realtime_factor = 0.0;
        double active_elapsed_sec = 0.0;
        double stage_elapsed_sec = 0.0;
        double stage_eta_sec = -1.0;
        uint64_t processed_frames = 0;
        double media_advanced_sec = 0.0;
        double source_fps = 0.0;
        double target_media_sec = 0.0;
        std::string rate_unit = "frames";
    };

    // Pass the same ordered CaptureRange::keptSegments() result throughout a run.
    // Each segment is consumed once. Timestamps are on the global capture clock.
    class KeptMediaCursor {
    public:
        template <typename Segments>
        [[nodiscard]] static double duration(const Segments& kept) noexcept {
            double total = 0.0;
            for (const auto& segment : kept) {
                if (segment.end < 0.0 || !std::isfinite(segment.end))
                    return 0.0; // Open-ended selection.
                total += std::max(0.0, segment.end - segment.start);
            }
            return total;
        }

        template <typename Segments>
        [[nodiscard]] double advance(const Segments& kept, const double timestamp) noexcept {
            if (!std::isfinite(timestamp) || timestamp <= last_)
                return 0.0;
            double delta = 0.0;
            while (next_ < kept.size()) {
                const auto& segment = kept[next_];
                if (timestamp <= segment.start)
                    break;
                const double end = segment.end < 0.0 ? timestamp : std::min(segment.end, timestamp);
                delta += std::max(0.0, end - std::max(last_, segment.start));
                if (segment.end < 0.0 || timestamp < segment.end)
                    break;
                ++next_;
            }
            last_ = timestamp;
            return delta;
        }

    private:
        std::size_t next_ = 0;
        double last_ = 0.0;
    };

    // Caller synchronizes all operations, including snapshot(), with the session lock.
    class ThroughputTracker {
        using Clock = std::chrono::steady_clock;
        static constexpr double kSampleInterval = 0.25;
        static constexpr double kTimeConstant = 2.0;
        static constexpr double kEtaWarmup = 1.5;
        static constexpr double kStale = 2.0;

    public:
        void onStart(double source_fps, double target_media_sec) noexcept {
            *this = ThroughputTracker{};
            totals_.source_fps = positive(source_fps);
            totals_.target_media_sec = positive(target_media_sec);
            resumed_ = Clock::now();
            running_ = true;
        }

        void onPause() noexcept {
            if (running_ && !paused_) {
                accumulated_ = elapsed();
                paused_ = true;
            }
        }

        void onResume() noexcept {
            if (running_ && paused_) {
                resumed_ = Clock::now();
                paused_ = false;
                resetWindow(accumulated_);
            }
        }

        void onStageChange(int stage_id) noexcept {
            if (!running_ || stage_id == stage_)
                return;
            stage_ = stage_id;
            stage_start_ = elapsed();
            item_mode_ = false;
            item_done_ = 0;
            item_total_ = 0;
            sample_items_ = 0;
            resetWindow(stage_start_);
        }

        void setTargetMedia(double target_media_sec) noexcept {
            const double clean = positive(target_media_sec);
            if (clean > 0.0)
                totals_.target_media_sec = clean;
        }

        void setTargetMediaSec(double target_media_sec) noexcept {
            setTargetMedia(target_media_sec);
        }

        void setSourceFps(double source_fps) noexcept {
            const double clean = positive(source_fps);
            if (clean > 0.0)
                totals_.source_fps = clean;
        }

        void setRateUnit(std::string unit) {
            if (!unit.empty())
                totals_.rate_unit = std::move(unit);
        }

        void onStageItems(uint64_t completed, uint64_t total) noexcept {
            if (!running_ || paused_)
                return;
            const double now = elapsed();
            if (!item_mode_ || completed < item_done_) {
                item_mode_ = true;
                item_done_ = completed;
                item_total_ = total;
                sample_items_ = completed;
                sample_time_ = now;
                window_start_ = now;
                last_advance_ = now;
                sampled_ = false;
                totals_.fps = totals_.rate_instant = 0.0;
                return;
            }
            item_total_ = total;
            if (completed == item_done_)
                return;
            item_done_ = completed;
            last_advance_ = now;
            const double dt = now - sample_time_;
            if (dt < kSampleInterval)
                return;
            const double alpha = sampled_ ? -std::expm1(-dt / kTimeConstant) : 1.0;
            const double rate = static_cast<double>(item_done_ - sample_items_) / dt;
            totals_.rate_instant = positive(rate);
            totals_.fps += alpha * (rate - totals_.fps);
            sampled_ = true;
            sample_time_ = now;
            sample_items_ = item_done_;
        }

        // Count one synchronized group even on tracking loss. At natural EOF the
        // caller can credit the last partial interval with frames_delta == 0.
        void onFrameProcessed(double media_sec_advanced, uint64_t frames_delta = 1) noexcept {
            if (!running_ || paused_)
                return;
            item_mode_ = false;
            const double now = elapsed();
            const double target = totals_.target_media_sec;
            double delta = positive(media_sec_advanced);
            if (target > 0.0)
                delta = std::min(delta, std::max(0.0, target - totals_.media_advanced_sec));
            if (frames_delta == 0 && delta == 0.0)
                return;

            totals_.processed_frames += frames_delta;
            totals_.media_advanced_sec += delta;
            last_advance_ = now;
            if (delta > 0.0)
                last_media_advance_ = now;
            const double dt = now - sample_time_;
            if (dt < kSampleInterval)
                return;

            const double alpha = sampled_ ? -std::expm1(-dt / kTimeConstant) : 1.0;
            const double fps = static_cast<double>(totals_.processed_frames - sample_frames_) / dt;
            const double factor = (totals_.media_advanced_sec - sample_media_) / dt;
            totals_.rate_instant = positive(fps);
            totals_.fps += alpha * (fps - totals_.fps);
            totals_.realtime_factor += alpha * (factor - totals_.realtime_factor);
            sampled_ = true;
            markSample(now);
        }

        void onFinish() noexcept {
            if (running_) {
                accumulated_ = elapsed();
                running_ = false;
            }
        }

        [[nodiscard]] ThroughputSnapshot snapshot() const noexcept {
            auto result = totals_;
            const double active = elapsed();
            result.active_elapsed_sec = active;
            result.stage_elapsed_sec = active - stage_start_;
            if (active > 0.0) {
                result.avg_fps = static_cast<double>(result.processed_frames) / active;
                result.avg_realtime_factor = positive(result.media_advanced_sec / active);
            }
            if (!running_ || paused_ || active - last_advance_ >= kStale) {
                result.fps = result.rate_instant = result.realtime_factor = 0.0;
            } else if (item_mode_) {
                result.realtime_factor = 0.0;
                if (active - window_start_ >= kEtaWarmup && result.fps > 0.0 && item_total_ > item_done_) {
                    const double eta = static_cast<double>(item_total_ - item_done_) / result.fps;
                    if (std::isfinite(eta) && eta > 0.0)
                        result.stage_eta_sec = eta;
                }
            } else if (active - last_media_advance_ >= kStale) {
                // Repeated source timestamps can still produce completed frames.
                result.realtime_factor = 0.0;
            } else if (active - window_start_ >= kEtaWarmup && result.realtime_factor > 0.0) {
                const double remaining = result.target_media_sec - result.media_advanced_sec;
                const double eta = remaining / result.realtime_factor;
                if (std::isfinite(eta) && eta > 0.0)
                    result.stage_eta_sec = eta;
            }
            return result;
        }

    private:
        static double positive(double value) noexcept {
            return std::isfinite(value) && value > 0.0 ? value : 0.0;
        }

        [[nodiscard]] double elapsed() const noexcept {
            if (!running_ || paused_)
                return accumulated_;
            return accumulated_ + std::chrono::duration<double>(Clock::now() - resumed_).count();
        }

        void markSample(double now) noexcept {
            sample_time_ = now;
            sample_frames_ = totals_.processed_frames;
            sample_media_ = totals_.media_advanced_sec;
        }

        void resetWindow(double now) noexcept {
            markSample(now);
            sample_items_ = item_done_;
            window_start_ = now;
            sampled_ = false;
            totals_.fps = totals_.rate_instant = totals_.realtime_factor = 0.0;
        }

        ThroughputSnapshot totals_;
        Clock::time_point resumed_{};
        double accumulated_ = 0.0;
        double stage_start_ = 0.0;
        double window_start_ = 0.0;
        double last_advance_ = 0.0;
        double last_media_advance_ = 0.0;
        double sample_time_ = 0.0;
        double sample_media_ = 0.0;
        uint64_t sample_frames_ = 0;
        uint64_t item_done_ = 0;
        uint64_t item_total_ = 0;
        uint64_t sample_items_ = 0;
        int stage_ = -1;
        bool running_ = false;
        bool paused_ = false;
        bool sampled_ = false;
        bool item_mode_ = false;
    };

} // namespace lfs::slam
