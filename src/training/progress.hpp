/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>

namespace lfs::training {
    [[nodiscard]] int64_t next_training_iteration(int completed);

    // Command line training progress. A terminal gets a bar redrawn in place; any other
    // stream gets plain lines. Not thread safe: call it from the training thread only.
    class TrainingProgress {
    public:
        using Clock = std::chrono::steady_clock;

        enum class Phase {
            Train,
            Refine,
            Controller,
            Sparse,
            Score,
            Recover
        };

        struct Options {
            // Must outlive the TrainingProgress. Null means std::cout.
            std::ostream* stream = nullptr;
            // Redraw one line in place. Unset: only if the stream is a terminal.
            std::optional<bool> interactive;
            // Columns. 0 or less: ask the terminal, or assume 80 if there is none.
            int terminal_width = 0;
            // Unset: 250 ms on a terminal, 2 s elsewhere. Negative counts as zero.
            std::optional<std::chrono::milliseconds> min_update_interval;
            // Empty: Clock::now.
            std::function<Clock::time_point()> now;
        };

        // Redraws are paced by time, so update_frequency no longer has an effect.
        TrainingProgress(int total_iterations, int update_frequency = 100);
        TrainingProgress(int total_iterations, Options options);
        ~TrainingProgress();

        TrainingProgress(const TrainingProgress&) = delete;
        TrainingProgress& operator=(const TrainingProgress&) = delete;
        TrainingProgress(TrainingProgress&&) = delete;
        TrainingProgress& operator=(TrainingProgress&&) = delete;

        // Cheap enough for every iteration. The first call starts the clock. An iteration
        // older than the newest one (a late loss readback) only refreshes loss and splats.
        void update(int current_iteration, float loss, int splat_count, Phase phase = Phase::Train);
        // Ends the line and stops the clock until resume().
        void pause();
        void resume(int current_iteration, float loss, int splat_count, Phase phase = Phase::Train);
        // Prints the last line. Later calls, and later updates, do nothing.
        void complete(bool user_stopped = false, int actual_iterations = -1);
        void print_final_summary(int final_splats, int actual_iterations = -1,
                                 bool user_stopped = false);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace lfs::training
