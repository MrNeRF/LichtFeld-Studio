/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "progress.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <langinfo.h>
#include <locale.h>
#include <sys/ioctl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#endif

#include "indicators.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace lfs::training {
    int64_t next_training_iteration(const int completed) {
        return static_cast<int64_t>(std::max(0, completed)) + 1;
    }

    namespace {
        using Clock = TrainingProgress::Clock;
        using Phase = TrainingProgress::Phase;

        constexpr std::chrono::milliseconds kTerminalInterval{250};
        constexpr std::chrono::milliseconds kLogInterval{2000};
        constexpr int kDefaultTerminalWidth = 80;
        constexpr int kMaxBarWidth = 40;
        constexpr int kMinBarWidth = 8;
        // Brackets and the space behind them.
        constexpr int kBarFrameWidth = 3;
        constexpr double kRateWindowSeconds = 10.0;
        constexpr double kMaxShownSeconds = 1000.0 * 86400.0;
        constexpr std::string_view kPrefix = "Training ";

        const char* phase_label(const Phase phase) {
            switch (phase) {
            case Phase::Train:
                return "";
            case Phase::Refine:
                return "(+)";
            case Phase::Controller:
                return "Ctrl";
            case Phase::Sparse:
                return "(-)";
            case Phase::Score:
                return "POP";
            case Phase::Recover:
                return "Recover";
            }
            return "";
        }

        // Refinement lasts a single iteration and comes back every refine_every iterations.
        bool alternates_with_refinement(const Phase a, const Phase b) {
            const auto regular = [](const Phase phase) { return phase == Phase::Train || phase == Phase::Refine; };
            return regular(a) && regular(b);
        }

        // Whether the environment's character set has the bar's block glyphs.
        bool block_glyphs_supported() {
#ifdef _WIN32
            return false;
#else
            // Not setlocale: it would change number parsing and formatting in every other thread.
            const locale_t locale = newlocale(LC_CTYPE_MASK, "", static_cast<locale_t>(0));
            if (locale == static_cast<locale_t>(0))
                return false;
            const auto same_letter = [](const char a, const char b) {
                return (a >= 'A' && a <= 'Z' ? a - 'A' + 'a' : a) == b;
            };
            const std::string_view charset = nl_langinfo_l(CODESET, locale);
            const bool utf8 = std::ranges::equal(charset, std::string_view("utf-8"), same_letter) ||
                              std::ranges::equal(charset, std::string_view("utf8"), same_letter);
            freelocale(locale);
            return utf8;
#endif
        }

        // 0 if the stream is not a standard one or has no terminal.
        int query_terminal_width(const std::ostream& stream) {
            if (&stream != &std::cout && &stream != &std::cerr && &stream != &std::clog)
                return 0;
#ifdef _WIN32
            CONSOLE_SCREEN_BUFFER_INFO info{};
            const DWORD handle = &stream == &std::cout ? STD_OUTPUT_HANDLE : STD_ERROR_HANDLE;
            if (GetConsoleScreenBufferInfo(GetStdHandle(handle), &info))
                return info.srWindow.Right - info.srWindow.Left + 1;
#else
            struct winsize size {};
            const int fd = &stream == &std::cout ? STDOUT_FILENO : STDERR_FILENO;
            if (ioctl(fd, TIOCGWINSZ, &size) == 0)
                return size.ws_col;
#endif
            return 0;
        }

        std::string format_duration(const double seconds) {
            const auto total = static_cast<int64_t>(std::clamp(seconds, 0.0, kMaxShownSeconds));
            const int64_t days = total / 86400;
            const int64_t hours = total / 3600 % 24;
            const int64_t minutes = total / 60 % 60;
            if (days > 0)
                return std::format("{}d {:02}:{:02}:{:02}", days, hours, minutes, total % 60);
            if (hours > 0)
                return std::format("{}:{:02}:{:02}", hours, minutes, total % 60);
            return std::format("{:02}:{:02}", minutes, total % 60);
        }

        std::string format_rate(const std::optional<double> rate) {
            if (!rate)
                return "-- it/s";
            if (*rate < 0.1)
                return std::format("{:.3f} it/s", *rate);
            if (*rate < 10.0)
                return std::format("{:.2f} it/s", *rate);
            if (*rate < 100.0)
                return std::format("{:.1f} it/s", *rate);
            return std::format("{:.0f} it/s", *rate);
        }

        std::string format_short_count(const int count) {
            if (count >= 1'000'000)
                return std::format("{:.2f}M", count / 1e6);
            if (count >= 10'000)
                return std::format("{:.0f}k", count / 1e3);
            return std::to_string(count);
        }
    } // namespace

    struct TrainingProgress::Impl {
        enum class Ending {
            None,
            Completed,
            UserStopped
        };

        struct Line {
            std::string_view prefix;
            std::string text;
            int bar_width = 0;
        };

        Impl(const int total_iterations, Options opts)
            : options(std::move(opts)),
              out(options.stream ? *options.stream : std::cout),
              interactive(options.interactive.value_or(termcolor::_internal::is_atty(out))),
              interval(std::max<Clock::duration>(
                  Clock::duration::zero(),
                  options.min_update_interval.value_or(interactive ? kTerminalInterval : kLogInterval))),
              total(std::max(0, total_iterations)),
              bar(indicators::option::Stream{bar_text},
                  indicators::option::MaxProgress{static_cast<size_t>(std::max(1, total_iterations))},
                  indicators::option::Start{"["},
                  indicators::option::End{"]"}) {
            if (!interactive)
                return;
            // An explicitly interactive stream is drawn like a terminal, colors included. The flag
            // stays on the stream, so a real terminal, colored anyway, is left alone.
            if (!termcolor::_internal::is_atty(out))
                out << termcolor::colorize;
            const bool blocks = block_glyphs_supported();
            bar.set_option(indicators::option::Fill(blocks ? "█" : "="));
            bar.set_option(indicators::option::Lead(blocks ? "▌" : ">"));
            bar.set_option(indicators::option::Remainder(blocks ? "░" : " "));
        }

        [[nodiscard]] Clock::time_point now() const { return options.now ? options.now() : Clock::now(); }

        // Seconds since the first update, without pauses.
        [[nodiscard]] double active_seconds(const Clock::time_point time) const {
            if (!started)
                return 0.0;
            const auto end = std::max(paused_at.value_or(time), start_time);
            return std::chrono::duration<double>(end - start_time - paused_total).count();
        }

        void accept(const int reported_iteration, const float new_loss, const int reported_splats,
                    const Phase new_phase, const Clock::time_point time) {
            const int new_iteration = std::max(0, reported_iteration);
            const int new_splats = std::max(0, reported_splats);
            if (!started) {
                started = true;
                start_time = time;
                first_iteration = iteration = rate_iteration = new_iteration;
                phase = new_phase;
            } else if (new_iteration >= iteration) {
                changed |= new_iteration != iteration || new_phase != phase;
                iteration = new_iteration;
                phase = new_phase;
            }

            // The trainer reports 0 until the first loss has been read back.
            std::optional<float> known_loss;
            if (std::isfinite(new_loss) && (loss_seen || new_loss != 0.0f)) {
                known_loss = new_loss;
                loss_seen = true;
            }
            changed |= known_loss != loss || new_splats != splats;
            loss = known_loss;
            splats = new_splats;

            // Until an iteration has finished, repeats of the first one are setup, not training speed.
            if (rate_seconds == 0.0 && iteration == rate_iteration)
                rate_time = active_seconds(time);
        }

        [[nodiscard]] bool due(const Clock::time_point time) const {
            if (!rendered)
                return true;
            if (iteration >= total && rendered_iteration < total)
                return true;
            if (phase != rendered_phase && (interactive || !alternates_with_refinement(phase, rendered_phase)))
                return true;
            return time - rendered_at >= interval && (interactive || changed);
        }

        // Iterations per second, older samples fading out over kRateWindowSeconds.
        void sample_rate(const double seconds) {
            const int iterations = iteration - rate_iteration;
            const double elapsed = seconds - rate_time;
            if (iterations <= 0 || elapsed <= 0.0)
                return;
            const double keep = std::exp(-elapsed / kRateWindowSeconds);
            rate_iterations = rate_iterations * keep + iterations;
            rate_seconds = rate_seconds * keep + elapsed;
            rate_iteration = iteration;
            rate_time = seconds;
        }

        [[nodiscard]] std::optional<double> session_rate(const int last_iteration, const double seconds) const {
            const int64_t iterations = int64_t{last_iteration} - first_iteration + 1;
            if (!started || iterations <= 0 || seconds <= 0.0)
                return std::nullopt;
            return static_cast<double>(iterations) / seconds;
        }

        // Position on a scale of max(1, total) steps. Without any iterations to do, only a user stop
        // leaves the run unfinished.
        [[nodiscard]] int bar_progress(const Ending ending) const {
            if (total == 0)
                return ending == Ending::UserStopped ? 0 : 1;
            return std::clamp(iteration, 0, total);
        }

        [[nodiscard]] std::string percentage(const Ending ending) const {
            const int64_t tenths = int64_t{bar_progress(ending)} * 1000 / std::max(1, total);
            return std::format("{}.{}%", tenths / 10, tenths % 10);
        }

        // The full text, then shorter ones for narrower terminals.
        [[nodiscard]] std::array<Line, 5> lines(const double seconds, const Ending ending) const {
            const std::string percent = percentage(ending);
            const std::string count = std::format("{}/{}", iteration, total);
            if (ending == Ending::UserStopped) {
                const std::string stopped = std::format("Stopped by user at {}", count);
                const std::string full = std::format("{} [{}] {}", percent, format_duration(seconds), stopped);
                return {Line{kPrefix, full}, Line{"", full}, Line{"", stopped}, Line{"", stopped}, Line{"", count}};
            }

            const auto live_rate = rate_seconds > 0.0 ? std::optional(rate_iterations / rate_seconds) : std::nullopt;
            const auto rate = live_rate || ending == Ending::None ? live_rate : session_rate(iteration, seconds);
            std::string times = format_duration(seconds);
            std::string remaining = "--:--";
            if (iteration >= total)
                remaining = format_duration(0.0);
            else if (rate && (total - iteration) / *rate < kMaxShownSeconds)
                remaining = format_duration((total - iteration) / *rate);
            if (ending == Ending::None)
                times += "<" + remaining;

            const std::string speed = format_rate(rate);
            const std::string loss_text = loss ? std::format("{:.4f}", *loss) : "--";
            const std::string label = phase == Phase::Train ? "" : std::format(" {}", phase_label(phase));
            const std::string compact = std::format("[{}] {} {} Loss {} {}{}", times, count, speed, loss_text,
                                                    format_short_count(splats), label);
            return {
                Line{kPrefix, std::format("{} [{}] {} | {} | Loss: {} | Splats: {}{}", percent, times, count, speed,
                                          loss_text, splats, label)},
                Line{"", std::format("{} {}", percent, compact)},
                Line{"", compact},
                Line{"", std::format("{} {}{}", count, speed, label)},
                Line{"", count}};
        }

        [[nodiscard]] int available_columns() const {
            int columns = options.terminal_width > 0 ? options.terminal_width : query_terminal_width(out);
            if (columns <= 0)
                columns = kDefaultTerminalWidth;
            // The last column stays free: a cursor resting there wraps on some terminals.
            return columns - 1;
        }

        [[nodiscard]] Line fitted_line(const double seconds, const Ending ending, const int available) const {
            auto candidates = lines(seconds, ending);
            const auto room_for_bar = [&](const Line& line) {
                return available - static_cast<int>(line.prefix.size() + line.text.size()) - kBarFrameWidth;
            };
            for (auto& line : candidates) {
                line.bar_width = std::min(room_for_bar(line), kMaxBarWidth);
                if (line.bar_width >= kMinBarWidth)
                    return std::move(line);
            }
            Line& shortest = candidates.back();
            shortest.bar_width = std::max(0, shortest.bar_width);
            shortest.text.resize(std::min(shortest.text.size(), static_cast<size_t>(available - kBarFrameWidth)));
            return std::move(shortest);
        }

        void draw_bar(const double seconds, const Ending ending) {
            const int available = available_columns();
            // Not even an empty bar fits. A line from before the terminal shrank stays open.
            if (available < kBarFrameWidth)
                return;
            const Line line = fitted_line(seconds, ending, available);
            const int width = static_cast<int>(line.prefix.size() + line.text.size()) + line.bar_width + kBarFrameWidth;
            bar_text.str({});
            bar.set_option(indicators::option::BarWidth(static_cast<size_t>(line.bar_width)));
            bar.set_option(indicators::option::PrefixText(std::string(line.prefix)));
            // The control character makes indicators skip its padding, which reads the size of
            // stdout even if that is not the terminal drawn on.
            bar.set_option(indicators::option::PostfixText(line.text + "\r"));
            bar.set_progress(static_cast<size_t>(bar_progress(ending)));
            // indicators completes itself at 100%. Here only complete() ends the run.
            bar.set_option(indicators::option::Completed(false));
            std::string text = bar_text.str();
            const auto last = text.find_last_not_of("\r\n");
            text.erase(last == std::string::npos ? 0 : last + 1);
            // Blank what the previous, longer line left behind, but no further than the terminal
            // reaches: it may have shrunk since.
            text.append(static_cast<size_t>(std::max(0, std::min(drawn_width, available) - width)), ' ');

            // Flushed before the reset: the Windows console colors text as it arrives.
            out << termcolor::cyan << termcolor::bold << text << std::flush << termcolor::reset << '\r' << std::flush;
            drawn_width = width;
            line_open = true;
        }

        void render(const Clock::time_point time, const Ending ending = Ending::None) {
            const double seconds = active_seconds(time);
            if (ending == Ending::None)
                sample_rate(seconds);
            if (interactive)
                draw_bar(seconds, ending);
            else
                out << kPrefix << lines(seconds, ending).front().text << '\n'
                    << std::flush;
            rendered = true;
            rendered_at = time;
            rendered_iteration = iteration;
            rendered_phase = phase;
            changed = false;
        }

        void end_line() {
            if (!line_open)
                return;
            out << '\n'
                << std::flush;
            line_open = false;
            drawn_width = 0;
        }

        Options options;
        std::ostream& out;
        bool interactive;
        Clock::duration interval;
        int total;
        std::ostringstream bar_text;
        indicators::ProgressBar bar;

        bool started = false;
        bool finished = false;
        bool summary_printed = false;
        Clock::time_point start_time{};
        std::optional<Clock::time_point> paused_at;
        Clock::duration paused_total{};
        double final_seconds = 0.0;

        int first_iteration = 0;
        int iteration = 0;
        std::optional<float> loss;
        bool loss_seen = false;
        int splats = 0;
        Phase phase = Phase::Train;

        int rate_iteration = 0;
        double rate_time = 0.0;
        double rate_iterations = 0.0;
        double rate_seconds = 0.0;

        bool rendered = false;
        bool changed = false;
        Clock::time_point rendered_at{};
        int rendered_iteration = 0;
        Phase rendered_phase = Phase::Train;
        bool line_open = false;
        int drawn_width = 0;
    };

    TrainingProgress::TrainingProgress(const int total_iterations, [[maybe_unused]] const int update_frequency)
        : TrainingProgress(total_iterations, Options{}) {}

    TrainingProgress::TrainingProgress(const int total_iterations, Options options)
        : impl_(std::make_unique<Impl>(total_iterations, std::move(options))) {}

    TrainingProgress::~TrainingProgress() {
        // Without complete() the run did not get to its end, so only the open line is closed.
        impl_->end_line();
    }

    void TrainingProgress::update(
        const int current_iteration,
        const float loss,
        const int splat_count,
        const Phase phase) {
        if (impl_->finished)
            return;
        const auto time = impl_->now();
        impl_->accept(current_iteration, loss, splat_count, phase, time);
        if (!impl_->paused_at && impl_->due(time))
            impl_->render(time);
    }

    void TrainingProgress::pause() {
        if (impl_->finished || impl_->paused_at)
            return;
        const auto time = impl_->now();
        if (impl_->line_open)
            impl_->render(time);
        impl_->end_line();
        impl_->paused_at = time;
    }

    void TrainingProgress::resume(
        const int current_iteration,
        const float loss,
        const int splat_count,
        const Phase phase) {
        if (impl_->finished)
            return;
        const auto time = impl_->now();
        if (impl_->paused_at) {
            if (impl_->started)
                impl_->paused_total += time - std::max(*impl_->paused_at, impl_->start_time);
            impl_->paused_at.reset();
        }
        impl_->accept(current_iteration, loss, splat_count, phase, time);
        impl_->render(time);
    }

    void TrainingProgress::complete(const bool user_stopped, const int actual_iterations) {
        if (impl_->finished)
            return;
        impl_->finished = true;
        const auto time = impl_->now();
        impl_->final_seconds = impl_->active_seconds(time);
        if (actual_iterations >= 0)
            impl_->iteration = actual_iterations;
        else if (!user_stopped)
            impl_->iteration = impl_->total;

        // A log already holds the last line if the last update printed it.
        const bool already_logged = !impl_->interactive && !user_stopped && impl_->rendered &&
                                    impl_->rendered_iteration == impl_->iteration;
        if (!already_logged)
            impl_->render(time, user_stopped ? Impl::Ending::UserStopped : Impl::Ending::Completed);
        impl_->end_line();
    }

    void TrainingProgress::print_final_summary(const int final_splats, const int actual_iterations,
                                               const bool user_stopped) {
        complete(user_stopped, actual_iterations);
        if (std::exchange(impl_->summary_printed, true))
            return;

#ifdef _WIN32
        constexpr std::string_view done = "* ";
#else
        constexpr std::string_view done = "✓ ";
#endif
        auto& out = impl_->out;
        if (user_stopped) {
            out << std::format("Training stopped by user at iteration {} (checkpoint saved)\n* Final splats: {}\n",
                               impl_->iteration, final_splats);
        } else {
            const auto rate = impl_->session_rate(impl_->iteration, impl_->final_seconds);
            out << std::format("{}Training completed in {:.3f}s (avg {:.1f} iter/s)\n{}Final splats: {}\n",
                               done, impl_->final_seconds, rate.value_or(0.0), done, final_splats);
        }
        out << std::flush;
    }
} // namespace lfs::training
