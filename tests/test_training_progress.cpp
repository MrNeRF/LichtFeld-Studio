/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "indicators.hpp"
#include "training/progress.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <langinfo.h>
#include <locale.h>
#include <optional>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#ifdef __APPLE__
#include <xlocale.h>
#endif
#endif

namespace {
    using lfs::training::TrainingProgress;
    using Phase = TrainingProgress::Phase;
    using std::chrono::milliseconds;
    using std::chrono::seconds;

    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

    size_t count_of(const std::string_view text, const std::string_view part) {
        size_t count = 0;
        for (size_t at = text.find(part); at != std::string_view::npos; at = text.find(part, at + part.size()))
            ++count;
        return count;
    }

    // What a terminal of the given width shows after receiving the text.
    std::vector<std::string> screen(const std::string_view text, const size_t columns) {
        std::vector<std::vector<std::string>> rows(1);
        size_t column = 0;
        for (size_t i = 0; i < text.size();) {
            const auto byte = static_cast<unsigned char>(text[i]);
            if (byte == '\033') {
                i = text.find('m', i) + 1;
            } else if (byte == '\r') {
                column = 0;
                ++i;
            } else if (byte == '\n') {
                rows.emplace_back();
                column = 0;
                ++i;
            } else {
                const size_t length = byte < 0x80 ? 1 : byte < 0xE0 ? 2
                                                    : byte < 0xF0   ? 3
                                                                    : 4;
                if (column == columns) {
                    rows.emplace_back();
                    column = 0;
                }
                auto& row = rows.back();
                if (row.size() <= column)
                    row.resize(column + 1, " ");
                row[column++] = text.substr(i, length);
                i += length;
            }
        }
        std::vector<std::string> shown;
        for (const auto& row : rows) {
            std::string line;
            for (const auto& cell : row)
                line += cell;
            const auto last = line.find_last_not_of(' ');
            line.erase(last == std::string::npos ? 0 : last + 1);
            shown.push_back(line);
        }
        return shown;
    }

    // Cells taken by each redraw, trailing blanks included. Redraws end in a carriage return and
    // may start with one.
    std::vector<size_t> drawn_widths(const std::string_view text) {
        std::vector<size_t> widths;
        size_t width = 0;
        for (size_t i = 0; i < text.size(); ++i) {
            const auto byte = static_cast<unsigned char>(text[i]);
            if (byte == '\033') {
                i = std::min(text.find('m', i), text.size());
            } else if (byte == '\r') {
                if (width > 0)
                    widths.push_back(std::exchange(width, 0));
            } else if (byte != '\n' && (byte & 0xC0) != 0x80) {
                ++width;
            }
        }
        return widths;
    }

    size_t filled_cells(const std::string_view line) {
        return std::max(count_of(line, "█"), count_of(line, "="));
    }

#ifndef _WIN32
    // Puts a terminal of a chosen width behind stdout or stderr until finish().
    class PseudoTerminal {
    public:
        PseudoTerminal(const int fd, const unsigned short columns) : fd_(fd) {
            master_ = posix_openpt(O_RDWR | O_NOCTTY);
            if (master_ < 0 || grantpt(master_) != 0 || unlockpt(master_) != 0)
                return;
            const char* name = ptsname(master_);
            slave_ = name ? open(name, O_RDWR | O_NOCTTY) : -1;
            termios mode{};
            if (slave_ < 0 || tcgetattr(slave_, &mode) != 0)
                return;
            // Keep the bytes as written.
            mode.c_oflag &= ~static_cast<tcflag_t>(OPOST);
            if (tcsetattr(slave_, TCSANOW, &mode) != 0 || !resize(columns))
                return;
            flush();
            saved_ = dup(fd_);
            ready_ = saved_ >= 0 && dup2(slave_, fd_) >= 0;
        }
        ~PseudoTerminal() { finish(); }
        PseudoTerminal(const PseudoTerminal&) = delete;
        PseudoTerminal& operator=(const PseudoTerminal&) = delete;

        [[nodiscard]] bool ready() const { return ready_; }

        bool resize(const unsigned short columns) const {
            winsize size{};
            size.ws_row = 24;
            size.ws_col = columns;
            return ioctl(slave_, TIOCSWINSZ, &size) == 0;
        }

        // Restores the descriptor and returns what the terminal received.
        std::string finish() {
            if (saved_ >= 0) {
                flush();
                dup2(saved_, fd_);
                close(std::exchange(saved_, -1));
            }
            if (slave_ >= 0)
                close(std::exchange(slave_, -1));
            std::string received;
            if (master_ >= 0) {
                char buffer[4096];
                // Fails once everything is read, since no writer is left.
                for (ssize_t size = 0; ready_ && (size = read(master_, buffer, sizeof buffer)) > 0;)
                    received.append(buffer, static_cast<size_t>(size));
                close(std::exchange(master_, -1));
            }
            ready_ = false;
            return received;
        }

    private:
        static void flush() {
            std::cout.flush();
            std::cerr.flush();
            std::fflush(nullptr);
        }

        int fd_;
        int master_ = -1;
        int slave_ = -1;
        int saved_ = -1;
        bool ready_ = false;
    };

    // Sets LC_ALL in the environment, not in the process, and restores it.
    class LocaleEnvironment {
    public:
        explicit LocaleEnvironment(const std::string& name) {
            if (const char* current = std::getenv("LC_ALL"))
                saved_ = current;
            setenv("LC_ALL", name.c_str(), 1);
        }
        ~LocaleEnvironment() {
            if (saved_)
                setenv("LC_ALL", saved_->c_str(), 1);
            else
                unsetenv("LC_ALL");
        }
        LocaleEnvironment(const LocaleEnvironment&) = delete;
        LocaleEnvironment& operator=(const LocaleEnvironment&) = delete;

    private:
        std::optional<std::string> saved_;
    };

    // The first of the locales that is installed and has the given property, or an empty string.
    std::string find_locale(const std::initializer_list<const char*> names, const nl_item item,
                            const std::string_view value) {
        for (const char* name : names) {
            const locale_t locale = newlocale(LC_ALL_MASK, name, static_cast<locale_t>(0));
            if (locale == static_cast<locale_t>(0))
                continue;
            const bool matches = nl_langinfo_l(item, locale) == value;
            freelocale(locale);
            if (matches)
                return name;
        }
        return {};
    }
#endif

    class TrainingProgressTest : public ::testing::Test {
    protected:
        void start(const int total, const bool interactive, const int columns = 160) {
            progress_.reset();
            out_.str({});
            taken_ = 0;
            columns_ = static_cast<size_t>(columns);
            progress_ = std::make_unique<TrainingProgress>(
                total, TrainingProgress::Options{.stream = &out_,
                                                 .interactive = interactive,
                                                 .terminal_width = columns,
                                                 .min_update_interval = {},
                                                 .now = [this] { return now_; }});
        }

        // Everything written since the last call.
        std::string take() {
            const std::string all = out_.str();
            return all.substr(std::exchange(taken_, all.size()));
        }

        std::vector<std::string> shown() const { return screen(out_.str(), columns_); }

        TrainingProgress::Clock::time_point now_{std::chrono::hours{1}};
        std::ostringstream out_;
        size_t taken_ = 0;
        size_t columns_ = 0;
        std::unique_ptr<TrainingProgress> progress_;
    };

    TEST(TrainingIterationTest, NextIterationStartsAtOneAndDoesNotOverflow) {
        EXPECT_EQ(lfs::training::next_training_iteration(-5), 1);
        EXPECT_EQ(lfs::training::next_training_iteration(0), 1);
        EXPECT_EQ(lfs::training::next_training_iteration(299), 300);
        constexpr int last = std::numeric_limits<int>::max();
        EXPECT_EQ(lfs::training::next_training_iteration(last), int64_t{last} + 1);
    }

    TEST_F(TrainingProgressTest, FirstUpdateRendersAtOnceWithUnknownLossAndEta) {
        start(30000, true);
        EXPECT_EQ(take(), "");
        progress_->update(1, 0.0f, 54275);
        const auto line = shown().front();
        EXPECT_TRUE(line.starts_with("Training ["));
        EXPECT_TRUE(line.ends_with("0.0% [00:00<--:--] 1/30000 | -- it/s | Loss: -- | Splats: 54275")) << line;
        EXPECT_EQ(shown().size(), 1u);
    }

    TEST_F(TrainingProgressTest, SlowRunRendersEveryIteration) {
        start(30000, true);
        progress_->update(1, 0.0f, 1000);
        for (int iteration = 2; iteration <= 36; ++iteration) {
            take();
            now_ += milliseconds(1650);
            progress_->update(iteration, 0.0412f, 1000 + iteration);
            const auto written = take();
            EXPECT_NE(written.find(" " + std::to_string(iteration) + "/30000 | 0.61 it/s | Loss: 0.0412 | Splats: " +
                                   std::to_string(1000 + iteration)),
                      std::string::npos)
                << written;
        }
        // 35 iterations took 57.75 s, and 29964 more take 49440 s.
        const auto line = shown().back();
        EXPECT_NE(line.find("0.1% [00:57<13:44:00] 36/30000"), std::string::npos) << line;
        EXPECT_EQ(shown().size(), 1u);
    }

    TEST_F(TrainingProgressTest, FastRunRendersFourTimesASecond) {
        start(30000, true);
        int renders = 0;
        for (int iteration = 1; iteration <= 10001; ++iteration) {
            progress_->update(iteration, 0.05f, 1000);
            renders += !take().empty();
            now_ += milliseconds(1);
        }
        EXPECT_EQ(renders, 41);
        EXPECT_NE(shown().back().find("10001/30000 | 1000 it/s"), std::string::npos) << shown().back();
    }

    TEST_F(TrainingProgressTest, PhaseChangeAndFinalIterationSkipTheThrottle) {
        start(1000, true);
        progress_->update(998, 0.05f, 1000);
        take();
        now_ += milliseconds(1);
        progress_->update(998, 0.05f, 1000);
        EXPECT_EQ(take(), "");
        progress_->update(999, 0.05f, 1000, Phase::Sparse);
        EXPECT_NE(take().find("999/1000"), std::string::npos);
        now_ += milliseconds(1);
        progress_->update(1000, 0.05f, 1000, Phase::Sparse);
        EXPECT_NE(take().find("100.0% [00:00<00:00] 1000/1000"), std::string::npos);
        // The drained loss of the last iteration is no reason to draw it again.
        progress_->update(1000, 0.04f, 1000, Phase::Sparse);
        EXPECT_EQ(take(), "");
    }

    TEST_F(TrainingProgressTest, FirstPercentAdvances) {
        start(30000, true);
        for (int iteration = 1; iteration <= 299; ++iteration) {
            progress_->update(iteration, 0.05f, 1000);
            now_ += milliseconds(300);
        }
        const auto line = shown().back();
        EXPECT_NE(line.find("0.9% [01:29<2:28:30] 299/30000 | 3.33 it/s"), std::string::npos) << line;
    }

    TEST_F(TrainingProgressTest, BarFillFollowsTheIteration) {
        start(200, true);
        progress_->update(50, 0.05f, 1000);
        const auto filled = [&] { return filled_cells(shown().front()); };
        EXPECT_EQ(filled(), 10u);
        now_ += seconds(1);
        progress_->update(150, 0.05f, 1000);
        EXPECT_EQ(filled(), 30u);
        progress_->complete();
        EXPECT_EQ(filled(), 40u);
    }

    TEST_F(TrainingProgressTest, CheckpointResumeCountsOnlyThisSession) {
        start(30000, false);
        progress_->update(15001, 0.0f, 1000);
        now_ += seconds(10);
        progress_->update(15101, 0.05f, 1000);
        // 10 it/s, 14899 left.
        EXPECT_NE(take().find("50.3% [00:10<24:49] 15101/30000 | 10.0 it/s"), std::string::npos) << out_.str();
        now_ += seconds(1490);
        progress_->print_final_summary(1000, 30000);
        EXPECT_NE(take().find("completed in 1500.000s (avg 10.0 iter/s)"), std::string::npos) << out_.str();
    }

    TEST_F(TrainingProgressTest, SetupBeforeTheFirstIterationDoesNotCountAsSpeed) {
        start(30000, true);
        progress_->update(1, 0.0f, 1000);
        now_ += seconds(60);
        progress_->update(1, 0.0f, 1000);
        now_ += seconds(2);
        progress_->update(2, 0.05f, 1000);
        EXPECT_NE(shown().back().find("[01:02<16:39:56] 2/30000 | 0.50 it/s"), std::string::npos) << shown().back();
    }

    TEST_F(TrainingProgressTest, RateFollowsASlowdown) {
        start(30000, true);
        int iteration = 1;
        for (; iteration <= 1000; ++iteration) {
            progress_->update(iteration, 0.05f, 1000);
            now_ += milliseconds(10);
        }
        for (; iteration <= 1100; ++iteration) {
            progress_->update(iteration, 0.05f, 1000);
            now_ += seconds(1);
        }
        EXPECT_NE(shown().back().find("| 1.00 it/s |"), std::string::npos) << shown().back();
    }

    TEST_F(TrainingProgressTest, PauseFreezesTheClockAndKeepsTheRunOpen) {
        start(100, true);
        progress_->update(1, 0.05f, 1000);
        now_ += seconds(9);
        progress_->update(10, 0.05f, 1000);
        progress_->pause();
        progress_->pause();
        ASSERT_EQ(shown().size(), 2u);
        EXPECT_NE(shown()[0].find("[00:09<01:30] 10/100 | 1.00 it/s"), std::string::npos) << shown()[0];
        EXPECT_EQ(shown()[1], "");

        now_ += std::chrono::hours(1);
        take();
        progress_->update(10, 0.05f, 1000);
        EXPECT_EQ(take(), "");
        progress_->resume(11, 0.05f, 1000);
        now_ += seconds(1);
        progress_->update(12, 0.05f, 1000);
        ASSERT_EQ(shown().size(), 2u);
        EXPECT_NE(shown()[1].find("[00:10<"), std::string::npos) << shown()[1];
        EXPECT_NE(shown()[1].find(" 12/100"), std::string::npos) << shown()[1];

        now_ += seconds(90);
        progress_->print_final_summary(1000, 100);
        const auto lines = shown();
        ASSERT_EQ(lines.size(), 5u);
        EXPECT_NE(lines[1].find("100.0% [01:40] 100/100"), std::string::npos) << lines[1];
        EXPECT_NE(lines[2].find("completed in 100.000s (avg 1.0 iter/s)"), std::string::npos) << lines[2];
    }

    TEST_F(TrainingProgressTest, PauseBeforeTheFirstUpdatePrintsNothing) {
        start(100, true);
        progress_->pause();
        EXPECT_EQ(take(), "");
        now_ += seconds(5);
        progress_->resume(1, 0.05f, 1000);
        EXPECT_NE(shown().back().find("[00:00<--:--] 1/100"), std::string::npos) << shown().back();
    }

    TEST_F(TrainingProgressTest, StopWhilePausedExcludesThePause) {
        start(100, true);
        progress_->update(1, 0.05f, 1000);
        now_ += seconds(9);
        progress_->update(10, 0.05f, 1000);
        progress_->pause();
        now_ += std::chrono::hours(1);
        progress_->complete(true);
        const auto lines = shown();
        ASSERT_EQ(lines.size(), 3u);
        EXPECT_TRUE(lines[1].ends_with("10.0% [00:09] Stopped by user at 10/100")) << lines[1];
        EXPECT_EQ(lines[2], "");
    }

    TEST_F(TrainingProgressTest, CompletionWhilePausedExcludesThePause) {
        start(10, false);
        progress_->update(1, 0.05f, 1000);
        now_ += seconds(10);
        progress_->update(10, 0.05f, 1000);
        progress_->pause();
        now_ += std::chrono::hours(1);
        progress_->print_final_summary(1000);
        EXPECT_NE(out_.str().find("completed in 10.000s (avg 1.0 iter/s)"), std::string::npos) << out_.str();
    }

    TEST_F(TrainingProgressTest, UserStopPrintsOnce) {
        for (const bool interactive : {true, false}) {
            for (const bool updated : {true, false}) {
                SCOPED_TRACE(testing::Message() << "interactive " << interactive << ", updated " << updated);
                start(30000, interactive);
                if (updated)
                    progress_->update(36, 0.05f, 1000);
                progress_->complete(true, 36);
                progress_->complete(true, 36);
                progress_->update(37, 0.05f, 1000);
                progress_->print_final_summary(1000, 36, true);
                progress_->print_final_summary(1000, 36, true);
                progress_.reset();
                EXPECT_EQ(count_of(out_.str(), "Stopped by user at 36/30000"), 1u);
                const auto lines = shown();
                // Stop line, two summary lines, the cursor's empty line, and the update a log keeps.
                ASSERT_EQ(lines.size(), updated && !interactive ? 5u : 4u);
                EXPECT_EQ(lines[lines.size() - 3], "Training stopped by user at iteration 36 (checkpoint saved)");
                EXPECT_EQ(lines[lines.size() - 2], "* Final splats: 1000");
                EXPECT_EQ(lines.back(), "");
            }
        }
    }

    TEST_F(TrainingProgressTest, UserStopWithoutAnIterationUsesTheNewestOne) {
        start(30000, false);
        progress_->update(12, 0.05f, 1000);
        progress_->complete(true);
        EXPECT_NE(out_.str().find("Stopped by user at 12/30000"), std::string::npos) << out_.str();

        start(30000, false);
        progress_->complete(true, 0);
        EXPECT_NE(out_.str().find("Stopped by user at 0/30000"), std::string::npos) << out_.str();
    }

    TEST_F(TrainingProgressTest, DestructionWithoutCompletionDoesNotClaimIt) {
        start(100, true);
        progress_.reset();
        EXPECT_EQ(take(), "");

        start(100, true);
        progress_->update(5, 0.05f, 1000);
        progress_.reset();
        ASSERT_EQ(shown().size(), 2u);
        EXPECT_EQ(out_.str().find("100.0%"), std::string::npos);
    }

    TEST_F(TrainingProgressTest, LogOutputIsPlainLinesEveryTwoSeconds) {
        start(1000, false);
        for (int iteration = 1; iteration <= 1000; ++iteration) {
            progress_->update(iteration, 0.05f, 1000);
            now_ += milliseconds(10);
        }
        progress_->print_final_summary(1000, 1000);
        const auto text = out_.str();
        EXPECT_EQ(text.find('\r'), std::string::npos);
        EXPECT_EQ(text.find('\033'), std::string::npos);
        EXPECT_EQ(text.find("\n\n"), std::string::npos);
        EXPECT_TRUE(text.ends_with('\n'));
        // Iterations 1, 201, 401, 601, 801 and 1000, then the summary.
        EXPECT_EQ(count_of(text, "\n"), 8u) << text;
        EXPECT_EQ(count_of(text, " 1000/1000 "), 1u) << text;
    }

    TEST_F(TrainingProgressTest, LogOutputSkipsRefinementFlickerButKeepsPhaseChanges) {
        start(30000, false);
        progress_->update(1, 0.05f, 1000);
        progress_->update(100, 0.05f, 1000, Phase::Refine);
        progress_->update(101, 0.05f, 1000);
        EXPECT_EQ(count_of(take(), "\n"), 1u);
        progress_->update(102, 0.05f, 1000, Phase::Sparse);
        progress_->update(103, 0.05f, 1000, Phase::Score);
        EXPECT_EQ(count_of(take(), "\n"), 2u);
    }

    TEST_F(TrainingProgressTest, LogOutputDoesNotRepeatAnUnchangedLine) {
        start(30000, false);
        progress_->update(7, 0.05f, 1000);
        take();
        now_ += seconds(10);
        progress_->update(7, 0.05f, 1000);
        EXPECT_EQ(take(), "");
    }

    TEST_F(TrainingProgressTest, LateLossReadbackDoesNotMoveBackwards) {
        start(30000, true);
        progress_->update(20, 0.0f, 1000);
        now_ += seconds(1);
        progress_->update(10, 0.0321f, 2000, Phase::Refine);
        const auto line = shown().back();
        EXPECT_NE(line.find(" 20/30000 "), std::string::npos) << line;
        EXPECT_TRUE(line.ends_with("Loss: 0.0321 | Splats: 2000")) << line;
    }

    TEST_F(TrainingProgressTest, LossIsUnknownUntilReadBackAndWhenNotFinite) {
        start(30000, true);
        const auto show = [&](const float loss) {
            now_ += seconds(1);
            progress_->update(1, loss, 1000);
            return shown().back();
        };
        EXPECT_NE(show(0.0f).find("Loss: -- "), std::string::npos);
        EXPECT_NE(show(0.0412f).find("Loss: 0.0412 "), std::string::npos);
        EXPECT_NE(show(0.0f).find("Loss: 0.0000 "), std::string::npos);
        EXPECT_NE(show(kNaN).find("Loss: -- "), std::string::npos);
    }

    TEST_F(TrainingProgressTest, EveryPhaseHasItsLabel) {
        const std::pair<Phase, std::string> labels[] = {
            {Phase::Train, ""},
            {Phase::Refine, " (+)"},
            {Phase::Controller, " Ctrl"},
            {Phase::Sparse, " (-)"},
            {Phase::Score, " POP"},
            {Phase::Recover, " Recover"}};
        for (const auto& [phase, label] : labels) {
            start(100, false);
            progress_->update(1, 0.05f, 1000, phase);
            EXPECT_TRUE(out_.str().ends_with("Splats: 1000" + label + "\n")) << out_.str();
        }
    }

    TEST_F(TrainingProgressTest, LineNeverWraps) {
        for (int columns = 1; columns <= 200; ++columns) {
            SCOPED_TRACE(columns);
            start(30000, true, columns);
            progress_->update(1, 0.0f, 1000);
            now_ += seconds(4000);
            progress_->update(2345, 0.0412f, 12'345'678, Phase::Recover);
            if (columns <= 3) {
                // Not even "[] " fits beside the free last column.
                progress_->pause();
                progress_->resume(2346, 0.0412f, 12'345'678);
                progress_->complete();
                EXPECT_EQ(out_.str(), "");
                continue;
            }
            const auto lines = shown();
            ASSERT_EQ(lines.size(), 1u);
            const auto widths = drawn_widths(out_.str());
            EXPECT_EQ(widths.size(), 2u);
            for (const size_t width : widths)
                EXPECT_LE(width, static_cast<size_t>(columns - 1));
            if (columns >= 80) {
                EXPECT_NE(lines[0].find("2345/30000"), std::string::npos) << lines[0];
                EXPECT_NE(lines[0].find("0.0412"), std::string::npos) << lines[0];
                EXPECT_NE(lines[0].find("Recover"), std::string::npos) << lines[0];
            }
        }
    }

    TEST_F(TrainingProgressTest, ShorterLineLeavesNoRemains) {
        start(30000, true);
        progress_->update(1, 0.05f, 12'345'678, Phase::Recover);
        progress_->complete(true, 1);
        EXPECT_TRUE(shown().front().ends_with("Stopped by user at 1/30000")) << shown().front();
    }

    TEST_F(TrainingProgressTest, BlankingAWiderLineStaysInsideTheTerminal) {
        for (int columns = 4; columns <= 200; ++columns) {
            SCOPED_TRACE(columns);
            start(30000, true, columns);
            progress_->update(1, 0.05f, 12'345'678, Phase::Recover);
            progress_->complete(true, 1);
            for (const size_t width : drawn_widths(out_.str()))
                EXPECT_LE(width, static_cast<size_t>(columns - 1));
        }
    }

#ifndef _WIN32
    TEST_F(TrainingProgressTest, ShrunkTerminalIsNotOverrun) {
        std::string received;
        {
            PseudoTerminal terminal(STDOUT_FILENO, 160);
            if (!terminal.ready())
                GTEST_SKIP() << "no pseudo terminal";
            TrainingProgress progress(30000, TrainingProgress::Options{.stream = nullptr,
                                                                       .interactive = {},
                                                                       .terminal_width = 0,
                                                                       .min_update_interval = milliseconds(0),
                                                                       .now = [this] { return now_; }});
            progress.update(1, 0.05f, 12'345'678, Phase::Recover);
            terminal.resize(60);
            progress.update(2, 0.05f, 12'345'678, Phase::Recover);
            terminal.resize(30);
            progress.update(3, 0.05f, 12'345'678, Phase::Recover);
            received = terminal.finish();
        }
        const auto widths = drawn_widths(received);
        ASSERT_EQ(widths.size(), 3u) << received;
        EXPECT_GT(widths[0], 100u);
        EXPECT_LE(widths[0], 159u);
        EXPECT_LE(widths[1], 59u);
        EXPECT_LE(widths[2], 29u);
    }

    TEST_F(TrainingProgressTest, TerminalTooNarrowForABarIsLeftAlone) {
        std::string received;
        {
            PseudoTerminal terminal(STDOUT_FILENO, 80);
            if (!terminal.ready())
                GTEST_SKIP() << "no pseudo terminal";
            TrainingProgress progress(30000, TrainingProgress::Options{.stream = nullptr,
                                                                       .interactive = {},
                                                                       .terminal_width = 0,
                                                                       .min_update_interval = milliseconds(0),
                                                                       .now = [this] { return now_; }});
            int iteration = 0;
            for (const unsigned short columns : std::initializer_list<unsigned short>{80, 3, 2, 1, 80, 2}) {
                terminal.resize(columns);
                progress.update(++iteration, 0.05f, 1000);
            }
            progress.complete();
            received = terminal.finish();
        }
        // Drawn at 80 columns only. The open line is still ended, once.
        const auto widths = drawn_widths(received);
        ASSERT_EQ(widths.size(), 2u) << received;
        EXPECT_LE(widths[0], 79u);
        EXPECT_LE(widths[1], 79u);
        EXPECT_NE(received.find(" 1/30000"), std::string::npos) << received;
        EXPECT_NE(received.find(" 5/30000"), std::string::npos) << received;
        EXPECT_EQ(count_of(received, "\n"), 1u) << received;
        EXPECT_TRUE(received.ends_with('\n'));
    }

    TEST_F(TrainingProgressTest, OtherStreamsIgnoreTheTerminalOnStderr) {
        {
            PseudoTerminal terminal(STDERR_FILENO, 30);
            if (!terminal.ready())
                GTEST_SKIP() << "no pseudo terminal";
            start(30000, true, 0);
            progress_->update(1, 0.05f, 1000);
        }
        const auto widths = drawn_widths(out_.str());
        ASSERT_EQ(widths.size(), 1u);
        // Too wide for 30 columns, fits the default 80.
        EXPECT_GT(widths[0], 29u);
        EXPECT_LE(widths[0], 79u);
    }
#endif

    TEST_F(TrainingProgressTest, ColorIsResetAfterEveryRender) {
        start(30000, true);
        for (int iteration = 1; iteration <= 5; ++iteration) {
            progress_->update(iteration, 0.05f, 1000);
            now_ += seconds(1);
            const auto written = take();
            EXPECT_TRUE(written.ends_with('\r'));
#ifndef _WIN32
            EXPECT_TRUE(written.ends_with("\033[00m\r"));
#endif
        }
    }

    TEST_F(TrainingProgressTest, LocaleSurvivesRendering) {
        const std::string before = std::setlocale(LC_ALL, nullptr);
        start(30000, true);
        progress_->update(1, 0.05f, 1000);
        progress_->complete();
        EXPECT_EQ(std::setlocale(LC_ALL, nullptr), before);
    }

#ifndef _WIN32
    TEST_F(TrainingProgressTest, BlockGlyphsNeedAUtf8Environment) {
        const auto draw = [&](const std::string& name) {
            const LocaleEnvironment environment(name);
            start(200, true);
            progress_->update(50, 0.05f, 1000);
            EXPECT_EQ(filled_cells(shown().front()), 10u) << shown().front();
            return shown().front();
        };
        for (const char* name : {"C", "POSIX", "no_SUCH.locale"}) {
            SCOPED_TRACE(name);
            const auto line = draw(name);
            EXPECT_TRUE(std::ranges::all_of(line, [](const char c) { return c >= ' ' && c <= '~'; })) << line;
        }

        const auto utf8 = find_locale({"C.UTF-8", "en_US.UTF-8", "de_DE.UTF-8"}, CODESET, "UTF-8");
        if (utf8.empty())
            GTEST_SKIP() << "no UTF-8 locale";
        const auto line = draw(utf8);
        EXPECT_EQ(count_of(line, "█"), 10u) << line;
        EXPECT_EQ(count_of(line, "▌"), 1u) << line;
        EXPECT_EQ(count_of(line, "░"), 29u) << line;
    }
#endif

    TEST_F(TrainingProgressTest, RedrawsDoNotDisturbNumberParsingInOtherThreads) {
#ifndef _WIN32
        // An environment with a decimal comma. Switching the process to it breaks "0.5".
        const auto comma = find_locale({"de_DE.UTF-8", "fr_FR.UTF-8", "es_ES.UTF-8", "it_IT.UTF-8", "ru_RU.UTF-8"},
                                       RADIXCHAR, ",");
        if (comma.empty())
            GTEST_SKIP() << "no locale with a decimal comma";
        const LocaleEnvironment environment(comma);
#endif
        std::atomic<bool> stop{false};
        std::atomic<int> parsed{0};
        std::atomic<int> wrong{0};
        std::thread parser([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                if (std::strtod("0.5", nullptr) != 0.5)
                    wrong.fetch_add(1, std::memory_order_relaxed);
                parsed.fetch_add(1, std::memory_order_relaxed);
            }
        });
        while (parsed.load(std::memory_order_relaxed) == 0)
            std::this_thread::yield();
        const int parsed_before = parsed.load(std::memory_order_relaxed);
        for (int run = 0; run < 20; ++run) {
            start(30000, true);
            for (int iteration = 1; iteration <= 50; ++iteration) {
                progress_->update(iteration, 0.05f, 1000);
                now_ += seconds(1);
            }
        }
        const int parsed_during = parsed.load(std::memory_order_relaxed) - parsed_before;
        stop = true;
        parser.join();
        EXPECT_GT(parsed_during, 0);
        EXPECT_EQ(wrong.load(), 0);
    }

    TEST(IndicatorsTextTest, DisplayWidthDoesNotDependOnTheLocale) {
#ifndef _WIN32
        const LocaleEnvironment environment("C");
#endif
        EXPECT_EQ(unicode::display_width(std::string()), 0);
        EXPECT_EQ(unicode::display_width(std::string("Training ")), 9);
        for (const char* glyph : {"█", "▌", "░", "é", "€"})
            EXPECT_EQ(unicode::display_width(std::string(glyph)), 1) << glyph;
        EXPECT_EQ(unicode::display_width(std::string("漢字")), 4);
        // A combining accent takes no column of its own.
        EXPECT_EQ(unicode::display_width(std::string("e\xCC\x81")), 1);
        EXPECT_EQ(unicode::display_width(std::string("\xF0\x9F\x98\x80")), 1);
        EXPECT_EQ(unicode::display_width(std::string("\xFF\xE2\x96")), 3);
        EXPECT_EQ(unicode::display_width(std::string("a\r")), -1);
    }

    TEST(IndicatorsTextTest, Utf8DecodingReplacesWhatIsNotWellFormed) {
        const auto decode = [](const std::string& text) {
            std::vector<uint32_t> codes;
            for (const wchar_t c : unicode::details::utf8_decode(text))
                codes.push_back(static_cast<uint32_t>(c));
            return codes;
        };
        using Codes = std::vector<uint32_t>;
        constexpr uint32_t bad = 0xFFFD;
        constexpr bool wide = sizeof(wchar_t) > 2;

        // The first and last character of each length, and the neighbors of the surrogates.
        EXPECT_EQ(decode("\x01\x7F"), (Codes{0x01, 0x7F}));
        EXPECT_EQ(decode("\xC2\x80\xDF\xBF"), (Codes{0x80, 0x7FF}));
        EXPECT_EQ(decode("\xE0\xA0\x80\xEF\xBF\xBF"), (Codes{0x800, 0xFFFF}));
        EXPECT_EQ(decode("\xED\x9F\xBF\xEE\x80\x80"), (Codes{0xD7FF, 0xE000}));
        EXPECT_EQ(decode("\xF0\x90\x80\x80\xF4\x8F\xBF\xBF"),
                  (wide ? Codes{0x10000, 0x10FFFF} : Codes{bad, bad}));

        // Overlong forms, surrogates, and numbers past the last character.
        EXPECT_EQ(decode("\xC0\x80"), Codes(2, bad));
        EXPECT_EQ(decode("\xC1\xBF"), Codes(2, bad));
        EXPECT_EQ(decode("\xE0\x9F\xBF"), Codes(3, bad));
        EXPECT_EQ(decode("\xF0\x8F\xBF\xBF"), Codes(4, bad));
        EXPECT_EQ(decode("\xED\xA0\x80"), Codes(3, bad));
        EXPECT_EQ(decode("\xED\xBF\xBF"), Codes(3, bad));
        EXPECT_EQ(decode("\xF4\x90\x80\x80"), Codes(4, bad));
        EXPECT_EQ(decode("\xF8\x88\x80\x80\x80"), Codes(5, bad));

        // Stray and missing continuation bytes. What follows them is kept.
        EXPECT_EQ(decode("\x80\xBF\xFE\xFF"), Codes(4, bad));
        EXPECT_EQ(decode("\xC3"), Codes(1, bad));
        EXPECT_EQ(decode("\xE2\x96"), Codes(2, bad));
        EXPECT_EQ(decode("\xF0\x9F\x98"), Codes(3, bad));
        EXPECT_EQ(decode("\xE2(\xC3\xA9"), (Codes{bad, '(', 0xE9}));
        EXPECT_EQ(decode("\xE2\x96\xE2\x96\x88"), (Codes{bad, bad, 0x2588}));
    }

    TEST_F(TrainingProgressTest, DegenerateTotalsComplete) {
        for (const int total : {-1, 0, 1}) {
            for (const bool interactive : {true, false}) {
                SCOPED_TRACE(testing::Message() << "total " << total << ", interactive " << interactive);
                start(total, interactive);
                progress_->update(1, 0.05f, 1000);
                progress_->print_final_summary(1000);
                EXPECT_NE(out_.str().find("100.0%"), std::string::npos) << out_.str();
                EXPECT_NE(out_.str().find("Final splats: 1000"), std::string::npos);
            }
        }
    }

    TEST_F(TrainingProgressTest, EmptyRunFillsTheBarUnlessStopped) {
        start(0, true);
        progress_->complete(false);
        auto line = shown().front();
        EXPECT_NE(line.find("100.0% "), std::string::npos) << line;
        EXPECT_EQ(filled_cells(line), 40u) << line;

        start(0, true);
        progress_->complete(true);
        line = shown().front();
        EXPECT_NE(line.find(" 0.0% "), std::string::npos) << line;
        EXPECT_EQ(filled_cells(line), 0u) << line;
    }

    TEST_F(TrainingProgressTest, NegativeInputsCountAsZero) {
        progress_ = std::make_unique<TrainingProgress>(
            100, TrainingProgress::Options{.stream = &out_,
                                           .interactive = false,
                                           .terminal_width = 0,
                                           .min_update_interval = milliseconds(-5),
                                           .now = [this] { return now_; }});
        progress_->update(-5, 0.05f, -7);
        const auto first = take();
        EXPECT_NE(first.find(" 0.0% [00:00<--:--] 0/100 "), std::string::npos) << first;
        EXPECT_TRUE(first.ends_with("Splats: 0\n")) << first;
        // No throttling, even though no time has passed.
        progress_->update(1, 0.05f, 1000);
        EXPECT_NE(take().find(" 1/100 "), std::string::npos) << out_.str();
    }

    TEST_F(TrainingProgressTest, LargestIterationCountDoesNotOverflow) {
        constexpr int last = std::numeric_limits<int>::max();
        start(last, false);
        progress_->update(0, 0.05f, 1000);
        now_ += seconds(1);
        progress_->print_final_summary(1000, last);
        EXPECT_NE(out_.str().find("(avg 2147483648.0 iter/s)"), std::string::npos) << out_.str();
    }

    TEST(TrainingProgressStdoutTest, UpdateFrequencyDoesNotGateRendering) {
        for (const int frequency : {100, 1, 0, -5}) {
            SCOPED_TRACE(frequency);
            testing::internal::CaptureStdout();
            {
                TrainingProgress progress(30000, frequency);
                progress.update(1, 0.05f, 1000);
            }
            EXPECT_NE(testing::internal::GetCapturedStdout().find("1/30000"), std::string::npos);
        }
    }
} // namespace
