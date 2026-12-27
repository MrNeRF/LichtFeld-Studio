/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/video/ffmpeg_logging.hpp"

#include "core/logger.hpp"

extern "C" {
#include <libavutil/log.h>
}

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdarg>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace lfs::io::video {
    namespace {

        constexpr size_t kMaxDedupEntries = 512;
        constexpr size_t kMaxPendingBytes = 4096;

        [[nodiscard]] bool contains_ascii_icase(std::string_view haystack, std::string_view needle) noexcept {
            if (needle.empty() || needle.size() > haystack.size())
                return false;
            const auto it = std::search(
                haystack.begin(), haystack.end(),
                needle.begin(), needle.end(),
                [](const char a, const char b) noexcept {
                    return std::tolower(static_cast<unsigned char>(a)) ==
                           std::tolower(static_cast<unsigned char>(b));
                });
            return it != haystack.end();
        }

        [[nodiscard]] std::string_view trim_ascii(std::string_view text) noexcept {
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())))
                text.remove_prefix(1);
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())))
                text.remove_suffix(1);
            return text;
        }

        [[nodiscard]] bool is_hex_digit(const char c) noexcept {
            return std::isxdigit(static_cast<unsigned char>(c)) != 0;
        }

        struct FfmpegLogState {
            std::mutex mutex;
            std::string pending_line;
            int pending_level = AV_LOG_INFO;
            int print_prefix = 1;
            std::unordered_map<std::string, size_t> seen_counts;
        };

        FfmpegLogState& log_state() {
            static FfmpegLogState state;
            return state;
        }

        void emit_completed_line(FfmpegLogState& state, const int av_level, std::string_view raw_line) {
            const std::string_view line = trim_ascii(raw_line);
            if (line.empty())
                return;

            auto& logger = lfs::core::Logger::get();
            if (!logger.is_ready())
                return;

            const FfmpegLogRoute route = classify_ffmpeg_log(av_level, line);
            switch (route) {
            case FfmpegLogRoute::Drop:
                return;
            case FfmpegLogRoute::Trace:
                LOG_TRACE("[ffmpeg] {}", line);
                return;
            case FfmpegLogRoute::Debug:
                LOG_DEBUG("[ffmpeg] {}", line);
                return;
            case FfmpegLogRoute::Warn:
            case FfmpegLogRoute::Error: {
                const std::string dedup_key =
                    std::string(route == FfmpegLogRoute::Error ? "E:" : "W:") +
                    normalize_ffmpeg_log_dedup_key(line);
                if (state.seen_counts.size() >= kMaxDedupEntries && !state.seen_counts.contains(dedup_key)) {
                    state.seen_counts.clear();
                }
                const size_t count = ++state.seen_counts[dedup_key];
                if (count == 1) {
                    if (route == FfmpegLogRoute::Error)
                        LOG_ERROR("[ffmpeg] {}", line);
                    else
                        LOG_WARN("[ffmpeg] {}", line);
                } else {
                    LOG_DEBUG("[ffmpeg] {} (repeat #{})", line, count);
                }
                return;
            }
            }
        }

        void flush_pending_locked(FfmpegLogState& state) {
            if (state.pending_line.empty())
                return;
            emit_completed_line(state, state.pending_level, state.pending_line);
            state.pending_line.clear();
            state.print_prefix = 1;
        }

        void handle_ffmpeg_av_log(void* ptr, int level, const char* fmt, va_list vl) {
            if (!fmt || level > AV_LOG_VERBOSE)
                return;

            auto& logger = lfs::core::Logger::get();
            if (!logger.is_ready())
                return;

            // Fast path: AV_LOG_INFO / AV_LOG_VERBOSE only route to Debug / Trace.
            if (level > AV_LOG_WARNING && !logger.is_enabled(lfs::core::LogLevel::Debug))
                return;
            if (level > AV_LOG_INFO && !logger.is_enabled(lfs::core::LogLevel::Trace))
                return;

            auto& state = log_state();
            std::lock_guard lock(state.mutex);

            if (!state.pending_line.empty() && state.pending_level != level)
                flush_pending_locked(state);

            state.pending_level = level;

            std::array<char, 2048> buffer{};
            const int written = av_log_format_line2(
                ptr, level, fmt, vl, buffer.data(), static_cast<int>(buffer.size()), &state.print_prefix);
            if (written <= 0)
                return;

            const size_t len = std::min<size_t>(static_cast<size_t>(written), buffer.size() - 1);
            state.pending_line.append(buffer.data(), len);

            size_t newline_pos = state.pending_line.find('\n');
            while (newline_pos != std::string::npos) {
                emit_completed_line(
                    state, state.pending_level, std::string_view(state.pending_line).substr(0, newline_pos));
                state.pending_line.erase(0, newline_pos + 1);
                newline_pos = state.pending_line.find('\n');
            }

            if (state.pending_line.size() >= kMaxPendingBytes)
                flush_pending_locked(state);
        }

    } // namespace

    extern "C" void lfs_ffmpeg_av_log_callback(void* ptr, int level, const char* fmt, va_list vl) {
        handle_ffmpeg_av_log(ptr, level, fmt, vl);
    }

    void install_ffmpeg_log_callback() noexcept {
        static std::once_flag once;
        std::call_once(once, []() {
            av_log_set_callback(&lfs_ffmpeg_av_log_callback);
        });
    }

    std::string normalize_ffmpeg_log_dedup_key(std::string_view message) {
        const std::string_view trimmed = trim_ascii(message);
        std::string out;
        out.reserve(trimmed.size());
        for (size_t i = 0; i < trimmed.size();) {
            if (i + 5 < trimmed.size() && trimmed[i] == '0' && (trimmed[i + 1] == 'x' || trimmed[i + 1] == 'X') &&
                is_hex_digit(trimmed[i + 2])) {
                size_t j = i + 2;
                while (j < trimmed.size() && is_hex_digit(trimmed[j]))
                    ++j;
                if (j - (i + 2) >= 4) {
                    out += "0x...";
                    i = j;
                    continue;
                }
            }
            out.push_back(trimmed[i]);
            ++i;
        }
        return out;
    }

    FfmpegLogRoute classify_ffmpeg_log(const int av_level, const std::string_view message) noexcept {
        if (av_level <= AV_LOG_ERROR)
            return FfmpegLogRoute::Error;

        if (av_level <= AV_LOG_WARNING) {
            static constexpr std::array<std::string_view, 6> kTraceWarnings = {
                "Using current CUDA context",
                "timescale not set",
                "not enough frames to estimate rate",
                "Consider increasing the value for the 'analyzeduration'",
                "deprecated pixel format used",
                "All samples in data stream",
            };
            for (const auto pattern : kTraceWarnings) {
                if (contains_ascii_icase(message, pattern))
                    return FfmpegLogRoute::Trace;
            }

            static constexpr std::array<std::string_view, 8> kDebugWarnings = {
                "Could not find codec parameters for stream",
                "Unsupported codec with id",
                "Estimating duration from bitrate",
                "Unknown cover type",
                "Non-monotonous DTS",
                "Could not find tag for codec",
                "unspecified pixel format",
                "edit list",
            };
            for (const auto pattern : kDebugWarnings) {
                if (contains_ascii_icase(message, pattern))
                    return FfmpegLogRoute::Debug;
            }
            return FfmpegLogRoute::Warn;
        }

        if (av_level <= AV_LOG_INFO) {
            if (contains_ascii_icase(message, "Using current CUDA context"))
                return FfmpegLogRoute::Trace;
            return FfmpegLogRoute::Debug;
        }

        if (av_level <= AV_LOG_VERBOSE)
            return FfmpegLogRoute::Trace;

        return FfmpegLogRoute::Drop;
    }

} // namespace lfs::io::video
