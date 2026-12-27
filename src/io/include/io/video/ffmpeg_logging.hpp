/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace lfs::io::video {

    enum class FfmpegLogRoute : uint8_t {
        Drop,
        Trace,
        Debug,
        Warn,
        Error,
    };

    // Installs a thread-safe FFmpeg av_log callback once per process so libav*
    // output routes cleanly through LichtFeld's logger instead of raw stderr.
    void install_ffmpeg_log_callback() noexcept;

    // Normalizes transient hex pointer addresses (e.g. "0x7f9a4c001230" -> "0x...")
    // and trims surrounding whitespace to build a stable deduplication key.
    [[nodiscard]] std::string normalize_ffmpeg_log_dedup_key(std::string_view message);

    // Maps an FFmpeg AV_LOG_* level and message text to the LichtFeld logger route.
    [[nodiscard]] FfmpegLogRoute classify_ffmpeg_log(int av_level, std::string_view message) noexcept;

} // namespace lfs::io::video
