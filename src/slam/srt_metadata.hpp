/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam {

    struct DjiFlightSample {
        double time_s = 0.0;
        std::optional<double> distance_m;
        std::optional<double> relative_height_m;
        std::optional<double> horizontal_speed_mps;
        std::optional<double> vertical_speed_mps;
    };

    // Legacy DJI timed text. D is the reported distance, not accumulated path length.
    [[nodiscard]] std::optional<DjiFlightSample> parseDjiFlightSample(std::string_view body);

    struct SrtGpsSample {
        double time_s = 0.0; // Midpoint timestamp in seconds relative to video frame 0.
        double lat_deg = 0.0;
        double lon_deg = 0.0;
        double alt_m = 0.0; // Absolute altitude if available, otherwise relative AGL altitude.
        double relative_alt_m = 0.0;
        bool has_absolute_alt = false;
        bool has_relative_alt = false;
    };

    struct SrtMetadata {
        bool recognized = false;
        std::filesystem::path source_path;
        std::string format; // "potensic", "dji", "dji_legacy", "generic"
        std::vector<SrtGpsSample> gps;
    };

    // Finds a companion .srt/.SRT sidecar alongside a video file (case-insensitive stem match).
    [[nodiscard]] std::optional<std::filesystem::path> findCompanionSrtPath(
        const std::filesystem::path& video_path);

    // Parses drone SRT subtitle telemetry text into deduplicated, smoothly timestamped GPS fixes.
    [[nodiscard]] std::optional<SrtMetadata> readSrtMetadataFromText(
        std::string_view text,
        const std::filesystem::path& source_path = {});

    // Reads either a direct .srt path or the companion .srt sidecar next to a video file.
    [[nodiscard]] std::optional<SrtMetadata> readSrtMetadata(
        const std::filesystem::path& video_or_srt_path,
        std::stop_token stop = {});

} // namespace lfs::slam
