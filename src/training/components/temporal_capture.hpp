/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include <optional>

#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace lfs::training {
    [[nodiscard]] inline std::optional<std::filesystem::path>
    temporal_capture_manifest_in_directory(const std::filesystem::path& directory) {
        auto manifest = directory / "sequence.json";
        std::error_code error;
        if (!core::native_fs::is_regular_file(manifest, error))
            return std::nullopt;
        return manifest;
    }

    struct TemporalCaptureFrame {
        std::int64_t frame;
        double seconds;
        std::filesystem::path dataset;
    };

    // Exports identify the per-frame dataset directly. A capture plan instead
    // identifies the capture folder containing its dataset/ child.
    [[nodiscard]] inline std::expected<std::vector<TemporalCaptureFrame>, lfs::Error>
    parse_temporal_capture(const nlohmann::json& plan, const std::filesystem::path& plan_directory) {
        const auto invalid_capture = [](std::string message, const lfs::core::SourceSite site) {
            return std::unexpected(lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                                    .domain = lfs::ErrorDomain::Training,
                                                    .user_message = std::move(message),
                                                    .detection = site}));
        };
        try {
            const auto& frames = plan.at("frames");
            if (!frames.is_array() || frames.size() < 2)
                return invalid_capture("Temporal training requires at least two capture frames", LFS_SOURCE_SITE_CURRENT());

            const bool exported_sequence = frames.front().contains("dataset");
            std::vector<TemporalCaptureFrame> result;
            result.reserve(frames.size());
            for (const auto& frame : frames) {
                const auto& source_number = frame.at("frame");
                const auto& time = frame.at("seconds");
                if (!source_number.is_number_integer() || !time.is_number())
                    return invalid_capture("Capture frame or seconds has an invalid type", LFS_SOURCE_SITE_CURRENT());
                if (frame.contains("dataset") == frame.contains("capture") ||
                    frame.contains("dataset") != exported_sequence)
                    return invalid_capture("All frames must identify datasets in the same manifest layout", LFS_SOURCE_SITE_CURRENT());
                if (!exported_sequence) {
                    const auto& ordinal = frame.at("ordinal");
                    if (!ordinal.is_number_integer() || ordinal != result.size())
                        return invalid_capture("Capture ordinals must start at zero and be consecutive", LFS_SOURCE_SITE_CURRENT());
                }
                if (source_number.is_number_unsigned() &&
                    source_number.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                    return invalid_capture("Capture frame number exceeds the supported range", LFS_SOURCE_SITE_CURRENT());
                const auto number = source_number.get<std::int64_t>();
                const auto seconds = time.get<double>();
                if (!std::isfinite(seconds) || seconds < 0.0 ||
                    (!result.empty() && (number <= result.back().frame || seconds <= result.back().seconds)))
                    return invalid_capture("Capture frame numbers and times must be finite and strictly increasing", LFS_SOURCE_SITE_CURRENT());
                const auto& folder = frame.at(exported_sequence ? "dataset" : "capture").get_ref<const std::string&>();
                if (folder.empty())
                    return invalid_capture("Capture folder is empty", LFS_SOURCE_SITE_CURRENT());
                auto dataset = plan_directory / lfs::core::utf8_to_path(folder);
                if (!exported_sequence)
                    dataset /= "dataset";
                result.push_back({number, seconds, std::move(dataset)});
            }
            return result;
        } catch (const nlohmann::json::exception& e) {
            return invalid_capture(e.what(), LFS_SOURCE_SITE_CURRENT());
        }
    }
    // Resolve dataset references against the selected manifest location even
    // when file I/O uses a resolved path for provenance.
    [[nodiscard]] inline lfs::Result<std::vector<TemporalCaptureFrame>>
    read_temporal_capture(const std::filesystem::path& manifest_path,
                          const std::filesystem::path& dataset_base) {
        auto manifest = core::param::read_config_json(manifest_path);
        if (!manifest)
            return std::move(manifest).error();
        auto frames = parse_temporal_capture(*manifest, dataset_base);
        if (!frames)
            return std::move(frames).error();
        return std::move(*frames);
    }
} // namespace lfs::training
