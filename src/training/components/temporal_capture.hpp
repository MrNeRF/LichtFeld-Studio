/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include <optional>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace lfs::training {
    inline constexpr auto COLMAP_CAPTURE_TIMESTAMPS = "frame_timestamps.json";

    [[nodiscard]] inline bool is_synchronized_colmap_capture_manifest(const std::filesystem::path& path) {
        std::error_code ec;
        return path.filename() == COLMAP_CAPTURE_TIMESTAMPS &&
               core::native_fs::is_regular_file(path, ec) &&
               core::native_fs::is_directory(path.parent_path() / "sparse", ec);
    }

    [[nodiscard]] inline std::optional<std::filesystem::path>
    temporal_capture_manifest_in_directory(const std::filesystem::path& directory) {
        auto manifest = directory / "sequence.json";
        std::error_code error;
        if (core::native_fs::is_regular_file(manifest, error))
            return manifest;
        const auto timing = directory / COLMAP_CAPTURE_TIMESTAMPS;
        if (is_synchronized_colmap_capture_manifest(timing))
            return timing;
        return std::nullopt;
    }

    struct SynchronizedColmapCapture {
        std::vector<std::string> cameras;
        std::size_t frame_count = 0;
    };

    struct TemporalCaptureFrame {
        std::int64_t frame;
        double seconds;
        std::filesystem::path dataset;
        std::shared_ptr<const SynchronizedColmapCapture> colmap;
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
                result.push_back({number, seconds, std::move(dataset), {}});
            }
            return result;
        } catch (const nlohmann::json::exception& e) {
            return invalid_capture(e.what(), LFS_SOURCE_SITE_CURRENT());
        }
    }
    [[nodiscard]] inline lfs::Result<std::vector<TemporalCaptureFrame>>
    parse_synchronized_colmap_capture(const nlohmann::json& timing, const std::filesystem::path& root) {
        const auto invalid = [](std::string message) {
            return lfs::make_error({.code = lfs::ErrorCode::InvalidArgument,
                                    .domain = lfs::ErrorDomain::Training,
                                    .user_message = std::move(message),
                                    .detection = LFS_SOURCE_SITE_CURRENT()});
        };
        const auto nanoseconds = [](const nlohmann::json& value) -> std::int64_t {
            if (!value.is_number_integer() ||
                (value.is_number_unsigned() && value.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
                return -1;
            return value.get<std::int64_t>();
        };
        try {
            const auto origin = nanoseconds(timing.at("logical_origin_timestamp_ns"));
            const auto& cameras = timing.at("cameras");
            if (origin < 0 || !cameras.is_object() || cameras.size() < 2)
                return invalid("Synchronized COLMAP requires a nonnegative time origin and at least two cameras");

            auto capture = std::make_shared<SynchronizedColmapCapture>();
            capture->cameras.reserve(cameras.size());
            const nlohmann::json* reference = nullptr;
            for (const auto& [name, camera] : cameras.items()) {
                if (name.empty() || name == "." || name == ".." ||
                    name.find_first_of("/\\:") != std::string::npos || name.find('\0') != std::string::npos)
                    return invalid("Invalid camera folder in synchronized COLMAP timestamps");
                const auto& samples = camera.at("timestamp_ns");
                if (!samples.is_array() || samples.size() < 2)
                    return invalid(std::format("COLMAP camera '{}' requires at least two timestamps", name));
                if (reference) {
                    const auto same_stamp = [&](const auto& a, const auto& b) {
                        return nanoseconds(a) >= origin && nanoseconds(a) == nanoseconds(b);
                    };
                    if (!std::ranges::equal(samples, *reference, same_stamp))
                        return invalid(std::format("COLMAP camera '{}' does not share the synchronized timestamp sequence", name));
                } else {
                    reference = &samples;
                }
                capture->cameras.push_back(name);
            }
            std::vector<TemporalCaptureFrame> frames;
            capture->frame_count = reference->size();
            frames.reserve(capture->frame_count);
            std::int64_t previous = -1;
            for (const auto& sample : *reference) {
                const auto time = nanoseconds(sample);
                if (time < origin)
                    return invalid("COLMAP timestamp must be an integer at or after the time origin");
                if (time <= previous)
                    return invalid("Synchronized COLMAP timestamps must be strictly increasing");
                const double seconds = static_cast<double>(time - origin) / 1e9;
                if (!frames.empty() && seconds <= frames.back().seconds)
                    return invalid(std::format("COLMAP timestamps {} and {} ns cannot be distinguished relative to origin {} ns",
                                               previous, time, origin));
                frames.push_back({static_cast<std::int64_t>(frames.size()), seconds, root, capture});
                previous = time;
            }
            return frames;
        } catch (const nlohmann::json::exception& e) {
            return invalid(e.what());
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
        if (manifest_path.filename() == COLMAP_CAPTURE_TIMESTAMPS)
            return parse_synchronized_colmap_capture(*manifest, dataset_base);
        auto frames = parse_temporal_capture(*manifest, dataset_base);
        if (!frames)
            return std::move(frames).error();
        return std::move(*frames);
    }
} // namespace lfs::training
