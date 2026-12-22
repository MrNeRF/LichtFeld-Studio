/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "io/hdr_tonemap.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace lfs::io::video {

    enum class VideoColorMode : uint8_t {
        Original,
        Auto,
        HdrToSdr,
        Builtin,
        Cube,
    };

    struct VideoColorOptions {
        VideoColorMode mode = VideoColorMode::Original;
        std::string preset;
        std::filesystem::path cube_path;

        [[nodiscard]] static VideoColorOptions original() { return {}; }
        [[nodiscard]] static VideoColorOptions autoMode() { return {VideoColorMode::Auto, {}, {}}; }
        [[nodiscard]] static VideoColorOptions hdrToSdr() { return {VideoColorMode::HdrToSdr, {}, {}}; }
        [[nodiscard]] static VideoColorOptions fromHdrToSdr(const bool enabled) {
            return enabled ? hdrToSdr() : original();
        }

        [[nodiscard]] bool operator==(const VideoColorOptions&) const = default;
    };

    struct ResolvedVideoColor {
        enum class Operation : uint8_t {
            Identity,
            HdrToSdr,
            Lut3D,
        };

        Operation operation = Operation::Identity;
        HdrFormat hdr_format = HdrFormat::SDR;
        uint64_t fingerprint = 0;

        [[nodiscard]] bool operator==(const ResolvedVideoColor&) const = default;
    };

    [[nodiscard]] std::filesystem::path normalizeVideoColorPath(const std::filesystem::path& source_path);

    struct VideoColorStreamKey {
        std::filesystem::path path;
        int stream_index = -1;

        [[nodiscard]] static VideoColorStreamKey make(const std::filesystem::path& source_path,
                                                      int stream_index = -1);

        [[nodiscard]] auto operator<=>(const VideoColorStreamKey&) const = default;
    };

    // Immutable per-stream color resolution table constructed through a single builder.
    // Stream index -1 acts as a file-level fallback only when every stream in that file
    // resolved identically.
    class VideoStreamColorTable {
    public:
        VideoStreamColorTable() = default;

        [[nodiscard]] static VideoStreamColorTable build(
            const std::map<VideoColorStreamKey, HdrFormat>& stream_formats,
            const VideoColorOptions& options);

        [[nodiscard]] static VideoStreamColorTable fromResolved(
            const std::map<VideoColorStreamKey, ResolvedVideoColor>& resolved_streams);

        [[nodiscard]] std::optional<ResolvedVideoColor> find(
            const std::filesystem::path& source_path, int stream_index = -1) const;

        [[nodiscard]] const std::map<VideoColorStreamKey, ResolvedVideoColor>& entries() const noexcept {
            return entries_;
        }

        [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
        [[nodiscard]] size_t size() const noexcept { return entries_.size(); }

        [[nodiscard]] bool operator==(const VideoStreamColorTable&) const = default;

    private:
        explicit VideoStreamColorTable(std::map<VideoColorStreamKey, ResolvedVideoColor> entries)
            : entries_(std::move(entries)) {}

        std::map<VideoColorStreamKey, ResolvedVideoColor> entries_;
    };

    [[nodiscard]] const char* videoColorModeName(VideoColorMode mode) noexcept;
    [[nodiscard]] VideoColorOptions parseVideoColorOptions(std::string_view spec);

    [[nodiscard]] uint64_t videoColorFingerprint(ResolvedVideoColor::Operation operation,
                                                 HdrFormat hdr_format = HdrFormat::SDR,
                                                 uint64_t payload_hash = 0) noexcept;

    [[nodiscard]] ResolvedVideoColor resolveVideoColor(const VideoColorOptions& options,
                                                       HdrFormat hdr_format);

    [[nodiscard]] VideoStreamColorTable buildVideoStreamColorTable(
        const std::map<VideoColorStreamKey, HdrFormat>& stream_formats,
        const VideoColorOptions& options);

    using HdrTonemapAvailabilityProbe = std::function<bool(std::string&)>;

    // Cached once-per-process check for whether Vulkan/libplacebo HDR tone mapping can initialize.
    [[nodiscard]] bool isHdrTonemapRuntimeAvailable(std::string* error = nullptr);
    [[nodiscard]] bool isHdrToSdrAvailable(
        HdrFormat format,
        std::string* error = nullptr,
        const HdrTonemapAvailabilityProbe& runtime_probe = {});

} // namespace lfs::io::video
