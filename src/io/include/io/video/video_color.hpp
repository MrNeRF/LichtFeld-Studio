/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "io/video/cube_lut.hpp"
#include "media/hdr_tonemap.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace lfs::io::video {

    enum class VideoColorMode : uint8_t {
        Original,
        Auto,
        HdrToSdr,
        Builtin,
        Cube,
    };

    struct LFS_MEDIA_API VideoColorOptions {
        VideoColorMode mode = VideoColorMode::Original;
        std::string preset;
        std::filesystem::path cube_path;
        // Contents of cube_path, read once so later edits of the file have no effect.
        std::shared_ptr<const CubeLut> lut;
        // Files that do not follow the settings above, keyed by normalizeVideoColorPath().
        // An entry's own per_path_overrides stays empty; use setPathOverride() to add one.
        std::map<std::filesystem::path, VideoColorOptions> per_path_overrides;

        [[nodiscard]] static VideoColorOptions original() { return {}; }
        [[nodiscard]] static VideoColorOptions autoMode() { return {VideoColorMode::Auto, {}, {}, {}, {}}; }
        [[nodiscard]] static VideoColorOptions hdrToSdr() { return {VideoColorMode::HdrToSdr, {}, {}, {}, {}}; }
        // Both throw when the profile is unknown or the file is not a usable 3D LUT.
        [[nodiscard]] static VideoColorOptions builtin(std::string_view profile);
        [[nodiscard]] static VideoColorOptions cube(const std::filesystem::path& path);
        [[nodiscard]] static VideoColorOptions fromHdrToSdr(const bool enabled) {
            return enabled ? hdrToSdr() : original();
        }

        void setPathOverride(const std::filesystem::path& path, VideoColorOptions options);
        // The settings of one file, without any overrides. The second file of a split Insta360
        // recording follows its first unless it has an override of its own.
        [[nodiscard]] VideoColorOptions forPath(const std::filesystem::path& path) const;

        [[nodiscard]] bool operator==(const VideoColorOptions& other) const;
    };

    // What a stream declares about its own colors.
    struct VideoSourceColor {
        HdrFormat hdr_format = HdrFormat::SDR;
        std::string log_profile; // built-in Log profile named by the camera's metadata, or empty

        VideoSourceColor() = default;
        VideoSourceColor(const HdrFormat format, std::string profile = {})
            : hdr_format(format),
              log_profile(std::move(profile)) {}

        [[nodiscard]] bool operator==(const VideoSourceColor&) const = default;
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
        std::string log_profile;            // see VideoSourceColor
        std::shared_ptr<const CubeLut> lut; // set exactly for Lut3D
        bool default_full_range = false;    // the applied Log profile's range for untagged video

        [[nodiscard]] VideoSourceColor source() const { return {hdr_format, log_profile}; }
        // False when the stream's transfer is unknown and could still change the resolution.
        [[nodiscard]] bool settled() const noexcept {
            return hdr_format != HdrFormat::UNKNOWN || operation == Operation::Lut3D;
        }
        // The fingerprint stands for the LUT contents.
        [[nodiscard]] bool operator==(const ResolvedVideoColor& other) const {
            return operation == other.operation && fingerprint == other.fingerprint && source() == other.source();
        }
    };

    [[nodiscard]] LFS_MEDIA_API std::filesystem::path normalizeVideoColorPath(const std::filesystem::path& source_path);

    struct LFS_MEDIA_API VideoColorStreamKey {
        std::filesystem::path path;
        int stream_index = -1;

        [[nodiscard]] static VideoColorStreamKey make(const std::filesystem::path& source_path,
                                                      int stream_index = -1);

        [[nodiscard]] auto operator<=>(const VideoColorStreamKey&) const = default;
    };

    using VideoStreamSourceColors = std::map<VideoColorStreamKey, VideoSourceColor>;

    // Immutable per-stream color resolution table constructed through a single builder.
    // Stream index -1 acts as a file-level fallback only when every stream in that file
    // resolved identically.
    class LFS_MEDIA_API VideoStreamColorTable {
    public:
        VideoStreamColorTable() = default;

        [[nodiscard]] static VideoStreamColorTable build(
            const VideoStreamSourceColors& stream_formats,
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

    [[nodiscard]] LFS_MEDIA_API const char* videoColorModeName(VideoColorMode mode) noexcept;
    // Accepts auto, original, hdr_to_sdr, builtin:<profile id> or the path of a .cube file.
    [[nodiscard]] LFS_MEDIA_API VideoColorOptions parseVideoColorOptions(std::string_view spec);
    // The inverse of parseVideoColorOptions().
    [[nodiscard]] LFS_MEDIA_API std::string videoColorSpec(const VideoColorOptions& options);

    // Reads the LUT of a training input LUT setting, builtin:<profile id> or the path of a .cube file. A run
    // loads it once and passes it on, so editing the file later changes nothing.
    // Null for an empty setting; throws when it names no usable LUT.
    [[nodiscard]] LFS_MEDIA_API std::shared_ptr<const CubeLut> loadInputLut(const std::string& spec);
    // Why loadInputLut() rejects the setting, or nothing.
    [[nodiscard]] LFS_MEDIA_API std::optional<std::string> inputLutProblem(const std::string& spec);

    [[nodiscard]] LFS_MEDIA_API uint64_t videoColorFingerprint(ResolvedVideoColor::Operation operation,
                                                               HdrFormat hdr_format = HdrFormat::SDR,
                                                               uint64_t payload_hash = 0,
                                                               bool default_full_range = false) noexcept;

    [[nodiscard]] LFS_MEDIA_API ResolvedVideoColor resolveVideoColor(const VideoColorOptions& options,
                                                                     const VideoSourceColor& source);

    // Throws when the settings or any of their overrides could not be applied to a stream.
    LFS_MEDIA_API void validateVideoColorOptions(const VideoColorOptions& options);

    [[nodiscard]] LFS_MEDIA_API VideoStreamColorTable buildVideoStreamColorTable(
        const VideoStreamSourceColors& stream_formats,
        const VideoColorOptions& options);

    using HdrTonemapAvailabilityProbe = std::function<bool(std::string&)>;

    // Cached once-per-process check for whether Vulkan/libplacebo HDR tone mapping can initialize.
    [[nodiscard]] LFS_MEDIA_API bool isHdrTonemapRuntimeAvailable(std::string* error = nullptr);
    [[nodiscard]] LFS_MEDIA_API bool isHdrToSdrAvailable(
        HdrFormat format,
        std::string* error = nullptr,
        const HdrTonemapAvailabilityProbe& runtime_probe = {});

} // namespace lfs::io::video
