/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/video/video_color.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "hdr_libplacebo.hpp"
#include "io/video/log_luts.hpp"
#include "io/video/split_insv.hpp"

#include <algorithm>
#include <cctype>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace lfs::io::video {

    namespace {
        constexpr uint32_t kVideoColorFingerprintVersion = 1;
        constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
        constexpr uint64_t kFnvPrime = 1099511628211ULL;

        constexpr uint64_t fnvMixByte(const uint64_t hash, const uint8_t value) noexcept {
            return (hash ^ static_cast<uint64_t>(value)) * kFnvPrime;
        }

        constexpr uint64_t fnvMixU32(uint64_t hash, const uint32_t value) noexcept {
            for (int shift = 0; shift < 32; shift += 8)
                hash = fnvMixByte(hash, static_cast<uint8_t>((value >> shift) & 0xFFu));
            return hash;
        }

        constexpr uint64_t fnvMixU64(uint64_t hash, const uint64_t value) noexcept {
            for (int shift = 0; shift < 64; shift += 8)
                hash = fnvMixByte(hash, static_cast<uint8_t>((value >> shift) & 0xFFu));
            return hash;
        }

        std::string asciiLower(const std::string_view input) {
            std::string out(input);
            std::transform(out.begin(), out.end(), out.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return out;
        }

        ResolvedVideoColor resolved(const ResolvedVideoColor::Operation operation, const VideoSourceColor& source,
                                    std::shared_ptr<const CubeLut> lut = nullptr,
                                    const bool default_full_range = false) {
            const uint64_t payload_hash = lut ? lut->contentHash() : 0;
            return {
                .operation = operation,
                .hdr_format = source.hdr_format,
                .fingerprint = videoColorFingerprint(operation, source.hdr_format, payload_hash, default_full_range),
                .log_profile = source.log_profile,
                .lut = std::move(lut),
                .default_full_range = default_full_range,
            };
        }

        ResolvedVideoColor resolvedLog(const std::string_view profile, const VideoSourceColor& source) {
            auto lut = logProfileLut(profile); // rejects unknown profiles
            return resolved(ResolvedVideoColor::Operation::Lut3D, source, std::move(lut),
                            findLogProfile(profile)->full_range);
        }

        std::string logProfileIds() {
            std::string ids;
            for (const LogProfile& profile : logProfiles()) {
                if (!ids.empty())
                    ids += ", ";
                ids += profile.id;
            }
            return ids;
        }
    } // namespace

    VideoColorOptions VideoColorOptions::builtin(const std::string_view profile) {
        const LogProfile* const found = findLogProfile(profile);
        if (!found)
            throw std::invalid_argument("Unknown built-in Log profile: " + std::string(profile) + "; expected " +
                                        logProfileIds());
        return {VideoColorMode::Builtin, std::string(found->id), {}, {}, {}};
    }

    VideoColorOptions VideoColorOptions::cube(const std::filesystem::path& path) {
        return {VideoColorMode::Cube, {}, path, loadCubeLut(path), {}};
    }

    void VideoColorOptions::setPathOverride(const std::filesystem::path& path, VideoColorOptions options) {
        if (path.empty())
            throw std::invalid_argument("A video color override needs the path of its video");
        options.per_path_overrides.clear();
        per_path_overrides.insert_or_assign(normalizeVideoColorPath(path), std::move(options));
    }

    VideoColorOptions VideoColorOptions::forPath(const std::filesystem::path& path) const {
        if (!per_path_overrides.empty()) {
            const auto normalized = normalizeVideoColorPath(path);
            auto found = per_path_overrides.find(normalized);
            if (found == per_path_overrides.end())
                found = per_path_overrides.find(splitInsvPairedPath(normalized, "_10_", "_00_"));
            if (found != per_path_overrides.end())
                return found->second;
        }
        return {mode, preset, cube_path, lut, {}};
    }

    bool VideoColorOptions::operator==(const VideoColorOptions& other) const {
        const auto hash = [](const auto& options) { return options.lut ? options.lut->contentHash() : 0; };
        return mode == other.mode && preset == other.preset && cube_path == other.cube_path &&
               hash(*this) == hash(other) && per_path_overrides == other.per_path_overrides;
    }

    std::filesystem::path normalizeVideoColorPath(const std::filesystem::path& source_path) {
        if (source_path.empty())
            return {};
        std::error_code ec;
        // A missing relative path can remain relative after weakly_canonical.
        const auto absolute = source_path.is_absolute() ? source_path : std::filesystem::absolute(source_path, ec);
        if (ec)
            return source_path.lexically_normal();
        const auto canonical = core::native_fs::weakly_canonical(absolute, ec);
        return (ec ? absolute : canonical).lexically_normal();
    }

    VideoColorStreamKey VideoColorStreamKey::make(const std::filesystem::path& source_path,
                                                  const int stream_index) {
        return {normalizeVideoColorPath(source_path), stream_index};
    }

    VideoStreamColorTable VideoStreamColorTable::fromResolved(
        const std::map<VideoColorStreamKey, ResolvedVideoColor>& resolved_streams) {
        std::map<VideoColorStreamKey, ResolvedVideoColor> entries;
        struct FileUniformity {
            bool uniform = true;
            ResolvedVideoColor value{};
        };
        std::map<std::filesystem::path, FileUniformity> by_file;

        for (const auto& [key, resolved] : resolved_streams) {
            if (key.path.empty() || key.stream_index < 0)
                continue;
            const auto normalized = normalizeVideoColorPath(key.path);
            entries.insert_or_assign(VideoColorStreamKey{normalized, key.stream_index}, resolved);

            const bool stream_known = resolved.settled();
            const auto [it, inserted] = by_file.try_emplace(normalized, FileUniformity{stream_known, resolved});
            if (!stream_known || (!inserted && it->second.value != resolved))
                it->second.uniform = false;
        }

        for (const auto& [path, state] : by_file) {
            if (state.uniform)
                entries.insert_or_assign(VideoColorStreamKey{path, -1}, state.value);
        }
        return VideoStreamColorTable(std::move(entries));
    }

    VideoStreamColorTable VideoStreamColorTable::build(
        const VideoStreamSourceColors& stream_formats,
        const VideoColorOptions& options) {
        std::map<VideoColorStreamKey, ResolvedVideoColor> resolved_streams;
        for (const auto& [key, source] : stream_formats) {
            if (key.path.empty() || key.stream_index < 0)
                continue;
            resolved_streams.insert_or_assign(
                VideoColorStreamKey::make(key.path, key.stream_index),
                resolveVideoColor(options.forPath(key.path), source));
        }
        return fromResolved(resolved_streams);
    }

    std::optional<ResolvedVideoColor> VideoStreamColorTable::find(
        const std::filesystem::path& source_path,
        const int stream_index) const {
        if (source_path.empty())
            return std::nullopt;
        const auto normalized = normalizeVideoColorPath(source_path);
        if (stream_index >= 0) {
            if (const auto it = entries_.find(VideoColorStreamKey{normalized, stream_index});
                it != entries_.end()) {
                return it->second;
            }
            return std::nullopt;
        }
        if (const auto it = entries_.find(VideoColorStreamKey{normalized, -1});
            it != entries_.end()) {
            return it->second;
        }
        return std::nullopt;
    }

    const char* videoColorModeName(const VideoColorMode mode) noexcept {
        switch (mode) {
        case VideoColorMode::Original:
            return "original";
        case VideoColorMode::Auto:
            return "auto";
        case VideoColorMode::HdrToSdr:
            return "hdr_to_sdr";
        case VideoColorMode::Builtin:
            return "builtin";
        case VideoColorMode::Cube:
            return "cube";
        }
        return "original";
    }

    VideoColorOptions parseVideoColorOptions(const std::string_view spec) {
        const std::string lowered = asciiLower(spec);
        if (lowered.empty() || lowered == "original" || lowered == "none" || lowered == "off")
            return VideoColorOptions::original();
        if (lowered == "auto")
            return VideoColorOptions::autoMode();
        if (lowered == "hdr_to_sdr" || lowered == "hdr-to-sdr" || lowered == "hdr")
            return VideoColorOptions::hdrToSdr();
        if (constexpr std::string_view prefix = "builtin:"; lowered.starts_with(prefix))
            return VideoColorOptions::builtin(std::string_view(lowered).substr(prefix.size()));
        if (lowered.ends_with(".cube"))
            return VideoColorOptions::cube(core::utf8_to_path(std::string(spec)));
        throw std::invalid_argument("Unsupported video color transform: " + std::string(spec));
    }

    std::string videoColorSpec(const VideoColorOptions& options) {
        switch (options.mode) {
        case VideoColorMode::Builtin:
            return "builtin:" + options.preset;
        case VideoColorMode::Cube:
            return core::path_to_utf8(options.cube_path);
        default:
            return videoColorModeName(options.mode);
        }
    }

    std::shared_ptr<const CubeLut> loadInputLut(const std::string& spec) {
        if (spec.empty())
            return nullptr;
        std::shared_ptr<const CubeLut> lut;
        if (asciiLower(spec).ends_with(".cube") || asciiLower(spec).starts_with("builtin:")) {
            const auto options = parseVideoColorOptions(spec);
            lut = options.mode == VideoColorMode::Builtin ? logProfileLut(options.preset) : options.lut;
        }
        if (!lut)
            throw std::invalid_argument("An input LUT must be builtin:<profile> or a .cube file, not " + spec);
        return lut;
    }

    std::optional<std::string> inputLutProblem(const std::string& spec) {
        try {
            (void)loadInputLut(spec);
            return std::nullopt;
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): the caller receives the reason and reports it
            return error.what();
        }
    }

    uint64_t videoColorFingerprint(const ResolvedVideoColor::Operation operation,
                                   const HdrFormat hdr_format,
                                   const uint64_t payload_hash,
                                   const bool default_full_range) noexcept {
        uint64_t hash = kFnvOffsetBasis;
        hash = fnvMixU32(hash, kVideoColorFingerprintVersion);
        hash = fnvMixByte(hash, static_cast<uint8_t>(operation));
        switch (operation) {
        case ResolvedVideoColor::Operation::Identity:
            // Any stream resolving to Identity produces the exact same fingerprint regardless
            // of whether the user chose Original, Auto, or HdrToSdr.
            break;
        case ResolvedVideoColor::Operation::HdrToSdr:
            hash = fnvMixByte(hash, static_cast<uint8_t>(hdr_format));
            break;
        case ResolvedVideoColor::Operation::Lut3D:
            hash = fnvMixU64(hash, payload_hash);
            if (default_full_range)
                hash = fnvMixByte(hash, 1);
            break;
        }
        return hash == 0 ? 1ULL : hash;
    }

    ResolvedVideoColor resolveVideoColor(const VideoColorOptions& options,
                                         const VideoSourceColor& source) {
        using enum ResolvedVideoColor::Operation;
        switch (options.mode) {
        case VideoColorMode::Original:
            break;
        case VideoColorMode::Auto:
        case VideoColorMode::HdrToSdr:
            if (isHdrTonemapSupported(source.hdr_format))
                return resolved(HdrToSdr, source);
            // An HDR transfer that cannot be tone mapped is still not Log.
            if (options.mode == VideoColorMode::Auto && !source.log_profile.empty() && !isHdrFormat(source.hdr_format))
                return resolvedLog(source.log_profile, source);
            break;
        case VideoColorMode::Builtin:
            return resolvedLog(options.preset, source);
        case VideoColorMode::Cube:
            if (!options.lut)
                throw std::invalid_argument("The .cube LUT has not been loaded: " +
                                            core::path_to_utf8(options.cube_path));
            return resolved(Lut3D, source, options.lut);
        }
        return resolved(Identity, source);
    }

    void validateVideoColorOptions(const VideoColorOptions& options) {
        (void)resolveVideoColor(options, HdrFormat::SDR);
        for (const auto& [path, override_options] : options.per_path_overrides)
            (void)resolveVideoColor(override_options, HdrFormat::SDR);
    }

    VideoStreamColorTable buildVideoStreamColorTable(
        const VideoStreamSourceColors& stream_formats,
        const VideoColorOptions& options) {
        return VideoStreamColorTable::build(stream_formats, options);
    }

    bool isHdrTonemapRuntimeAvailable(std::string* const error) {
        static std::once_flag probe_once;
        static bool cached_available = false;
        static std::string cached_error;
        std::call_once(probe_once, [] {
            HdrLibplaceboRenderer renderer;
            cached_available = renderer.isAvailable(cached_error);
        });
        if (error && !cached_available)
            *error = cached_error;
        return cached_available;
    }

    bool isHdrToSdrAvailable(const HdrFormat format,
                             std::string* const error,
                             const HdrTonemapAvailabilityProbe& runtime_probe) {
        if (!isHdrTonemapSupported(format))
            return false;
        if (runtime_probe) {
            std::string probe_error;
            const bool available = runtime_probe(probe_error);
            if (error && !available)
                *error = std::move(probe_error);
            return available;
        }
        return isHdrTonemapRuntimeAvailable(error);
    }

} // namespace lfs::io::video
