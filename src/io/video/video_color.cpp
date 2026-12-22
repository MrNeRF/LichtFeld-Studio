/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/video/video_color.hpp"

#include "core/native_fs.hpp"
#include "hdr_libplacebo.hpp"

#include <algorithm>
#include <cctype>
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
    } // namespace

    std::filesystem::path normalizeVideoColorPath(const std::filesystem::path& source_path) {
        if (source_path.empty())
            return {};
        std::error_code ec;
        const auto canonical = core::native_fs::weakly_canonical(source_path, ec);
        return ec ? source_path.lexically_normal() : canonical.lexically_normal();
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

            const bool stream_known = resolved.hdr_format != HdrFormat::UNKNOWN;
            const auto [it, inserted] = by_file.try_emplace(normalized, FileUniformity{stream_known, resolved});
            if (!stream_known || (!inserted && it->second.value != resolved))
                it->second.uniform = false;
        }

        for (const auto& [path, state] : by_file) {
            if (state.uniform && state.value.hdr_format != HdrFormat::UNKNOWN)
                entries.insert_or_assign(VideoColorStreamKey{path, -1}, state.value);
        }
        return VideoStreamColorTable(std::move(entries));
    }

    VideoStreamColorTable VideoStreamColorTable::build(
        const std::map<VideoColorStreamKey, HdrFormat>& stream_formats,
        const VideoColorOptions& options) {
        std::map<VideoColorStreamKey, ResolvedVideoColor> resolved_streams;
        for (const auto& [key, hdr_format] : stream_formats) {
            if (key.path.empty() || key.stream_index < 0)
                continue;
            resolved_streams.insert_or_assign(
                VideoColorStreamKey::make(key.path, key.stream_index),
                resolveVideoColor(options, hdr_format));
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
        if (lowered.starts_with("builtin:"))
            throw std::invalid_argument("Built-in video color presets are not supported yet: " + std::string(spec));
        if (lowered.ends_with(".cube"))
            throw std::invalid_argument("Custom .cube LUT video color transforms are not supported yet: " +
                                        std::string(spec));
        throw std::invalid_argument("Unsupported video color transform: " + std::string(spec));
    }

    uint64_t videoColorFingerprint(const ResolvedVideoColor::Operation operation,
                                   const HdrFormat hdr_format,
                                   const uint64_t payload_hash) noexcept {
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
            break;
        }
        return hash == 0 ? 1ULL : hash;
    }

    ResolvedVideoColor resolveVideoColor(const VideoColorOptions& options,
                                         const HdrFormat hdr_format) {
        switch (options.mode) {
        case VideoColorMode::Original:
            return ResolvedVideoColor{
                .operation = ResolvedVideoColor::Operation::Identity,
                .hdr_format = hdr_format,
                .fingerprint = videoColorFingerprint(ResolvedVideoColor::Operation::Identity),
            };
        case VideoColorMode::Auto:
        case VideoColorMode::HdrToSdr:
            if (isHdrTonemapSupported(hdr_format)) {
                return ResolvedVideoColor{
                    .operation = ResolvedVideoColor::Operation::HdrToSdr,
                    .hdr_format = hdr_format,
                    .fingerprint = videoColorFingerprint(ResolvedVideoColor::Operation::HdrToSdr, hdr_format),
                };
            }
            return ResolvedVideoColor{
                .operation = ResolvedVideoColor::Operation::Identity,
                .hdr_format = hdr_format,
                .fingerprint = videoColorFingerprint(ResolvedVideoColor::Operation::Identity),
            };
        case VideoColorMode::Builtin:
            throw std::invalid_argument("Built-in video color presets are not supported yet");
        case VideoColorMode::Cube:
            throw std::invalid_argument("Custom .cube LUT video color transforms are not supported yet");
        }
        return ResolvedVideoColor{
            .operation = ResolvedVideoColor::Operation::Identity,
            .hdr_format = hdr_format,
            .fingerprint = videoColorFingerprint(ResolvedVideoColor::Operation::Identity),
        };
    }

    VideoStreamColorTable buildVideoStreamColorTable(
        const std::map<VideoColorStreamKey, HdrFormat>& stream_formats,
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
