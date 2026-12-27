/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "log_detection.hpp"

#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "dji_wire.hpp"

extern "C" {
#include <libavformat/avformat.h>
}

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <exception>
#include <fstream>
#include <optional>
#include <string_view>

namespace lfs::io::video {

    namespace {
        // Camera settings are small; anything larger is not what this looks for.
        constexpr uint64_t kMaxMetadataBytes = 4ull * 1024 * 1024;
        constexpr int kMaxBoxesPerLevel = 4096;

        uint64_t bigEndian(const std::string_view bytes) {
            uint64_t value = 0;
            for (const char byte : bytes)
                value = value << 8 | static_cast<uint8_t>(byte);
            return value;
        }

        bool equalsIgnoringCase(const std::string_view a, const std::string_view b) {
            return std::ranges::equal(a, b, [](const unsigned char x, const unsigned char y) {
                return std::tolower(x) == std::tolower(y);
            });
        }

        class BoxReader {
        public:
            struct Range {
                uint64_t begin = 0;
                uint64_t end = 0;
            };

            explicit BoxReader(const std::filesystem::path& path) {
                if (core::open_file_for_read(path, std::ios::binary | std::ios::ate, file_))
                    size_ = static_cast<uint64_t>(std::max<std::streamoff>(file_.tellg(), 0));
            }

            [[nodiscard]] Range all() const { return {0, size_}; }

            [[nodiscard]] std::string read(const uint64_t offset, const uint64_t size) {
                if (size > kMaxMetadataBytes || offset > size_ || size > size_ - offset)
                    return {};
                std::string bytes(static_cast<size_t>(size), '\0');
                file_.clear();
                file_.seekg(static_cast<std::streamoff>(offset));
                if (!file_.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
                    return {};
                return bytes;
            }

            [[nodiscard]] std::string read(const Range range) { return read(range.begin, range.end - range.begin); }

            // Payload of the first ISO base media box of this type directly inside `parent`.
            [[nodiscard]] std::optional<Range> find(const Range parent, const std::string_view type) {
                uint64_t offset = parent.begin;
                for (int i = 0; i < kMaxBoxesPerLevel && parent.end - offset >= 8; ++i) {
                    const auto header = read(offset, std::min<uint64_t>(16, parent.end - offset));
                    if (header.size() < 8)
                        return std::nullopt;
                    const std::string_view bytes(header);
                    uint64_t size = bigEndian(bytes.substr(0, 4));
                    uint64_t header_size = 8;
                    if (size == 1 && header.size() == 16) {
                        size = bigEndian(bytes.substr(8, 8));
                        header_size = 16;
                    } else if (size == 0) {
                        size = parent.end - offset;
                    }
                    if (size < header_size || size > parent.end - offset)
                        return std::nullopt;
                    if (bytes.substr(4, 4) == type)
                        return Range{offset + header_size, offset + size};
                    offset += size;
                }
                return std::nullopt;
            }

        private:
            std::ifstream file_;
            uint64_t size_ = 0;
        };

        enum class DjiModeStatus {
            Log,
            ExplicitNonLog,
            Absent,
            Invalid,
        };

        struct DjiModeResult {
            DjiModeStatus status = DjiModeStatus::Invalid;
            std::string profile;
        };

        std::string djiModeToProfile(const uint64_t mode) {
            return mode == 2 ? "dji-dlog" : mode == 19 ? "dji-dlog-m"
                                                       : "";
        }

        // The color mode of a DJI metadata sample. Its field path is only known for these schemas.
        DjiModeResult djiProfile(const std::string_view sample) {
            const auto header = dji::field(dji::field(sample, 1).bytes, 1).bytes;
            const auto schema = dji::field(header, 1).bytes;
            if (dji::field(header, 7).integer || dji::field(header, 8).integer) // encrypted or compressed
                return {DjiModeStatus::Invalid, {}};
            if (schema == "dvtm_OQ102.proto") {
                // Osmo 360 II stores per-frame color mode + bit depth in frame.camera.14.1
                // (e.g. packed varints [19, 10] for 10-bit D-Log M), while stream.4.1 is 1.
                // Secondary djmd streams omit frame.camera.14 completely and abstain.
                const auto cam = dji::field(dji::field(sample, 3).bytes, 2).bytes;
                const auto color_msg = dji::field(cam, 14);
                if (color_msg.number && color_msg.wire == 2 && !color_msg.bytes.empty()) {
                    const auto mode_field = dji::field(color_msg.bytes, 1);
                    uint64_t mode = 0;
                    bool have_mode = false;
                    if (mode_field.number && mode_field.wire == 0) {
                        mode = mode_field.integer;
                        have_mode = true;
                    } else if (mode_field.number && mode_field.wire == 2 && !mode_field.bytes.empty()) {
                        size_t offset = 0;
                        mode = dji::varint(mode_field.bytes, offset);
                        have_mode = true;
                    }
                    if (have_mode) {
                        auto found = djiModeToProfile(mode);
                        return found.empty() ? DjiModeResult{DjiModeStatus::ExplicitNonLog, {}}
                                             : DjiModeResult{DjiModeStatus::Log, std::move(found)};
                    }
                }
                const auto stream_mode_msg = dji::field(dji::field(sample, 2).bytes, 4);
                if (stream_mode_msg.number && stream_mode_msg.wire == 2 && !stream_mode_msg.bytes.empty()) {
                    const auto mode_field = dji::field(stream_mode_msg.bytes, 1);
                    if (mode_field.number && mode_field.wire == 0) {
                        if (auto found = djiModeToProfile(mode_field.integer); !found.empty())
                            return {DjiModeStatus::Log, std::move(found)};
                    }
                }
                return {DjiModeStatus::Absent, {}};
            }
            auto settings = dji::field(sample, 2).bytes;
            if (schema == "dvtm_AVATA360.proto" || schema == "dvtm_eagle4_wa530.proto")
                settings = dji::field(settings, 2).bytes;
            else if (schema != "dvtm_ac204.proto" && schema != "dvtm_oq101.proto")
                return {DjiModeStatus::Invalid, {}};
            const auto mode_msg = dji::field(settings, 4);
            if (!mode_msg.number)
                return {DjiModeStatus::Absent, {}};
            const uint64_t mode = dji::field(mode_msg.bytes, 1).integer;
            auto found = djiModeToProfile(mode);
            return found.empty() ? DjiModeResult{DjiModeStatus::ExplicitNonLog, {}}
                                 : DjiModeResult{DjiModeStatus::Log, std::move(found)};
        }

        // Every DJI track that reports a color mode must agree; secondary tracks
        // that omit the color-mode field abstain rather than vetoing detection.
        std::string detectDji(const AVFormatContext& context, BoxReader& reader) {
            std::string profile;
            bool first = true;
            for (unsigned i = 0; i < context.nb_streams; ++i) {
                AVStream* const stream = context.streams[i];
                if (!stream || !stream->codecpar || stream->codecpar->codec_tag != MKTAG('d', 'j', 'm', 'd'))
                    continue;
                const AVIndexEntry* const entry = avformat_index_get_entry(stream, 0);
                if (!entry || entry->pos < 0 || entry->size <= 0)
                    return {};
                const auto sample = reader.read(static_cast<uint64_t>(entry->pos), static_cast<uint64_t>(entry->size));
                const auto found = djiProfile(sample);
                if (found.status == DjiModeStatus::Absent)
                    continue;
                if (found.status != DjiModeStatus::Log || (!first && found.profile != profile))
                    return {};
                profile = found.profile;
                first = false;
            }
            return profile;
        }

        // Calls visit(key, type, payload) for each GPMF entry; false stops.
        template <typename Visitor>
        void visitGpmf(std::string_view bytes, Visitor&& visit) {
            while (bytes.size() >= 8) {
                const auto key = bytes.substr(0, 4);
                const char type = bytes[4];
                const uint64_t size = static_cast<uint8_t>(bytes[5]) * bigEndian(bytes.substr(6, 2));
                if (size > bytes.size() - 8 || !visit(key, type, bytes.substr(8, size)))
                    return;
                bytes.remove_prefix(std::min<uint64_t>(8 + (size + 3) / 4 * 4, bytes.size()));
            }
        }

        // GoPro stores the clip's settings as device 1. "FLAT" is Protune, a different curve.
        bool isGoProLog(const std::string_view gpmf) {
            bool log = false;
            visitGpmf(gpmf, [&](const auto key, const char type, const auto device) {
                if (key != "DEVC" || type != '\0')
                    return true;
                bool global = false;
                std::string_view profile;
                visitGpmf(device, [&](const auto entry, const char entry_type, auto value) {
                    if (entry == "DVID" && entry_type == 'L')
                        global = value.size() == 4 && bigEndian(value) == 1;
                    else if (entry == "PTCL" && entry_type == 'c')
                        profile = value.substr(0, value.find('\0'));
                    return true;
                });
                log = global && profile == "LOG";
                return !log;
            });
            return log;
        }

        // `value` of <Item name="NAME" value="VALUE"/> in Sony's NonRealTimeMeta document.
        std::string_view xmlItem(const std::string_view xml, const std::string_view name) {
            const std::string attribute = "name=\"" + std::string(name) + "\"";
            const size_t begin = xml.find(attribute);
            if (begin == std::string_view::npos)
                return {};
            const auto tag = xml.substr(begin, std::min(xml.find('>', begin), xml.size()) - begin);
            constexpr std::string_view prefix = "value=\"";
            const size_t value = tag.find(prefix);
            if (value == std::string_view::npos)
                return {};
            const auto rest = tag.substr(value + prefix.size());
            const size_t end = rest.find('"');
            return end == std::string_view::npos ? std::string_view{} : rest.substr(0, end);
        }

        bool isSonySLog3Cine(const std::string_view meta) {
            if (meta.find("<NonRealTimeMeta") == std::string_view::npos)
                return false;
            const auto gamma = xmlItem(meta, "CaptureGammaEquation");
            return equalsIgnoringCase(gamma, "s-log3-cine") ||
                   (equalsIgnoringCase(gamma, "s-log3") &&
                    equalsIgnoringCase(xmlItem(meta, "CaptureColorPrimaries"), "s-gamut3-cine"));
        }

        // V-Log L is a different curve and does not match.
        bool isPanasonicVLog(const std::string_view meta) {
            return meta.find("com.panasonic.Semi-Pro.metadata.xml") != std::string_view::npos &&
                   meta.find("<CaptureGamma>V-Log</CaptureGamma>") != std::string_view::npos;
        }

        std::string detect(const AVFormatContext& context, BoxReader& reader) {
            if (auto dji = detectDji(context, reader); !dji.empty())
                return dji;
            if (const auto meta = reader.find(reader.all(), "meta"); meta && isSonySLog3Cine(reader.read(*meta)))
                return "sony-slog3";
            const auto movie = reader.find(reader.all(), "moov");
            if (!movie)
                return {};
            if (const auto meta = reader.find(*movie, "meta"); meta && isPanasonicVLog(reader.read(*meta)))
                return "panasonic-vlog";
            if (const auto user = reader.find(*movie, "udta")) {
                if (const auto gpmf = reader.find(*user, "GPMF"); gpmf && isGoProLog(reader.read(*gpmf)))
                    return "gopro-gplog";
            }
            return {};
        }
    } // namespace

    std::string detectLogProfile(const AVFormatContext* const context,
                                 const std::filesystem::path& path) noexcept {
        try {
            if (!context || !context->iformat || !context->iformat->name ||
                std::string_view(context->iformat->name).find("mp4") == std::string_view::npos)
                return {};
            BoxReader reader(path);
            return detect(*context, reader);
        } catch (const std::exception& error) {
            LOG_DEBUG("Log profile detection skipped: {}", error.what());
            return {};
        }
    }

} // namespace lfs::io::video
