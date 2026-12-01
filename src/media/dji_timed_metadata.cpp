// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "media/dji_timed_metadata.hpp"
#include "media/protobuf_wire.hpp"
#include <algorithm>
#include <initializer_list>
#include <span>
#include <string_view>
#include <utility>
extern "C" {
#include <libavutil/avutil.h>
#include <libavutil/mathematics.h>
}

namespace lfs::media {
    namespace {
        using detail::protobuf::Bytes;
        constexpr detail::protobuf::Reader wire;
        struct Failure {
            ErrorCode code;
            std::string detail;
        };

        [[noreturn]] void malformed(std::string_view detail) {
            throw Failure{ErrorCode::DataLoss, std::string(detail)};
        }
        std::optional<Bytes> sub(Bytes bytes, std::initializer_list<std::uint32_t> path) {
            for (const auto number : path) {
                const auto field = wire.last(bytes, number);
                if (!field)
                    return std::nullopt;
                field->expect(2);
                bytes = field->bytes;
            }
            return bytes;
        }
        std::uint64_t uint(Bytes bytes, std::uint32_t number) {
            const auto field = wire.last(bytes, number);
            return field ? field->uint() : 0;
        }
        float real(Bytes bytes, std::uint32_t number) {
            const auto field = wire.last(bytes, number);
            return field ? field->real() : 0.0f;
        }
        std::array<std::uint64_t, 2> exposure(Bytes bytes) {
            std::array<std::uint64_t, 2> ratio{};
            std::size_t count = 0;
            const auto append = [&](std::uint64_t value) {
                if (count == ratio.size())
                    malformed("Too many DJI exposure operands");
                ratio[count++] = value;
            };
            while (!bytes.empty()) {
                const auto field = wire.next(bytes);
                if (field.number != 1)
                    continue;
                if (field.wire == 0)
                    append(field.integer);
                else {
                    field.expect(2);
                    auto packed = field.bytes;
                    while (!packed.empty())
                        append(wire.varint(packed));
                }
            }
            if (count != 2 || !ratio[1])
                malformed("DJI exposure requires two operands and a nonzero denominator");
            return ratio;
        }
    } // namespace
    Result<std::vector<DjiSample>> interpretDjiMetadata(const TimedMetadataObservation& observation) {
        try {
            constexpr std::uint32_t djmd = 'd' | std::uint32_t('j') << 8 | std::uint32_t('m') << 16 | std::uint32_t('d') << 24;
            if (observation.codec_tag != djmd || observation.packets.empty())
                throw Failure{ErrorCode::Unsupported, "DJI interpretation requires a nonempty djmd observation"};
            const auto header = sub(observation.packets.front().bytes, {1, 1});
            const auto name = header ? wire.last(*header, 1) : std::nullopt;
            const auto version = header ? wire.last(*header, 3) : std::nullopt;
            const bool action = name && version && version->text("2.0.1") &&
                                (name->text("dvtm_ac203.proto") || name->text("dvtm_ac204.proto"));
            const bool osmo360 = name && version && name->text("dvtm_oq101.proto") &&
                                 (version->text("2.0.5") || version->text("2.0.7"));
            const bool osmo360ii = name && version && name->text("dvtm_OQ102.proto") && version->text("2.1.6");
            if (!action && !osmo360 && !osmo360ii) {
                const auto declarationValue = [](const auto& field) -> std::string {
                    if (!field)
                        return "<absent>";
                    constexpr std::size_t limit = 32;
                    constexpr std::string_view hex = "0123456789abcdef";
                    std::string text = "\"";
                    for (const auto byte : field->bytes.first(std::min(limit, field->bytes.size()))) {
                        if (byte >= 0x20 && byte <= 0x7e && byte != '"' && byte != '\\')
                            text += static_cast<char>(byte);
                        else {
                            text += "\\x";
                            text += hex[byte >> 4];
                            text += hex[byte & 0x0f];
                        }
                    }
                    if (field->bytes.size() > limit)
                        text += "...";
                    return text + '"';
                };
                throw Failure{ErrorCode::Unsupported, "Unsupported DJI declaration in the first packet (schema=" +
                                                          declarationValue(name) + ", version=" + declarationValue(version) +
                                                          "); supported: dvtm_ac203.proto/dvtm_ac204.proto 2.0.1, dvtm_oq101.proto 2.0.5/2.0.7, dvtm_OQ102.proto 2.1.6"};
            }
            std::vector<DjiSample> result;
            result.reserve(observation.packets.size());
            for (const auto& packet : observation.packets) {
                if (packet.bytes.empty())
                    malformed("Empty DJI packet");
                DjiSample sample;
                if (const auto value = sub(packet.bytes, {3, 1})) {
                    sample.sequence = uint(*value, 1);
                    sample.camera_timestamp = uint(*value, 2);
                }
                if (const auto value = sub(packet.bytes, {3, 2, 3}))
                    sample.iso = real(*value, 1);
                if (const auto value = sub(packet.bytes, {3, 2, 4}))
                    sample.exposure_time_ratio = exposure(*value);
                if (const auto value = sub(packet.bytes, {3, 2, 6}))
                    sample.white_balance_cct = uint(*value, 1);
                // OQ102 reuses the camera field numbers for other data; its GPS path is unqualified.
                if (action || osmo360) {
                    if (const auto value = sub(packet.bytes, {3, 2, 9}); value && (action || !value->empty()))
                        sample.quaternion_wxyz = std::array{real(*value, 1), real(*value, 2), real(*value, 3), real(*value, 4)};
                    if (const auto value = sub(packet.bytes, {3, 2, 10}); value && (action || !value->empty()))
                        sample.accelerometer_xyz = std::array{real(*value, 2), real(*value, 3), real(*value, 4)};
                    if (const auto value = sub(packet.bytes, {3, 4, 2}))
                        sample.gps_status = uint(*value, 3);
                }
                result.push_back(std::move(sample));
            }
            return result;
        } catch (const detail::protobuf::WireFailure& error) {
            return make_error({.code = error.code, .domain = ErrorDomain::IO, .detail = "DJI: " + std::string(error.detail), .detection = LFS_SOURCE_SITE_CURRENT()});
        } catch (Failure& error) {
            return make_error({.code = error.code, .domain = ErrorDomain::IO, .detail = std::move(error.detail), .detection = LFS_SOURCE_SITE_CURRENT()});
        } catch (const std::bad_alloc&) {
            // Do not allocate a diagnostic while handling an allocation failure.
            return make_error({.code = ErrorCode::ResourceExhausted, .domain = ErrorDomain::IO, .detection = LFS_SOURCE_SITE_CURRENT()});
        }
    }
    struct DjiFrameStorage {
        int stream_index;
        std::vector<DjiFrameSample> samples;
    };
    Result<DjiFrameMetadata> DjiFrameMetadata::create(const TimedMetadataObservation& observation) {
        try {
            auto parsed = interpretDjiMetadata(observation);
            if (!parsed)
                return parsed.error();
            // Validate clocks before copying payloads decoded by the shared interpreter.
            for (std::size_t i = 0; i < observation.packets.size(); ++i) {
                const auto& pts = observation.packets[i].pts;
                if (!pts)
                    throw Failure{ErrorCode::InvalidArgument, "DJI frame metadata requires valid packet PTS (packet=" + std::to_string(i) + ")"};
                if (i && observation.packets[i - 1].pts->ticks >= pts->ticks)
                    throw Failure{ErrorCode::FailedPrecondition, "DJI frame metadata requires strictly increasing packet PTS (packet=" + std::to_string(i) + ")"};
            }
            auto storage = std::make_shared<DjiFrameStorage>();
            storage->stream_index = observation.stream_index;
            storage->samples.reserve(parsed->size());
            for (std::size_t i = 0; i < parsed->size(); ++i) {
                const auto& packet = observation.packets[i];
                storage->samples.push_back({*packet.pts, std::move((*parsed)[i]), packet.source_offset, packet.bytes});
            }
            return DjiFrameMetadata(std::move(storage));
        } catch (Failure& error) {
            return make_error({.code = error.code, .domain = ErrorDomain::IO, .detail = std::move(error.detail), .detection = LFS_SOURCE_SITE_CURRENT()});
        } catch (const std::bad_alloc&) {
            return make_error({.code = ErrorCode::ResourceExhausted, .domain = ErrorDomain::IO, .detection = LFS_SOURCE_SITE_CURRENT()});
        }
    }
    int DjiFrameMetadata::streamIndex() const noexcept {
        return storage_ ? storage_->stream_index : -1;
    }
    std::span<const DjiFrameSample> DjiFrameMetadata::samples() const noexcept {
        return storage_ ? std::span<const DjiFrameSample>(storage_->samples) : std::span<const DjiFrameSample>{};
    }
    Result<std::optional<std::size_t>> DjiFrameMetadata::lookup(Timestamp query) const {
        if (!storage_ || query.ticks == AV_NOPTS_VALUE || query.time_base.numerator <= 0 || query.time_base.denominator <= 0)
            return make_error({.code = ErrorCode::InvalidArgument, .domain = ErrorDomain::IO, .detail = "DJI frame lookup requires a live binding and a valid timestamp with positive time base", .detection = LFS_SOURCE_SITE_CURRENT()});
        const auto& entries = storage_->samples;
        const auto clock = entries.front().pts.time_base;
        const AVRational source{query.time_base.numerator, query.time_base.denominator}, target{clock.numerator, clock.denominator};
        auto ticks = query.ticks;
        if (av_cmp_q(source, target) != 0) {
            const auto down = av_rescale_q_rnd(ticks, source, target, AV_ROUND_DOWN);
            const auto up = av_rescale_q_rnd(ticks, source, target, AV_ROUND_UP);
            // FFmpeg reports overflow as INT64_MIN, also its missing-PTS sentinel.
            // Neither sentinel nor rounded fractional ticks can match a sample.
            if (down == AV_NOPTS_VALUE || up == AV_NOPTS_VALUE)
                return make_error({.code = ErrorCode::InvalidArgument, .domain = ErrorDomain::IO, .detail = "DJI frame lookup timestamp cannot be represented in the stream time base (ticks=" + std::to_string(ticks) + ", time_base=" + std::to_string(source.num) + "/" + std::to_string(source.den) + ")", .detection = LFS_SOURCE_SITE_CURRENT()});
            if (down != up)
                return std::optional<std::size_t>{};
            ticks = down;
        }
        const auto found = std::lower_bound(entries.begin(), entries.end(), ticks, [](const auto& sample, std::int64_t value) { return sample.pts.ticks < value; });
        if (found == entries.end() || found->pts.ticks != ticks)
            return std::optional<std::size_t>{};
        return std::optional<std::size_t>(static_cast<std::size_t>(found - entries.begin()));
    }
} // namespace lfs::media
