/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/temporal_splat_payload.hpp"
#include "chapter_binary_utils.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace lfs::io::project {
    namespace {
        // SPLT envelope: LFSTMP, u16 version, u64 canonical length, u64 row
        // count, f64 first and last time, canonical SPLT bytes, then f64 rows.
        constexpr std::array magic{std::byte{'L'}, std::byte{'F'}, std::byte{'S'},
                                   std::byte{'T'}, std::byte{'M'}, std::byte{'P'}};
        constexpr size_t header_bytes = temporal_splat_header_bytes;
        static_assert(std::endian::native == std::endian::little && std::numeric_limits<double>::is_iec559 &&
                      sizeof(TemporalSplatRow) == 30 * 8);

        lfs::Error temporal_error(const lfs::ErrorCode code, const char* detail) {
            return lfs::make_error({
                .code = code,
                .domain = lfs::ErrorDomain::IO,
                .user_message = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

    } // namespace

    namespace {
        constexpr size_t timeline_header = 40, clip_bytes = 64, group_bytes = 16;
        constexpr size_t max_timeline_bytes = 64 * 1024 * 1024;
        constexpr uint64_t quartic_flag = 1, audio_flag = 2, subframe_flag = 4;
        constexpr uint64_t supported_flags = quartic_flag | audio_flag | subframe_flag;
    } // namespace

    lfs::Result<std::shared_ptr<const core::TemporalPlaybackTimeline>>
    decode_playback_timeline(std::span<const std::byte> bytes, size_t rows, core::TemporalSplatTimeRange range,
                             bool embedded_audio, bool fractional_boundaries) {
        using namespace chapter_binary;
        if (bytes.size() < timeline_header || bytes.size() > max_timeline_bytes)
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid SPLT playback timeline length");
        auto result = std::make_shared<core::TemporalPlaybackTimeline>();
        size_t offset = 0;
        const auto next = [&] { const auto v = read_u64(bytes, offset); offset += 8; return v; };
        result->fps = std::bit_cast<double>(next());
        result->frames = std::bit_cast<int64_t>(next());
        result->opacity_cutoff = std::bit_cast<double>(next());
        const auto clips = next(), groups = next();
        if (clips == 0 || clips > (bytes.size() - offset) / clip_bytes ||
            groups > (bytes.size() - offset - clips * clip_bytes) / group_bytes)
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid SPLT playback timeline");
        const auto index = [&] { return std::bit_cast<int64_t>(next()); };
        const auto boundary = [&] {
            return fractional_boundaries ? std::bit_cast<double>(next()) : static_cast<double>(index());
        };
        result->clips.reserve(clips);
        for (size_t i = 0; i < clips; ++i) {
            core::TemporalPlaybackClip c{boundary(), boundary(), boundary(), boundary(), index(), index(), index()};
            const auto smooth = next();
            if (smooth > 1)
                return temporal_error(lfs::ErrorCode::DataLoss, "Invalid SPLT playback clip");
            c.smooth_fade = smooth != 0;
            result->clips.push_back(c);
        }
        result->groups.reserve(groups);
        for (size_t i = 0; i < groups; ++i) {
            const auto count = next();
            const auto clip = index();
            if (clip < -1 || clip > INT32_MAX)
                return temporal_error(lfs::ErrorCode::DataLoss, "Invalid SPLT playback row group");
            result->groups.push_back({static_cast<size_t>(count), static_cast<int>(clip)});
        }
        if (embedded_audio) {
            if (bytes.size() - offset < 8)
                return temporal_error(lfs::ErrorCode::DataLoss, "Missing SPLT audio metadata");
            const auto mime_size = next();
            if (!mime_size || mime_size > 255 || mime_size >= bytes.size() - offset ||
                bytes.size() - offset - mime_size > core::TemporalPlaybackAudio::max_bytes)
                return temporal_error(lfs::ErrorCode::DataLoss, "Invalid SPLT audio extent");
            auto audio = std::make_shared<core::TemporalPlaybackAudio>();
            audio->mime.assign(reinterpret_cast<const char*>(bytes.data() + offset), mime_size);
            offset += mime_size;
            audio->bytes.assign(bytes.begin() + offset, bytes.end());
            offset = bytes.size();
            result->audio = std::move(audio);
        }
        if (offset != bytes.size() || !result->valid(rows, range.first_seconds, range.last_seconds) ||
            (!fractional_boundaries && result->requires_extended_clip_boundaries()))
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid SPLT playback schedule");
        return std::shared_ptr<const core::TemporalPlaybackTimeline>(std::move(result));
    }

    bool has_temporal_splat_prefix(const std::span<const std::byte> bytes) noexcept {
        return bytes.size() >= magic.size() && std::ranges::equal(bytes.first(magic.size()), magic);
    }

    lfs::Result<TemporalSplatPayloadHeader>
    parse_temporal_splat_header(const std::span<const std::byte> bytes, const size_t payload_bytes) {
        using namespace chapter_binary;
        if (bytes.size() < header_bytes || payload_bytes < header_bytes || !has_temporal_splat_prefix(bytes))
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid temporal splat header");
        const auto version = read_u16(bytes, 6);
        if (version < 1 || version > temporal_splat_extended_version)
            return temporal_error(lfs::ErrorCode::Unsupported, "Unsupported temporal splat version");

        const auto envelope_bytes = version == temporal_splat_extended_version ? temporal_splat_extended_header_bytes : header_bytes;
        if (bytes.size() < envelope_bytes || payload_bytes < envelope_bytes)
            return temporal_error(lfs::ErrorCode::DataLoss, "Truncated temporal splat feature flags");
        const auto flags = version == temporal_splat_extended_version ? read_u64(bytes, header_bytes) : 0;
        if (version == temporal_splat_extended_version && (!flags || (flags & ~supported_flags)))
            return temporal_error(lfs::ErrorCode::Unsupported, "Unsupported temporal splat feature flags");
        const auto canonical_length = read_u64(bytes, 8);
        const auto count = read_u64(bytes, 16);
        const auto first = std::bit_cast<double>(read_u64(bytes, 24));
        const auto last = std::bit_cast<double>(read_u64(bytes, 32));
        if (canonical_length == 0 || canonical_length > payload_bytes - envelope_bytes ||
            count == 0 || !core::TemporalSplatTimeRange{first, last}.valid())
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid temporal splat dimensions or time range");

        const size_t motion_bytes = payload_bytes - envelope_bytes - static_cast<size_t>(canonical_length);
        if (count > motion_bytes / sizeof(TemporalSplatRow))
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid temporal splat motion length");
        const auto tail = static_cast<size_t>(motion_bytes - count * sizeof(TemporalSplatRow));
        if ((version == 1 && tail != 0) || (version >= 2 && (tail < timeline_header || tail > max_timeline_bytes)))
            return temporal_error(lfs::ErrorCode::DataLoss, "Invalid temporal splat timeline length");
        return TemporalSplatPayloadHeader{
            static_cast<size_t>(canonical_length),
            static_cast<size_t>(count),
            {first, last},
            tail,
            envelope_bytes,
            (flags & quartic_flag) != 0,
            (flags & audio_flag) != 0,
            (flags & subframe_flag) != 0};
    }

    lfs::Result<TemporalSplatPayloadView>
    TemporalSplatPayloadView::read_envelope(const std::span<const std::byte> bytes) {
        auto header = parse_temporal_splat_header(bytes, bytes.size());
        if (!header)
            return std::move(header).error();
        TemporalSplatPayloadView view{bytes.subspan(header->envelope_bytes, header->canonical_bytes),
                                      bytes.subspan(header->envelope_bytes + header->canonical_bytes, header->row_count * sizeof(TemporalSplatRow)),
                                      header->time_range.first_seconds, header->time_range.last_seconds};
        view.axial_quartic_ = header->axial_quartic;
        if (header->timeline_bytes) {
            auto timeline = decode_playback_timeline(bytes.last(header->timeline_bytes), header->row_count,
                                                     header->time_range, header->embedded_audio,
                                                     header->fractional_boundaries);
            if (!timeline)
                return std::move(timeline).error();
            view.timeline_ = std::move(*timeline);
        }
        return view;
    }

    lfs::Result<TemporalSplatPayloadView> parse_temporal_splat_payload(const std::span<const std::byte> bytes) {
        auto view = TemporalSplatPayloadView::read_envelope(bytes);
        if (!view)
            return std::move(view).error();
        const auto motion = view->motion_rows_;
        for (size_t offset = 0; offset < motion.size(); offset += sizeof(TemporalSplatRow)) {
            TemporalSplatRow row;
            std::memcpy(row.data(), motion.data() + offset, sizeof(row));
            if (!core::valid_playback_motion_row(row, view->axial_quartic_))
                return temporal_error(lfs::ErrorCode::DataLoss, "Invalid temporal splat motion coefficient");
        }
        return view;
    }

    TemporalSplatPlayback TemporalSplatPayloadView::playback() const {
        TemporalSplatPlayback result;
        result.first_seconds = first_seconds_;
        result.last_seconds = last_seconds_;
        result.timeline = timeline_;
        result.rows.resize(row_count());
        std::memcpy(result.rows.data(), motion_rows_.data(), motion_rows_.size());
        return result;
    }

    lfs::Result<std::vector<std::byte>>
    encode_temporal_splat_payload(const std::span<const std::byte> canonical_splat,
                                  const TemporalSplatPlayback& playback) {
        using namespace chapter_binary;
        const bool quartic = std::ranges::any_of(playback.rows, [](const auto& row) {
            return row[2] == core::axial_quartic_motion_tag;
        });
        const bool audio = playback.timeline && playback.timeline->audio;
        const bool subframe = playback.timeline && playback.timeline->requires_extended_clip_boundaries();
        const auto flags = (quartic ? quartic_flag : 0) | (audio ? audio_flag : 0) | (subframe ? subframe_flag : 0);
        const auto envelope_bytes = flags ? temporal_splat_extended_header_bytes : header_bytes;
        size_t payload_bytes = 0;
        size_t total_bytes = 0;
        if (canonical_splat.empty() || playback.rows.empty() ||
            (playback.timeline && !playback.timeline->valid(playback.rows.size(), playback.first_seconds, playback.last_seconds)) ||
            !core::TemporalSplatTimeRange{playback.first_seconds, playback.last_seconds}.valid() ||
            (quartic && !playback.timeline) ||
            !std::ranges::all_of(playback.rows, [&](const auto& row) { return core::valid_playback_motion_row(row, quartic); }) ||
            !checked_mul(playback.rows.size(), sizeof(TemporalSplatRow), payload_bytes) ||
            !checked_add(payload_bytes, canonical_splat.size(), total_bytes) ||
            !checked_add(total_bytes, envelope_bytes, total_bytes))
            return temporal_error(lfs::ErrorCode::InvalidArgument, "Invalid temporal splat playback data");

        const size_t timeline_start = total_bytes;
        if (const auto& t = playback.timeline) {
            size_t clips{}, groups{};
            if (!checked_mul(t->clips.size(), clip_bytes, clips) || !checked_mul(t->groups.size(), group_bytes, groups) ||
                !checked_add(total_bytes, timeline_header, total_bytes) || !checked_add(total_bytes, clips, total_bytes) ||
                !checked_add(total_bytes, groups, total_bytes) ||
                (t->audio && (!checked_add(total_bytes, 8 + t->audio->mime.size(), total_bytes) ||
                              !checked_add(total_bytes, t->audio->bytes.size(), total_bytes))) ||
                total_bytes - timeline_start > max_timeline_bytes)
                return temporal_error(lfs::ErrorCode::InvalidArgument, "Invalid temporal splat timeline length");
        }
        std::vector<std::byte> bytes(total_bytes);
        std::ranges::copy(magic, bytes.begin());
        const uint16_t version = flags ? temporal_splat_extended_version : playback.timeline ? 2
                                                                                             : 1;
        write_u16(bytes, 6, version);
        if (flags)
            write_u64(bytes, header_bytes, flags);
        write_u64(bytes, 8, canonical_splat.size());
        write_u64(bytes, 16, playback.rows.size());
        write_u64(bytes, 24, std::bit_cast<std::uint64_t>(playback.first_seconds));
        write_u64(bytes, 32, std::bit_cast<std::uint64_t>(playback.last_seconds));
        std::memcpy(bytes.data() + envelope_bytes, canonical_splat.data(), canonical_splat.size());
        std::memcpy(bytes.data() + envelope_bytes + canonical_splat.size(), playback.rows.data(), payload_bytes);
        if (const auto& t = playback.timeline) {
            size_t offset = timeline_start;
            const auto put = [&](uint64_t v) { write_u64(bytes, offset, v); offset += 8; };
            const auto put_boundary = [&](double value) {
                put(subframe ? std::bit_cast<uint64_t>(value) : static_cast<uint64_t>(value));
            };
            put(std::bit_cast<uint64_t>(t->fps));
            put(t->frames);
            put(std::bit_cast<uint64_t>(t->opacity_cutoff));
            put(t->clips.size());
            put(t->groups.size());
            for (const auto& c : t->clips) {
                put_boundary(c.active_start);
                put_boundary(c.active_end);
                put_boundary(c.core_start);
                put_boundary(c.core_end);
                put(c.local_origin);
                put(c.fade_in);
                put(c.fade_out);
                put(c.smooth_fade);
            }
            for (const auto& g : t->groups) {
                put(g.rows);
                put(static_cast<uint64_t>(g.clip));
            }
            if (t->audio) {
                put(t->audio->mime.size());
                std::memcpy(bytes.data() + offset, t->audio->mime.data(), t->audio->mime.size());
                std::memcpy(bytes.data() + offset + t->audio->mime.size(), t->audio->bytes.data(), t->audio->bytes.size());
            }
        }
        return bytes;
    }
} // namespace lfs::io::project
