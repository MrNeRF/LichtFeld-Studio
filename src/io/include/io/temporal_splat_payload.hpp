/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/temporal_playback.hpp"
#include "core/temporal_splat_row.hpp"
#include <memory>

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace lfs::io::project {
    using lfs::core::TemporalSplatRow;

    inline constexpr size_t temporal_splat_header_bytes = 40;
    inline constexpr uint16_t temporal_splat_subframe_version = 5;
    inline constexpr uint16_t temporal_splat_subframe_audio_version = 6;

    [[nodiscard]] inline constexpr bool temporal_splat_version_has_audio(uint16_t version) noexcept {
        return version == 4 || version == temporal_splat_subframe_audio_version;
    }

    struct TemporalSplatPayloadHeader {
        size_t canonical_bytes;
        size_t row_count;
        core::TemporalSplatTimeRange time_range;
        size_t timeline_bytes{};
        bool axial_quartic{};
        bool embedded_audio{};
        bool fractional_boundaries{};
    };

    [[nodiscard]] LFS_IO_API lfs::Result<TemporalSplatPayloadHeader>
    parse_temporal_splat_header(std::span<const std::byte> header, size_t payload_bytes);

    struct TemporalSplatPlayback {
        double first_seconds = 0.0;
        double last_seconds = 0.0;
        std::vector<TemporalSplatRow> rows;
        std::shared_ptr<const core::TemporalPlaybackTimeline> timeline;
    };

    [[nodiscard]] LFS_IO_API lfs::Result<std::shared_ptr<const core::TemporalPlaybackTimeline>>
    decode_playback_timeline(std::span<const std::byte> bytes, size_t rows, core::TemporalSplatTimeRange range,
                             bool embedded_audio, bool fractional_boundaries);

    class LFS_IO_API TemporalSplatPayloadView;

    [[nodiscard]] LFS_IO_API lfs::Result<TemporalSplatPayloadView>
    parse_temporal_splat_payload(std::span<const std::byte> bytes);

    // Borrowed view of a validated payload. The caller retains the backing bytes.
    class LFS_IO_API TemporalSplatPayloadView {
    public:
        [[nodiscard]] std::span<const std::byte> canonical_splat() const noexcept { return canonical_splat_; }
        [[nodiscard]] size_t row_count() const noexcept { return motion_rows_.size() / sizeof(TemporalSplatRow); }
        [[nodiscard]] TemporalSplatPlayback playback() const;

    private:
        friend class SplatChapterPayload;
        static lfs::Result<TemporalSplatPayloadView> read_envelope(std::span<const std::byte> bytes);
        friend lfs::Result<TemporalSplatPayloadView>
        parse_temporal_splat_payload(std::span<const std::byte> bytes);
        TemporalSplatPayloadView(std::span<const std::byte> canonical_splat,
                                 std::span<const std::byte> motion_rows,
                                 double first_seconds, double last_seconds) noexcept
            : canonical_splat_(canonical_splat), motion_rows_(motion_rows), first_seconds_(first_seconds), last_seconds_(last_seconds) {}

        std::span<const std::byte> canonical_splat_;
        std::span<const std::byte> motion_rows_;
        double first_seconds_;
        double last_seconds_;
        std::shared_ptr<const core::TemporalPlaybackTimeline> timeline_;
        bool axial_quartic_{};
    };

    [[nodiscard]] LFS_IO_API bool has_temporal_splat_prefix(std::span<const std::byte> bytes) noexcept;

    [[nodiscard]] LFS_IO_API lfs::Result<std::vector<std::byte>>
    encode_temporal_splat_payload(std::span<const std::byte> canonical_splat,
                                  const TemporalSplatPlayback& playback);
} // namespace lfs::io::project
