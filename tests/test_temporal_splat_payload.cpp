/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/temporal_splat_payload.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <ranges>

namespace {
    using namespace lfs::io::project;
    constexpr std::array canonical{std::byte{0x01}, std::byte{0x02}, std::byte{0x03}};

    TEST(TemporalSplatPayload, PreservesPlaybackRangeAndEveryCoefficient) {
        TemporalSplatPlayback input{.first_seconds = 0.125, .last_seconds = 3.75};
        input.rows.resize(2);
        for (size_t i = 0; i < input.rows[0].size(); ++i) {
            input.rows[0][i] = static_cast<double>(i) / 7.0;
            input.rows[1][i] = -input.rows[0][i];
        }
        input.rows[0][2] = 0.0;
        input.rows[1][2] = 1.0;
        auto encoded = encode_temporal_splat_payload(canonical, input);
        ASSERT_TRUE(encoded);
        auto view = parse_temporal_splat_payload(*encoded);
        ASSERT_TRUE(view);
        EXPECT_TRUE(std::ranges::equal(view->canonical_splat(), canonical));
        EXPECT_EQ(view->row_count(), 2u);
        const auto decoded = view->playback();
        EXPECT_EQ(decoded.first_seconds, input.first_seconds);
        EXPECT_EQ(decoded.last_seconds, input.last_seconds);
        EXPECT_EQ(decoded.rows, input.rows);
        EXPECT_FALSE(has_temporal_splat_prefix(canonical));
    }

    TEST(TemporalSplatPayload, RejectsInvalidSizesTimesAndVersions) {
        TemporalSplatPlayback playback{.first_seconds = 0.0, .last_seconds = 1.0, .rows = {TemporalSplatRow{}}};
        auto encoded = encode_temporal_splat_payload(canonical, playback);
        ASSERT_TRUE(encoded);
        const auto truncated = std::span<const std::byte>(*encoded).first(encoded->size() - 1);
        EXPECT_FALSE(parse_temporal_splat_payload(truncated));
        auto future = *encoded;
        future[6] = std::byte{2};
        const auto missing_timeline = parse_temporal_splat_payload(future);
        ASSERT_FALSE(missing_timeline);
        EXPECT_EQ(missing_timeline.error().code(), lfs::ErrorCode::DataLoss);
        future[6] = std::byte{temporal_splat_extended_version};
        std::fill_n(future.begin() + temporal_splat_header_bytes, 8, std::byte{0});
        future[temporal_splat_header_bytes] = std::byte{2};
        const auto missing_audio_timeline = parse_temporal_splat_payload(future);
        ASSERT_FALSE(missing_audio_timeline);
        EXPECT_EQ(missing_audio_timeline.error().code(), lfs::ErrorCode::DataLoss);
        future[6] = std::byte{4};
        const auto unsupported = parse_temporal_splat_payload(future);
        ASSERT_FALSE(unsupported);
        EXPECT_EQ(unsupported.error().code(), lfs::ErrorCode::Unsupported);

        auto invalid_count = *encoded;
        invalid_count[23] = std::byte{0xff};
        EXPECT_FALSE(parse_temporal_splat_payload(invalid_count));
        auto invalid_canonical_length = *encoded;
        invalid_canonical_length[15] = std::byte{0xff};
        const auto bad_length = parse_temporal_splat_payload(invalid_canonical_length);
        ASSERT_FALSE(bad_length);
        EXPECT_EQ(bad_length.error().code(), lfs::ErrorCode::DataLoss);
        auto nonfinite = *encoded;
        for (size_t i = 0; i < sizeof(double); ++i)
            nonfinite[40 + canonical.size() + i] = std::byte{0xff};
        EXPECT_FALSE(parse_temporal_splat_payload(nonfinite));

        playback.rows[0][2] = 0.5;
        EXPECT_FALSE(encode_temporal_splat_payload(canonical, playback));
        playback.rows[0][2] = 0.0;
        playback.last_seconds = std::numeric_limits<double>::infinity();
        EXPECT_FALSE(encode_temporal_splat_payload(canonical, playback));
    }

    TEST(TemporalSplatPayload, PreservesSubframeBoundariesAndFade) {
        TemporalSplatPlayback input{.first_seconds = 0, .last_seconds = 1, .rows = {TemporalSplatRow{}}};
        auto timeline = std::make_shared<lfs::core::TemporalPlaybackTimeline>();
        timeline->fps = 2;
        timeline->frames = 3;
        timeline->clips = {{0.25, 2.75, 1.25, 2.25, 0, 1, 0}};
        timeline->groups = {{1, 0}};
        input.timeline = timeline;
        const auto encoded = encode_temporal_splat_payload(canonical, input);
        ASSERT_TRUE(encoded);
        EXPECT_EQ(encoded->at(6), std::byte{temporal_splat_extended_version});
        // SPLT v3 uses mask 2 for fractional clip boundaries.
        EXPECT_EQ(encoded->at(temporal_splat_header_bytes), std::byte{2});
        const auto decoded = parse_temporal_splat_payload(*encoded);
        ASSERT_TRUE(decoded);
        const auto output = decoded->playback().timeline;
        ASSERT_TRUE(output);
        EXPECT_DOUBLE_EQ(output->clips.front().active_start, 0.25);
        EXPECT_DOUBLE_EQ(output->clips.front().active_end, 2.75);
        EXPECT_DOUBLE_EQ(output->clips.front().opacity(0.75), 0.5);
        EXPECT_DOUBLE_EQ(output->clips.front().opacity(2.75), 0);
        auto unknown_feature = *encoded;
        unknown_feature[temporal_splat_header_bytes] |= std::byte{0x80};
        const auto unsupported = parse_temporal_splat_payload(unknown_feature);
        ASSERT_FALSE(unsupported);
        EXPECT_EQ(unsupported.error().code(), lfs::ErrorCode::Unsupported);
        auto invalid_boundary = *encoded;
        std::fill_n(invalid_boundary.begin() + temporal_splat_extended_header_bytes +
                        canonical.size() + sizeof(TemporalSplatRow) + 40,
                    sizeof(double), std::byte{0xff});
        EXPECT_FALSE(parse_temporal_splat_payload(invalid_boundary));
    }
} // namespace
