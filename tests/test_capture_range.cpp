/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "io/capture_range.hpp"

#include <array>
#include <vector>

namespace {

    using namespace lfs::io;

    TEST(CaptureRangeTest, TrimExcludeMergeAndRestore) {
        CaptureRange range;
        range.reset(100.0);
        EXPECT_TRUE(range.isDefault(100.0));

        range.setIn(5.0, 100.0);
        range.setOut(95.0, 100.0);
        EXPECT_FALSE(range.isDefault(100.0));
        EXPECT_FALSE(range.isTimeKept(4.5));
        EXPECT_TRUE(range.isTimeKept(5.0));
        EXPECT_TRUE(range.isTimeKept(95.0));
        EXPECT_FALSE(range.isTimeKept(95.5));

        range.excludeSpan(20.0, 30.0, 100.0);
        range.excludeSpan(28.0, 40.0, 100.0);
        ASSERT_EQ(range.excluded_spans.size(), 1u);
        EXPECT_DOUBLE_EQ(range.excluded_spans[0].start, 20.0);
        EXPECT_DOUBLE_EQ(range.excluded_spans[0].end, 40.0);
        EXPECT_TRUE(range.isTimeExcluded(25.0));
        EXPECT_FALSE(range.isTimeKept(25.0));

        // Restore middle of exclusion -> splits into two spans
        range.restoreSpan(25.0, 35.0);
        ASSERT_EQ(range.excluded_spans.size(), 2u);
        EXPECT_DOUBLE_EQ(range.excluded_spans[0].start, 20.0);
        EXPECT_DOUBLE_EQ(range.excluded_spans[0].end, 25.0);
        EXPECT_DOUBLE_EQ(range.excluded_spans[1].start, 35.0);
        EXPECT_DOUBLE_EQ(range.excluded_spans[1].end, 40.0);
        EXPECT_TRUE(range.isTimeKept(30.0));

        const auto kept = range.keptSegments(100.0);
        ASSERT_EQ(kept.size(), 3u);
        EXPECT_DOUBLE_EQ(kept[0].start, 5.0);
        EXPECT_DOUBLE_EQ(kept[0].end, 20.0);
        EXPECT_DOUBLE_EQ(kept[1].start, 25.0);
        EXPECT_DOUBLE_EQ(kept[1].end, 35.0);
        EXPECT_DOUBLE_EQ(kept[2].start, 40.0);
        EXPECT_DOUBLE_EQ(kept[2].end, 95.0);
    }

    TEST(CaptureRangeTest, SplitOrJoinAtTogglesCut) {
        CaptureRange range;
        range.reset(60.0);
        range.splitOrJoinAt(30.0, 60.0, 1.0);
        ASSERT_EQ(range.excluded_spans.size(), 1u);
        EXPECT_DOUBLE_EQ(range.excluded_spans[0].start, 29.0);
        EXPECT_DOUBLE_EQ(range.excluded_spans[0].end, 31.0);

        range.splitOrJoinAt(30.0, 60.0, 1.0);
        EXPECT_TRUE(range.excluded_spans.empty());
    }

    TEST(CaptureRangeTest, SelectFrameIndicesAllDensityModes) {
        std::vector<double> times;
        std::vector<std::array<double, 3>> positions;
        std::vector<double> sharpness;
        for (int i = 0; i < 20; ++i) {
            times.push_back(i * 0.5); // 0.0 .. 9.5 s
            positions.push_back({i * 0.25, 0.0, 0.0});
            sharpness.push_back(static_cast<double>(i % 4));
        }

        CaptureRange range;
        range.reset(9.5);
        range.excludeSpan(3.0, 4.5, 9.5); // excludes indices 6, 7, 8, 9

        // All
        range.density = CaptureDensityMode::All;
        const auto all_idx = range.selectFrameIndices(times);
        EXPECT_EQ(all_idx.size(), 16u);
        for (size_t idx : all_idx) {
            EXPECT_TRUE(idx < 6 || idx > 9);
        }

        // EveryNth
        range.density = CaptureDensityMode::EveryNth;
        range.every_n = 2;
        const auto nth_idx = range.selectFrameIndices(times);
        EXPECT_EQ(nth_idx.size(), 8u);

        // ByDistance (0.5 m step along x with 0.25 m/frame -> every 2 frames)
        range.density = CaptureDensityMode::ByDistance;
        range.min_distance_m = 0.5;
        range.min_angle_deg = 90.0;
        const auto dist_idx = range.selectFrameIndices(times, positions);
        EXPECT_GE(dist_idx.size(), 7u);
        EXPECT_LE(dist_idx.size(), 9u);

        // Fps (1.0 fps over 0.5 s spacing)
        range.density = CaptureDensityMode::Fps;
        range.target_fps = 1.0;
        const auto fps_idx = range.selectFrameIndices(times);
        EXPECT_GE(fps_idx.size(), 7u);
        EXPECT_LE(fps_idx.size(), 9u);

        // SharpestInWindow (1.0 fps -> picks sharpest per 1.0 s window)
        range.density = CaptureDensityMode::SharpestInWindow;
        range.target_fps = 1.0;
        const auto sharp_idx = range.selectFrameIndices(times, {}, {}, sharpness);
        EXPECT_FALSE(sharp_idx.empty());
        for (size_t idx : sharp_idx) {
            EXPECT_TRUE(idx < 6 || idx > 9);
        }
    }

    TEST(CaptureRangeTest, ResolvedClipDensityHandlesPerClipModesAndParams) {
        CaptureRange range;
        range.reset(30.0);
        range.density = CaptureDensityMode::All;
        range.every_n = 2;
        range.target_fps = 5.0;
        range.clip_density = {
            {0, CaptureDensityMode::EveryNth},
            {100, CaptureDensityMode::Fps},
            {200, CaptureDensityMode::EveryNth},
        };
        range.clip_density_param = {
            {0, 4.0},
            {100, 1.5},
        };

        const auto [m0, p0] = range.resolvedClipDensity(0);
        EXPECT_EQ(m0, CaptureDensityMode::EveryNth);
        EXPECT_DOUBLE_EQ(p0, 4.0);

        const auto [m100, p100] = range.resolvedClipDensity(100);
        EXPECT_EQ(m100, CaptureDensityMode::Fps);
        EXPECT_DOUBLE_EQ(p100, 1.5);

        // Omitted clip_density_param falls back to global every_n / target_fps.
        const auto [m200, p200] = range.resolvedClipDensity(200);
        EXPECT_EQ(m200, CaptureDensityMode::EveryNth);
        EXPECT_DOUBLE_EQ(p200, 2.0);

        // Clip without override uses base density.
        const auto [m300, p300] = range.resolvedClipDensity(300);
        EXPECT_EQ(m300, CaptureDensityMode::All);
        EXPECT_DOUBLE_EQ(p300, 0.0);

        range.reset(30.0);
        EXPECT_TRUE(range.clip_density.empty());
        EXPECT_TRUE(range.clip_density_param.empty());
        EXPECT_TRUE(range.isDefault(30.0));
    }

} // namespace
