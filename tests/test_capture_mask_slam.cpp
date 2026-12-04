/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "slam/capture_mask.hpp"
#include "slam/session.hpp"
#include "slam/tersus_mvp_s1.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

    using namespace lfs::slam;

    TEST(CaptureMaskSlamTest, UnifiedMaskRejectsEveryMaskedPixelAndComposesNativeMask) {
        constexpr int kSize = 100;
        CaptureMaskSpec spec;
        spec.enable_lens_circle = true;
        spec.lens_circle_radius_fraction = 0.455;
        spec.enable_rim_occluder = false;

        // Static mask on lens 0 blocks top-left quadrant inside circle (x in [25..45], y in [25..45])
        auto static_t = lfs::core::Tensor::full({kSize, kSize}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto* sp = static_t.ptr<uint8_t>();
        for (int y = 25; y <= 45; ++y)
            for (int x = 25; x <= 45; ++x)
                sp[y * kSize + x] = 0;
        spec.static_lens_valid_mask[0] = std::move(static_t);

        // Per-frame mask on lens 0, frame 3 blocks [55..75] x [55..75]
        auto frame_t = lfs::core::Tensor::full({kSize, kSize}, 255.0f, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto* fp = frame_t.ptr<uint8_t>();
        for (int y = 55; y <= 75; ++y)
            for (int x = 55; x <= 75; ++x)
                fp[y * kSize + x] = 0;
        spec.frame_valid_masks[0][3] = std::move(frame_t);

        EXPECT_TRUE(spec.hasExternalMasks());

        // Built-in fisheye circle mask
        const auto circle = buildFisheyeCircleMask(kSize, kSize, 50.0, 50.0, 0.455);
        ASSERT_TRUE(circle.is_valid());
        const auto* cp = circle.ptr<uint8_t>();

        // Test every candidate keypoint in a dense grid on frame 3:
        // 0 keypoints inside static mask, per-frame mask, or outside circle may pass isPixelValid.
        int rejected = 0;
        int accepted_inside_mask = 0;
        int accepted_valid = 0;
        for (int y = 0; y < kSize; ++y) {
            for (int x = 0; x < kSize; ++x) {
                const double u = (x + 0.5) / double(kSize);
                const double v = (y + 0.5) / double(kSize);
                const bool ok = spec.isPixelValid(0, 3, u, v, cp, kSize, kSize, 0);
                const bool in_static = (x >= 25 && x <= 45 && y >= 25 && y <= 45);
                const bool in_frame = (x >= 55 && x <= 75 && y >= 55 && y <= 75);
                const bool in_circle = (cp[y * kSize + x] != 0);
                const bool should_be_masked = in_static || in_frame || !in_circle;
                if (ok) {
                    ++accepted_valid;
                    if (should_be_masked)
                        ++accepted_inside_mask;
                } else {
                    ++rejected;
                }
            }
        }
        EXPECT_GT(rejected, 0);
        EXPECT_GT(accepted_valid, 0);
        EXPECT_EQ(accepted_inside_mask, 0);

        // On frame 4 (no per-frame mask), [65, 65] should be valid while static [35, 35] stays rejected
        EXPECT_FALSE(spec.isPixelValid(0, 4, 0.355, 0.355, cp, kSize, kSize, 0));
        EXPECT_TRUE(spec.isPixelValid(0, 4, 0.655, 0.655, cp, kSize, kSize, 0));

        // Compose native 200x200 mask for export and verify exact 0/255 values
        const auto base_native = buildFisheyeCircleMask(200, 200, 100.0, 100.0, 0.455);
        const auto unified = spec.composeNativeValidMask(0, 3, 200, 200, base_native);
        ASSERT_TRUE(unified.is_valid());
        ASSERT_EQ(unified.shape()[0], 200u);
        ASSERT_EQ(unified.shape()[1], 200u);
        const auto* up = unified.ptr<uint8_t>();
        EXPECT_EQ(up[70 * 200 + 70], 0u);   // inside static mask
        EXPECT_EQ(up[130 * 200 + 130], 0u); // inside frame 3 mask
        EXPECT_EQ(up[2 * 200 + 2], 0u);     // outside fisheye circle
        EXPECT_EQ(up[100 * 200 + 100], 255u);
    }

    TEST(CaptureMaskSlamTest, SnapshotHygieneAndPhaseNames) {
        EXPECT_EQ(slamPhaseName(SlamPhase::Idle), "idle");
        EXPECT_EQ(slamPhaseName(SlamPhase::Initializing), "initializing");
        EXPECT_EQ(slamPhaseName(SlamPhase::Tracking), "tracking");
        EXPECT_EQ(slamPhaseName(SlamPhase::LoopClosure), "loop_closure");
        EXPECT_EQ(slamPhaseName(SlamPhase::Refining), "refining");
        EXPECT_EQ(slamPhaseName(SlamPhase::Colorizing), "colorizing");
        EXPECT_EQ(slamPhaseName(SlamPhase::Finished), "finished");
        EXPECT_EQ(slamPhaseName(SlamPhase::Stopped), "stopped");
        EXPECT_EQ(slamPhaseName(SlamPhase::Error), "error");

        Snapshot snap;
        EXPECT_EQ(snap.phase, SlamPhase::Idle);
        EXPECT_DOUBLE_EQ(snap.lidar_rmse_m, 0.0);
        EXPECT_DOUBLE_EQ(snap.reprojection_median_px, 0.0);
        EXPECT_EQ(snap.masked_keypoints_rejected, 0u);
        EXPECT_EQ(snap.masked_keypoints_in_mask, 0u);
    }

    TEST(CaptureMaskSlamTest, OdometryAndBinaryPcdLoaders) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_tersus_loaders";
        std::filesystem::create_directories(dir);

        // Synthetic Tersus odom-realtime.csv: walk 10 m over 10 s, then stand still for 4 s
        const auto odom_path = dir / "odom-realtime.csv";
        {
            std::ofstream out(odom_path);
            out << "timestamp,x,y,z,qx,qy,qz,qw\n";
            for (int i = 0; i <= 140; ++i) {
                const uint64_t ts_ns = 100'000'000'000ULL + uint64_t(i) * 100'000'000ULL;
                const double x = (i <= 100) ? (i * 0.1) : 10.0;
                out << ts_ns << "," << x << ",0.0,0.0,0,0,0,1\n";
            }
        }
        const auto odo = loadTersusOdometry(odom_path, 100'000'000'000ULL);
        EXPECT_NEAR(odo.path_length_m, 10.0, 0.15);
        ASSERT_FALSE(odo.at_rest_spans.empty());
        EXPECT_GE(odo.at_rest_spans.back().first, 9.5);
        EXPECT_LE(odo.at_rest_spans.back().second, 14.1);

        // Synthetic binary Preview.pcd with 4 points
        const auto pcd_path = dir / "Preview.pcd";
        {
            std::ofstream out(pcd_path, std::ios::binary | std::ios::trunc);
            const std::string header =
                "# .PCD v0.7\n"
                "VERSION 0.7\n"
                "FIELDS x y z rgb\n"
                "SIZE 4 4 4 4\n"
                "TYPE F F F F\n"
                "COUNT 1 1 1 1\n"
                "WIDTH 4\n"
                "HEIGHT 1\n"
                "POINTS 4\n"
                "DATA binary\n";
            out.write(header.data(), std::streamsize(header.size()));
            for (int i = 0; i < 4; ++i) {
                const float xyz[3] = {float(i), float(i * 2), 1.0f};
                const uint32_t packed = (uint32_t(10 + i) << 16) | (uint32_t(20 + i) << 8) | uint32_t(30 + i);
                out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
                out.write(reinterpret_cast<const char*>(&packed), sizeof(packed));
            }
        }
        const auto cloud = loadBinaryPcd(pcd_path, 1);
        ASSERT_TRUE(cloud.positions.is_valid());
        ASSERT_TRUE(cloud.colors.is_valid());
        EXPECT_EQ(cloud.positions.shape()[0], 4u);
        EXPECT_EQ(cloud.colors.shape()[0], 4u);
        const auto* cptr = cloud.colors.ptr<uint8_t>();
        EXPECT_EQ(cptr[0], 10u);
        EXPECT_EQ(cptr[1], 20u);
        EXPECT_EQ(cptr[2], 30u);

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

} // namespace
