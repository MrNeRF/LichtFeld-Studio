/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <io/pcd.hpp>
#include <io/tersus_capture_io.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

namespace {
    using namespace lfs::io;

    TEST(CaptureIoTest, LoadBinaryPcdAndTersusPreviewCloud) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_pcd";
        std::filesystem::create_directories(dir);
        const auto pcd_path = dir / "preview.pcd";
        {
            std::ofstream out(pcd_path, std::ios::binary);
            out << "VERSION .7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
                   "WIDTH 4\nHEIGHT 1\nPOINTS 4\nDATA binary\n";
            for (int i = 0; i < 4; ++i) {
                float xyz[3] = {float(i + 1), 2.0f, 3.0f};
                uint32_t rgb = (0x10u << 16) | (0x20u << 8) | 0x30u;
                out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
                out.write(reinterpret_cast<const char*>(&rgb), sizeof(rgb));
            }
        }

        const auto raw = loadBinaryPcd(pcd_path, 2);
        ASSERT_EQ(raw.total_points_in_file, 4u);
        ASSERT_EQ(raw.positions.shape()[0], 2u);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[0], 1.0f);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[1], 2.0f);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[2], 3.0f);
        EXPECT_EQ(raw.colors.ptr<uint8_t>()[0], 0x10u);
        EXPECT_EQ(raw.colors.ptr<uint8_t>()[1], 0x20u);
        EXPECT_EQ(raw.colors.ptr<uint8_t>()[2], 0x30u);

        // Tersus preview applies Z-up world -> Y-down dataset rotation (-y, -z, x)
        const auto ds = loadTersusPreviewCloud(pcd_path, 4);
        ASSERT_EQ(ds.positions.shape()[0], 1u);
        EXPECT_FLOAT_EQ(ds.positions.ptr<float>()[0], -2.0f);
        EXPECT_FLOAT_EQ(ds.positions.ptr<float>()[1], -3.0f);
        EXPECT_FLOAT_EQ(ds.positions.ptr<float>()[2], 1.0f);
        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadTersusMetadataYamlAndOdometryAtRestSpan) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_tersus";
        std::filesystem::create_directories(dir);

        const auto yaml_path = dir / "metadata.yaml";
        {
            std::ofstream out(yaml_path, std::ios::binary);
            out << "project:\r\n"
                   "  start_time: 2026-12-03T11:18:17+01:00\r\n"
                   "  duration: 00:06:20\r\n"
                   "  image_num: \"1518 \"\r\n";
        }
        const auto meta = loadTersusMetadataYaml(yaml_path);
        EXPECT_EQ(meta.start_time, "2026-12-03T11:18:17+01:00");
        EXPECT_EQ(meta.duration, "00:06:20");
        EXPECT_EQ(meta.image_num, 1518);

        {
            std::ofstream out(yaml_path, std::ios::binary);
            out << "project:\r\n  image_num: 2147483648\r\n";
        }
        EXPECT_EQ(loadTersusMetadataYaml(yaml_path).image_num, 0);

        {
            std::ofstream out(yaml_path, std::ios::binary);
            out << "project:\r\n  image_num: 1518oops\r\n";
        }
        EXPECT_EQ(loadTersusMetadataYaml(yaml_path).image_num, 0);

        const auto csv_path = dir / "odom-realtime.csv";
        {
            std::ofstream out(csv_path, std::ios::binary);
            out << "1000000000,invalid,0,0\r\n1000000000,1e999,0,0\r\n1000000000,1.25oops,0,0\r\n";
            const uint64_t t0 = 1'000'000'000ULL;
            // 3s walking at 1 m/s then 4s stationary
            for (int i = 0; i <= 70; ++i) {
                const uint64_t t_ns = t0 + uint64_t(i) * 100'000'000ULL;
                const double x = i <= 30 ? (0.1 * double(i)) : 3.0;
                out << t_ns << "," << x << " ,0,0,0,0,0,1 \r\n";
            }
        }
        const auto odom = loadTersusOdometry(csv_path, 1'000'000'000ULL);
        EXPECT_EQ(odom.samples.size(), 71u);
        EXPECT_NEAR(odom.path_length_m, 3.0, 0.05);
        ASSERT_FALSE(odom.at_rest_spans.empty());
        EXPECT_GE(odom.at_rest_spans.back().second - odom.at_rest_spans.back().first, 2.5);
        std::filesystem::remove_all(dir);
    }
} // namespace
