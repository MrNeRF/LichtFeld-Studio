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
        EXPECT_EQ(odom.rtk_ppk_fixed_samples, 0u);
        EXPECT_TRUE(odom.control_points.empty());
        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadTersusOdometryFullElevenColumnsControlPointsAndBackwardCompat) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_odom11";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const uint64_t t0 = 1'760'000'000'000'000'000ULL;

        // 1. Full 11-column CSV: quaternion, points, rtk_ppk_fix, and coalesced ctrl_pt_idx visits.
        const auto csv11 = dir / "odom11.csv";
        {
            std::ofstream out(csv11, std::ios::binary);
            out << "#timestamp, x, y, z, q_x, q_y, q_z, q_w, pts, rtk_ppk_fix, ctrl_pt_idx\n";
            // Sample 0: non-GCP, unnormalized 90 deg yaw quaternion (0, 0, 1, 1) -> (0, 0, sqrt(0.5), sqrt(0.5))
            out << (t0 + 0ULL) << ", 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1200, 1, 0\n";
            // Samples 1..5: ctrl_pt_idx = 1 (5 samples, including one noisy outlier at sample 3)
            out << (t0 + 100'000'000ULL) << ", 1.0, 2.0, 0.5, 0, 0, 0, 1, 1250, 1, 1\n";
            out << (t0 + 200'000'000ULL) << ", 1.02, 2.01, 0.51, 0, 0, 0, 1, 1260, 1, 1\n";
            out << (t0 + 300'000'000ULL) << ", 9.9, -9.9, 5.0, 0, 0, 0, 1, 1270, 0, 1\n";
            out << (t0 + 400'000'000ULL) << ", 1.01, 1.99, 0.49, 0, 0, 0, 1, 1280, 1, 1\n";
            out << (t0 + 500'000'000ULL) << ", 0.99, 2.02, 0.50, 0, 0, 0, 1, 1290, 1, 1\n";
            // Sample 6: transition between control points
            out << (t0 + 600'000'000ULL) << ", 3.0, 4.0, 0.5, 0, 0, 0, 1, 1300, 0, 0\n";
            // Samples 7..9: ctrl_pt_idx = 2 (3 samples)
            out << (t0 + 700'000'000ULL) << ", 5.0, -1.0, 1.0, 0, 0, 0, 1, 1310, 1, 2\n";
            out << (t0 + 800'000'000ULL) << ", 5.2, -1.2, 1.1, 0, 0, 0, 1, 1320, 1, 2\n";
            out << (t0 + 900'000'000ULL) << ", 5.4, -1.4, 1.2, 0, 0, 0, 1, 1330, 0, 2\n";
            // Samples 10..11: revisit ctrl_pt_idx = 1 (even count = 2 samples)
            out << (t0 + 1'000'000'000ULL) << ", 1.0, 2.0, 0.4, 0, 0, 0, 1, 1340, 1, 1\n";
            out << (t0 + 1'100'000'000ULL) << ", 1.2, 2.2, 0.6, 0, 0, 0, 1, 1350, 0, 1\n";
        }
        const auto odom11 = loadTersusOdometry(csv11, t0);
        ASSERT_EQ(odom11.samples.size(), 12u);
        EXPECT_NEAR(odom11.samples[0].quat_xyzw[2], std::sqrt(0.5), 1e-9);
        EXPECT_NEAR(odom11.samples[0].quat_xyzw[3], std::sqrt(0.5), 1e-9);
        EXPECT_NEAR(odom11.samples[0].yaw_rad, 1.57079632679, 1e-6);
        EXPECT_EQ(odom11.samples[0].points, 1200);
        EXPECT_EQ(odom11.samples[0].rtk_ppk_fix, 1);
        EXPECT_EQ(odom11.samples[0].ctrl_pt_idx, 0);
        EXPECT_EQ(odom11.rtk_ppk_fixed_samples, 8u);

        ASSERT_EQ(odom11.control_points.size(), 3u);
        // Visit 0: ctrl_pt_idx=1, 5 samples, median immune to outlier (9.9, -9.9, 5.0)
        EXPECT_EQ(odom11.control_points[0].ctrl_pt_idx, 1);
        EXPECT_EQ(odom11.control_points[0].sample_count, 5u);
        EXPECT_NEAR(odom11.control_points[0].start_time_s, 0.1, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].end_time_s, 0.5, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].pos_world[0], 1.01, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].pos_world[1], 2.00, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].pos_world[2], 0.50, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].pos_dataset[0], -2.00, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].pos_dataset[1], -0.50, 1e-6);
        EXPECT_NEAR(odom11.control_points[0].pos_dataset[2], 1.01, 1e-6);

        // Visit 1: ctrl_pt_idx=2, 3 samples
        EXPECT_EQ(odom11.control_points[1].ctrl_pt_idx, 2);
        EXPECT_EQ(odom11.control_points[1].sample_count, 3u);
        EXPECT_NEAR(odom11.control_points[1].pos_world[0], 5.2, 1e-6);
        EXPECT_NEAR(odom11.control_points[1].pos_world[1], -1.2, 1e-6);
        EXPECT_NEAR(odom11.control_points[1].pos_world[2], 1.1, 1e-6);

        // Visit 2: revisit ctrl_pt_idx=1, 2 samples (exact even median)
        EXPECT_EQ(odom11.control_points[2].ctrl_pt_idx, 1);
        EXPECT_EQ(odom11.control_points[2].sample_count, 2u);
        EXPECT_NEAR(odom11.control_points[2].pos_world[0], 1.1, 1e-6);
        EXPECT_NEAR(odom11.control_points[2].pos_world[1], 2.1, 1e-6);
        EXPECT_NEAR(odom11.control_points[2].pos_world[2], 0.5, 1e-6);

        // 2. 4-column CSV backward compatibility (defaults for quat, pts, rtk_ppk_fix, ctrl_pt_idx).
        const auto csv4 = dir / "odom4.csv";
        {
            std::ofstream out(csv4, std::ios::binary);
            out << (t0 + 0ULL) << ", 0.0, 0.0, 0.0\n";
            out << (t0 + 1'000'000'000ULL) << ", 2.0, 0.0, 0.0\n";
        }
        const auto odom4 = loadTersusOdometry(csv4, t0);
        ASSERT_EQ(odom4.samples.size(), 2u);
        EXPECT_NEAR(odom4.path_length_m, 2.0, 1e-6);
        EXPECT_DOUBLE_EQ(odom4.samples[0].quat_xyzw[3], 1.0);
        EXPECT_EQ(odom4.samples[0].points, 0);
        EXPECT_EQ(odom4.samples[0].rtk_ppk_fix, 0);
        EXPECT_EQ(odom4.samples[0].ctrl_pt_idx, 0);
        EXPECT_EQ(odom4.rtk_ppk_fixed_samples, 0u);
        EXPECT_TRUE(odom4.control_points.empty());

        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadBinaryLasFormat2AndRejectLaz) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_las";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto las_path = dir / "colorized-realtime.las";

        auto writeLe = [](std::vector<uint8_t>& buf, const size_t off, const auto& val) {
            std::memcpy(buf.data() + off, &val, sizeof(val));
        };

        // Build minimal valid LAS 1.2 Point Data Format 2 (26 bytes/record) with 16-bit RGB.
        std::vector<uint8_t> hdr(227, 0);
        hdr[0] = 'L';
        hdr[1] = 'A';
        hdr[2] = 'S';
        hdr[3] = 'F';
        hdr[24] = 1; // version major
        hdr[25] = 2; // version minor
        const uint16_t hdr_size = 227;
        const uint32_t pt_offset = 227;
        const uint8_t pt_format = 2;
        const uint16_t rec_len = 26;
        const uint32_t pt_count = 4;
        const double scale = 0.001;
        const double offset = 0.0;
        writeLe(hdr, 94, hdr_size);
        writeLe(hdr, 96, pt_offset);
        writeLe(hdr, 104, pt_format);
        writeLe(hdr, 105, rec_len);
        writeLe(hdr, 107, pt_count);
        writeLe(hdr, 131, scale);
        writeLe(hdr, 139, scale);
        writeLe(hdr, 147, scale);
        writeLe(hdr, 155, offset);
        writeLe(hdr, 163, offset);
        writeLe(hdr, 171, offset);

        {
            std::ofstream out(las_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
            for (int32_t i = 0; i < 4; ++i) {
                std::vector<uint8_t> rec(26, 0);
                const int32_t xi = (i + 1) * 1000; // 1.0, 2.0, 3.0, 4.0
                const int32_t yi = 2000;           // 2.0
                const int32_t zi = 3000;           // 3.0
                const uint16_t r16 = uint16_t(0x10u << 8);
                const uint16_t g16 = uint16_t(0x20u << 8);
                const uint16_t b16 = uint16_t(0x30u << 8);
                writeLe(rec, 0, xi);
                writeLe(rec, 4, yi);
                writeLe(rec, 8, zi);
                writeLe(rec, 20, r16);
                writeLe(rec, 22, g16);
                writeLe(rec, 24, b16);
                out.write(reinterpret_cast<const char*>(rec.data()), static_cast<std::streamsize>(rec.size()));
            }
        }

        const auto raw = loadBinaryLas(las_path, 2);
        ASSERT_EQ(raw.total_points_in_file, 4u);
        ASSERT_EQ(raw.positions.shape()[0], 2u);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[0], 1.0f);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[1], 2.0f);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[2], 3.0f);
        EXPECT_FLOAT_EQ(raw.positions.ptr<float>()[3], 3.0f);
        EXPECT_EQ(raw.colors.ptr<uint8_t>()[0], 0x10u);
        EXPECT_EQ(raw.colors.ptr<uint8_t>()[1], 0x20u);
        EXPECT_EQ(raw.colors.ptr<uint8_t>()[2], 0x30u);

        // Tersus preview dispatch handles .las and applies Z-up -> Y-down rotation (-y, -z, x).
        const auto ds = loadTersusPreviewCloud(las_path, 4);
        ASSERT_EQ(ds.positions.shape()[0], 1u);
        EXPECT_FLOAT_EQ(ds.positions.ptr<float>()[0], -2.0f);
        EXPECT_FLOAT_EQ(ds.positions.ptr<float>()[1], -3.0f);
        EXPECT_FLOAT_EQ(ds.positions.ptr<float>()[2], 1.0f);

        // Compressed LAZ (bit 7 set on point format) must fail cleanly.
        const auto laz_path = dir / "compressed.las";
        hdr[104] = uint8_t(pt_format | 0x80u);
        {
            std::ofstream out(laz_path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        }
        EXPECT_THROW((void)loadBinaryLas(laz_path, 1), std::runtime_error);
        std::filesystem::remove_all(dir);
    }
} // namespace
