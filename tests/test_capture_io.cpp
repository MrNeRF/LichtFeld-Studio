/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <core/point_cloud.hpp>
#include <io/exporter.hpp>
#include <io/loader.hpp>
#include <io/pcd.hpp>
#include <io/rosbag_reader.hpp>
#include <io/tersus_capture_io.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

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

    TEST(CaptureIoTest, PointCloudReflectivityHelpersAndPlyRoundTrip) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_ply_refl";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);

        constexpr size_t kN = 5;
        auto means = lfs::core::Tensor::from_vector(
            {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, -1.5f, 0.25f, 2.5f, 0.0f, 1.0f, -2.0f, 3.5f, -0.5f, 4.0f},
            {kN, 3}, lfs::core::Device::CPU);
        auto colors = lfs::core::Tensor::empty({kN, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* cptr = colors.ptr<uint8_t>();
        for (size_t i = 0; i < kN; ++i) {
            cptr[3 * i + 0] = static_cast<uint8_t>(20 + 40 * i);
            cptr[3 * i + 1] = static_cast<uint8_t>(50 + 30 * i);
            cptr[3 * i + 2] = static_cast<uint8_t>(200 - 25 * i);
        }
        auto normals = lfs::core::Tensor::from_vector(
            {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, -1.0f, 0.0f},
            {kN, 3}, lfs::core::Device::CPU);
        const std::vector<float> expected_refl = {0.0f, 0.125f, 0.5f, 0.875f, 1.0f};
        auto refl = lfs::core::Tensor::from_vector(expected_refl, {kN}, lfs::core::Device::CPU);

        lfs::core::PointCloud pc(means, colors);
        pc.normals = normals;
        pc.reflectivity = refl;

        // 1. PointCloud::cpu() and select_rows() (both bool mask and integer index tensor) preserve reflectivity.
        const auto pc_cpu = pc.cpu();
        ASSERT_TRUE(pc_cpu.reflectivity.is_valid());
        ASSERT_EQ(pc_cpu.reflectivity.shape()[0], kN);

        auto mask = lfs::core::Tensor::from_vector(std::vector<bool>{false, true, false, true, true},
                                                   {kN}, lfs::core::Device::CPU);
        const auto pc_masked = pc.select_rows(mask);
        ASSERT_EQ(pc_masked.size(), 3);
        ASSERT_EQ(pc_masked.means.shape()[1], 3u);
        ASSERT_TRUE(pc_masked.reflectivity.is_valid());
        ASSERT_EQ(pc_masked.reflectivity.shape()[0], 3u);
        EXPECT_FLOAT_EQ(pc_masked.reflectivity.ptr<float>()[0], 0.125f);
        EXPECT_FLOAT_EQ(pc_masked.reflectivity.ptr<float>()[1], 0.875f);
        EXPECT_FLOAT_EQ(pc_masked.reflectivity.ptr<float>()[2], 1.0f);

        auto indices = lfs::core::Tensor::from_vector(std::vector<int32_t>{4, 1}, {2}, lfs::core::Device::CPU);
        const auto pc_indexed = pc.select_rows(indices);
        ASSERT_EQ(pc_indexed.size(), 2);
        ASSERT_EQ(pc_indexed.means.shape()[1], 3u);
        ASSERT_TRUE(pc_indexed.reflectivity.is_valid());
        EXPECT_FLOAT_EQ(pc_indexed.means.ptr<float>()[0], 3.5f);
        EXPECT_FLOAT_EQ(pc_indexed.reflectivity.ptr<float>()[0], 1.0f);
        EXPECT_FLOAT_EQ(pc_indexed.reflectivity.ptr<float>()[1], 0.125f);

        auto readPlyHeader = [](const std::filesystem::path& path) {
            std::ifstream in(path, std::ios::binary);
            std::string header;
            std::string line;
            while (std::getline(in, line)) {
                header += line;
                header.push_back('\n');
                if (line == "end_header" || line == "end_header\r")
                    break;
            }
            return header;
        };

        // 2. Binary PLY round-trip WITH reflectivity writes standard `property float intensity` and reloads cleanly.
        const auto bin_with_path = dir / "cloud_with_intensity_bin.ply";
        const auto save_bin_res = save_ply(pc, PlySaveOptions{.output_path = bin_with_path, .binary = true});
        ASSERT_TRUE(save_bin_res.has_value()) << save_bin_res.error().format();
        const std::string bin_hdr = readPlyHeader(bin_with_path);
        EXPECT_NE(bin_hdr.find("property float intensity"), std::string::npos);

        const auto loaded_bin = load_ply_point_cloud(bin_with_path);
        ASSERT_TRUE(loaded_bin.has_value()) << loaded_bin.error();
        ASSERT_EQ(loaded_bin->size(), static_cast<int64_t>(kN));
        ASSERT_TRUE(loaded_bin->reflectivity.is_valid());
        ASSERT_EQ(loaded_bin->reflectivity.ndim(), 1u);
        ASSERT_EQ(loaded_bin->reflectivity.shape()[0], kN);
        ASSERT_EQ(loaded_bin->reflectivity.dtype(), lfs::core::DataType::Float32);
        for (size_t i = 0; i < kN; ++i) {
            EXPECT_NEAR(loaded_bin->reflectivity.ptr<float>()[i], expected_refl[i], 1e-6f);
        }

        // 3. ASCII PLY round-trip WITH reflectivity (tinyply reader fallback) preserves exact intensity.
        const auto ascii_with_path = dir / "cloud_with_intensity_ascii.ply";
        const auto save_ascii_res = save_ply(pc, PlySaveOptions{.output_path = ascii_with_path, .binary = false});
        ASSERT_TRUE(save_ascii_res.has_value()) << save_ascii_res.error().format();
        const std::string ascii_hdr = readPlyHeader(ascii_with_path);
        EXPECT_NE(ascii_hdr.find("property float intensity"), std::string::npos);

        const auto loaded_ascii = load_ply_point_cloud(ascii_with_path);
        ASSERT_TRUE(loaded_ascii.has_value()) << loaded_ascii.error();
        ASSERT_TRUE(loaded_ascii->reflectivity.is_valid());
        ASSERT_EQ(loaded_ascii->reflectivity.shape()[0], kN);
        for (size_t i = 0; i < kN; ++i) {
            EXPECT_NEAR(loaded_ascii->reflectivity.ptr<float>()[i], expected_refl[i], 1e-5f);
        }

        // 4. Binary PLY WITHOUT reflectivity keeps output schema untouched (no `intensity` property).
        lfs::core::PointCloud pc_plain(means, colors);
        pc_plain.normals = normals;
        const auto plain_masked = pc_plain.select_rows(mask);
        EXPECT_FALSE(plain_masked.reflectivity.is_valid());

        const auto bin_plain_path = dir / "cloud_plain_bin.ply";
        const auto save_plain_res = save_ply(pc_plain, PlySaveOptions{.output_path = bin_plain_path, .binary = true});
        ASSERT_TRUE(save_plain_res.has_value()) << save_plain_res.error().format();
        const std::string plain_hdr = readPlyHeader(bin_plain_path);
        EXPECT_EQ(plain_hdr.find("intensity"), std::string::npos);

        const auto loaded_plain = load_ply_point_cloud(bin_plain_path);
        ASSERT_TRUE(loaded_plain.has_value()) << loaded_plain.error();
        EXPECT_EQ(loaded_plain->size(), static_cast<int64_t>(kN));
        EXPECT_FALSE(loaded_plain->reflectivity.is_valid());

        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadBinaryPcdDirectoryNaturalOrderStrideAndValidation) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_pcd_dir";
        std::filesystem::remove_all(dir);
        const auto pcd_dir = dir / "pointcloud.pcd";
        std::filesystem::create_directories(pcd_dir);

        auto writePcd = [](const std::filesystem::path& p, const int start_idx, const int count,
                           const bool add_pad_field = false) {
            std::ofstream out(p, std::ios::binary);
            if (add_pad_field) {
                out << "VERSION .7\nFIELDS x y z pad rgba\nSIZE 4 4 4 2 4\nTYPE F F F U U\nCOUNT 1 1 1 2 1\n"
                       "WIDTH "
                    << count << "\nHEIGHT 1\nPOINTS " << count << "\nDATA binary\n";
            } else {
                out << "VERSION .7\nFIELDS x y z rgba\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
                       "WIDTH "
                    << count << "\nHEIGHT 1\nPOINTS " << count << "\nDATA binary\n";
            }
            for (int i = 0; i < count; ++i) {
                const int id = start_idx + i;
                const float xyz[3] = {float(id), 1.0f, 2.0f};
                const uint32_t rgba = (0xFFu << 24) | (uint32_t(id & 0xFF) << 16) | (0x40u << 8) | 0x80u;
                out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
                if (add_pad_field) {
                    const uint16_t pad[2] = {0x1234u, 0x5678u};
                    out.write(reinterpret_cast<const char*>(pad), sizeof(pad));
                }
                out.write(reinterpret_cast<const char*>(&rgba), sizeof(rgba));
            }
        };

        // Write 0.pcd (5 pts: 0..4), 2.pcd (4 pts: 5..8), 10.pcd (8 pts: 9..16) -> 17 total.
        // Natural order MUST visit 0.pcd -> 2.pcd -> 10.pcd (NOT lexicographical 0 -> 10 -> 2).
        writePcd(pcd_dir / "10.pcd", 9, 8, /*add_pad_field=*/true);
        writePcd(pcd_dir / "0.pcd", 0, 5);
        writePcd(pcd_dir / "2.pcd", 5, 4);

        const auto all = loadBinaryPcdDirectory(pcd_dir, 1);
        ASSERT_EQ(all.total_points_in_file, 17u);
        ASSERT_EQ(all.positions.shape()[0], 17u);
        for (size_t i = 0; i < 17; ++i) {
            EXPECT_FLOAT_EQ(all.positions.ptr<float>()[3 * i + 0], float(i));
            EXPECT_EQ(all.colors.ptr<uint8_t>()[3 * i + 0], static_cast<uint8_t>(i));
        }

        // Uniform stride across file boundaries: keep_every=3 keeps global indices 0, 3, 6, 9, 12, 15 (6 pts).
        const auto strided = loadTersusPreviewCloud(pcd_dir, 3);
        ASSERT_EQ(strided.total_points_in_file, 17u);
        ASSERT_EQ(strided.positions.shape()[0], 6u);
        const std::array<int, 6> expected_ids = {0, 3, 6, 9, 12, 15};
        for (size_t k = 0; k < expected_ids.size(); ++k) {
            // Z-up -> dataset rotation: (-y, -z, x)
            EXPECT_FLOAT_EQ(strided.positions.ptr<float>()[3 * k + 0], -1.0f);
            EXPECT_FLOAT_EQ(strided.positions.ptr<float>()[3 * k + 1], -2.0f);
            EXPECT_FLOAT_EQ(strided.positions.ptr<float>()[3 * k + 2], float(expected_ids[k]));
            EXPECT_EQ(strided.colors.ptr<uint8_t>()[3 * k + 0], static_cast<uint8_t>(expected_ids[k]));
        }

        // Empty directory and truncated PCD file must throw explicitly.
        const auto empty_dir = dir / "empty_pcd";
        std::filesystem::create_directories(empty_dir);
        EXPECT_THROW((void)loadBinaryPcdDirectory(empty_dir, 1), std::runtime_error);

        const auto trunc_pcd = dir / "trunc.pcd";
        {
            std::ofstream out(trunc_pcd, std::ios::binary);
            out << "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                   "WIDTH 4\nHEIGHT 1\nPOINTS 4\nDATA binary\n";
            const float xyz[3] = {1.0f, 2.0f, 3.0f};
            out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
        }
        EXPECT_THROW((void)loadBinaryPcd(trunc_pcd, 1), std::runtime_error);

        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadShareOdometryPrecisionPrerollAndGapHandling) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_share_odom";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);

        const auto pose_path = dir / "frame_pose.txt";
        const uint64_t bag_start_ns = 1'792'889'598'000'000'000ULL;
        {
            std::ofstream out(pose_path, std::ios::binary);
            out << "# timestamp tx ty tz qx qy qz qw rtk_status\r\n";
            // Preroll sample 9.070 s before bag start (must stay negative, not clamp to 0)
            out << "1792889588.930000000 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0\r\n";
            // Segment 1: 0.0..2.0 s walking +X at 1 m/s (10 Hz)
            for (int i = 0; i <= 20; ++i) {
                const uint64_t t_ns = bag_start_ns + uint64_t(i) * 100'000'000ULL;
                const uint64_t sec = t_ns / 1'000'000'000ULL;
                const uint64_t nsec = t_ns % 1'000'000'000ULL;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%llu.%09llu %.3f 0.0 0.0 0.0 0.0 1.0 1.0 0\n",
                              static_cast<unsigned long long>(sec),
                              static_cast<unsigned long long>(nsec),
                              0.1 * double(i));
                out << buf;
            }
            // 9.1 s gap, then Segment 2: 11.1..14.6 s stationary at (2.0, 1.0, 0.5)
            for (int i = 0; i <= 35; ++i) {
                const uint64_t t_ns = bag_start_ns + 11'100'000'000ULL + uint64_t(i) * 100'000'000ULL;
                const uint64_t sec = t_ns / 1'000'000'000ULL;
                const uint64_t nsec = t_ns % 1'000'000'000ULL;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%llu.%09llu 2.0 1.0 0.5 0.0 0.0 0.0 1.0 0\n",
                              static_cast<unsigned long long>(sec),
                              static_cast<unsigned long long>(nsec));
                out << buf;
            }
            // Malformed row should be ignored cleanly
            out << "not_a_timestamp 0 0 0 0 0 0 1 0\n";
        }

        const auto odom = loadShareOdometry(pose_path, bag_start_ns);
        ASSERT_EQ(odom.samples.size(), 58u);
        EXPECT_NEAR(odom.samples.front().time_s, -9.070, 1e-6);
        EXPECT_NEAR(odom.samples[1].time_s, 0.0, 1e-6);
        // Unnormalized quat (0,0,1,1) -> 90 deg yaw
        EXPECT_NEAR(odom.samples[1].yaw_rad, 1.57079632679, 1e-6);
        // Path length should reflect the 2.0 m walk without adding jumps across the 9.1 s gap
        EXPECT_NEAR(odom.path_length_m, 2.0, 0.05);
        // Stationary span in Segment 2 must be detected (~3.5 s) and never bridged across the gap
        ASSERT_FALSE(odom.at_rest_spans.empty());
        EXPECT_GE(odom.at_rest_spans.back().first, 11.0);
        EXPECT_GE(odom.at_rest_spans.back().second - odom.at_rest_spans.back().first, 3.0);
        // Z-up -> dataset transform (-y, -z, x)
        EXPECT_NEAR(odom.samples.back().pos_dataset[0], -1.0, 1e-6);
        EXPECT_NEAR(odom.samples.back().pos_dataset[1], -0.5, 1e-6);
        EXPECT_NEAR(odom.samples.back().pos_dataset[2], 2.0, 1e-6);
        EXPECT_EQ(odom.rtk_ppk_fixed_samples, 0u);

        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadBinaryPcdStrictHeaderValidation) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_pcd_strict";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);

        auto writeRaw = [](const std::filesystem::path& p, const std::string& header, const size_t payload_bytes) {
            std::ofstream out(p, std::ios::binary);
            out.write(header.data(), static_cast<std::streamsize>(header.size()));
            if (payload_bytes > 0) {
                std::vector<char> zeros(payload_bytes, 0);
                out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
            }
        };

        // 1. Trailing garbage in integer field must be rejected.
        const auto bad_width = dir / "bad_width.pcd";
        writeRaw(bad_width,
                 "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                 "WIDTH 2abc\nHEIGHT 1\nPOINTS 2\nDATA binary\n",
                 24);
        EXPECT_THROW((void)loadBinaryPcd(bad_width, 1), std::runtime_error);

        // 2. WIDTH * HEIGHT != POINTS mismatch must be rejected.
        const auto mismatch = dir / "mismatch.pcd";
        writeRaw(mismatch,
                 "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                 "WIDTH 3\nHEIGHT 2\nPOINTS 4\nDATA binary\n",
                 72);
        EXPECT_THROW((void)loadBinaryPcd(mismatch, 1), std::runtime_error);

        // 3. Missing TYPE line must be rejected (never silently interpret bytes as floats).
        const auto no_type = dir / "no_type.pcd";
        writeRaw(no_type,
                 "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nCOUNT 1 1 1\n"
                 "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n",
                 24);
        EXPECT_THROW((void)loadBinaryPcd(no_type, 1), std::runtime_error);

        // 4. WIDTH * HEIGHT overflow must be rejected cleanly before allocation.
        const auto overflow = dir / "overflow.pcd";
        writeRaw(overflow,
                 "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                 "WIDTH 10000000000\nHEIGHT 10000000000\nDATA binary\n",
                 24);
        EXPECT_THROW((void)loadBinaryPcd(overflow, 1), std::runtime_error);

        // 5. Trailing garbage in SIZE and COUNT tokens must be rejected.
        const auto bad_size = dir / "bad_size.pcd";
        writeRaw(bad_size,
                 "VERSION .7\nFIELDS x y z\nSIZE 4 4 4junk\nTYPE F F F\nCOUNT 1 1 1\n"
                 "WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n",
                 12);
        EXPECT_THROW((void)loadBinaryPcd(bad_size, 1), std::runtime_error);

        const auto bad_count = dir / "bad_count.pcd";
        writeRaw(bad_count,
                 "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1bad\n"
                 "WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n",
                 12);
        EXPECT_THROW((void)loadBinaryPcd(bad_count, 1), std::runtime_error);

        std::filesystem::remove_all(dir);
    }

    TEST(CaptureIoTest, LoadShareOdometrySparseMovingAndInvalidQuaternion) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_share_odom_sparse";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);

        const auto pose_path = dir / "frame_pose.txt";
        const uint64_t bag_start_ns = 1'792'889'598'000'000'000ULL;
        {
            std::ofstream out(pose_path, std::ios::binary);
            out << "# timestamp tx ty tz qx qy qz qw rtk_status\n";
            // Isolated single sample at t = -10 s (must not be classified as stationary).
            out << "1792889588.000000000 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0\n";
            // 1 Hz moving trajectory (dt = 1.0 s < 1.5 s continuity gap, > ±0.5 s window):
            // 6 samples moving +1.0 m/s along X. Adjacent-neighbor fallback must recover ~1.0 m/s
            // and produce ZERO false at-rest spans!
            for (int i = 0; i < 6; ++i) {
                const uint64_t sec = (bag_start_ns / 1'000'000'000ULL) + uint64_t(i);
                // Insert an invalid zero-norm quaternion with a future timestamp right before i == 3;
                // it MUST be ignored without advancing prev_ts_ns (otherwise i == 3 would be dropped!).
                if (i == 3) {
                    out << (sec + 50) << ".000000000 99.0 0.0 0.0 0.0 0.0 0.0 0.0 0\n";
                }
                out << sec << ".000000000 " << double(i) << " 0.0 0.0 0.0 0.0 0.0 1.0 0\n";
            }
        }

        const auto odom = loadShareOdometry(pose_path, bag_start_ns);
        ASSERT_EQ(odom.samples.size(), 7u);
        EXPECT_TRUE(odom.at_rest_spans.empty());
        EXPECT_NEAR(odom.path_length_m, 5.0, 1e-4);
        for (size_t i = 1; i < odom.samples.size(); ++i)
            EXPECT_NEAR(odom.samples[i].speed_mps, 1.0, 0.05);

        std::filesystem::remove_all(dir);
    }

    namespace {
        template <typename T>
        void appendLeIo(std::vector<uint8_t>& out, const T v) {
            const auto* p = reinterpret_cast<const uint8_t*>(&v);
            out.insert(out.end(), p, p + sizeof(T));
        }

        std::vector<uint8_t> makeBagField(const std::string& name, const std::vector<uint8_t>& val) {
            std::vector<uint8_t> f;
            const uint32_t total = static_cast<uint32_t>(name.size() + 1 + val.size());
            appendLeIo<uint32_t>(f, total);
            f.insert(f.end(), name.begin(), name.end());
            f.push_back(static_cast<uint8_t>('='));
            f.insert(f.end(), val.begin(), val.end());
            return f;
        }

        std::vector<uint8_t> makeBagU8(const std::string& k, const uint8_t v) { return makeBagField(k, {v}); }
        std::vector<uint8_t> makeBagU32(const std::string& k, const uint32_t v) {
            std::vector<uint8_t> b;
            appendLeIo<uint32_t>(b, v);
            return makeBagField(k, b);
        }
        std::vector<uint8_t> makeBagU64(const std::string& k, const uint64_t v) {
            std::vector<uint8_t> b;
            appendLeIo<uint64_t>(b, v);
            return makeBagField(k, b);
        }
        std::vector<uint8_t> makeBagStr(const std::string& k, const std::string& v) {
            return makeBagField(k, std::vector<uint8_t>(v.begin(), v.end()));
        }
        std::vector<uint8_t> makeBagTime(const std::string& k, const uint64_t ns) {
            std::vector<uint8_t> b;
            appendLeIo<uint32_t>(b, static_cast<uint32_t>(ns / 1'000'000'000ULL));
            appendLeIo<uint32_t>(b, static_cast<uint32_t>(ns % 1'000'000'000ULL));
            return makeBagField(k, b);
        }
        void appendBagRecord(std::vector<uint8_t>& out, const std::vector<uint8_t>& hdr, const std::vector<uint8_t>& data) {
            appendLeIo<uint32_t>(out, static_cast<uint32_t>(hdr.size()));
            out.insert(out.end(), hdr.begin(), hdr.end());
            appendLeIo<uint32_t>(out, static_cast<uint32_t>(data.size()));
            out.insert(out.end(), data.begin(), data.end());
        }

        struct TestBagMsg {
            uint32_t conn_id = 0;
            uint64_t ts_ns = 0;
            std::vector<uint8_t> payload;
            bool omit_conn_field = false;
            bool omit_op_field = false;
        };

        struct TestBagOptions {
            bool truncate_last_inner_record = false;
            uint32_t declared_chunk_count_override = 0;
            uint32_t declared_conn_count_override = 0;
            bool duplicate_conn_id = false;
            uint64_t forced_index_pos = 0;
            int64_t chunk0_start_time_bias_ns = 0;
            std::string trailing_bytes;
        };

        void writeTestBag(const std::filesystem::path& path,
                          const std::vector<std::vector<TestBagMsg>>& chunks,
                          const TestBagOptions& opts = {}) {
            std::vector<uint8_t> out;
            const std::string magic = "#ROSBAG V2.0\n";
            out.insert(out.end(), magic.begin(), magic.end());

            const uint32_t declared_chunks =
                opts.declared_chunk_count_override > 0 ? opts.declared_chunk_count_override
                                                       : static_cast<uint32_t>(chunks.size());
            const uint32_t declared_conns =
                opts.declared_conn_count_override > 0 ? opts.declared_conn_count_override : 1u;
            auto makeBagHdr = [&](const uint64_t index_pos) {
                std::vector<uint8_t> h;
                auto add = [&](const std::vector<uint8_t>& f) { h.insert(h.end(), f.begin(), f.end()); };
                add(makeBagU8("op", 0x03));
                add(makeBagU64("index_pos", index_pos));
                add(makeBagU32("conn_count", declared_conns));
                add(makeBagU32("chunk_count", declared_chunks));
                return h;
            };
            const size_t hdr_pos = out.size();
            const auto placeholder = makeBagHdr(0);
            appendBagRecord(out, placeholder, {});

            struct ChunkMeta {
                uint64_t pos = 0;
                uint64_t start_ns = 0;
                uint64_t end_ns = 0;
                uint32_t count = 0;
            };
            std::vector<ChunkMeta> metas;
            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                ChunkMeta cm;
                cm.pos = out.size();
                cm.start_ns = UINT64_MAX;
                cm.end_ns = 0;
                std::vector<uint8_t> inner;
                for (const auto& m : chunks[ci]) {
                    cm.start_ns = std::min(cm.start_ns, m.ts_ns);
                    cm.end_ns = std::max(cm.end_ns, m.ts_ns);
                    ++cm.count;
                    std::vector<uint8_t> mh;
                    auto add = [&](const std::vector<uint8_t>& f) { mh.insert(mh.end(), f.begin(), f.end()); };
                    if (!m.omit_op_field)
                        add(makeBagU8("op", 0x02));
                    if (!m.omit_conn_field)
                        add(makeBagU32("conn", m.conn_id));
                    add(makeBagTime("time", m.ts_ns));
                    appendBagRecord(inner, mh, m.payload);
                }
                if (opts.truncate_last_inner_record && ci + 1 == chunks.size() && inner.size() > 3)
                    inner.resize(inner.size() - 3);
                if (cm.start_ns == UINT64_MAX)
                    cm.start_ns = 0;
                if (ci == 0 && opts.chunk0_start_time_bias_ns != 0)
                    cm.start_ns = static_cast<uint64_t>(static_cast<int64_t>(cm.start_ns) + opts.chunk0_start_time_bias_ns);
                std::vector<uint8_t> ch;
                auto addc = [&](const std::vector<uint8_t>& f) { ch.insert(ch.end(), f.begin(), f.end()); };
                addc(makeBagU8("op", 0x05));
                addc(makeBagStr("compression", "none"));
                addc(makeBagU32("size", static_cast<uint32_t>(inner.size())));
                appendBagRecord(out, ch, inner);
                metas.push_back(cm);
            }

            const uint64_t index_pos = opts.forced_index_pos != 0 ? opts.forced_index_pos : out.size();
            const auto final_hdr = makeBagHdr(index_pos);
            std::memcpy(out.data() + hdr_pos + 4, final_hdr.data(), final_hdr.size());

            // Connection record(s) (conn=0)
            const int conn_copies = opts.duplicate_conn_id ? 2 : 1;
            for (int c = 0; c < conn_copies; ++c) {
                std::vector<uint8_t> ch, cd;
                auto addc = [&](const std::vector<uint8_t>& f) { ch.insert(ch.end(), f.begin(), f.end()); };
                auto addd = [&](const std::vector<uint8_t>& f) { cd.insert(cd.end(), f.begin(), f.end()); };
                addc(makeBagU8("op", 0x07));
                addc(makeBagU32("conn", 0));
                addc(makeBagStr("topic", c == 0 ? "/test" : "/test_dup"));
                addd(makeBagStr("topic", c == 0 ? "/test" : "/test_dup"));
                addd(makeBagStr("type", "std_msgs/String"));
                addd(makeBagStr("md5sum", "00000000000000000000000000000000"));
                appendBagRecord(out, ch, cd);
            }
            for (const auto& cm : metas) {
                std::vector<uint8_t> cih, cid;
                auto addci = [&](const std::vector<uint8_t>& f) { cih.insert(cih.end(), f.begin(), f.end()); };
                addci(makeBagU8("op", 0x06));
                addci(makeBagU32("ver", 1));
                addci(makeBagU64("chunk_pos", cm.pos));
                addci(makeBagTime("start_time", cm.start_ns));
                addci(makeBagTime("end_time", cm.end_ns));
                addci(makeBagU32("count", 1));
                appendLeIo<uint32_t>(cid, 0);
                appendLeIo<uint32_t>(cid, cm.count);
                appendBagRecord(out, cih, cid);
            }
            out.insert(out.end(), opts.trailing_bytes.begin(), opts.trailing_bytes.end());
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        }
    } // namespace

    TEST(CaptureIoTest, RosbagOverlappingChunksWatermarkAndCorruption) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_capture_io_rosbag_watermark";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);

        // 1. 12 overlapping chunks (exceeds old 8-chunk cap): every chunk spans [base + i*10ms .. base + 200ms + i*10ms].
        // Watermark min-heap merge MUST deliver all 48 messages in strictly non-decreasing order!
        const uint64_t t0 = 1'700'000'000'000'000'000ULL;
        std::vector<std::vector<TestBagMsg>> chunks12(12);
        for (size_t c = 0; c < 12; ++c) {
            for (size_t k = 0; k < 4; ++k) {
                const uint64_t ts = t0 + uint64_t(c) * 10'000'000ULL + uint64_t(k) * 65'000'000ULL;
                chunks12[c].push_back({0, ts, {static_cast<uint8_t>(c), static_cast<uint8_t>(k)}, false, false});
            }
        }
        const auto bag12 = dir / "overlap12.bag";
        writeTestBag(bag12, chunks12, {.trailing_bytes = "\n===SCXOS_BAG_SIGNATURE_V2===\n{\"ok\":true}\n"});
        const auto sum12 = readRosbagSummary(bag12);
        EXPECT_EQ(sum12.chunks.size(), 12u);

        std::vector<uint64_t> delivered;
        streamRosbagMessages(bag12, sum12, {0}, [&](const RosbagMessageView& msg) {
            delivered.push_back(msg.log_time_ns);
            return true;
        });
        ASSERT_EQ(delivered.size(), 48u);
        EXPECT_TRUE(std::is_sorted(delivered.begin(), delivered.end()));

        // 2. 18 simultaneously overlapping chunks exceed kMaxActiveChunks=16 -> MUST throw, never silently reorder.
        std::vector<std::vector<TestBagMsg>> chunks18(18);
        for (size_t c = 0; c < 18; ++c) {
            chunks18[c].push_back({0, t0 + uint64_t(c) * 1'000'000ULL, {1}, false, false});
            chunks18[c].push_back({0, t0 + 500'000'000ULL + uint64_t(c) * 1'000'000ULL, {2}, false, false});
        }
        const auto bag18 = dir / "overlap18.bag";
        writeTestBag(bag18, chunks18);
        const auto sum18 = readRosbagSummary(bag18);
        EXPECT_THROW(streamRosbagMessages(bag18, sum18, {0}, [](const RosbagMessageView&) { return true; }),
                     std::runtime_error);

        // 3. Truncated inner record MUST throw explicitly in both streaming AND fallback random-access indexing.
        const auto bag_trunc = dir / "trunc_inner.bag";
        writeTestBag(bag_trunc, {{{0, t0, {1, 2, 3, 4}, false, false}}}, {.truncate_last_inner_record = true});
        const auto sum_trunc = readRosbagSummary(bag_trunc);
        EXPECT_THROW(streamRosbagMessages(bag_trunc, sum_trunc, {0}, [](const RosbagMessageView&) { return true; }),
                     std::runtime_error);
        EXPECT_THROW((void)buildRosbagChannelIndex(bag_trunc, sum_trunc, 0), std::runtime_error);

        // 4. Missing conn field or missing op field MUST throw.
        const auto bag_noconn = dir / "missing_conn.bag";
        writeTestBag(bag_noconn, {{{0, t0, {1, 2, 3}, /*omit_conn_field=*/true, false}}});
        const auto sum_noconn = readRosbagSummary(bag_noconn);
        EXPECT_THROW(streamRosbagMessages(bag_noconn, sum_noconn, {0}, [](const RosbagMessageView&) { return true; }),
                     std::runtime_error);

        const auto bag_noop = dir / "missing_op.bag";
        writeTestBag(bag_noop, {{{0, t0, {1, 2, 3}, false, /*omit_op_field=*/true}}});
        const auto sum_noop = readRosbagSummary(bag_noop);
        EXPECT_THROW(streamRosbagMessages(bag_noop, sum_noop, {0}, [](const RosbagMessageView&) { return true; }),
                     std::runtime_error);

        // 5. Non-SCXOS trailing garbage after declared index records MUST throw.
        const auto bag_garbage = dir / "trailing_garbage.bag";
        writeTestBag(bag_garbage, {{{0, t0, {1}, false, false}}},
                     {.trailing_bytes = "NOT_A_VALID_ROS_RECORD_OR_TRAILER"});
        EXPECT_THROW((void)readRosbagSummary(bag_garbage), std::runtime_error);

        // 6. Clean EOF index-count mismatches MUST throw: fewer chunks, excess chunks, fewer connections, duplicate conn_id, invalid nonzero index_pos.
        const auto bag_fewer_chunks = dir / "fewer_chunks.bag";
        writeTestBag(bag_fewer_chunks, {{{0, t0, {1}, false, false}}}, {.declared_chunk_count_override = 2});
        EXPECT_THROW((void)readRosbagSummary(bag_fewer_chunks), std::runtime_error);

        const auto bag_excess_chunks = dir / "excess_chunks.bag";
        writeTestBag(bag_excess_chunks,
                     {{{0, t0, {1}, false, false}}, {{0, t0 + 10'000'000ULL, {2}, false, false}}},
                     {.declared_chunk_count_override = 1});
        EXPECT_THROW((void)readRosbagSummary(bag_excess_chunks), std::runtime_error);

        const auto bag_fewer_conns = dir / "fewer_conns.bag";
        writeTestBag(bag_fewer_conns, {{{0, t0, {1}, false, false}}}, {.declared_conn_count_override = 2});
        EXPECT_THROW((void)readRosbagSummary(bag_fewer_conns), std::runtime_error);

        const auto bag_dup_conn = dir / "dup_conn.bag";
        writeTestBag(bag_dup_conn, {{{0, t0, {1}, false, false}}},
                     {.declared_conn_count_override = 2, .duplicate_conn_id = true});
        EXPECT_THROW((void)readRosbagSummary(bag_dup_conn), std::runtime_error);

        const auto bag_bad_index_pos = dir / "bad_index_pos.bag";
        writeTestBag(bag_bad_index_pos, {{{0, t0, {1}, false, false}}}, {.forced_index_pos = 999'999'999ULL});
        EXPECT_THROW((void)readRosbagSummary(bag_bad_index_pos), std::runtime_error);

        // 7. Inner timestamp outside declared ChunkInfo [start_time, end_time] bounds MUST throw even on chunk 0,
        //    including when an indexed ChunkInfo explicitly declares [0, 0] bounds!
        const auto bag_bad_bounds = dir / "bad_chunk_bounds.bag";
        writeTestBag(bag_bad_bounds,
                     {{{0, t0, {1}, false, false}, {0, t0 + 50'000'000ULL, {2}, false, false}}},
                     {.chunk0_start_time_bias_ns = 10'000'000LL});
        const auto sum_bad_bounds = readRosbagSummary(bag_bad_bounds);
        EXPECT_THROW(streamRosbagMessages(bag_bad_bounds, sum_bad_bounds, {0}, [](const RosbagMessageView&) { return true; }),
                     std::runtime_error);

        {
            // Indexed chunk with declared [0, 0] bounds containing a nonzero timestamp message MUST throw.
            auto sum_zero_bounds = sum_bad_bounds;
            sum_zero_bounds.chunks[0].start_time_ns = 0;
            sum_zero_bounds.chunks[0].end_time_ns = 0;
            sum_zero_bounds.chunks[0].has_time_bounds = true;
            EXPECT_THROW(
                streamRosbagMessages(bag_bad_bounds, sum_zero_bounds, {0}, [](const RosbagMessageView&) { return true; }),
                std::runtime_error);
        }

        // 8. Random-access IndexData fast path:
        //    (a) Chunk with conn=0 + conn=1 messages where IndexData exists ONLY for conn=0 MUST fall back
        //        and recover ALL conn=1 frames (never silently drop conn=1!).
        //    (b) Undersized / truncated IndexData payload for conn=1 MUST throw.
        //    (c) IndexData count mismatch vs ChunkInfo declared count MUST throw.
        {
            auto writeTwoConnBag = [&](const std::filesystem::path& p,
                                       const bool write_conn1_index,
                                       const bool truncate_conn1_index_payload,
                                       const uint32_t conn1_index_count_override,
                                       const std::optional<uint32_t> chunkinfo_conn1_count_override = std::nullopt) {
                std::vector<uint8_t> out;
                const std::string magic = "#ROSBAG V2.0\n";
                out.insert(out.end(), magic.begin(), magic.end());
                auto makeHdr = [&](const uint64_t idx_pos) {
                    std::vector<uint8_t> h;
                    auto add = [&](const std::vector<uint8_t>& f) { h.insert(h.end(), f.begin(), f.end()); };
                    add(makeBagU8("op", 0x03));
                    add(makeBagU64("index_pos", idx_pos));
                    add(makeBagU32("conn_count", 2));
                    add(makeBagU32("chunk_count", 1));
                    return h;
                };
                const size_t hdr_pos = out.size();
                appendBagRecord(out, makeHdr(0), {});

                const uint64_t chunk_pos = out.size();
                std::vector<uint8_t> inner;
                std::vector<std::pair<uint64_t, uint32_t>> conn0_offs, conn1_offs;
                auto pushInner = [&](const uint32_t cid, const uint64_t ts, const uint8_t tag) {
                    const uint32_t off = static_cast<uint32_t>(inner.size());
                    if (cid == 0)
                        conn0_offs.emplace_back(ts, off);
                    else
                        conn1_offs.emplace_back(ts, off);
                    std::vector<uint8_t> mh;
                    auto add = [&](const std::vector<uint8_t>& f) { mh.insert(mh.end(), f.begin(), f.end()); };
                    add(makeBagU8("op", 0x02));
                    add(makeBagU32("conn", cid));
                    add(makeBagTime("time", ts));
                    appendBagRecord(inner, mh, {tag});
                };
                pushInner(0, t0, 1);
                pushInner(1, t0 + 10'000'000ULL, 2);
                pushInner(0, t0 + 20'000'000ULL, 3);
                pushInner(1, t0 + 30'000'000ULL, 4);

                std::vector<uint8_t> ch;
                auto addc = [&](const std::vector<uint8_t>& f) { ch.insert(ch.end(), f.begin(), f.end()); };
                addc(makeBagU8("op", 0x05));
                addc(makeBagStr("compression", "none"));
                addc(makeBagU32("size", static_cast<uint32_t>(inner.size())));
                appendBagRecord(out, ch, inner);

                auto writeIndexData = [&](const uint32_t cid,
                                          const std::vector<std::pair<uint64_t, uint32_t>>& entries,
                                          const uint32_t declared_cnt,
                                          const bool trunc_payload) {
                    std::vector<uint8_t> ih, id;
                    auto add = [&](const std::vector<uint8_t>& f) { ih.insert(ih.end(), f.begin(), f.end()); };
                    add(makeBagU8("op", 0x04));
                    add(makeBagU32("ver", 1));
                    add(makeBagU32("conn", cid));
                    add(makeBagU32("count", declared_cnt));
                    for (const auto& [ts, off] : entries) {
                        appendLeIo<uint32_t>(id, static_cast<uint32_t>(ts / 1'000'000'000ULL));
                        appendLeIo<uint32_t>(id, static_cast<uint32_t>(ts % 1'000'000'000ULL));
                        appendLeIo<uint32_t>(id, off);
                    }
                    if (trunc_payload && id.size() > 4)
                        id.resize(id.size() - 4);
                    appendBagRecord(out, ih, id);
                };
                writeIndexData(0, conn0_offs, static_cast<uint32_t>(conn0_offs.size()), false);
                if (write_conn1_index) {
                    const uint32_t cnt = conn1_index_count_override > 0 ? conn1_index_count_override
                                                                        : static_cast<uint32_t>(conn1_offs.size());
                    auto entries = conn1_offs;
                    if (cnt < entries.size())
                        entries.resize(cnt);
                    writeIndexData(1, entries, cnt, truncate_conn1_index_payload);
                }

                const uint64_t idx_pos = out.size();
                const auto final_h = makeHdr(idx_pos);
                std::memcpy(out.data() + hdr_pos + 4, final_h.data(), final_h.size());

                for (uint32_t cid = 0; cid < 2; ++cid) {
                    std::vector<uint8_t> coh, cod;
                    auto addh = [&](const std::vector<uint8_t>& f) { coh.insert(coh.end(), f.begin(), f.end()); };
                    auto addd = [&](const std::vector<uint8_t>& f) { cod.insert(cod.end(), f.begin(), f.end()); };
                    addh(makeBagU8("op", 0x07));
                    addh(makeBagU32("conn", cid));
                    addh(makeBagStr("topic", cid == 0 ? "/imu" : "/cam"));
                    addd(makeBagStr("topic", cid == 0 ? "/imu" : "/cam"));
                    addd(makeBagStr("type", "std_msgs/String"));
                    addd(makeBagStr("md5sum", "00000000000000000000000000000000"));
                    appendBagRecord(out, coh, cod);
                }
                {
                    std::vector<uint8_t> cih, cid;
                    auto addci = [&](const std::vector<uint8_t>& f) { cih.insert(cih.end(), f.begin(), f.end()); };
                    addci(makeBagU8("op", 0x06));
                    addci(makeBagU32("ver", 1));
                    addci(makeBagU64("chunk_pos", chunk_pos));
                    addci(makeBagTime("start_time", t0));
                    addci(makeBagTime("end_time", t0 + 30'000'000ULL));
                    addci(makeBagU32("count", 2));
                    appendLeIo<uint32_t>(cid, 0);
                    appendLeIo<uint32_t>(cid, 2);
                    appendLeIo<uint32_t>(cid, 1);
                    appendLeIo<uint32_t>(cid, chunkinfo_conn1_count_override.value_or(2u));
                    appendBagRecord(out, cih, cid);
                }
                std::ofstream f(p, std::ios::binary);
                f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
            };

            const auto bag_missing_cam_idx = dir / "missing_cam_indexdata.bag";
            writeTwoConnBag(bag_missing_cam_idx, /*write_conn1_index=*/false, false, 0);
            const auto sum_mci = readRosbagSummary(bag_missing_cam_idx);
            const auto cam_idx = buildRosbagChannelIndex(bag_missing_cam_idx, sum_mci, 1);
            ASSERT_EQ(cam_idx.entries.size(), 2u);
            EXPECT_EQ(cam_idx.entries[0].log_time_ns, t0 + 10'000'000ULL);
            EXPECT_EQ(cam_idx.entries[1].log_time_ns, t0 + 30'000'000ULL);

            const auto bag_trunc_idx = dir / "trunc_cam_indexdata.bag";
            writeTwoConnBag(bag_trunc_idx, /*write_conn1_index=*/true, /*truncate_conn1_index_payload=*/true, 0);
            const auto sum_ti = readRosbagSummary(bag_trunc_idx);
            EXPECT_THROW((void)buildRosbagChannelIndex(bag_trunc_idx, sum_ti, 1), std::runtime_error);

            const auto bag_short_cnt_idx = dir / "short_cnt_cam_indexdata.bag";
            writeTwoConnBag(bag_short_cnt_idx, /*write_conn1_index=*/true, false, /*conn1_index_count_override=*/1);
            const auto sum_sci = readRosbagSummary(bag_short_cnt_idx);
            EXPECT_THROW((void)buildRosbagChannelIndex(bag_short_cnt_idx, sum_sci, 1), std::runtime_error);

            // Explicit zero ChunkInfo count while IndexData contains 2 entries MUST throw (never silently skip!).
            const auto bag_zero_ci_cnt = dir / "zero_chunkinfo_cnt.bag";
            writeTwoConnBag(bag_zero_ci_cnt, /*write_conn1_index=*/true, false, 0, /*chunkinfo_conn1_count_override=*/0u);
            const auto sum_zci = readRosbagSummary(bag_zero_ci_cnt);
            EXPECT_THROW((void)buildRosbagChannelIndex(bag_zero_ci_cnt, sum_zci, 1), std::runtime_error);
        }

        // 9. Single chunk exceeding the chronological merge memory budget MUST throw even on chunk 0.
        const auto bag_single_big = dir / "single_big_chunk.bag";
        std::vector<TestBagMsg> single_chunk_msgs;
        for (int i = 0; i < 64; ++i)
            single_chunk_msgs.push_back({0, t0 + uint64_t(i) * 1'000'000ULL, std::vector<uint8_t>(64, 0xAB), false, false});
        writeTestBag(bag_single_big, {single_chunk_msgs});
        const auto sum_single_big = readRosbagSummary(bag_single_big);
        // Tight payload budget (smaller than chunk bytes).
        EXPECT_THROW(streamRosbagMessages(bag_single_big, sum_single_big, {0}, [](const RosbagMessageView&) { return true; }, {}, /*max_active_bytes=*/512), std::runtime_error);
        // Budget larger than chunk payload alone (~6.8 KiB) but smaller than payload + InnerMsg metadata capacity.
        const uint64_t payload_only_plus_128 = sum_single_big.chunks[0].uncompressed_size + 128ULL;
        EXPECT_THROW(streamRosbagMessages(bag_single_big, sum_single_big, {0}, [](const RosbagMessageView&) { return true; }, {}, payload_only_plus_128), std::runtime_error);

        std::filesystem::remove_all(dir);
    }
} // namespace
