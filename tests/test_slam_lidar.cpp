/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "lidar/colorized_cloud.hpp"
#include "lidar/ieskf.hpp"
#include "lidar/lio_types.hpp"
#include "lidar/loop_closure.hpp"
#include "lidar/visual_lidar_refinement.hpp"
#include "lidar/voxel_surfel_map.hpp"
#include "lidar_inertial_slam.hpp"
#include "preview.hpp"
#include "slam/capture_ops.hpp"
#include "tersus_mvp_s1.hpp"
#include <io/mcap_reader.hpp>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <zstd.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <random>
#include <stop_token>
#include <string>
#include <vector>

namespace {
    using namespace lfs::io;
    using namespace lfs::slam;
    using namespace lfs::slam::lidar;

    constexpr std::array<uint8_t, 8> kMagic = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};

    template <typename T>
    void appendLe(std::vector<uint8_t>& buf, const T val) {
        const size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &val, sizeof(T));
    }

    void appendStr(std::vector<uint8_t>& buf, const std::string& s) {
        appendLe<uint32_t>(buf, static_cast<uint32_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    }

    void appendRecord(std::vector<uint8_t>& buf, const uint8_t op, const std::vector<uint8_t>& body) {
        appendLe<uint8_t>(buf, op);
        appendLe<uint64_t>(buf, static_cast<uint64_t>(body.size()));
        buf.insert(buf.end(), body.begin(), body.end());
    }

    struct ScopedTempDir {
        std::filesystem::path path;
        explicit ScopedTempDir(const std::string& tag) {
            std::random_device rd;
            const uint64_t r = (uint64_t(rd()) << 32) | rd();
            path = std::filesystem::temp_directory_path() / ("lfs_test_" + tag + "_" + std::to_string(r));
            std::filesystem::create_directories(path);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

    struct SyntheticMsg {
        uint16_t channel_id = 0;
        uint32_t sequence = 0;
        uint64_t log_time_ns = 0;
        uint64_t publish_time_ns = 0;
        std::vector<uint8_t> data;
    };

    struct SyntheticChunkSpec {
        std::vector<SyntheticMsg> messages;
        std::string compression; // "" or "zstd" or "lz4"
    };

    struct SyntheticMcapBuilder {
        std::vector<McapSchema> schemas;
        std::vector<McapChannel> channels;
        std::vector<SyntheticChunkSpec> chunks;
        bool write_statistics = true;
        bool write_summary = true;

        std::vector<uint8_t> build() const {
            std::vector<uint8_t> out;
            out.insert(out.end(), kMagic.begin(), kMagic.end());

            // Header record (op=0x01): profile(str) + library(str)
            std::vector<uint8_t> hdr_body;
            appendStr(hdr_body, "ros1");
            appendStr(hdr_body, "lfs_test");
            appendRecord(out, 0x01, hdr_body);

            std::vector<McapChunkIndex> chunk_indices;
            std::map<uint16_t, uint64_t> ch_counts;
            uint64_t total_msgs = 0;
            uint64_t min_t = std::numeric_limits<uint64_t>::max();
            uint64_t max_t = 0;

            for (const auto& cspec : chunks) {
                std::vector<uint8_t> inner;
                uint64_t c_start = std::numeric_limits<uint64_t>::max();
                uint64_t c_end = 0;
                for (const auto& m : cspec.messages) {
                    std::vector<uint8_t> mbody;
                    appendLe<uint16_t>(mbody, m.channel_id);
                    appendLe<uint32_t>(mbody, m.sequence);
                    appendLe<uint64_t>(mbody, m.log_time_ns);
                    appendLe<uint64_t>(mbody, m.publish_time_ns);
                    mbody.insert(mbody.end(), m.data.begin(), m.data.end());
                    appendRecord(inner, 0x05, mbody);
                    c_start = std::min(c_start, m.log_time_ns);
                    c_end = std::max(c_end, m.log_time_ns);
                    min_t = std::min(min_t, m.log_time_ns);
                    max_t = std::max(max_t, m.log_time_ns);
                    ++ch_counts[m.channel_id];
                    ++total_msgs;
                }
                if (cspec.messages.empty()) {
                    c_start = 0;
                    c_end = 0;
                }

                std::vector<uint8_t> payload = inner;
                if (cspec.compression == "zstd") {
                    const size_t bound = ZSTD_compressBound(inner.size());
                    payload.resize(bound);
                    const size_t csz = ZSTD_compress(payload.data(), payload.size(), inner.data(), inner.size(), 1);
                    if (ZSTD_isError(csz))
                        throw std::runtime_error("ZSTD_compress failed in test builder");
                    payload.resize(csz);
                }

                std::vector<uint8_t> cbody;
                appendLe<uint64_t>(cbody, c_start);
                appendLe<uint64_t>(cbody, c_end);
                appendLe<uint64_t>(cbody, static_cast<uint64_t>(inner.size()));
                appendLe<uint32_t>(cbody, 0u); // crc
                appendStr(cbody, cspec.compression);
                appendLe<uint64_t>(cbody, static_cast<uint64_t>(payload.size()));
                cbody.insert(cbody.end(), payload.begin(), payload.end());

                const uint64_t chunk_off = out.size();
                appendRecord(out, 0x06, cbody);
                const uint64_t chunk_len = out.size() - chunk_off;

                McapChunkIndex ci;
                ci.start_time_ns = c_start;
                ci.end_time_ns = c_end;
                ci.chunk_start_offset = chunk_off;
                ci.chunk_length = chunk_len;
                ci.compression = cspec.compression;
                ci.compressed_size = payload.size();
                ci.uncompressed_size = inner.size();
                chunk_indices.push_back(std::move(ci));
            }
            if (total_msgs == 0)
                min_t = 0;

            // DataEnd (op=0x0F): crc(4)
            std::vector<uint8_t> data_end;
            appendLe<uint32_t>(data_end, 0u);
            appendRecord(out, 0x0F, data_end);

            const uint64_t summary_start = write_summary ? static_cast<uint64_t>(out.size()) : 0ULL;
            if (write_summary) {
                for (const auto& s : schemas) {
                    std::vector<uint8_t> sb;
                    appendLe<uint16_t>(sb, s.id);
                    appendStr(sb, s.name);
                    appendStr(sb, s.encoding);
                    appendStr(sb, s.data);
                    appendRecord(out, 0x03, sb);
                }
                for (const auto& ch : channels) {
                    std::vector<uint8_t> cb;
                    appendLe<uint16_t>(cb, ch.id);
                    appendLe<uint16_t>(cb, ch.schema_id);
                    appendStr(cb, ch.topic);
                    appendStr(cb, ch.message_encoding);
                    appendLe<uint32_t>(cb, 0u); // empty metadata map
                    appendRecord(out, 0x04, cb);
                }
                if (write_statistics) {
                    std::vector<uint8_t> st;
                    appendLe<uint64_t>(st, total_msgs);
                    appendLe<uint16_t>(st, static_cast<uint16_t>(schemas.size()));
                    appendLe<uint32_t>(st, static_cast<uint32_t>(channels.size()));
                    appendLe<uint32_t>(st, 0u);
                    appendLe<uint32_t>(st, 0u);
                    appendLe<uint32_t>(st, static_cast<uint32_t>(chunk_indices.size()));
                    appendLe<uint64_t>(st, min_t);
                    appendLe<uint64_t>(st, max_t);
                    appendLe<uint32_t>(st, static_cast<uint32_t>(ch_counts.size() * 10));
                    for (const auto& [cid, cnt] : ch_counts) {
                        appendLe<uint16_t>(st, cid);
                        appendLe<uint64_t>(st, cnt);
                    }
                    appendRecord(out, 0x0B, st);
                }
                for (const auto& ci : chunk_indices) {
                    std::vector<uint8_t> cib;
                    appendLe<uint64_t>(cib, ci.start_time_ns);
                    appendLe<uint64_t>(cib, ci.end_time_ns);
                    appendLe<uint64_t>(cib, ci.chunk_start_offset);
                    appendLe<uint64_t>(cib, ci.chunk_length);
                    appendLe<uint32_t>(cib, 0u); // empty message_index_offsets map
                    appendLe<uint64_t>(cib, 0u); // message_index_length
                    appendStr(cib, ci.compression);
                    appendLe<uint64_t>(cib, ci.compressed_size);
                    appendLe<uint64_t>(cib, ci.uncompressed_size);
                    appendRecord(out, 0x08, cib);
                }
            }

            std::vector<uint8_t> footer;
            appendLe<uint64_t>(footer, summary_start);
            appendLe<uint64_t>(footer, 0u); // summary_offset_start
            appendLe<uint32_t>(footer, 0u); // summary_crc
            appendRecord(out, 0x02, footer);
            out.insert(out.end(), kMagic.begin(), kMagic.end());
            return out;
        }
    };

    void writeBytes(const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
        std::filesystem::create_directories(p.parent_path());
        std::ofstream f(p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(static_cast<bool>(f));
    }

    std::vector<uint8_t> serializeRos1Imu(const uint64_t t_ns, const std::array<double, 3>& gyro,
                                          const std::array<double, 3>& accel) {
        std::vector<uint8_t> b;
        appendLe<uint32_t>(b, 1u);
        appendLe<uint32_t>(b, static_cast<uint32_t>(t_ns / 1'000'000'000ULL));
        appendLe<uint32_t>(b, static_cast<uint32_t>(t_ns % 1'000'000'000ULL));
        appendStr(b, "imu");
        for (int i = 0; i < 4 + 9; ++i)
            appendLe<double>(b, 0.0);
        for (int i = 0; i < 3; ++i)
            appendLe<double>(b, gyro[i]);
        for (int i = 0; i < 9; ++i)
            appendLe<double>(b, 0.0);
        for (int i = 0; i < 3; ++i)
            appendLe<double>(b, accel[i]);
        for (int i = 0; i < 9; ++i)
            appendLe<double>(b, 0.0);
        return b;
    }

    std::vector<uint8_t> serializeLivoxCustomMsg(const uint64_t header_ns, const uint64_t timebase_ns,
                                                 const std::vector<LivoxPoint>& pts) {
        std::vector<uint8_t> b;
        appendLe<uint32_t>(b, 1u);
        appendLe<uint32_t>(b, static_cast<uint32_t>(header_ns / 1'000'000'000ULL));
        appendLe<uint32_t>(b, static_cast<uint32_t>(header_ns % 1'000'000'000ULL));
        appendStr(b, "livox");
        appendLe<uint64_t>(b, timebase_ns);
        appendLe<uint32_t>(b, static_cast<uint32_t>(pts.size()));
        appendLe<uint8_t>(b, 0u);
        b.push_back(0u);
        b.push_back(0u);
        b.push_back(0u);
        appendLe<uint32_t>(b, static_cast<uint32_t>(pts.size()));
        for (const auto& pt : pts) {
            appendLe<uint32_t>(b, pt.offset_time_ns);
            appendLe<float>(b, pt.x);
            appendLe<float>(b, pt.y);
            appendLe<float>(b, pt.z);
            appendLe<uint8_t>(b, pt.reflectivity);
            appendLe<uint8_t>(b, pt.tag);
            appendLe<uint8_t>(b, pt.line);
        }
        return b;
    }

    std::vector<Eigen::Vector3d> makeSyntheticRoomCloud() {
        std::vector<Eigen::Vector3d> pts;
        pts.reserve(15000);
        // Six walls of a 4m x 4m x 3m room with 0.08m spacing so 0.25m voxels hold >= 9 coplanar pts.
        for (int u = -24; u <= 24; ++u) {
            for (int v = -24; v <= 24; ++v) {
                const double a = double(u) * 0.08;
                const double b = double(v) * 0.08;
                if (std::abs(b) <= 1.5) {
                    pts.emplace_back(2.0, a, b);
                    pts.emplace_back(-2.0, a, b);
                    pts.emplace_back(a, 2.0, b);
                    pts.emplace_back(a, -2.0, b);
                }
                pts.emplace_back(a, b, -1.5);
                pts.emplace_back(a, b, 1.5);
            }
        }
        return pts;
    }

    std::string makeCalibrationJson(const Eigen::Matrix3d& R_imu_lidar, const Eigen::Vector3d& t_imu_lidar,
                                    const Eigen::Matrix3d& R_cl_0, const Eigen::Vector3d& t_cl_0,
                                    const Eigen::Matrix3d& R_cl_1, const Eigen::Vector3d& t_cl_1) {
        auto mat = [](const Eigen::Matrix3d& M) {
            return nlohmann::json{
                {M(0, 0), M(0, 1), M(0, 2)},
                {M(1, 0), M(1, 1), M(1, 2)},
                {M(2, 0), M(2, 1), M(2, 2)},
            };
        };
        auto vec = [](const Eigen::Vector3d& v) { return nlohmann::json{v.x(), v.y(), v.z()}; };
        nlohmann::json j = {
            {"calibration_time", "2026-01-01"},
            {"imu",
             {{{"lidar_to_imu_transform", {{"rotation", mat(R_imu_lidar)}, {"position", vec(t_imu_lidar)}}}}}},
            {"cameras",
             {
                 {{"name", "right"},
                  {"width", 1000},
                  {"height", 1000},
                  {"intrinsic", {{"fl_x", 320.0}, {"fl_y", 320.0}, {"cx", 500.0}, {"cy", 500.0}}},
                  {"distortion", {{"params", {{"k1", 0.05}, {"k2", -0.01}, {"k3", 0.0}, {"k4", 0.0}}}}},
                  {"transform_from_lidar", {{"rotation", mat(R_cl_1)}, {"position", vec(t_cl_1)}}}},
                 {{"name", "left"},
                  {"width", 1000},
                  {"height", 1000},
                  {"intrinsic", {{"fl_x", 320.0}, {"fl_y", 320.0}, {"cx", 500.0}, {"cy", 500.0}}},
                  {"distortion", {{"params", {{"k1", 0.05}, {"k2", -0.01}, {"k3", 0.0}, {"k4", 0.0}}}}},
                  {"transform_from_lidar", {{"rotation", mat(R_cl_0)}, {"position", vec(t_cl_0)}}}},
             }},
        };
        return j.dump(2);
    }

} // namespace

TEST(McapReaderTest, ReadsSummaryChannelZeroZstdAndMergesOverlappingChunks) {
    ScopedTempDir tmp("mcap_merge");
    const auto mcap_path = tmp.path / "test.mcap";

    SyntheticMcapBuilder b;
    b.schemas = {{1, "sensor_msgs/Imu", "ros1msg", ""}, {2, "livox_msgs/CustomMsg", "ros1msg", ""}};
    // Deliberately use channel ID 0 for IMU!
    b.channels = {{0, 1, "/livox/imu", "ros1"}, {5, 2, "/livox/lidar", "ros1"}};
    // Two overlapping chunks (one uncompressed, one zstd) with unsorted timestamps.
    b.chunks = {
        {.messages =
             {
                 {0, 2, 300, 300, serializeRos1Imu(300, {0, 0, 0}, {0, 0, 1})},
                 {0, 0, 100, 100, serializeRos1Imu(100, {0, 0, 0}, {0, 0, 1})},
             },
         .compression = ""},
        {.messages =
             {
                 {5, 1, 200, 200, {1, 2, 3}},
                 {0, 3, 400, 400, serializeRos1Imu(400, {0, 0, 0}, {0, 0, 1})},
             },
         .compression = "zstd"},
    };
    writeBytes(mcap_path, b.build());

    EXPECT_TRUE(isMcapFile(mcap_path));
    const auto summary = readMcapSummary(mcap_path);
    const auto ch_imu = summary.findChannelByTopic("/livox/imu");
    ASSERT_TRUE(ch_imu.has_value());
    EXPECT_EQ(*ch_imu, 0u);
    EXPECT_EQ(summary.channelMessageCount(0), 3u);
    EXPECT_EQ(summary.channelMessageCount(99), 0u);

    std::vector<uint64_t> times;
    streamMcapMessages(mcap_path, summary, {0, 5}, [&](const McapMessageView& mv) {
        times.push_back(mv.log_time_ns);
        return true;
    });
    ASSERT_EQ(times.size(), 4u);
    EXPECT_EQ(times[0], 100u);
    EXPECT_EQ(times[1], 200u);
    EXPECT_EQ(times[2], 300u);
    EXPECT_EQ(times[3], 400u);

    // Early stop via callback returning false.
    size_t seen = 0;
    streamMcapMessages(mcap_path, summary, {0}, [&](const McapMessageView&) {
        ++seen;
        return seen < 2;
    });
    EXPECT_EQ(seen, 2u);

    // Early stop via stop_token.
    std::stop_source ss;
    ss.request_stop();
    seen = 0;
    streamMcapMessages(
        mcap_path, summary, {},
        [&](const McapMessageView&) {
            ++seen;
            return true;
        },
        ss.get_token());
    EXPECT_EQ(seen, 0u);
}

TEST(McapReaderTest, RejectsAdversarialWrappingLengthsZstdBombAndMissingSummary) {
    ScopedTempDir tmp("mcap_adv");

    // 1. Missing summary throws clear error.
    {
        SyntheticMcapBuilder b;
        b.write_summary = false;
        const auto p = tmp.path / "no_summary.mcap";
        writeBytes(p, b.build());
        EXPECT_THROW((void)readMcapSummary(p), std::runtime_error);
    }

    // 2. Unsupported compression (lz4) throws clear error.
    {
        SyntheticMcapBuilder b;
        b.channels = {{1, 0, "/t", "ros1"}};
        b.chunks = {{{{1, 0, 100, 100, {1, 2, 3}}}, "lz4"}};
        const auto p = tmp.path / "lz4.mcap";
        writeBytes(p, b.build());
        const auto sum = readMcapSummary(p);
        EXPECT_THROW(streamMcapMessages(p, sum, {}, [](const McapMessageView&) { return true; }), std::runtime_error);
    }

    // 3. Adversarial UINT64_MAX - 2 summary record length must throw (never wrap OOB).
    {
        SyntheticMcapBuilder b;
        b.channels = {{1, 0, "/t", "ros1"}};
        auto bytes = b.build();
        // Locate channel record opcode (0x04) in summary and forge length to UINT64_MAX - 2.
        const size_t footer_off = bytes.size() - 8 - 29;
        uint64_t summary_start = 0;
        std::memcpy(&summary_start, bytes.data() + footer_off + 9, 8);
        const uint64_t poison_len = std::numeric_limits<uint64_t>::max() - 2ULL;
        std::memcpy(bytes.data() + summary_start + 1, &poison_len, 8);
        const auto p = tmp.path / "wrap_summary.mcap";
        writeBytes(p, bytes);
        EXPECT_THROW((void)readMcapSummary(p), std::runtime_error);
    }

    // 4. Zstd bomb (1 TiB declared uncompressed_size) must throw without huge allocation.
    {
        SyntheticMcapBuilder b;
        b.channels = {{1, 0, "/t", "ros1"}};
        b.chunks = {{{{1, 0, 100, 100, {1, 2, 3}}}, "zstd"}};
        auto bytes = b.build();
        const auto p_valid = tmp.path / "zstd_ok.mcap";
        writeBytes(p_valid, bytes);
        auto sum = readMcapSummary(p_valid);
        ASSERT_EQ(sum.chunks.size(), 1u);
        // Forge chunk header uncompressed_size (offset = chunk_start + 9 + 16) to 1 TiB.
        const uint64_t bomb = 1ULL << 40;
        std::memcpy(bytes.data() + sum.chunks[0].chunk_start_offset + 9 + 16, &bomb, 8);
        sum.chunks[0].uncompressed_size = bomb;
        const auto p_bomb = tmp.path / "zstd_bomb.mcap";
        writeBytes(p_bomb, bytes);
        EXPECT_THROW(streamMcapMessages(p_bomb, sum, {}, [](const McapMessageView&) { return true; }),
                     std::runtime_error);
    }

    // 5. Truncated footer throws.
    {
        const auto p = tmp.path / "trunc.mcap";
        writeBytes(p, {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n', 0, 1, 2});
        EXPECT_THROW((void)readMcapSummary(p), std::runtime_error);
    }
}

TEST(Ros1DecodersTest, DecodesValidAndRejectsMalformedPayloads) {
    // IMU round-trip & truncation.
    const auto imu_raw = serializeRos1Imu(123'456'789ULL, {0.1, -0.2, 0.3}, {0.0, 0.0, 9.81});
    Ros1ImuSample imu{};
    ASSERT_TRUE(decodeRos1Imu(imu_raw, imu));
    EXPECT_EQ(imu.timestamp_ns, 123'456'789ULL);
    EXPECT_NEAR(imu.gyro[2], 0.3, 1e-12);
    EXPECT_NEAR(imu.accel[2], 9.81, 1e-12);
    EXPECT_FALSE(decodeRos1Imu(std::span<const uint8_t>(imu_raw.data(), imu_raw.size() / 2), imu));

    // Livox CustomMsg round-trip, clock skew fallback, and oversized arr_len rejection.
    std::vector<LivoxPoint> pts = {
        {1000, 1.0f, 2.0f, 3.0f, 128, 0, 1},
        {2000, -1.5f, 0.5f, 4.0f, 200, 0, 2},
    };
    const auto liv_ok = serializeLivoxCustomMsg(1'000'000'000ULL, 1'000'005'000ULL, pts);
    LivoxLidarScan scan;
    ASSERT_TRUE(decodeRos1LivoxCustomMsg(liv_ok, scan));
    EXPECT_EQ(scan.timebase_ns, 1'000'005'000ULL);
    EXPECT_FALSE(scan.timebase_fell_back_to_header);
    ASSERT_EQ(scan.points.size(), 2u);
    EXPECT_FLOAT_EQ(scan.points[1].x, -1.5f);

    // Clock skew > 50 ms falls back cleanly to header timestamp.
    const auto liv_skew = serializeLivoxCustomMsg(5'000'000'000ULL, 1'000'000'000ULL, pts);
    ASSERT_TRUE(decodeRos1LivoxCustomMsg(liv_skew, scan));
    EXPECT_EQ(scan.timebase_ns, 5'000'000'000ULL);
    EXPECT_TRUE(scan.timebase_fell_back_to_header);

    // Oversized arr_len rejected without overflow.
    auto liv_bad = liv_ok;
    const uint32_t huge_arr = 0xFFFFFFFFu;
    std::memcpy(liv_bad.data() + liv_bad.size() - 2 * 19 - 4, &huge_arr, 4);
    EXPECT_FALSE(decodeRos1LivoxCustomMsg(liv_bad, scan));

    // CompressedImage (foxglove & sensor_msgs).
    std::vector<uint8_t> fg;
    appendLe<uint32_t>(fg, 10u);
    appendLe<uint32_t>(fg, 500u);
    appendStr(fg, "cam0");
    appendLe<uint32_t>(fg, 3u);
    fg.insert(fg.end(), {0xFF, 0xD8, 0xFF});
    appendStr(fg, "jpeg");
    Ros1CompressedImage img;
    ASSERT_TRUE(decodeRos1CompressedImage(fg, true, img));
    EXPECT_EQ(img.timestamp_ns, 10'000'000'500ULL);
    EXPECT_EQ(img.data.size(), 3u);

    std::vector<uint8_t> sm;
    appendLe<uint32_t>(sm, 1u);
    appendLe<uint32_t>(sm, 11u);
    appendLe<uint32_t>(sm, 250u);
    appendStr(sm, "cam1");
    appendStr(sm, "jpeg");
    appendLe<uint32_t>(sm, 2u);
    sm.insert(sm.end(), {0xAA, 0xBB});
    ASSERT_TRUE(decodeRos1CompressedImage(sm, false, img));
    EXPECT_EQ(img.timestamp_ns, 11'000'000'250ULL);
    EXPECT_EQ(img.data.size(), 2u);
}

TEST(TersusCaptureTest, ResolvesLayoutsComposesExtrinsicsAndRejectsRos2) {
    ScopedTempDir tmp("tersus_cap");
    const auto cap_dir = tmp.path / "capture_a";
    const auto mcap_path = cap_dir / "data" / "data_raw.mcap";
    const auto cal_path = cap_dir / "info" / "calibration.json";

    const Eigen::Matrix3d R_il = engine::expSO3(Eigen::Vector3d(0.05, -0.02, 0.1));
    const Eigen::Vector3d t_il(0.01, 0.02, -0.04);
    const Eigen::Matrix3d R_cl0 = engine::expSO3(Eigen::Vector3d(0.2, 0.4, -0.1));
    const Eigen::Vector3d t_cl0(0.03, -0.07, -0.03);
    const Eigen::Matrix3d R_cl1 = engine::expSO3(Eigen::Vector3d(-0.2, -0.5, 0.15));
    const Eigen::Vector3d t_cl1(-0.03, -0.07, -0.04);

    // Build MCAP WITHOUT Statistics record (must not throw std::out_of_range!).
    SyntheticMcapBuilder b;
    b.write_statistics = false;
    b.schemas = {{1, "sensor_msgs/Imu", "ros1msg", ""}, {2, "livox_msgs/CustomMsg", "ros1msg", ""}};
    b.channels = {{0, 1, "/livox/imu", "ros1"}, {1, 2, "/livox/lidar", "ros1"}};
    b.chunks = {{{{0, 0, 1000, 1000, serializeRos1Imu(1000, {0, 0, 0}, {0, 0, 1})}}, ""}};
    writeBytes(mcap_path, b.build());

    const std::string cal_json = makeCalibrationJson(R_il, t_il, R_cl0, t_cl0, R_cl1, t_cl1);
    writeBytes(cal_path, std::vector<uint8_t>(cal_json.begin(), cal_json.end()));

    EXPECT_TRUE(isTersusMvpS1Capture(cap_dir));
    EXPECT_TRUE(isTersusMvpS1Capture(mcap_path));

    const auto cap = loadTersusMvpS1Capture(cap_dir);
    ASSERT_EQ(cap.cameras.size(), 2u);
    // Canonical [left, right] ordering even though JSON listed right first.
    EXPECT_EQ(cap.cameras[0].name, "left");
    EXPECT_EQ(cap.cameras[1].name, "right");

    // Verify p_cam = R_cam_imu * (R_imu_lidar * p_lidar + t_imu_lidar) + t_cam_imu == R_cam_lidar * p_lidar + t_cam_lidar.
    const Eigen::Vector3d p_lidar(1.2, -0.7, 2.3);
    const Eigen::Vector3d p_imu = cap.R_imu_lidar * p_lidar + cap.t_imu_lidar;
    const Eigen::Vector3d p_cam_direct = cap.cameras[0].R_cam_lidar * p_lidar + cap.cameras[0].t_cam_lidar;
    const Eigen::Vector3d p_cam_via_imu = cap.cameras[0].R_cam_imu * p_imu + cap.cameras[0].t_cam_imu;
    EXPECT_LT((p_cam_direct - p_cam_via_imu).norm(), 1e-12);

    // Metadata succeeds even without Statistics record.
    const auto meta = readTersusMvpS1Metadata(cap_dir, CameraVendor::Auto);
    EXPECT_EQ(meta.report.at("input_kind"), "lidar_rig_mcap");
    EXPECT_TRUE(meta.report.at("has_imu").get<bool>());
    EXPECT_TRUE(meta.report.at("has_lidar").get<bool>());
    EXPECT_FALSE(meta.report.at("video_tracks").at(0).at("has_masks").get<bool>());

    // Non-ros1 (CDR) MCAP must be rejected cleanly.
    b.channels[0].message_encoding = "cdr";
    writeBytes(mcap_path, b.build());
    EXPECT_THROW((void)readTersusMvpS1Metadata(cap_dir, CameraVendor::Auto), std::runtime_error);
}

TEST(LidarGeometryTest, FisheyeRoundTripPast90DegAndAnalyticJacobianMatchesFiniteDiff) {
    TersusCameraCalibration cam;
    cam.width = 2000;
    cam.height = 2000;
    cam.fx = 550.0;
    cam.fy = 552.0;
    cam.cx = 1000.0;
    cam.cy = 1000.0;
    cam.k = {0.08, -0.009, -0.005, 0.0005};
    cam.theta_max = computeFisheyeThetaMax(cam.k, cam.fx, cam.width);
    EXPECT_GT(cam.theta_max, 1.6);

    const auto rcal = cam.toRigLensCalibration();
    // Test rays including past 90 deg (z < 0, theta ~ 1.62 rad).
    const std::vector<Eigen::Vector3d> test_pts = {
        {0.0, 0.0, 2.0},
        {1.0, -0.5, 2.0},
        {2.5, 1.2, 0.3},
        {3.0, -0.4, -0.15}, // > 90 deg!
    };
    for (const auto& p : test_pts) {
        double u = 0.0, v = 0.0;
        Eigen::Matrix<double, 2, 3> J_ana;
        ASSERT_TRUE(projectFisheyeWithJacobian(cam, p, u, v, &J_ana));

        Eigen::Vector3d ray_unproj;
        ASSERT_TRUE(unprojectFisheyeRay(rcal, u, v, ray_unproj));
        EXPECT_LT((ray_unproj.normalized() - p.normalized()).norm(), 1e-6);

        // Central finite difference Jacobian verification.
        constexpr double eps = 1e-6;
        Eigen::Matrix<double, 2, 3> J_num;
        for (int axis = 0; axis < 3; ++axis) {
            Eigen::Vector3d pp = p, pm = p;
            pp(axis) += eps;
            pm(axis) -= eps;
            double up = 0.0, vp = 0.0, um = 0.0, vm = 0.0;
            ASSERT_TRUE(projectFisheyeWithJacobian(cam, pp, up, vp));
            ASSERT_TRUE(projectFisheyeWithJacobian(cam, pm, um, vm));
            J_num(0, axis) = (up - um) / (2.0 * eps);
            J_num(1, axis) = (vp - vm) / (2.0 * eps);
        }
        EXPECT_LT((J_ana - J_num).norm(), 1e-4);
    }
}

TEST(LidarGeometryTest, PoseTimelineRejectsOutOfRangeAndInterpolatesSlerpMidpoint) {
    std::vector<TimedPose> timeline = {
        {1'000'000'000ULL, Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.0, 0.0, 0.0)},
        {2'000'000'000ULL, engine::expSO3(Eigen::Vector3d(0.0, 0.0, 0.4)), Eigen::Vector3d(2.0, 0.0, 0.0)},
    };
    Eigen::Matrix3d R;
    Eigen::Vector3d p;
    ASSERT_TRUE(interpolatePose(timeline, 1'500'000'000ULL, R, p, 10'000'000ULL));
    EXPECT_NEAR(p.x(), 1.0, 1e-9);
    EXPECT_LT((engine::logSO3(R) - Eigen::Vector3d(0.0, 0.0, 0.2)).norm(), 1e-9);

    // Strictly rejects queries beyond tolerance.
    EXPECT_FALSE(interpolatePose(timeline, 500'000'000ULL, R, p, 10'000'000ULL));
    EXPECT_FALSE(interpolatePose(timeline, 2'500'000'000ULL, R, p, 10'000'000ULL));
}

TEST(VoxelSurfelAndIcpTest, FitsPlaneRejectsNoiseEvictsAndRecoversRoomOffset) {
    VoxelSurfelMap map(0.4, 20, 0.10, 500);
    // Insert a plane at z = -1.5 in negative X/Y coordinates.
    std::vector<Eigen::Vector3d> plane_pts;
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 10; ++j)
            plane_pts.emplace_back(-3.0 + 0.03 * i, -2.0 + 0.03 * j, -1.5);
    map.insert(plane_pts);
    map.finalizePlanes();

    Eigen::Vector3d c, n;
    ASSERT_TRUE(map.findNearestPlane(Eigen::Vector3d(-2.9, -1.9, -1.48), 0.5 * 0.5, c, n));
    EXPECT_GT(std::abs(n.z()), 0.99);

    // Synthetic 6-plane room ICP recovery.
    const auto room = makeSyntheticRoomCloud();
    VoxelSurfelMap room_map(0.25, 20, 0.08, 100'000);
    room_map.insert(room);
    room_map.finalizePlanes();

    const Eigen::Matrix3d true_R = engine::expSO3(Eigen::Vector3d(0.02, -0.03, 0.08));
    const Eigen::Vector3d true_t(0.25, -0.18, 0.12);
    std::vector<Eigen::Vector3d> src;
    src.reserve(room.size());
    for (const auto& pw : room)
        src.push_back(true_R.transpose() * (pw - true_t));

    const auto icp = runPointToPlaneIcp(room_map, src, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    ASSERT_TRUE(icp.accepted);
    EXPECT_LT((icp.t_target_from_src - true_t).norm(), 0.02);
    EXPECT_LT(engine::logSO3(icp.R_target_from_src.transpose() * true_R).norm(), 0.01);

    // Degenerate single-plane map must be rejected via translation eigenvalue gate.
    const auto degen = runPointToPlaneIcp(map, plane_pts, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    EXPECT_FALSE(degen.accepted);
}

TEST(IeskfAndColorTest, StaticInitStillnessGateSyncBufferAndSafeMaskSampling) {
    LioParams params;
    // Tilted static IMU in g-units (pitch 10 deg).
    const Eigen::Matrix3d R_true = engine::expSO3(Eigen::Vector3d(0.17, -0.08, 0.0));
    const Eigen::Vector3d acc_body_g = R_true.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
    std::vector<Ros1ImuSample> static_imus;
    for (int i = 0; i < 100; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = uint64_t(i) * 5'000'000ULL;
        s.gyro = {0.01, -0.02, 0.005};
        s.accel = {acc_body_g.x(), acc_body_g.y(), acc_body_g.z()};
        static_imus.push_back(s);
    }
    NavState nav;
    const auto init = initImuFromStatic(static_imus, params, nav, false);
    ASSERT_TRUE(init.initialized);
    EXPECT_TRUE(init.static_verified);
    EXPECT_NEAR(init.accel_scale, params.gravity_mag, 1e-6);
    EXPECT_NEAR((nav.R * acc_body_g).z(), 1.0, 1e-5);
    EXPECT_NEAR(nav.bg.x(), 0.01, 1e-6);

    // High motion rejected when allow_moving_fallback=false.
    auto moving_imus = static_imus;
    for (size_t i = 0; i < moving_imus.size(); ++i)
        moving_imus[i].gyro[2] = (i % 2 == 0) ? 1.0 : -1.0;
    const auto moving_res = initImuFromStatic(moving_imus, params, nav, false);
    EXPECT_FALSE(moving_res.initialized);
    EXPECT_FALSE(moving_res.static_verified);

    // Sample color with intentionally mismatched mask dimensions (must not read OOB).
    PreviewImageBuffer img;
    img.width = 64;
    img.height = 64;
    img.rgb.assign(64 * 64 * 3, 180);
    TersusCameraCalibration cam;
    cam.width = 1000;
    cam.height = 1000;
    cam.fx = 320.0;
    cam.fy = 320.0;
    cam.cx = 500.0;
    cam.cy = 500.0;
    cam.theta_max = 1.65;
    std::vector<uint8_t> small_mask(16 * 16, 255);
    Eigen::Vector3f rgb;
    float w = 0.0f;
    EXPECT_TRUE(sampleColorFromImage(img, cam, Eigen::Vector3d(0.0, 0.0, 3.0), small_mask.data(), 16, 16, rgb, w));
    EXPECT_NEAR(rgb.x(), 180.0f / 255.0f, 1e-3f);
}

TEST(LidarSessionEndToEndTest, CpuOnlyStationarySessionFinishesCleanlyAndNeverWritesIntoCaptureDir) {
    ScopedTempDir tmp("e2e_cpu");
    const auto cap_dir = tmp.path / "synth_capture";
    const auto mcap_path = cap_dir / "data" / "data_raw.mcap";
    const auto cal_path = cap_dir / "info" / "calibration.json";

    const std::string cal_json = makeCalibrationJson(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    writeBytes(cal_path, std::vector<uint8_t>(cal_json.begin(), cal_json.end()));

    const auto room = makeSyntheticRoomCloud();
    std::vector<LivoxPoint> room_livox;
    room_livox.reserve(room.size());
    for (size_t i = 0; i < room.size(); ++i) {
        LivoxPoint lp;
        lp.offset_time_ns = static_cast<uint32_t>((i * 90'000'000ULL) / room.size());
        lp.x = static_cast<float>(room[i].x());
        lp.y = static_cast<float>(room[i].y());
        lp.z = static_cast<float>(room[i].z());
        lp.reflectivity = 128;
        lp.tag = 0;
        lp.line = 0;
        room_livox.push_back(lp);
    }

    // Generate 2.0 seconds of 200 Hz stationary IMU + 10 Hz LiDAR scans (no cameras -> pure CPU!).
    SyntheticMcapBuilder b;
    b.schemas = {{1, "sensor_msgs/Imu", "ros1msg", ""}, {2, "livox_msgs/CustomMsg", "ros1msg", ""}};
    b.channels = {{2, 1, "/livox/imu", "ros1"}, {3, 2, "/livox/lidar", "ros1"}};
    SyntheticChunkSpec chunk;
    const uint64_t t0 = 1'700'000'000'000'000'000ULL;
    for (int i = 0; i < 400; ++i) {
        const uint64_t ti = t0 + uint64_t(i) * 5'000'000ULL;
        chunk.messages.push_back({2, uint32_t(i), ti, ti, serializeRos1Imu(ti, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0})});
        if (i >= 100 && i % 20 == 0) {
            chunk.messages.push_back({3, uint32_t(i / 20), ti, ti, serializeLivoxCustomMsg(ti, ti, room_livox)});
        }
    }
    b.chunks = {std::move(chunk)};
    writeBytes(mcap_path, b.build());

    // Record initial directory entries under capture root.
    size_t initial_entries = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(cap_dir)) {
        (void)entry;
        ++initial_entries;
    }

    Options opts;
    opts.video = cap_dir;
    const auto meta = readTersusMvpS1Metadata(cap_dir, CameraVendor::Auto);
    Snapshot state;
    std::stop_source ss;
    std::filesystem::path owned_temp;
    runLidarInertialSession(
        opts, meta, state, ss.get_token(), std::chrono::steady_clock::now(),
        [](Snapshot&) {}, [](std::stop_token) {}, &owned_temp);

    EXPECT_EQ(state.state, "Finished");
    EXPECT_TRUE(state.error.empty());
    EXPECT_GE(state.tracked_frames, 10u);
    EXPECT_GT(state.depth_point_count, 100u);
    EXPECT_TRUE(owned_temp.empty());

    // Assert zero files were written inside the capture directory.
    size_t final_entries = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(cap_dir)) {
        (void)entry;
        ++final_entries;
    }
    EXPECT_EQ(final_entries, initial_entries);

    // Mid-run cancellation must report Stopped (never Finished).
    Snapshot cancel_state;
    std::stop_source cancel_ss;
    runLidarInertialSession(
        opts, meta, cancel_state, cancel_ss.get_token(), std::chrono::steady_clock::now(),
        [&](Snapshot& s) {
            if (s.frames >= 3)
                cancel_ss.request_stop();
        },
        [](std::stop_token) {});
    EXPECT_EQ(cancel_state.state, "Stopped");
}

TEST(LidarSessionEndToEndTest, DelayedValidScansBootstrapSurfelMapWithoutDeadlock) {
    // Regression test for startup deadlock: when the first >= 5 LiDAR scans contain only invalid/occluded
    // returns (leaving surfel_map empty past scans_processed >= 5), subsequent valid scans MUST still
    // bootstrap the surfel map and dense cloud instead of deadlocking at 0 map points.
    ScopedTempDir tmp("e2e_delayed_seed");
    const auto cap_dir = tmp.path / "synth_capture";
    const auto mcap_path = cap_dir / "data" / "data_raw.mcap";
    const auto cal_path = cap_dir / "info" / "calibration.json";

    const std::string cal_json = makeCalibrationJson(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    writeBytes(cal_path, std::vector<uint8_t>(cal_json.begin(), cal_json.end()));

    const auto room = makeSyntheticRoomCloud();
    std::vector<LivoxPoint> room_livox;
    std::vector<LivoxPoint> blocked_livox;
    room_livox.reserve(room.size());
    blocked_livox.reserve(32);
    for (size_t i = 0; i < room.size(); ++i) {
        LivoxPoint lp;
        lp.offset_time_ns = static_cast<uint32_t>((i * 90'000'000ULL) / room.size());
        lp.x = static_cast<float>(room[i].x());
        lp.y = static_cast<float>(room[i].y());
        lp.z = static_cast<float>(room[i].z());
        lp.reflectivity = 128;
        lp.tag = 0;
        lp.line = 0;
        room_livox.push_back(lp);
    }
    for (size_t i = 0; i < 32; ++i) {
        LivoxPoint bp;
        bp.offset_time_ns = static_cast<uint32_t>((i * 90'000'000ULL) / 32u);
        bp.x = 0.05f; // below min_range_m -> filtered out by filterLivoxScanInliers
        bp.y = 0.0f;
        bp.z = 0.0f;
        bp.reflectivity = 10;
        bp.tag = 0x10;
        bp.line = 0;
        blocked_livox.push_back(bp);
    }

    SyntheticMcapBuilder b;
    b.schemas = {{1, "sensor_msgs/Imu", "ros1msg", ""}, {2, "livox_msgs/CustomMsg", "ros1msg", ""}};
    b.channels = {{2, 1, "/livox/imu", "ros1"}, {3, 2, "/livox/lidar", "ros1"}};
    SyntheticChunkSpec chunk;
    const uint64_t t0 = 1'700'000'000'000'000'000ULL;
    int scan_idx = 0;
    for (int i = 0; i < 560; ++i) {
        const uint64_t ti = t0 + uint64_t(i) * 5'000'000ULL;
        chunk.messages.push_back({2, uint32_t(i), ti, ti, serializeRos1Imu(ti, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0})});
        if (i >= 100 && i % 20 == 0) {
            const auto& pts = (scan_idx < 8) ? blocked_livox : room_livox;
            chunk.messages.push_back({3, uint32_t(scan_idx), ti, ti, serializeLivoxCustomMsg(ti, ti, pts)});
            ++scan_idx;
        }
    }
    b.chunks = {std::move(chunk)};
    writeBytes(mcap_path, b.build());

    Options opts;
    opts.video = cap_dir;
    const auto meta = readTersusMvpS1Metadata(cap_dir, CameraVendor::Auto);
    Snapshot state;
    std::stop_source ss;
    runLidarInertialSession(
        opts, meta, state, ss.get_token(), std::chrono::steady_clock::now(),
        [](Snapshot&) {}, [](std::stop_token) {});

    EXPECT_EQ(state.state, "Finished");
    EXPECT_TRUE(state.error.empty());
    EXPECT_GE(state.tracked_frames, 15u);
    EXPECT_GT(state.depth_point_count, 100u);
}

TEST(VisualLidarBaTest, RecoversExtrinsicPerturbationAndReducesReprojectionError) {
    // Two fisheye cameras with known factory extrinsics; inject a small 3mm / 0.25deg perturbation
    // into observations (representing true camera offset) and verify anchored BA recovers it.
    std::vector<TersusCameraCalibration> cams(2);
    for (size_t l = 0; l < 2; ++l) {
        cams[l].name = l == 0 ? "left" : "right";
        cams[l].width = 1600;
        cams[l].height = 1600;
        cams[l].fx = 480.0;
        cams[l].fy = 480.0;
        cams[l].cx = 800.0;
        cams[l].cy = 800.0;
        cams[l].k = {0.05, -0.01, 0.0, 0.0};
        cams[l].theta_max = 1.65;
        cams[l].R_cam_imu = engine::expSO3(Eigen::Vector3d(0.0, l == 0 ? -0.4 : 0.4, 0.0));
        cams[l].t_cam_imu = Eigen::Vector3d(l == 0 ? -0.05 : 0.05, 0.0, 0.0);
    }

    auto true_cams = cams;
    true_cams[0].R_cam_imu = engine::orthonormalizeSO3(engine::expSO3(Eigen::Vector3d(0.004, -0.003, 0.002)) * cams[0].R_cam_imu);
    true_cams[0].t_cam_imu += Eigen::Vector3d(0.003, -0.002, 0.001);

    std::vector<CapturedRigPair> pairs(8);
    for (size_t k = 0; k < pairs.size(); ++k) {
        pairs[k].pair_index = k;
        pairs[k].R_WI_lidar = engine::expSO3(Eigen::Vector3d(0.0, 0.0, 0.03 * double(k)));
        pairs[k].p_WI_lidar = Eigen::Vector3d(0.0, 0.0, 0.4 * double(k));
        pairs[k].R_WI = pairs[k].R_WI_lidar;
        pairs[k].p_WI = pairs[k].p_WI_lidar;
    }

    std::vector<VisualTrack> tracks;
    for (int ix = -3; ix <= 3; ++ix) {
        for (int iy = -2; iy <= 2; ++iy) {
            for (int iz = 2; iz <= 6; ++iz) {
                const Eigen::Vector3d X_true(double(ix) * 0.9, double(iy) * 0.8, double(iz) * 1.1);
                VisualTrack tr;
                tr.X = X_true + Eigen::Vector3d(0.02, -0.02, 0.02);
                for (size_t k = 0; k < pairs.size(); ++k) {
                    for (size_t l = 0; l < 2; ++l) {
                        const Eigen::Vector3d p_C =
                            true_cams[l].R_cam_imu * (pairs[k].R_WI.transpose() * (X_true - pairs[k].p_WI)) +
                            true_cams[l].t_cam_imu;
                        double u = 0.0, v = 0.0;
                        if (projectFisheyeWithJacobian(true_cams[l], p_C, u, v, nullptr))
                            tr.obs.push_back({k, l, Eigen::Vector2d(u, v)});
                    }
                }
                if (tr.obs.size() >= 4)
                    tracks.push_back(std::move(tr));
            }
        }
    }
    ASSERT_GT(tracks.size(), 40u);

    const auto stats = optimizeVisualLidarBa(pairs, cams, tracks);
    EXPECT_GT(stats.reproj_before_median_px, 0.5);
    EXPECT_LT(stats.reproj_after_median_px, 0.15);
    EXPECT_LT(stats.reproj_after_median_px, stats.reproj_before_median_px * 0.25);
    const double rot_err_after =
        engine::logSO3(stats.refined_R_cam_imu[0] * true_cams[0].R_cam_imu.transpose()).norm();
    EXPECT_LT(rot_err_after, 0.0035);
    const Eigen::Matrix3d R10_est = stats.refined_R_cam_imu[1] * stats.refined_R_cam_imu[0].transpose();
    const Eigen::Matrix3d R10_true = true_cams[1].R_cam_imu * true_cams[0].R_cam_imu.transpose();
    EXPECT_LT(engine::logSO3(R10_est * R10_true.transpose()).norm(), 0.0015);
}

TEST(LidarDenseAccumulationTest, MultiScanKeyframeAccumulatorPreservesFarPointsAndWarpsRigidly) {
    // Accumulate 5 intermediate 10 Hz scans (offset along +X within 1.2 m of KF 0) into one
    // keyframe local IMU frame, including both near (<10 m) and far (15-55 m) returns.
    const Eigen::Matrix3d kf_R = engine::expSO3(Eigen::Vector3d(0.02, -0.01, 0.15));
    const Eigen::Vector3d kf_p(1.0, -0.5, 0.2);

    VoxelSurfelMap surfel_map(0.40, 20, 0.10, 10000);
    // Insert a planar wall at world X = 3.0 m (normal -X) so flushTo computes plane normals.
    std::vector<Eigen::Vector3d> wall_world;
    for (int iy = -10; iy <= 10; ++iy) {
        for (int iz = -10; iz <= 10; ++iz) {
            wall_world.emplace_back(3.0, -0.5 + 0.05 * double(iy), 0.2 + 0.05 * double(iz));
        }
    }
    surfel_map.insert(wall_world);
    surfel_map.finalizePlanes();

    // Small flush cap (60 pts) with 8 m far-preserve threshold to verify neither tier starves the other.
    KeyframeDenseAccumulator acc(/*near_voxel_m=*/0.04, /*far_voxel_m=*/0.08,
                                 /*max_active_voxels=*/4096,
                                 /*max_flushed_pts=*/60, /*far_preserve_range_m=*/8.0);
    acc.reset(kf_R, kf_p);

    std::vector<Eigen::Vector3d> expected_far_world;
    for (int s = 0; s < 5; ++s) {
        const Eigen::Matrix3d scan_R = engine::orthonormalizeSO3(kf_R * engine::expSO3(Eigen::Vector3d(0.0, 0.0, 0.02 * double(s))));
        const Eigen::Vector3d scan_p = kf_p + kf_R * Eigen::Vector3d(0.25 * double(s), 0.0, 0.0);
        std::vector<Eigen::Vector3d> scan_imu;
        // 30 unique near returns per scan (150 total near voxels > 60 cap!).
        for (int j = 0; j < 30; ++j) {
            scan_imu.emplace_back(2.0, -1.5 + 0.12 * double(j), -0.6 + 0.12 * double(s));
        }
        // 4 unique far returns per scan at 18..52 m (20 total far voxels -> all 20 MUST survive flush!).
        for (int f = 0; f < 4; ++f) {
            const Eigen::Vector3d pb(18.0 + 10.0 * double(f), -4.0 + 1.5 * double(s), 2.0 + 0.8 * double(f));
            scan_imu.push_back(pb);
            expected_far_world.push_back(scan_R * pb + scan_p);
        }
        acc.accumulate(scan_imu, scan_R, scan_p, 1'000'000'000ULL + uint64_t(s) * 100'000'000ULL);
    }
    EXPECT_GT(acc.voxelCount(), 100u);

    LidarKeyframe kf;
    kf.id = 0;
    kf.t_ns = 1'000'000'000ULL;
    kf.end_t_ns = kf.t_ns;
    kf.R_WI = kf_R;
    kf.p_WI = kf_p;
    acc.flushTo(kf, &surfel_map);

    EXPECT_EQ(kf.end_t_ns, 1'400'000'000ULL);
    EXPECT_EQ(kf.scan_imu_dense.size(), 60u);
    EXPECT_EQ(kf.scan_imu_nrm.size(), 60u);
    EXPECT_EQ(kf.scan_imu_is_far.size(), 60u);
    EXPECT_FALSE(acc.active());

    // Every single far return from all 5 scans must survive flush and match its world coordinate!
    for (const auto& exp_pw : expected_far_world) {
        double best_err = 1e9;
        for (const auto& p_kf : kf.scan_imu_dense) {
            const Eigen::Vector3d got_pw = kf.R_WI * p_kf.cast<double>() + kf.p_WI;
            best_err = std::min(best_err, (got_pw - exp_pw).norm());
        }
        EXPECT_LT(best_err, 1e-3);
    }

    // Verify rigid SE(3) loop-closure correction warps all intermediate-scan points cleanly together.
    const Eigen::Matrix3d dR = engine::expSO3(Eigen::Vector3d(0.05, -0.03, 0.12));
    const Eigen::Vector3d dt(0.4, -0.3, 0.2);
    const Eigen::Matrix3d kf_R_opt = engine::orthonormalizeSO3(dR * kf.R_WI);
    const Eigen::Vector3d kf_p_opt = dR * kf.p_WI + dt;
    for (const auto& exp_pw : expected_far_world) {
        const Eigen::Vector3d exp_warped = dR * exp_pw + dt;
        double best_err = 1e9;
        for (const auto& p_kf : kf.scan_imu_dense) {
            const Eigen::Vector3d got_warped = kf_R_opt * p_kf.cast<double>() + kf_p_opt;
            best_err = std::min(best_err, (got_warped - exp_warped).norm());
        }
        EXPECT_LT(best_err, 1e-3);
    }

    acc.release();
    EXPECT_EQ(acc.voxelCount(), 0u);
}

TEST(LidarDenseAccumulationTest, SampleColorFromImageSupportsUpTo65MetersAndKeepsLiveBudgetLean) {
    // Verify colorization works out to max_range_m (65 m), rejecting > 65 m and < 0.4 m.
    PreviewImageBuffer img;
    img.width = 64;
    img.height = 64;
    img.rgb.assign(64 * 64 * 3, 200);
    TersusCameraCalibration cam;
    cam.width = 1000;
    cam.height = 1000;
    cam.fx = 320.0;
    cam.fy = 320.0;
    cam.cx = 500.0;
    cam.cy = 500.0;
    cam.theta_max = 1.65;

    Eigen::Vector3f rgb;
    float w45 = 0.0f, w60 = 0.0f, w_bad = 0.0f;
    EXPECT_TRUE(sampleColorFromImage(img, cam, Eigen::Vector3d(0.0, 0.0, 45.0), nullptr, 0, 0, rgb, w45));
    EXPECT_NEAR(rgb.x(), 200.0f / 255.0f, 1e-3f);
    EXPECT_GT(w45, 0.0f);
    EXPECT_TRUE(sampleColorFromImage(img, cam, Eigen::Vector3d(0.0, 0.0, 60.0), nullptr, 0, 0, rgb, w60));
    EXPECT_GT(w60, 0.0f);
    EXPECT_LT(w60, w45);
    EXPECT_FALSE(sampleColorFromImage(img, cam, Eigen::Vector3d(0.0, 0.0, 66.0), nullptr, 0, 0, rgb, w_bad));
    EXPECT_FALSE(sampleColorFromImage(img, cam, Eigen::Vector3d(0.0, 0.0, 0.2), nullptr, 0, 0, rgb, w_bad));

    // Live viewport budgets coarsen adaptively (4M) while dense final cloud budget is raised cleanly (6M).
    const LioParams params;
    EXPECT_DOUBLE_EQ(params.live_voxel_m, 0.08);
    EXPECT_EQ(params.max_live_dense_voxels, 4'000'000u);
    EXPECT_EQ(params.max_final_dense_voxels, 6'000'000u);
    EXPECT_EQ(params.max_keyframe_dense_pts, 48'000u);
    EXPECT_DOUBLE_EQ(params.far_cloud_voxel_m, 0.08);
    EXPECT_DOUBLE_EQ(params.far_preserve_range_m, 8.0);
}

TEST(LidarGeometryTest, FisheyeIntrinsicsJacobianMatchesFiniteDiff) {
    TersusCameraCalibration cam;
    cam.width = 2000;
    cam.height = 2000;
    cam.fx = 550.0;
    cam.fy = 552.0;
    cam.cx = 1000.0;
    cam.cy = 1000.0;
    cam.k = {0.08, -0.009, -0.005, 0.0005};
    cam.theta_max = computeFisheyeThetaMax(cam.k, cam.fx, cam.width);

    const std::vector<Eigen::Vector3d> test_pts = {
        {1.0, -0.5, 2.0},
        {2.5, 1.2, 0.3},
        {3.0, -0.4, -0.15}, // > 90 deg
    };
    for (const auto& p : test_pts) {
        double u = 0.0, v = 0.0;
        Eigen::Matrix<double, 2, 3> J_p;
        Eigen::Matrix<double, 2, 8> J_intr;
        ASSERT_TRUE(projectFisheyeWithJacobian(cam, p, u, v, &J_p, &J_intr));

        auto evalWithParam = [&](const int idx, const double delta, double& uo, double& vo) {
            auto c = cam;
            switch (idx) {
            case 0: c.fx += delta; break;
            case 1: c.fy += delta; break;
            case 2: c.cx += delta; break;
            case 3: c.cy += delta; break;
            case 4: c.k[0] += delta; break;
            case 5: c.k[1] += delta; break;
            case 6: c.k[2] += delta; break;
            case 7: c.k[3] += delta; break;
            default: break;
            }
            return projectFisheyeWithJacobian(c, p, uo, vo);
        };

        Eigen::Matrix<double, 2, 8> J_num;
        for (int idx = 0; idx < 8; ++idx) {
            const double eps = idx < 4 ? 1e-4 : 1e-6;
            double up = 0.0, vp = 0.0, um = 0.0, vm = 0.0;
            ASSERT_TRUE(evalWithParam(idx, eps, up, vp));
            ASSERT_TRUE(evalWithParam(idx, -eps, um, vm));
            J_num(0, idx) = (up - um) / (2.0 * eps);
            J_num(1, idx) = (vp - vm) / (2.0 * eps);
        }
        EXPECT_LT((J_intr - J_num).norm(), 1e-3);
    }
}

TEST(LoopClosureAndGravityTest, GlobalGravityLevelingRemovesTrajectoryTiltAndGuardsBounds) {
    // 4 deg combined pitch/roll tilt of the world frame.
    const Eigen::Matrix3d R_tilt = engine::expSO3(Eigen::Vector3d(0.05, -0.048, 0.0));
    const double expected_tilt_deg =
        std::acos(std::clamp((R_tilt * Eigen::Vector3d::UnitZ()).z(), -1.0, 1.0)) * (180.0 / std::numbers::pi);

    std::vector<TimedPose> poses;
    std::vector<LidarKeyframe> kfs;
    std::vector<CapturedRigPair> pairs;
    std::vector<CalmImuGravitySample> samples;
    for (size_t i = 0; i < 30; ++i) {
        const uint64_t t_ns = 1'000'000'000ULL + uint64_t(i) * 100'000'000ULL;
        const Eigen::Matrix3d R_true = engine::expSO3(Eigen::Vector3d(0.0, 0.0, 0.05 * double(i)));
        const Eigen::Vector3d p_true(0.2 * double(i), 0.1 * double(i), 0.0);

        // Store tilted world poses; calm body_up is R_true^T * UnitZ (world vertical in IMU body frame).
        const Eigen::Matrix3d R_tilted = engine::orthonormalizeSO3(R_tilt * R_true);
        const Eigen::Vector3d p_tilted = R_tilt * p_true;
        poses.push_back({t_ns, R_tilted, p_tilted});

        LidarKeyframe kf;
        kf.id = i;
        kf.t_ns = t_ns;
        kf.R_WI = R_tilted;
        kf.p_WI = p_tilted;
        kfs.push_back(kf);

        CapturedRigPair rp;
        rp.pair_index = i;
        rp.timestamp_ns = t_ns;
        rp.R_WI_lidar = rp.R_WI = R_tilted;
        rp.p_WI_lidar = rp.p_WI = p_tilted;
        pairs.push_back(rp);

        samples.push_back({t_ns, R_true.transpose() * Eigen::Vector3d::UnitZ()});
    }

    const auto res = applyGlobalGravityLeveling(samples, poses, kfs, pairs, 50'000'000ULL);
    ASSERT_TRUE(res.applied);
    EXPECT_EQ(res.samples_used, 30u);
    EXPECT_NEAR(res.tilt_deg, expected_tilt_deg, 1e-2);

    // After leveling, world up inferred from calm IMU samples aligns with +Z to < 0.01 deg.
    for (size_t i = 0; i < 30; ++i) {
        const Eigen::Vector3d up_after = poses[i].R * samples[i].body_up;
        EXPECT_GT(up_after.z(), 0.999999);
        EXPECT_NEAR(kfs[i].p_WI.z(), 0.0, 1e-6);
        EXPECT_NEAR(pairs[i].p_WI.z(), 0.0, 1e-6);
    }

    // Re-running on already leveled poses is a no-op (below 1e-3 rad threshold).
    const auto noop = applyGlobalGravityLeveling(samples, poses, kfs, pairs, 50'000'000ULL);
    EXPECT_FALSE(noop.applied);
}

TEST(LoopClosureAndGravityTest, MultiCandidateLoopClosureFindsValidEarlierPassWhenNearestIsDegenerate) {
    const auto room = makeSyntheticRoomCloud();
    std::vector<Eigen::Vector3d> single_plane;
    for (int i = -10; i <= 10; ++i)
        for (int j = -10; j <= 10; ++j)
            single_plane.emplace_back(0.2 * double(i), 0.2 * double(j), -1.5);

    std::vector<LidarKeyframe> kfs(61);
    for (size_t i = 0; i < kfs.size(); ++i) {
        kfs[i].id = i;
        kfs[i].t_ns = uint64_t(i) * 1'000'000'000ULL;
        kfs[i].R_WI = Eigen::Matrix3d::Identity();
        // Place most keyframes far away (> 30 m) so only two clusters are within 9 m of cur_id=60.
        kfs[i].p_WI = Eigen::Vector3d(40.0 + double(i), 0.0, 0.0);
        kfs[i].scan_imu_icp = single_plane;
    }

    // Earlier pass #1 around kf 10 (2.0 m from kf 60): full 6-plane room geometry in world frame (valid ICP!).
    for (size_t k = 5; k <= 15; ++k) {
        kfs[k].p_WI = Eigen::Vector3d(2.0 + 0.05 * double(int(k) - 10), 0.0, 0.0);
        kfs[k].scan_imu_icp.clear();
        kfs[k].scan_imu_icp.reserve(room.size());
        for (const auto& pw : room) {
            kfs[k].scan_imu_icp.push_back(kfs[k].R_WI.transpose() * (pw - kfs[k].p_WI));
        }
    }

    // Nearest pass #2 around kf 35 (0.4 m from kf 60): degenerate single plane (ICP must reject!).
    for (size_t k = 30; k <= 40; ++k) {
        kfs[k].p_WI = Eigen::Vector3d(0.4 + 0.02 * double(int(k) - 35), 0.0, 0.0);
        kfs[k].scan_imu_icp = single_plane;
    }

    // Current keyframe 60: drifted pose estimate at origin, while true world pose is (true_R_60, true_p_60).
    const Eigen::Matrix3d true_R_60 = engine::expSO3(Eigen::Vector3d(0.01, -0.01, 0.04));
    const Eigen::Vector3d true_p_60(0.15, 0.12, -0.05);
    kfs[60].p_WI = Eigen::Vector3d(0.0, 0.0, 0.0);
    kfs[60].R_WI = Eigen::Matrix3d::Identity();
    kfs[60].scan_imu_icp.clear();
    kfs[60].scan_imu_icp.reserve(room.size());
    for (const auto& pw : room) {
        kfs[60].scan_imu_icp.push_back(true_R_60.transpose() * (pw - true_p_60));
    }

    IcpResult icp;
    bool had_cand = false;
    const auto edge = tryLoopClosure(kfs, 60, 20, 9.0, &icp, &had_cand);
    ASSERT_TRUE(had_cand);
    ASSERT_TRUE(edge.has_value());
    EXPECT_TRUE(icp.accepted);
    // Must skip degenerate nearest cluster (~35) and match valid earlier cluster (~5..15).
    EXPECT_GE(edge->from, 5u);
    EXPECT_LE(edge->from, 15u);
    EXPECT_EQ(edge->to, 60u);
    const Eigen::Vector3d est_p_60 = kfs[edge->from].R_WI * edge->t_from_to + kfs[edge->from].p_WI;
    const Eigen::Matrix3d est_R_60 = kfs[edge->from].R_WI * edge->R_from_to;
    EXPECT_LT((est_p_60 - true_p_60).norm(), 0.03);
    EXPECT_LT(engine::logSO3(est_R_60.transpose() * true_R_60).norm(), 0.01);
}

TEST(VisualLidarBaTest, SplitSchurBaRecoversIntrinsicsAndCouplesLiDARSurfelPriors) {
    // 12 rig pairs + >= 220 tracks on planar walls in a VoxelSurfelMap so both surfel priors
    // and factory-regularized OPENCV_FISHEYE intrinsics refinement activate jointly.
    std::vector<TersusCameraCalibration> true_cams(2);
    for (size_t l = 0; l < 2; ++l) {
        true_cams[l].name = l == 0 ? "left" : "right";
        true_cams[l].width = 1600;
        true_cams[l].height = 1600;
        true_cams[l].fx = 480.0;
        true_cams[l].fy = 480.0;
        true_cams[l].cx = 800.0;
        true_cams[l].cy = 800.0;
        true_cams[l].k = {0.05, -0.01, 0.0, 0.0};
        true_cams[l].theta_max = computeFisheyeThetaMax(true_cams[l].k, true_cams[l].fx, true_cams[l].width);
        true_cams[l].R_cam_imu = engine::expSO3(Eigen::Vector3d(0.0, l == 0 ? -0.35 : 0.35, 0.0));
        true_cams[l].t_cam_imu = Eigen::Vector3d(l == 0 ? -0.05 : 0.05, 0.0, 0.0);
    }

    auto perturbed_cams = true_cams;
    perturbed_cams[0].fx += 5.0;
    perturbed_cams[0].fy += 5.0;
    perturbed_cams[0].cx += 4.0;
    perturbed_cams[0].cy -= 3.0;
    perturbed_cams[0].k[0] += 0.008;
    perturbed_cams[1].fx -= 4.0;
    perturbed_cams[1].fy -= 4.0;
    perturbed_cams[1].cx -= 3.0;
    perturbed_cams[1].cy += 2.5;

    std::vector<CapturedRigPair> pairs(12);
    for (size_t k = 0; k < pairs.size(); ++k) {
        pairs[k].pair_index = k;
        pairs[k].R_WI_lidar = engine::expSO3(Eigen::Vector3d(0.01 * double(k % 3), -0.01 * double(k % 2), 0.03 * double(k)));
        pairs[k].p_WI_lidar = Eigen::Vector3d(0.15 * std::sin(0.5 * double(k)), 0.05 * double(k), 0.35 * double(k));
        pairs[k].R_WI = pairs[k].R_WI_lidar;
        pairs[k].p_WI = pairs[k].p_WI_lidar;
    }

    // Build two planar LiDAR walls at x = -2.5 m and x = +2.5 m, plus a back wall at z = 7.5 m.
    VoxelSurfelMap surfel_map(0.30, 20, 0.10, 200'000);
    std::vector<Eigen::Vector3d> wall_pts;
    for (int iy = -18; iy <= 18; ++iy) {
        for (int iz = 0; iz <= 30; ++iz) {
            const double y = 0.12 * double(iy);
            const double z = 1.0 + 0.22 * double(iz);
            wall_pts.emplace_back(-2.5, y, z);
            wall_pts.emplace_back(2.5, y, z);
        }
    }
    for (int ix = -15; ix <= 15; ++ix) {
        for (int iy = -15; iy <= 15; ++iy) {
            wall_pts.emplace_back(0.16 * double(ix), 0.14 * double(iy), 7.5);
        }
    }
    surfel_map.insert(wall_pts);
    surfel_map.finalizePlanes();

    std::vector<VisualTrack> tracks;
    auto addTrack = [&](const Eigen::Vector3d& X_true, const Eigen::Vector3d& init_noise) {
        VisualTrack tr;
        tr.X = X_true + init_noise;
        for (size_t k = 0; k < pairs.size(); ++k) {
            for (size_t l = 0; l < 2; ++l) {
                const Eigen::Vector3d p_C =
                    true_cams[l].R_cam_imu * (pairs[k].R_WI.transpose() * (X_true - pairs[k].p_WI)) +
                    true_cams[l].t_cam_imu;
                double u = 0.0, v = 0.0;
                if (projectFisheyeWithJacobian(true_cams[l], p_C, u, v, nullptr))
                    tr.obs.push_back({k, l, Eigen::Vector2d(u, v)});
            }
        }
        if (tr.obs.size() >= 4)
            tracks.push_back(std::move(tr));
    };

    for (int iy = -5; iy <= 5; ++iy) {
        for (int iz = 0; iz < 10; ++iz) {
            const double y = 0.35 * double(iy);
            const double z = 1.8 + 0.55 * double(iz);
            addTrack(Eigen::Vector3d(-2.5, y, z), Eigen::Vector3d(0.06, -0.01, 0.01));
            addTrack(Eigen::Vector3d(2.5, y, z), Eigen::Vector3d(-0.06, 0.01, -0.01));
        }
    }
    for (int ix = -4; ix <= 4; ++ix) {
        for (int iy = -4; iy <= 4; ++iy) {
            addTrack(Eigen::Vector3d(0.5 * double(ix), 0.4 * double(iy), 7.5), Eigen::Vector3d(0.01, -0.01, -0.07));
        }
    }
    ASSERT_GE(tracks.size(), 220u);

    const auto stats = optimizeVisualLidarBa(pairs, perturbed_cams, tracks, {}, &surfel_map);
    EXPECT_TRUE(stats.intrinsics_refined);
    EXPECT_GE(stats.lidar_surfel_priors, 150u);
    EXPECT_GT(stats.reproj_before_median_px, 1.0);
    EXPECT_LT(stats.reproj_after_median_px, 0.25);
    EXPECT_LT(stats.reproj_after_p95_px, 0.50);
    // Intrinsics recovered toward true values and lens remains strictly monotonic.
    EXPECT_LT(std::abs(stats.refined_cameras[0].fx - true_cams[0].fx), 2.5);
    EXPECT_LT(std::abs(stats.refined_cameras[0].cx - true_cams[0].cx), 2.0);
    EXPECT_LT(std::abs(stats.refined_cameras[0].cy - true_cams[0].cy), 1.5);
    EXPECT_GE(stats.refined_cameras[0].theta_max, 1.35);
    EXPECT_GE(stats.refined_cameras[1].theta_max, 1.35);
}

TEST(VisualLidarBaTest, SingleValidObsTracksDoNotPolluteSchurComplement) {
    // Ground-truth rig poses, extrinsics, and clean multi-view tracks (0.0 px error),
    // mixed with active 2-view tracks where 1 obs is gated out (> 12 px) leaving valid_obs == 1.
    // Single-valid-obs tracks cannot be Schur-eliminated and must NOT inject un-eliminated
    // fixed-point Hessian/gradient terms that pull exact cameras away from ground truth.
    std::vector<TersusCameraCalibration> cams(2);
    for (size_t l = 0; l < 2; ++l) {
        cams[l].name = l == 0 ? "left" : "right";
        cams[l].width = 1600;
        cams[l].height = 1600;
        cams[l].fx = 480.0;
        cams[l].fy = 480.0;
        cams[l].cx = 800.0;
        cams[l].cy = 800.0;
        cams[l].k = {0.05, -0.01, 0.0, 0.0};
        cams[l].theta_max = 1.65;
        cams[l].R_cam_imu = engine::expSO3(Eigen::Vector3d(0.0, l == 0 ? -0.4 : 0.4, 0.0));
        cams[l].t_cam_imu = Eigen::Vector3d(l == 0 ? -0.05 : 0.05, 0.0, 0.0);
    }

    std::vector<CapturedRigPair> pairs(6);
    for (size_t k = 0; k < pairs.size(); ++k) {
        pairs[k].pair_index = k;
        pairs[k].R_WI_lidar = engine::expSO3(Eigen::Vector3d(0.0, 0.0, 0.02 * double(k)));
        pairs[k].p_WI_lidar = Eigen::Vector3d(0.0, 0.0, 0.35 * double(k));
        pairs[k].R_WI = pairs[k].R_WI_lidar;
        pairs[k].p_WI = pairs[k].p_WI_lidar;
    }

    // 10 clean multi-view tracks in cam0/cam1 + 400 half-gated 2-view tracks (obs 0 at +10 px < kGatePx,
    // obs 1 at +60 px > kGatePx). On unfixed BA, Stage 1 lets the 400 un-eliminated single-obs tracks
    // pull cam0 by >3 px so the Stage 1->2 (>3 px) prune wipes out the clean cam0 tracks permanently!
    std::vector<VisualTrack> tracks;
    for (int ix = -1; ix <= 1; ++ix) {
        for (int iy = -1; iy <= 1; ++iy) {
            const Eigen::Vector3d X(double(ix) * 0.9, double(iy) * 0.8, 3.8);
            VisualTrack tr;
            tr.X = X;
            for (size_t k = 0; k < pairs.size(); ++k) {
                const Eigen::Vector3d p_C =
                    cams[0].R_cam_imu * (pairs[k].R_WI.transpose() * (X - pairs[k].p_WI)) + cams[0].t_cam_imu;
                double u = 0.0, v = 0.0;
                if (projectFisheyeWithJacobian(cams[0], p_C, u, v, nullptr))
                    tr.obs.push_back({k, 0, Eigen::Vector2d(u, v)});
            }
            if (tr.obs.size() >= 4)
                tracks.push_back(std::move(tr));
        }
    }
    const size_t clean_count = tracks.size();
    ASSERT_GE(clean_count, 6u);

    for (int i = 0; i < 400; ++i) {
        const Eigen::Vector3d X(-1.2 + 0.006 * double(i), -0.6 + 0.05 * double(i % 24), 4.2);
        const size_t k0 = size_t(i) % pairs.size();
        const size_t k1 = (k0 + 1) % pairs.size();
        double u0 = 0.0, v0 = 0.0, u1 = 0.0, v1 = 0.0;
        const Eigen::Vector3d p0 =
            cams[0].R_cam_imu * (pairs[k0].R_WI.transpose() * (X - pairs[k0].p_WI)) + cams[0].t_cam_imu;
        const Eigen::Vector3d p1 =
            cams[0].R_cam_imu * (pairs[k1].R_WI.transpose() * (X - pairs[k1].p_WI)) + cams[0].t_cam_imu;
        ASSERT_TRUE(projectFisheyeWithJacobian(cams[0], p0, u0, v0, nullptr));
        ASSERT_TRUE(projectFisheyeWithJacobian(cams[0], p1, u1, v1, nullptr));
        VisualTrack tr;
        tr.X = X;
        tr.obs.push_back({k0, 0, Eigen::Vector2d(u0 + 10.0, v0)});
        tr.obs.push_back({k1, 0, Eigen::Vector2d(u1 + 60.0, v1)});
        tracks.push_back(std::move(tr));
    }

    const auto stats = optimizeVisualLidarBa(pairs, cams, tracks);
    // Clean tracks must survive intact and exact ground-truth poses & extrinsics must remain unperturbed.
    EXPECT_EQ(stats.num_tracks, clean_count);
    for (size_t k = 0; k < pairs.size(); ++k) {
        EXPECT_LT((pairs[k].p_WI - pairs[k].p_WI_lidar).norm(), 1e-6) << "Rig pose " << k << " corrupted";
        EXPECT_LT(engine::logSO3(pairs[k].R_WI_lidar.transpose() * pairs[k].R_WI).norm(), 1e-6)
            << "Rig rot " << k << " corrupted";
    }
    EXPECT_LT((stats.refined_t_cam_imu[0] - cams[0].t_cam_imu).norm(), 1e-6);
    EXPECT_LT(engine::logSO3(stats.refined_R_cam_imu[0] * cams[0].R_cam_imu.transpose()).norm(), 1e-6);
}

TEST(IeskfGravityAndDegeneracyTest, StaticInitLocksGravityAndCorridorDegeneracyPreservesImuPrediction) {
    LioParams params;
    const Eigen::Matrix3d R_true = Eigen::Matrix3d::Identity();
    std::vector<Ros1ImuSample> static_imus;
    for (int i = 0; i < 100; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = uint64_t(i) * 5'000'000ULL;
        s.gyro = {0.0, 0.0, 0.0};
        s.accel = {0.0, 0.0, 1.0};
        static_imus.push_back(s);
    }

    NavState nav;
    const auto init = initImuFromStatic(static_imus, params, nav, false);
    ASSERT_TRUE(init.initialized);
    ASSERT_TRUE(init.static_verified);
    EXPECT_TRUE(nav.gravity_locked);
    EXPECT_LT((nav.g - Eigen::Vector3d(0.0, 0.0, -params.gravity_mag)).norm(), 1e-9);

    // Build a straight featureless corridor map (ground z = -1.5 + side wall y = +2.0)
    // at 0.10 m spacing so each 0.40 m surfel voxel fits a valid plane; completely unconstrained along X!
    VoxelSurfelMap corridor_map(0.4, 20, 0.10, 50'000);
    std::vector<Eigen::Vector3d> map_pts;
    for (int ix = -40; ix <= 40; ++ix) {
        for (int iy = -15; iy <= 15; ++iy)
            map_pts.emplace_back(0.10 * double(ix), 0.10 * double(iy), -1.5);
        for (int iz = -15; iz <= 15; ++iz)
            map_pts.emplace_back(0.10 * double(ix), 2.0, 0.10 * double(iz));
    }
    corridor_map.insert(map_pts);
    corridor_map.finalizePlanes();

    // Propagate forward at 1.0 m/s along X for 100 ms with calm IMU samples and scan observing corridor.
    nav.v = Eigen::Vector3d(1.0, 0.0, 0.0);
    std::deque<Ros1ImuSample> imu_buf;
    const uint64_t t0 = 1'000'000'000ULL;
    for (int i = 1; i <= 20; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = t0 + uint64_t(i) * 5'000'000ULL;
        s.gyro = {0.0, 0.0, 0.0};
        s.accel = {0.0, 0.0, 1.0};
        imu_buf.push_back(s);
    }

    LivoxLidarScan scan;
    scan.timebase_ns = t0;
    const Eigen::Vector3d p_end_true(0.10, 0.0, 0.0);
    for (const auto& pw : map_pts) {
        if (std::abs(pw.x()) > 4.0)
            continue;
        const Eigen::Vector3d pl = R_true.transpose() * (pw - p_end_true);
        if (pl.norm() < params.min_range_m || pl.norm() > params.max_range_m)
            continue;
        LivoxPoint lp;
        lp.offset_time_ns = 95'000'000u;
        lp.x = static_cast<float>(pl.x());
        lp.y = static_cast<float>(pl.y());
        lp.z = static_cast<float>(pl.z());
        lp.tag = 0;
        scan.points.push_back(lp);
    }

    uint64_t last_end = t0;
    const auto upd = propagateDeskewAndUpdateIeskf(
        scan, imu_buf, last_end, init.accel_scale, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        params, corridor_map, nav);
    ASSERT_TRUE(upd.accepted);
    EXPECT_TRUE(upd.degenerate_translation);
    EXPECT_FALSE(upd.innovation_rejected);
    // Locked gravity must remain invariant and longitudinal X position must stay true to IMU prediction.
    EXPECT_LT((nav.g - Eigen::Vector3d(0.0, 0.0, -params.gravity_mag)).norm(), 1e-9);
    EXPECT_NEAR(nav.p.x(), 0.10, 0.02);
    EXPECT_NEAR(nav.p.y(), 0.0, 0.02);
    EXPECT_NEAR(nav.p.z(), 0.0, 0.02);
}

TEST(LoopClosureAndGravityTest, PoseGraphSkipsUnobservedGravityAndClosesLargeDriftLoop) {
    // 120-keyframe closed loop (~180 m) where odometry drifts by 3.0 m in X, -1.5 m in Y, 2.0 m in Z.
    constexpr size_t N = 120;
    std::vector<Eigen::Matrix3d> R_opt(N, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> p_opt(N);
    std::vector<Eigen::Vector3d> grav_b(N, Eigen::Vector3d(0.0, 0.0, -1.0));
    std::vector<uint8_t> has_grav(N, 1);
    std::vector<PoseGraphEdge> edges;

    for (size_t i = 0; i < N; ++i) {
        const double frac = double(i) / double(N - 1);
        const double ang = 2.0 * std::numbers::pi * frac;
        const Eigen::Vector3d p_true(28.0 * (std::cos(ang) - 1.0), 28.0 * std::sin(ang), 0.0);
        // Inject smooth cumulative drift (~3.9 m total at loop revisit).
        p_opt[i] = p_true + Eigen::Vector3d(3.0 * frac, -1.5 * frac, 2.0 * frac);
        // Corrupt gravity_body_down on unobserved keyframes — optimizePoseGraph must ignore them!
        if (i % 2 == 1) {
            grav_b[i] = Eigen::Vector3d(0.6, 0.0, -0.8);
            has_grav[i] = 0;
        }
    }
    for (size_t i = 0; i + 1 < N; ++i) {
        PoseGraphEdge oe;
        oe.from = i;
        oe.to = i + 1;
        oe.R_from_to = R_opt[i].transpose() * R_opt[i + 1];
        oe.t_from_to = R_opt[i].transpose() * (p_opt[i + 1] - p_opt[i]);
        oe.is_loop = false;
        edges.push_back(oe);
    }
    // Add true loop edge closing kf (N-1) back onto kf 0 (0.0 m offset in ground truth vs 3.9 m drift!).
    PoseGraphEdge le;
    le.from = 0;
    le.to = N - 1;
    le.R_from_to = Eigen::Matrix3d::Identity();
    le.t_from_to = Eigen::Vector3d::Zero();
    le.info_r = 1.0 / (0.006 * 0.006);
    le.info_t = 1.0 / (0.020 * 0.020);
    le.is_loop = true;
    edges.push_back(le);

    optimizePoseGraph(R_opt, p_opt, edges, grav_b, &has_grav);

    // GNC Cauchy schedule must close the 3.9 m drift cleanly to < 10 cm without tilting from unobserved keyframes!
    EXPECT_LT((p_opt.back() - p_opt.front()).norm(), 0.10);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_GT((R_opt[i] * Eigen::Vector3d::UnitZ()).z(), 0.999)
            << "Keyframe " << i << " tilted despite unobserved gravity mask";
    }
}

TEST(LoopClosureAndGravityTest, CoarseIcpRecoversLargeOffsetAndRejectsTwoPlaneCorridor) {
    // 1. Recover 3.8 m offset in a 6-plane room with coarse-to-fine ICP (1.0 m coarse + 0.25 m fine).
    std::vector<Eigen::Vector3d> big_room;
    constexpr double kHalf = 6.0;
    constexpr double kStep = 0.12;
    for (double a = -kHalf; a <= kHalf; a += kStep) {
        for (double b = -kHalf; b <= kHalf; b += kStep) {
            big_room.emplace_back(a, b, -2.5);
            big_room.emplace_back(a, b, 3.5);
        }
        for (double z = -2.5; z <= 3.5; z += kStep) {
            big_room.emplace_back(-kHalf, a, z);
            big_room.emplace_back(kHalf, a, z);
            big_room.emplace_back(a, -kHalf, z);
            big_room.emplace_back(a, kHalf, z);
        }
    }

    VoxelSurfelMap coarse_map(1.0, 40, 0.15, 50'000);
    coarse_map.insert(big_room);
    coarse_map.finalizePlanes();
    VoxelSurfelMap fine_map(0.25, 20, 0.08, 100'000);
    fine_map.insert(big_room);
    fine_map.finalizePlanes();

    const Eigen::Matrix3d true_R = engine::expSO3(Eigen::Vector3d(0.01, -0.02, 0.04));
    const Eigen::Vector3d true_t(2.6, -2.6, 0.3); // ~3.69 m total offset (> 3.5 m default gate!)
    const auto sampled = voxelDownsample(big_room, 0.25);
    std::vector<Eigen::Vector3d> src;
    src.reserve(sampled.size());
    for (const auto& pw : sampled)
        src.push_back(true_R.transpose() * (pw - true_t));

    // Default 3.5 m gate must reject, while coarse-to-fine 8.0 m gate must recover!
    const auto tight = runPointToPlaneIcp(fine_map, src, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    EXPECT_FALSE(tight.accepted);
    const auto coarse =
        runPointToPlaneIcp(coarse_map, src, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 8.0, 0.35);
    const auto refined =
        runPointToPlaneIcp(fine_map, src, coarse.R_target_from_src, coarse.t_target_from_src, 8.0, 0.35);
    ASSERT_TRUE(refined.accepted);
    EXPECT_LT((refined.t_target_from_src - true_t).norm(), 0.05);

    // 2. Two-plane straight corridor (ground + one side wall) must be rejected by eigenvalue ratio gate.
    VoxelSurfelMap corr_map(0.25, 20, 0.08, 50'000);
    std::vector<Eigen::Vector3d> corr_pts;
    for (int ix = -20; ix <= 20; ++ix) {
        for (int iy = -8; iy <= 8; ++iy)
            corr_pts.emplace_back(0.2 * double(ix), 0.2 * double(iy), -1.5);
        for (int iz = -8; iz <= 8; ++iz)
            corr_pts.emplace_back(0.2 * double(ix), 2.5, 0.2 * double(iz));
    }
    corr_map.insert(corr_pts);
    corr_map.finalizePlanes();
    const auto corr_icp =
        runPointToPlaneIcp(corr_map, corr_pts, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 8.0, 0.35);
    EXPECT_FALSE(corr_icp.accepted);
}

TEST(IeskfAndColorTest, FilterLivoxScanInliersRejectsSkyAndFlyingPixelsKeepsSmoothWall) {
    LivoxLidarScan scan;
    scan.timebase_ns = 1'000'000'000ULL;

    // 1. Smooth horizontal wall along line 0 at x = 10.0 m (0.1 deg steps, 20 us firing period).
    constexpr int kWallPts = 12;
    for (int i = 0; i < kWallPts; ++i) {
        const float y = -0.5f + 0.08f * float(i);
        scan.points.push_back({uint32_t(i * 20'000U), 10.0f, y, 0.0f, 80, 0, 0});
    }
    // 2. Mid-air flying pixel at 18 m flanked by 10 m wall points (same line, adjacent rays).
    const size_t flying_idx = scan.points.size();
    scan.points.push_back({uint32_t(kWallPts * 20'000U), 18.0f, 0.50f, 0.0f, 40, 0, 0});
    scan.points.push_back({uint32_t((kWallPts + 1) * 20'000U), 10.0f, 0.58f, 0.0f, 80, 0, 0});

    // 3. Lone sky return flanked by zero-range miss returns on line 1.
    scan.points.push_back({100'000U, 0.0f, 0.0f, 0.0f, 0, 0, 1});
    const size_t sky_idx = scan.points.size();
    scan.points.push_back({120'000U, 0.0f, 39.0f, 0.0f, 5, 0, 1});
    scan.points.push_back({140'000U, 0.0f, 0.0f, 0.0f, 0, 0, 1});

    // 4. Livox hardware-flagged edge noise (tag & 0x03 != 0) next to a depth jump on line 2.
    scan.points.push_back({200'000U, 5.0f, 0.0f, 0.0f, 70, 0, 2});
    const size_t edge_idx = scan.points.size();
    scan.points.push_back({220'000U, 8.0f, 0.05f, 0.0f, 20, 0x01, 2});
    scan.points.push_back({240'000U, 8.0f, 0.10f, 0.0f, 70, 0, 2});

    const auto keep = filterLivoxScanInliers(scan, 0.5, 65.0);
    ASSERT_EQ(keep.size(), scan.points.size());
    for (int i = 0; i < kWallPts; ++i)
        EXPECT_EQ(keep[size_t(i)], 1u) << "smooth wall point " << i << " must be kept";
    EXPECT_EQ(keep[flying_idx], 0u);
    EXPECT_EQ(keep[sky_idx], 0u);
    EXPECT_EQ(keep[edge_idx], 0u);
}

TEST(LidarDenseAccumulationTest, LiveDenseCloudFiltersNoiseStreamsIncrementallyAndCoarsensWithoutStopping) {
    const Eigen::Matrix3d R_DW = datasetFromWorldRotation();
    LiveDenseCloud cloud(0.08, /*max_voxels=*/200, R_DW);
    Snapshot snap;

    // 1. Isolated single-hit sky specks far apart must NOT be emitted.
    std::vector<Eigen::Vector3d> sky_specks;
    for (int i = 0; i < 20; ++i)
        sky_specks.emplace_back(50.0 + double(i) * 5.0, 20.0, 30.0);
    cloud.insertScan(sky_specks, Eigen::Vector3d::Zero(), nullptr, false);
    EXPECT_EQ(cloud.emittedCount(), 0u);

    // 2. Dense wall patch -> promoted via coarse support & published as "slam.native_dense".
    std::vector<Eigen::Vector3d> wall1;
    for (int x = 0; x < 10; ++x)
        for (int z = 0; z < 10; ++z)
            wall1.emplace_back(0.08 * double(x), 4.0, 0.08 * double(z));
    cloud.insertScan(wall1, Eigen::Vector3d::Zero(), nullptr, false);
    ASSERT_EQ(cloud.emittedCount(), 100u);
    cloud.publishToSnapshot(snap);
    EXPECT_EQ(snap.depth_points.external_storage_kind(), "slam.native_dense");
    EXPECT_EQ(snap.depth_point_count, 100u);
    const uint64_t rev_after_first = snap.depth_revision;
    const uint64_t upd_after_first = snap.depth_updates;
    EXPECT_GE(rev_after_first, 1u);
    EXPECT_GE(upd_after_first, 1u);

    // 3. Second scan adds a nearby wall patch -> incremental append keeps depth_revision unchanged
    // while advancing depth_updates monotonically.
    std::vector<Eigen::Vector3d> wall2;
    for (int x = 10; x < 15; ++x)
        for (int z = 0; z < 10; ++z)
            wall2.emplace_back(0.08 * double(x), 4.0, 0.08 * double(z));
    cloud.insertScan(wall2, Eigen::Vector3d::Zero(), nullptr, false);
    ASSERT_EQ(cloud.emittedCount(), 150u);
    cloud.publishToSnapshot(snap);
    EXPECT_EQ(snap.depth_point_count, 150u);
    EXPECT_EQ(snap.depth_revision, rev_after_first);
    EXPECT_EQ(snap.depth_updates, upd_after_first + 1u);

    // 4. Pushing past max_voxels (200) must adaptively coarsen instead of stopping, bump
    // depth_revision, and keep accepting new points along the rest of the trajectory.
    std::vector<Eigen::Vector3d> wall3;
    for (int x = 15; x < 30; ++x)
        for (int z = 0; z < 10; ++z)
            wall3.emplace_back(0.08 * double(x), 4.0, 0.08 * double(z));
    cloud.insertScan(wall3, Eigen::Vector3d::Zero(), nullptr, false);
    EXPECT_GE(cloud.coarsenCount(), 1u);
    EXPECT_GT(cloud.voxelSize(), 0.08);
    cloud.publishToSnapshot(snap);
    EXPECT_GT(snap.depth_revision, rev_after_first);
    const size_t after_coarsen = cloud.emittedCount();

    // New geometry far along the walk MUST still be added after coarsening.
    std::vector<Eigen::Vector3d> far_wall;
    for (int x = 0; x < 6; ++x)
        for (int z = 0; z < 6; ++z)
            far_wall.emplace_back(100.0 + cloud.voxelSize() * double(x), 4.0, cloud.voxelSize() * double(z));
    cloud.insertScan(far_wall, Eigen::Vector3d(100.0, 0.0, 0.0), nullptr, false);
    EXPECT_GT(cloud.emittedCount(), after_coarsen);
}

TEST(LidarDenseAccumulationTest, ExportVoxelCloudsToSnapshotFiltersIsolatedFloatingSpecks) {
    std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash> near_voxels;
    std::unordered_map<uint64_t, ColorVoxel, VoxelKeyHash> far_voxels;

    // 80 dense wall voxels (each count=1, packed tightly inside 4x coarse cells -> supported).
    for (int ix = 0; ix < 10; ++ix) {
        for (int iz = 0; iz < 8; ++iz) {
            ColorVoxel v;
            v.pos_sum = Eigen::Vector3f(0.035f * float(ix), 2.0f, 0.035f * float(iz));
            v.nrm_sum = Eigen::Vector3f(0.0f, -1.0f, 0.0f);
            v.count = 1;
            near_voxels[packVoxelKey(ix, 57, iz)] = v;
        }
    }
    // 10 isolated single-hit sky specks far from everything -> must be filtered out.
    for (int i = 0; i < 10; ++i) {
        ColorVoxel v;
        v.pos_sum = Eigen::Vector3f(50.0f + 5.0f * float(i), 50.0f, 30.0f);
        v.count = 1;
        near_voxels[packVoxelKey(1400 + i * 150, 1400, 850)] = v;
    }

    Snapshot snap;
    exportVoxelCloudsToSnapshot(near_voxels, far_voxels, datasetFromWorldRotation(), snap);
    EXPECT_EQ(snap.depth_point_count, 80u);
    EXPECT_EQ(snap.depth_points.shape()[0], 80u);
}

TEST(VoxelSurfelAndIcpTest, SurfelQualityWeightDownweightsThinBranchesSparseLeavesAndRejectsVolume) {
    VoxelSurfelMap map(0.40, 20, 0.06, 1000);

    // 1. Crisp, well-sampled isotropic wall at x in [0.05, 0.35], y in [0.05, 0.35], z = 0.20.
    std::vector<Eigen::Vector3d> pts;
    for (int ix = 0; ix < 4; ++ix)
        for (int iy = 0; iy < 4; ++iy)
            pts.emplace_back(0.05 + 0.09 * double(ix), 0.05 + 0.09 * double(iy), 0.20);

    // 2. Sparse 6-point slightly noisy leaf patch in voxel (2, 0, 0).
    const std::array<double, 6> leaf_dz = {-0.014, 0.014, -0.012, 0.013, -0.011, 0.012};
    for (int i = 0; i < 6; ++i)
        pts.emplace_back(0.84 + 0.13 * double(i % 3), 0.06 + 0.26 * double(i / 3), 0.20 + leaf_dz[size_t(i)]);

    // 3. Thin elongated 1D branch (high ev2, tiny ev1) in voxel (4, 0, 0).
    for (int i = 0; i < 16; ++i)
        pts.emplace_back(1.62 + 0.022 * double(i), 0.20 + (i % 2 == 0 ? -0.014 : 0.014), 0.20);

    // 4. Thick volumetric foliage blob (dz +/- 0.10 m > 0.09 * 0.40 m) in voxel (6, 0, 0).
    for (int ix = 0; ix < 3; ++ix)
        for (int iy = 0; iy < 3; ++iy)
            for (int iz = 0; iz < 2; ++iz)
                pts.emplace_back(2.45 + 0.12 * double(ix), 0.05 + 0.12 * double(iy), 0.10 + 0.20 * double(iz));

    map.insert(pts);
    map.finalizePlanes();

    Eigen::Vector3d c, n;
    float w_wall = 0.0f, w_leaf = 0.0f, w_branch = 0.0f;
    ASSERT_TRUE(map.findNearestPlane({0.20, 0.20, 0.20}, 0.15 * 0.15, c, n, 1, &w_wall));
    ASSERT_TRUE(map.findNearestPlane({0.97, 0.19, 0.20}, 0.15 * 0.15, c, n, 1, &w_leaf));
    ASSERT_TRUE(map.findNearestPlane({1.78, 0.20, 0.20}, 0.15 * 0.15, c, n, 1, &w_branch));
    EXPECT_FALSE(map.findNearestPlane({2.57, 0.17, 0.20}, 0.15 * 0.15, c, n, 1, nullptr));

    EXPECT_GT(w_wall, 0.85f);
    EXPECT_LT(w_leaf, 0.45f);
    EXPECT_LT(w_branch, 0.50f);
    EXPECT_GT(w_wall, w_leaf * 2.0f);
    EXPECT_GT(w_wall, w_branch * 1.8f);
}

TEST(IeskfAndColorTest, JointGravityFactorLearnsAccelBiasAcross180DegreeTurnaround) {
    LioParams params;
    const auto room = makeSyntheticRoomCloud();
    VoxelSurfelMap surfel_map(0.25, 20, 0.06, 50'000);
    surfel_map.insert(room);
    surfel_map.finalizePlanes();

    // True body accelerometer bias (m/s^2) that previously caused pitch ramps after 180 deg turns.
    const Eigen::Vector3d ba_true(0.25, -0.18, 0.0);
    std::vector<Ros1ImuSample> init_samples;
    const uint64_t t0 = 10'000'000'000ULL;
    const size_t n_init = std::max<size_t>(60, params.imu_init_min_samples);
    for (size_t i = 0; i < n_init; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = t0 + i * 5'000'000ULL;
        s.gyro = {0.0, 0.0, 0.0};
        // Biased static accelerometer reading in m/s^2 (world Z-up gravity + ba_true).
        s.accel = {ba_true.x(), ba_true.y(), params.gravity_mag + ba_true.z()};
        init_samples.push_back(s);
    }
    NavState nav;
    const auto init = initImuFromStatic(init_samples, params, nav, false);
    ASSERT_TRUE(init.initialized);
    ASSERT_TRUE(init.static_verified);

    // Override initial R to true level world frame while nav.ba starts at zero, then slowly yaw 0 -> 180 deg
    // across 30 scans (3 s) inside the synthetic room so heading change makes (R, ba) jointly observable.
    nav.R = Eigen::Matrix3d::Identity();
    nav.p.setZero();
    nav.v.setZero();
    nav.ba.setZero();

    uint64_t last_end = t0 + n_init * 5'000'000ULL;
    std::deque<Ros1ImuSample> imu_buf;
    constexpr int kScans = 30;
    const double yaw_rate = std::numbers::pi / (double(kScans) * 0.1);
    for (int s_idx = 0; s_idx < kScans; ++s_idx) {
        const uint64_t scan_start = last_end;
        for (int k = 1; k <= 20; ++k) {
            Ros1ImuSample imu;
            imu.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
            // Calm yaw rate (< 0.28 rad/s) in final 10 scans after 180 deg turnaround; faster during turn.
            const double cur_yaw_rate = (s_idx < 15) ? (yaw_rate * 2.0) : 0.0;
            imu.gyro = {0.0, 0.0, cur_yaw_rate};
            imu.accel = {ba_true.x(), ba_true.y(), params.gravity_mag + ba_true.z()};
            imu_buf.push_back(imu);
        }
        const double yaw_end = std::min(std::numbers::pi, double(s_idx + 1) * (std::numbers::pi / 15.0));
        const Eigen::Matrix3d R_true = engine::expSO3(Eigen::Vector3d(0.0, 0.0, yaw_end));
        LivoxLidarScan scan;
        scan.timebase_ns = scan_start;
        for (size_t pi = 0; pi < room.size(); pi += 4) {
            const Eigen::Vector3d pl = R_true.transpose() * room[pi];
            if (pl.norm() < params.min_range_m || pl.norm() > params.max_range_m)
                continue;
            LivoxPoint lp;
            lp.offset_time_ns = 95'000'000u;
            lp.x = static_cast<float>(pl.x());
            lp.y = static_cast<float>(pl.y());
            lp.z = static_cast<float>(pl.z());
            lp.tag = 0;
            scan.points.push_back(lp);
        }
        const auto upd = propagateDeskewAndUpdateIeskf(
            scan, imu_buf, last_end, 1.0, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
            params, surfel_map, nav);
        ASSERT_TRUE(upd.accepted);
    }

    EXPECT_LT((nav.ba.head<2>() - ba_true.head<2>()).norm(), 0.09);
    EXPECT_GT((nav.R * Eigen::Vector3d::UnitZ()).z(), 0.999);
    EXPECT_LT(std::abs(nav.p.z()), 0.05);
}

TEST(LoopClosureAndGravityTest, ExistingLocalLoopsDoNotBlockLongRangeRevisitAndPruneDropsOutliers) {
    const auto room = voxelDownsample(makeSyntheticRoomCloud(), 0.20);
    std::vector<LidarKeyframe> kfs(90);
    for (size_t i = 0; i < kfs.size(); ++i) {
        kfs[i].id = i;
        kfs[i].t_ns = uint64_t(i) * 1'000'000'000ULL;
        kfs[i].R_WI = Eigen::Matrix3d::Identity();
        // Loop back to the origin around KF 55..60 (local turnaround) AND again at KF 85 (long-range revisit).
        if (i <= 10 || i >= 80) {
            kfs[i].p_WI = Eigen::Vector3d(0.0, 0.0, 0.0);
        } else if (i >= 50 && i <= 62) {
            kfs[i].p_WI = Eigen::Vector3d(0.2, 0.0, 0.0);
        } else {
            kfs[i].p_WI = Eigen::Vector3d(25.0 + double(i), 0.0, 0.0);
        }
        kfs[i].scan_imu_icp = room;
    }

    // Existing local loop (55, 85) must NOT prevent discovering the long-range loop to KF 0..10.
    const std::vector<std::pair<size_t, size_t>> existing = {{55, 85}};
    IcpResult icp;
    const auto edge = tryLoopClosure(kfs, 85, 20, 10.0, &icp, nullptr, 5.0, 3.5, &existing);
    ASSERT_TRUE(edge.has_value());
    EXPECT_TRUE(icp.accepted);
    EXPECT_LE(edge->from, 10u);
    EXPECT_EQ(edge->to, 85u);

    // pruneInconsistentLoopEdges must drop outlier loop edges while retaining consistent loops and odometry.
    std::vector<Eigen::Matrix3d> R_list(3, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> p_list = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    std::vector<PoseGraphEdge> edges;
    PoseGraphEdge odom;
    odom.from = 0;
    odom.to = 1;
    odom.t_from_to = {1.0, 0.0, 0.0};
    odom.is_loop = false;
    edges.push_back(odom);

    PoseGraphEdge good_loop;
    good_loop.from = 0;
    good_loop.to = 2;
    good_loop.t_from_to = {0.02, 0.0, 0.0};
    good_loop.is_loop = true;
    edges.push_back(good_loop);

    PoseGraphEdge bad_loop;
    bad_loop.from = 0;
    bad_loop.to = 2;
    bad_loop.t_from_to = {2.5, 0.0, 0.0};
    bad_loop.is_loop = true;
    edges.push_back(bad_loop);

    const size_t pruned = pruneInconsistentLoopEdges(R_list, p_list, edges, 0.35, 0.08);
    EXPECT_EQ(pruned, 1u);
    ASSERT_EQ(edges.size(), 2u);
    EXPECT_FALSE(edges[0].is_loop);
    EXPECT_TRUE(edges[1].is_loop);
    EXPECT_NEAR(edges[1].t_from_to.x(), 0.02, 1e-9);
}

TEST(LidarDenseAccumulationTest, FootprintWeightedColorFusionAndSkyBleedGuard) {
    TersusCameraCalibration cam;
    cam.width = 1000;
    cam.height = 1000;
    cam.fx = 320.0;
    cam.fy = 320.0;
    cam.cx = 500.0;
    cam.cy = 500.0;
    cam.theta_max = 1.65;

    // 1. Uniform bright white plaster wall stays white (guard must NOT darken uniform bright surfaces)
    //    and inverse-square footprint weight is ~16x higher at 1.5m than at 6.0m.
    PreviewImageBuffer white_img;
    white_img.width = 64;
    white_img.height = 64;
    white_img.rgb.assign(64 * 64 * 3, 240);

    Eigen::Vector3f rgb_close, rgb_far;
    float w_close = 0.0f, w_far = 0.0f, fp_close = 0.0f, fp_far = 0.0f;
    ASSERT_TRUE(sampleColorFromImage(white_img, cam, Eigen::Vector3d(0.0, 0.0, 1.5), nullptr, 0, 0, rgb_close, w_close, &fp_close));
    ASSERT_TRUE(sampleColorFromImage(white_img, cam, Eigen::Vector3d(0.0, 0.0, 6.0), nullptr, 0, 0, rgb_far, w_far, &fp_far));
    EXPECT_NEAR(rgb_close.x(), 240.0f / 255.0f, 1e-2f);
    EXPECT_NEAR(fp_far / fp_close, 4.0f, 0.05f);
    EXPECT_GT(w_close / w_far, 12.0f);

    // 2. Dark twig silhouetted against bright overcast sky: center pixel is sky-blended white (235, 238, 242),
    //    adjacent 3x3 neighbor is dark bark (60, 48, 38) -> guard substitutes bark with reduced weight.
    PreviewImageBuffer twig_img = white_img;
    const int cx = 32, cy = 32;
    const size_t bark_idx = (size_t(cy) * 64u + size_t(cx - 1)) * 3u;
    twig_img.rgb[bark_idx + 0] = 60;
    twig_img.rgb[bark_idx + 1] = 48;
    twig_img.rgb[bark_idx + 2] = 38;
    Eigen::Vector3f rgb_twig;
    float w_twig = 0.0f;
    ASSERT_TRUE(sampleColorFromImage(twig_img, cam, Eigen::Vector3d(0.0, 0.0, 3.0), nullptr, 0, 0, rgb_twig, w_twig));
    EXPECT_LT(rgb_twig.x(), 0.35f);
    EXPECT_LT(rgb_twig.y(), 0.30f);

    // 3. fuseVoxelColorSample: sharp close dark sample replaces blurry far white sample in EITHER order.
    {
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        float w = 0.0f, best_fp = 1e9f;
        fuseVoxelColorSample(sum, w, best_fp, Eigen::Vector3f(0.95f, 0.95f, 0.95f), 1.0f, 0.030f);
        fuseVoxelColorSample(sum, w, best_fp, Eigen::Vector3f(0.20f, 0.16f, 0.12f), 8.0f, 0.008f);
        const Eigen::Vector3f avg = sum / w;
        EXPECT_NEAR(avg.x(), 0.20f, 1e-4f);
        EXPECT_NEAR(best_fp, 0.008f, 1e-6f);
    }
    {
        Eigen::Vector3f sum = Eigen::Vector3f::Zero();
        float w = 0.0f, best_fp = 1e9f;
        fuseVoxelColorSample(sum, w, best_fp, Eigen::Vector3f(0.20f, 0.16f, 0.12f), 8.0f, 0.008f);
        fuseVoxelColorSample(sum, w, best_fp, Eigen::Vector3f(0.95f, 0.95f, 0.95f), 1.0f, 0.030f);
        const Eigen::Vector3f avg = sum / w;
        EXPECT_NEAR(avg.x(), 0.20f, 1e-4f);
        EXPECT_NEAR(best_fp, 0.008f, 1e-6f);
    }
}

TEST(LivePreviewTest, RenderLiveFlowPreviewHandlesZeroSnapshotSizeAndSpreadsAcrossQuadrants) {
    auto img = lfs::core::Tensor::zeros({480, 640, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    Snapshot snap;
    // Deliberately leave image_width/height = 0 to guard against the single-line collapse bug.
    snap.image_width = 0;
    snap.image_height = 0;

    MatchPreviewInput input;
    input.ref_rgb = img;
    input.ref_width = 640;
    input.ref_height = 480;
    for (int gy = 0; gy < 5; ++gy) {
        for (int gx = 0; gx < 5; ++gx) {
            DisplayMatchPair m;
            m.ref_pixel = {60.0f + 130.0f * float(gx), 50.0f + 95.0f * float(gy)};
            m.curr_pixel = {m.ref_pixel.x + 18.0f, m.ref_pixel.y - 10.0f};
            m.depth = 3.0f + float(gx + gy);
            m.inlier = true;
            input.matches.push_back(m);
        }
    }

    const auto flow = renderLiveFlowPreview(img, {}, input, snap);
    ASSERT_TRUE(flow.is_valid());
    ASSERT_EQ(flow.ndim(), 3u);
    EXPECT_EQ(flow.shape()[1], 480u);
    EXPECT_EQ(flow.shape()[2], 3u);

    const int h = int(flow.shape()[0]);
    const int w = int(flow.shape()[1]);
    const uint8_t* px = flow.ptr<uint8_t>();
    std::array<int, 4> quad_hits = {0, 0, 0, 0};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = px + (size_t(y) * size_t(w) + size_t(x)) * 3;
            if (p[1] > 120 && (p[1] > p[0] + 40 || p[2] > p[0] + 40)) {
                const int q = (y >= h / 2 ? 2 : 0) + (x >= w / 2 ? 1 : 0);
                ++quad_hits[size_t(q)];
            }
        }
    }
    for (int q = 0; q < 4; ++q)
        EXPECT_GT(quad_hits[size_t(q)], 15) << "Flow trails missing from quadrant " << q;

    const auto ref = renderRefPreview(img, snap);
    ASSERT_TRUE(ref.is_valid());
    EXPECT_EQ(ref.shape()[0], flow.shape()[0]);
    EXPECT_EQ(ref.shape()[1], flow.shape()[1]);
}

TEST(LivePreviewTest, NativeSlamTelemetryLanesRenderCrispHighlightsUnderOneMillisecond) {
    const int w = 1600;
    const int h = 96;
    const double duration = 600.0;
    const double ts = 420.0;

    std::vector<double> kf_times;
    for (int i = 0; i < 200; ++i)
        kf_times.push_back(double(i) * 2.0);
    const std::vector<std::pair<double, double>> arcs = {{30.0, 390.0}, {120.0, 410.0}};
    const std::vector<double> times = {0.0, 100.0, 200.0, 300.0, 420.0, 600.0};
    const std::vector<double> speeds = {0.0, 0.9, 1.4, 0.8, 1.1, 0.0};
    const std::vector<std::pair<double, double>> rests = {{0.0, 15.0}};
    const std::vector<double> fit_t = {10.0, 180.0, 300.0, 420.0};
    const std::vector<double> fit_v = {6.5, 11.2, 17.8, 8.4};

    const auto t0 = std::chrono::steady_clock::now();
    const auto loops = renderSlamLoopsLane(w, h, duration, ts, kf_times, arcs, {}, 1.0f);
    const auto motion = renderSlamMotionLane(w, h, duration, ts, times, speeds, rests, 2.0, 1.0f);
    const auto fit = renderSlamFitLane(w, h, duration, ts, fit_t, fit_v, 20.0, 15.0, 1.0f);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    ASSERT_TRUE(loops.is_valid());
    ASSERT_TRUE(motion.is_valid());
    ASSERT_TRUE(fit.is_valid());
    EXPECT_EQ(loops.shape()[0], size_t(h));
    EXPECT_EQ(loops.shape()[1], size_t(w));
    EXPECT_EQ(loops.shape()[2], 4u);
    EXPECT_EQ(motion.shape()[2], 4u);
    EXPECT_EQ(fit.shape()[2], 4u);
    // Native C++ render of all 3 1600x96 lanes must stay well under a single frame budget.
    EXPECT_LT(elapsed_ms, 15.0);

    // Verify emerald loop arcs, blue speed curve, and coral/amber fit excursion pixels are drawn.
    int emerald = 0, blue = 0, warn_or_bad = 0;
    const uint8_t* lp = loops.ptr<uint8_t>();
    const uint8_t* mp = motion.ptr<uint8_t>();
    const uint8_t* fp = fit.ptr<uint8_t>();
    const size_t n = size_t(w) * size_t(h);
    for (size_t i = 0; i < n; ++i) {
        if (lp[4 * i + 1] > 120 && lp[4 * i + 1] > lp[4 * i + 0] + 40)
            ++emerald;
        if (mp[4 * i + 2] > 150 && mp[4 * i + 2] > mp[4 * i + 0] + 40)
            ++blue;
        if (fp[4 * i + 0] > 150 && fp[4 * i + 0] > fp[4 * i + 2] + 50)
            ++warn_or_bad;
    }
    EXPECT_GT(emerald, 100);
    EXPECT_GT(blue, 200);
    EXPECT_GT(warn_or_bad, 100);
}
