/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "colmap_export.hpp"
#include "engine/map.hpp"
#include "lidar/colorized_cloud.hpp"
#include "lidar/gnss_rtk.hpp"
#include "lidar/ieskf.hpp"
#include "lidar/lio_types.hpp"
#include "lidar/loop_closure.hpp"
#include "lidar/visual_lidar_refinement.hpp"
#include "lidar/voxel_surfel_map.hpp"
#include "lidar_inertial_slam.hpp"
#include "preview.hpp"
#include "rig_self_calibration.hpp"
#include "slam/capture_ops.hpp"
#include "slam/capture_source.hpp"
#include "tersus_mvp_s1.hpp"
#include <core/image_io.hpp>
#include <core/point_cloud.hpp>
#include <core/slam_capture_path.hpp>
#include <io/loader.hpp>
#include <io/mcap_reader.hpp>
#include <io/rosbag_reader.hpp>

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

    std::vector<uint8_t> serializeRos1String(const std::string& s) {
        std::vector<uint8_t> b;
        appendStr(b, s);
        return b;
    }

    std::string makeNmeaSentence(const std::string& body) {
        uint8_t x = 0;
        for (const char c : body)
            x ^= static_cast<uint8_t>(c);
        static constexpr char kHex[] = "0123456789ABCDEF";
        std::string out;
        out.reserve(body.size() + 6);
        out.push_back('$');
        out += body;
        out.push_back('*');
        out.push_back(kHex[(x >> 4) & 0xF]);
        out.push_back(kHex[x & 0xF]);
        out += "\r\n";
        return out;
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

    // ROS1 std_msgs/String round-trip and truncated length rejection.
    const auto str_raw = serializeRos1String("{\"ok\":true}");
    std::string decoded_str;
    ASSERT_TRUE(decodeRos1String(str_raw, decoded_str));
    EXPECT_EQ(decoded_str, "{\"ok\":true}");
    EXPECT_FALSE(decodeRos1String(std::span<const uint8_t>(str_raw.data(), str_raw.size() - 2), decoded_str));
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

TEST(LidarDenseAccumulationTest, LiveDenseCloudIncrementalPublishUpdatesSparseReservoirAndRevisitPoints) {
    // Use identity rotation so dataset coordinates == world coordinates for direct assertions.
    LiveDenseCloud cloud(0.10, /*max_voxels=*/10000, Eigen::Matrix3d::Identity());
    Snapshot snap;

    // 1. First wall patch at x in [0, 0.9] -> published and reflected in snap.points.
    std::vector<Eigen::Vector3d> wall1;
    for (int x = 0; x < 10; ++x)
        for (int z = 0; z < 10; ++z)
            wall1.emplace_back(0.10 * double(x), 4.0, 0.10 * double(z));
    cloud.insertScan(wall1, Eigen::Vector3d::Zero(), nullptr, false);
    cloud.publishToSnapshot(snap);
    const uint64_t rev1 = snap.depth_revision;
    ASSERT_TRUE(snap.points.is_valid());
    EXPECT_GT(snap.points.shape()[0], 0u);

    auto hasPointNearX = [](const lfs::core::Tensor& pts, float target_x, float tol) {
        if (!pts.is_valid() || pts.ndim() != 2 || pts.shape()[1] != 3)
            return false;
        const auto cpu = pts.device() == lfs::core::Device::CPU ? pts.contiguous() : pts.cpu().contiguous();
        const float* p = cpu.ptr<float>();
        for (size_t i = 0; i < cpu.shape()[0]; ++i) {
            if (std::abs(p[i * 3] - target_x) <= tol)
                return true;
        }
        return false;
    };
    EXPECT_TRUE(hasPointNearX(snap.points, 0.9f, 0.15f));

    // 2. Second wall patch at x in [20.0, 20.9] -> incremental append MUST keep depth_revision
    // unchanged while updating snap.points so live sighting rays reach newly scanned geometry.
    std::vector<Eigen::Vector3d> wall2;
    for (int x = 0; x < 10; ++x)
        for (int z = 0; z < 10; ++z)
            wall2.emplace_back(20.0 + 0.10 * double(x), 4.0, 0.10 * double(z));
    cloud.insertScan(wall2, Eigen::Vector3d(20.0, 0.0, 0.0), nullptr, false);
    cloud.publishToSnapshot(snap);
    EXPECT_EQ(snap.depth_revision, rev1);
    EXPECT_TRUE(hasPointNearX(snap.points, 20.9f, 0.15f));

    // 3. Revisit already-emitted voxels at x in [0, 0.9] (0 new voxels emitted) ->
    // recent observations MUST still refresh snap.points without bumping depth_revision.
    const size_t emitted_before = cloud.emittedCount();
    cloud.insertScan(wall1, Eigen::Vector3d::Zero(), nullptr, false);
    EXPECT_EQ(cloud.emittedCount(), emitted_before);
    cloud.publishToSnapshot(snap);
    EXPECT_EQ(snap.depth_revision, rev1);
    EXPECT_TRUE(hasPointNearX(snap.points, 0.5f, 0.25f));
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

TEST(GnssRtkTest, NmeaChecksumGgaGstRmcGsaAndTimeSyncMidnightWrap) {
    // 1. Checksum verification positive and negative cases.
    const std::string valid_gga =
        makeNmeaSentence("GNGGA,235959.00,4600.000000,N,00830.000000,E,4,18,0.7,410.50,M,48.50,M,1.0,0000");
    EXPECT_TRUE(TersusGnssParser::verifyNmeaChecksum(valid_gga));
    std::string bad_cs = valid_gga;
    bad_cs[bad_cs.find('*') + 1] = (bad_cs[bad_cs.find('*') + 1] == '0') ? '1' : '0';
    EXPECT_FALSE(TersusGnssParser::verifyNmeaChecksum(bad_cs));
    EXPECT_FALSE(TersusGnssParser::verifyNmeaChecksum("$GNGGA,235959.00*ZZ\r\n"));
    EXPECT_FALSE(TersusGnssParser::verifyNmeaChecksum("GNGGA,235959.00*12"));

    // 2. Parse $GNGGA + $GNGST (both GGA-then-GST and GST-then-GGA), $GNRMC, $GNGSA,
    //    skip quality=0 invalid fixes, and verify /rtk/time midnight rollover alignment.
    TersusGnssParser parser;
    constexpr int64_t kDayNs = 86400LL * 1'000'000'000LL;
    const uint64_t local_midnight_ns = 1'750'000'000'000'000'000ULL;
    const uint64_t uart_latency_ns = 45'000'000ULL; // 45 ms MCAP log delay relative to UTC epoch.

    // /rtk/time sync messages straddling UTC midnight (23:59:59 UTC -> 00:00:01 UTC).
    const int64_t utc_day_base_ns = 1'760'000'000LL * 1'000'000'000LL - ((1'760'000'000LL * 1'000'000'000LL) % kDayNs);
    const std::array<int64_t, 3> sync_rel_s = {-1, 0, 1};
    for (const int64_t rel_s : sync_rel_s) {
        const int64_t utc_ns = utc_day_base_ns + kDayNs + rel_s * 1'000'000'000LL;
        const int64_t local_ns = static_cast<int64_t>(local_midnight_ns) + rel_s * 1'000'000'000LL;
        const nlohmann::json tj = {
            {"gps_time", utc_ns + 18'000'000'000LL},
            {"gps_valid", false},
            {"local_time", local_ns},
            {"rtc_valid", false},
            {"utc_time", utc_ns},
        };
        parser.feedRtkTime(tj.dump(), static_cast<uint64_t>(local_ns) + 10'000'000ULL);
    }

    // Epoch 0: 23:59:59.00 UTC (GGA then GST + GSA + RMC)
    const uint64_t log0 = local_midnight_ns - 1'000'000'000ULL + uart_latency_ns;
    parser.feedNmea(valid_gga, log0);
    parser.feedNmea(makeNmeaSentence("GNGST,235959.00,0.02,0.03,0.01,10.0,0.015,0.018,0.032"), log0 + 1'000'000ULL);
    parser.feedNmea(makeNmeaSentence("GNGSA,M,3,01,02,03,04,,,,,,,,,1.3,0.7,1.1,1"), log0 + 2'000'000ULL);
    parser.feedNmea(makeNmeaSentence("GNRMC,235959.00,A,4600.000000,N,00830.000000,E,2.000,123.4,151026,2.0,E,A"),
                    log0 + 3'000'000ULL);

    // Invalid fix (quality=0) and bad checksum sentence must both be ignored.
    parser.feedNmea(makeNmeaSentence("GNGGA,235959.50,4600.000000,N,00830.000000,E,0,00,99.9,0.0,M,0.0,M,,"),
                    log0 + 500'000'000ULL);
    parser.feedNmea(bad_cs, log0 + 600'000'000ULL);

    // Epoch 1: 00:00:00.50 UTC (GST arrives BEFORE GGA across midnight wrap!)
    const uint64_t log1 = local_midnight_ns + 500'000'000ULL + uart_latency_ns;
    parser.feedNmea(makeNmeaSentence("GNGST,000000.50,0.12,0.14,0.08,5.0,0.022,0.024,0.045"), log1);
    parser.feedNmea(
        makeNmeaSentence("GNGGA,000000.50,4600.000500,N,00830.000500,E,5,16,0.9,411.00,M,48.50,M,1.0,0000"),
        log1 + 1'000'000ULL);

    GnssParserStats stats;
    const auto epochs = parser.finalize(&stats);
    ASSERT_EQ(epochs.size(), 2u);
    EXPECT_TRUE(stats.time_sync_applied);
    EXPECT_EQ(stats.checksum_failed_sentences, 1u);
    EXPECT_EQ(stats.gga_parsed, 2u);
    EXPECT_EQ(stats.gst_paired, 2u);
    EXPECT_EQ(stats.rmc_parsed, 1u);
    EXPECT_EQ(stats.gsa_parsed, 1u);

    // Epoch 0 checks (exact midnight-1s local time, ellipsoidal height = 410.5 + 48.5 = 459.0 m)
    EXPECT_EQ(epochs[0].timestamp_ns, local_midnight_ns - 1'000'000'000ULL);
    EXPECT_NEAR(epochs[0].latitude_deg, 46.0, 1e-8);
    EXPECT_NEAR(epochs[0].longitude_deg, 8.5, 1e-8);
    EXPECT_TRUE(epochs[0].has_altitude);
    EXPECT_NEAR(epochs[0].altitude_ellipsoid_m, 459.0, 1e-6);
    EXPECT_EQ(epochs[0].fix_quality, 4);
    EXPECT_EQ(epochs[0].num_sats, 18);
    EXPECT_TRUE(epochs[0].has_gst);
    EXPECT_NEAR(epochs[0].sigma_lat_m, 0.015, 1e-9);
    EXPECT_NEAR(epochs[0].sigma_lon_m, 0.018, 1e-9);
    EXPECT_NEAR(epochs[0].sigma_alt_m, 0.032, 1e-9);
    EXPECT_TRUE(epochs[0].has_rmc);
    EXPECT_EQ(epochs[0].utc_year, 2026);
    EXPECT_EQ(epochs[0].utc_month, 10);
    EXPECT_EQ(epochs[0].utc_day, 15);
    EXPECT_NEAR(epochs[0].speed_mps, 2.0 * 0.514444, 1e-6);
    EXPECT_NEAR(epochs[0].course_deg, 123.4, 1e-6);
    EXPECT_TRUE(epochs[0].has_gsa_dop);
    EXPECT_NEAR(epochs[0].pdop, 1.3, 1e-6);
    EXPECT_NEAR(epochs[0].vdop, 1.1, 1e-6);

    // Epoch 1 checks (midnight + 0.5s across UTC day rollover, GST-before-GGA paired cleanly)
    EXPECT_EQ(epochs[1].timestamp_ns, local_midnight_ns + 500'000'000ULL);
    EXPECT_EQ(epochs[1].fix_quality, 5);
    EXPECT_TRUE(epochs[1].has_gst);
    EXPECT_NEAR(epochs[1].sigma_lat_m, 0.022, 1e-9);
    EXPECT_NEAR(epochs[1].sigma_lon_m, 0.024, 1e-9);
    EXPECT_NEAR(epochs[1].sigma_alt_m, 0.045, 1e-9);

    // 3. Fallback to MCAP log_time_ns when /rtk/time is absent.
    TersusGnssParser fallback_parser;
    fallback_parser.feedNmea(valid_gga, 9'876'543'210ULL);
    GnssParserStats fb_stats;
    const auto fb_epochs = fallback_parser.finalize(&fb_stats);
    ASSERT_EQ(fb_epochs.size(), 1u);
    EXPECT_FALSE(fb_stats.time_sync_applied);
    EXPECT_EQ(fb_epochs[0].timestamp_ns, 9'876'543'210ULL);
}

TEST(GnssRtkTest, Wgs84EcefEnuExactRoundTripAndMetricScale) {
    // Equator prime meridian must sit exactly at (a, 0, 0).
    const Eigen::Vector3d eq = geodeticToEcef(0.0, 0.0, 0.0);
    EXPECT_NEAR(eq.x(), 6378137.0, 1e-6);
    EXPECT_NEAR(eq.y(), 0.0, 1e-9);
    EXPECT_NEAR(eq.z(), 0.0, 1e-9);

    // North pole must sit at (0, 0, b = a * (1 - f)).
    const Eigen::Vector3d np = geodeticToEcef(90.0, 0.0, 0.0);
    const double expected_b = 6378137.0 * (1.0 - 1.0 / 298.257223563);
    EXPECT_NEAR(np.x(), 0.0, 1e-6);
    EXPECT_NEAR(np.z(), expected_b, 1e-6);

    const std::vector<std::array<double, 3>> cases = {
        {0.0, 0.0, 12.5},
        {46.5197, 6.6323, 450.25},
        {-33.8688, 151.2093, 28.4},
        {37.7749, -122.4194, 105.0},
    };
    for (const auto& c : cases) {
        const Eigen::Vector3d ecef = geodeticToEcef(c[0], c[1], c[2]);
        double lat = 0.0, lon = 0.0, alt = 0.0;
        ecefToGeodetic(ecef, lat, lon, alt);
        EXPECT_NEAR(lat, c[0], 1e-10);
        EXPECT_NEAR(lon, c[1], 1e-10);
        EXPECT_NEAR(alt, c[2], 1e-5);
    }

    // Local ENU round-trip accuracy at 100 m scale.
    const auto enu_frame = LocalEnuFrame::fromOrigin(46.5197, 6.6323, 450.0);
    const Eigen::Vector3d delta_enu(75.5, -42.25, 11.75);
    double lat2 = 0.0, lon2 = 0.0, alt2 = 0.0;
    enu_frame.enuToGeodetic(delta_enu, lat2, lon2, alt2);
    const Eigen::Vector3d back = enu_frame.geodeticToEnu(lat2, lon2, alt2);
    EXPECT_LT((back - delta_enu).norm(), 1e-5);
}

TEST(GnssRtkTest, RtkFixedShrinksOpenLoopDriftAndSinglePointGpsStrictlyGatedOff) {
    // Open-loop 100 m L-shaped trajectory (100 keyframes, 1 m spacing) with 2.0 m cumulative synthetic drift.
    constexpr size_t N = 100;
    const uint64_t t0 = 1'760'000'000'000'000'000ULL;
    const auto enu_origin = LocalEnuFrame::fromOrigin(46.5200, 6.6300, 420.0);
    const double true_yaw = 0.65; // ~37 deg heading between SLAM world and ENU.
    const Eigen::Matrix3d R_enu_true = engine::expSO3(Eigen::Vector3d(0.0, 0.0, true_yaw));
    const Eigen::Vector3d t_enu_true(12.0, -7.5, 1.2);

    std::vector<Eigen::Vector3d> p_true(N);
    std::vector<Eigen::Vector3d> p_drifted(N);
    std::vector<LidarKeyframe> kfs(N);
    std::vector<PoseGraphEdge> odom_edges;
    std::vector<Eigen::Vector3d> grav_b(N, Eigen::Vector3d(0.0, 0.0, -1.0));
    std::vector<uint8_t> has_grav(N, 1);

    for (size_t i = 0; i < N; ++i) {
        // 50 m along +X then 50 m along +Y (total open-loop length = 99 m).
        if (i < 50)
            p_true[i] = Eigen::Vector3d(double(i), 0.0, 0.02 * double(i));
        else
            p_true[i] = Eigen::Vector3d(50.0, double(i - 50), 1.0 + 0.01 * double(i - 50));

        // Smooth nonlinear drift reaching 2.0 m at the far end (zero at start, uncorrectable by rigid fit).
        const double u = double(i) / double(N - 1);
        const Eigen::Vector3d drift(1.6 * u * u, -1.2 * u * u, 0.35 * u * u);
        p_drifted[i] = p_true[i] + drift;

        kfs[i].id = i;
        kfs[i].t_ns = t0 + uint64_t(i) * 1'000'000'000ULL;
        kfs[i].R_WI = Eigen::Matrix3d::Identity();
        kfs[i].p_WI = p_drifted[i];
        kfs[i].gravity_body_down = Eigen::Vector3d(0.0, 0.0, -1.0);
        kfs[i].has_gravity_obs = true;
    }
    for (size_t i = 0; i + 1 < N; ++i) {
        PoseGraphEdge e;
        e.from = i;
        e.to = i + 1;
        e.R_from_to = Eigen::Matrix3d::Identity();
        e.t_from_to = p_drifted[i + 1] - p_drifted[i];
        e.info_r = 1.0 / (0.005 * 0.005);
        e.info_t = 1.0 / (0.015 * 0.015);
        e.is_loop = false;
        odom_edges.push_back(e);
    }

    auto computeAlignedRmse = [&](const std::vector<Eigen::Vector3d>& est,
                                  const std::vector<Eigen::Vector3d>& gt) {
        Eigen::Vector2d me = Eigen::Vector2d::Zero(), mg = Eigen::Vector2d::Zero();
        double mez = 0.0, mgz = 0.0;
        for (size_t i = 0; i < est.size(); ++i) {
            me += est[i].head<2>();
            mg += gt[i].head<2>();
            mez += est[i].z();
            mgz += gt[i].z();
        }
        me /= double(est.size());
        mg /= double(est.size());
        mez /= double(est.size());
        mgz /= double(est.size());
        double dot = 0.0, cross = 0.0;
        for (size_t i = 0; i < est.size(); ++i) {
            const Eigen::Vector2d de = est[i].head<2>() - me;
            const Eigen::Vector2d dg = gt[i].head<2>() - mg;
            dot += de.x() * dg.x() + de.y() * dg.y();
            cross += de.x() * dg.y() - de.y() * dg.x();
        }
        const double yaw = std::atan2(cross, dot);
        const Eigen::Matrix3d Rz = engine::expSO3(Eigen::Vector3d(0.0, 0.0, yaw));
        const Eigen::Vector3d t(mg.x() - (Rz.topLeftCorner<2, 2>() * me).x(),
                                mg.y() - (Rz.topLeftCorner<2, 2>() * me).y(),
                                mgz - mez);
        double sq = 0.0;
        for (size_t i = 0; i < est.size(); ++i)
            sq += (Rz * est[i] + t - gt[i]).squaredNorm();
        return std::sqrt(sq / double(est.size()));
    };

    const double rmse_before = computeAlignedRmse(p_drifted, p_true);
    ASSERT_GE((p_drifted.back() - p_true.back()).norm(), 2.0);
    ASSERT_GT(rmse_before, 0.30);

    // 1. Positive arm: cm-level RTK Fixed (quality=4, sigma=0.02 m) -> PGO shrinks RMSE by > 90%.
    std::vector<GnssEpoch> rtk_epochs(N);
    for (size_t i = 0; i < N; ++i) {
        const Eigen::Vector3d enu = R_enu_true * p_true[i] + t_enu_true;
        double lat = 0.0, lon = 0.0, alt = 0.0;
        enu_origin.enuToGeodetic(enu, lat, lon, alt);
        rtk_epochs[i].timestamp_ns = kfs[i].t_ns;
        rtk_epochs[i].latitude_deg = lat;
        rtk_epochs[i].longitude_deg = lon;
        rtk_epochs[i].altitude_ellipsoid_m = alt;
        rtk_epochs[i].has_altitude = true;
        rtk_epochs[i].fix_quality = 4;
        rtk_epochs[i].has_gst = true;
        rtk_epochs[i].sigma_lat_m = 0.02;
        rtk_epochs[i].sigma_lon_m = 0.02;
        rtk_epochs[i].sigma_alt_m = 0.04;
    }

    const auto rtk_factors = buildRtkPoseGraphFactors(kfs, rtk_epochs);
    ASSERT_GE(rtk_factors.size(), 90u);

    std::vector<Eigen::Matrix3d> R_opt(N, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> p_opt = p_drifted;
    optimizePoseGraph(R_opt, p_opt, odom_edges, grav_b, &has_grav, &rtk_factors);

    const double rmse_after = computeAlignedRmse(p_opt, p_true);
    EXPECT_LT(rmse_after, rmse_before * 0.10);
    EXPECT_LT(rmse_after, 0.03);

    auto kfs_opt = kfs;
    for (size_t i = 0; i < N; ++i) {
        kfs_opt[i].R_WI = R_opt[i];
        kfs_opt[i].p_WI = p_opt[i];
    }
    const auto geo_rtk = buildGeoReferenceInfo(kfs_opt, rtk_epochs, true, rtk_factors.size());
    EXPECT_TRUE(geo_rtk.valid);
    EXPECT_TRUE(geo_rtk.rtk_pgo_applied);
    EXPECT_EQ(geo_rtk.rtk_factors_used, rtk_factors.size());
    EXPECT_EQ(geo_rtk.max_fix_quality, 4);
    EXPECT_NEAR(geo_rtk.rtk_fixed_fraction, 1.0, 1e-6);
    EXPECT_LT(geo_rtk.alignment_residual_m, 0.03);

    // 2. Negative arm: meter-level single-point GPS (quality=1, sigma=2.0 m) -> RTK PGO strictly gated OFF
    //    (0.0 pose change!), while GeoReferenceInfo anchor IS populated accurately.
    std::mt19937 rng(42);
    std::normal_distribution<double> gps_noise(0.0, 1.2);
    std::vector<GnssEpoch> sps_epochs(N);
    for (size_t i = 0; i < N; ++i) {
        const Eigen::Vector3d enu =
            R_enu_true * p_true[i] + t_enu_true + Eigen::Vector3d(gps_noise(rng), gps_noise(rng), 2.0 * gps_noise(rng));
        double lat = 0.0, lon = 0.0, alt = 0.0;
        enu_origin.enuToGeodetic(enu, lat, lon, alt);
        sps_epochs[i].timestamp_ns = kfs[i].t_ns;
        sps_epochs[i].latitude_deg = lat;
        sps_epochs[i].longitude_deg = lon;
        sps_epochs[i].altitude_ellipsoid_m = alt;
        sps_epochs[i].has_altitude = true;
        sps_epochs[i].fix_quality = 1;
        sps_epochs[i].has_gst = true;
        sps_epochs[i].sigma_lat_m = 2.0;
        sps_epochs[i].sigma_lon_m = 2.0;
        sps_epochs[i].sigma_alt_m = 3.5;
    }

    const auto sps_factors = buildRtkPoseGraphFactors(kfs, sps_epochs);
    EXPECT_TRUE(sps_factors.empty());

    // Without RTK priors and with zero loop edges, poses remain completely untouched.
    std::vector<Eigen::Matrix3d> R_sps(N, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Vector3d> p_sps = p_drifted;
    if (!sps_factors.empty())
        optimizePoseGraph(R_sps, p_sps, odom_edges, grav_b, &has_grav, &sps_factors);
    for (size_t i = 0; i < N; ++i)
        EXPECT_DOUBLE_EQ((p_sps[i] - p_drifted[i]).norm(), 0.0);

    const auto geo_sps = buildGeoReferenceInfo(kfs, sps_epochs, false, 0);
    EXPECT_TRUE(geo_sps.valid);
    EXPECT_FALSE(geo_sps.rtk_pgo_applied);
    EXPECT_EQ(geo_sps.rtk_factors_used, 0u);
    EXPECT_EQ(geo_sps.max_fix_quality, 1);
    EXPECT_DOUBLE_EQ(geo_sps.rtk_fixed_fraction, 0.0);
    EXPECT_GT(geo_sps.median_hrms_m, 2.0);
    EXPECT_NEAR(geo_sps.origin_lat_deg, 46.5200, 0.002);
    EXPECT_NEAR(geo_sps.origin_lon_deg, 6.6300, 0.002);

    // 3. Forged quality=4 with gross 2.5 m random position jumps must fail the < 0.50 m median gate.
    auto bad_rtk = rtk_epochs;
    std::normal_distribution<double> big_jump(0.0, 2.5);
    for (size_t i = 0; i < N; ++i) {
        const Eigen::Vector3d enu =
            R_enu_true * p_true[i] + t_enu_true + Eigen::Vector3d(big_jump(rng), big_jump(rng), 0.0);
        double lat = 0.0, lon = 0.0, alt = 0.0;
        enu_origin.enuToGeodetic(enu, lat, lon, alt);
        bad_rtk[i].latitude_deg = lat;
        bad_rtk[i].longitude_deg = lon;
        bad_rtk[i].altitude_ellipsoid_m = alt;
    }
    EXPECT_TRUE(buildRtkPoseGraphFactors(kfs, bad_rtk).empty());
}

TEST(SystemInfoTelemetryTest, ExtractsTimeSyncWarningStateInitWindowAndRtkStats) {
    TersusSystemInfoParser parser;
    const uint64_t t0 = 1'760'000'000'000'000'000ULL;

    auto makeSysInfo = [](const char* status_name, const bool time_sync, const double temp_c,
                          const bool rtcm_rx, const char* sats, const char* hrms) {
        return nlohmann::json{
            {"controller",
             {{"project_name", "TestRun01"},
              {"timezone_offset", 60},
              {"status", {{"code", 3}, {"name", status_name}}}}},
            {"module",
             {{"status",
               {{"LiDAR",
                 {{"data", {{"model", "mid360s"}, {"temperature", temp_c}, {"time_sync", time_sync}}}}},
                {"RTK",
                 {{"data",
                   {{"num_sats", sats},
                    {"hrms", hrms},
                    {"rtcm", {{"received", rtcm_rx}, {"source", 1}}}}}}}}}}},
        }
            .dump();
    };

    parser.feedJson(makeSysInfo("StateInit", true, 39.0, false, "22", "2.45"), t0);
    parser.feedJson(makeSysInfo("StateInit", true, 41.5, false, "25", "1.95"), t0 + 100'000'000ULL);
    parser.feedJson(makeSysInfo("StateRunning", false, 44.0, true, "28", "0.018"), t0 + 200'000'000ULL);
    parser.feedJson(makeSysInfo("StateRunning", true, 43.0, true, "27", "0.021"), t0 + 300'000'000ULL);

    const auto tel = parser.summary();
    EXPECT_TRUE(tel.available);
    EXPECT_EQ(tel.message_count, 4u);
    EXPECT_TRUE(tel.lidar_time_sync_seen);
    EXPECT_FALSE(tel.lidar_time_sync_all_ok);
    EXPECT_EQ(tel.lidar_time_sync_false_count, 1u);
    EXPECT_EQ(tel.lidar_model, "mid360s");
    EXPECT_TRUE(tel.has_lidar_temp);
    EXPECT_DOUBLE_EQ(tel.lidar_temp_min_c, 39.0);
    EXPECT_DOUBLE_EQ(tel.lidar_temp_max_c, 44.0);
    EXPECT_EQ(tel.project_name, "TestRun01");
    EXPECT_TRUE(tel.has_timezone_offset);
    EXPECT_EQ(tel.timezone_offset_min, 60);
    EXPECT_EQ(tel.state_init_start_ns, t0);
    EXPECT_EQ(tel.state_init_end_ns, t0 + 100'000'000ULL);
    EXPECT_TRUE(tel.rtk_rtcm_ever_received);
    EXPECT_EQ(tel.rtk_max_sats, 28);
    EXPECT_TRUE(tel.has_rtk_hrms);
    EXPECT_NEAR(tel.rtk_min_hrms_m, 0.018, 1e-6);
    ASSERT_EQ(tel.warnings.size(), 1u);
    EXPECT_NE(tel.warnings[0].find("time_sync"), std::string::npos);

    // Clean all-locked stream produces zero warnings.
    TersusSystemInfoParser clean_parser;
    clean_parser.feedJson(makeSysInfo("StateRunning", true, 40.0, false, "20", "2.10"), t0);
    const auto clean_tel = clean_parser.summary();
    EXPECT_TRUE(clean_tel.lidar_time_sync_seen);
    EXPECT_TRUE(clean_tel.lidar_time_sync_all_ok);
    EXPECT_EQ(clean_tel.lidar_time_sync_false_count, 0u);
    EXPECT_TRUE(clean_tel.warnings.empty());

    // Metadata report integrates /rtk/nmea, /rtk/time, /system_info, and 11-col odom-realtime.csv.
    ScopedTempDir tmp("sysinfo_report");
    const auto cap_dir = tmp.path / "capture_tel";
    const auto mcap_path = cap_dir / "data" / "data_raw.mcap";
    const auto cal_path = cap_dir / "info" / "calibration.json";
    const std::string cal_json = makeCalibrationJson(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    writeBytes(cal_path, std::vector<uint8_t>(cal_json.begin(), cal_json.end()));

    SyntheticMcapBuilder b;
    b.schemas = {
        {1, "sensor_msgs/Imu", "ros1msg", ""},
        {2, "livox_msgs/CustomMsg", "ros1msg", ""},
        {3, "std_msgs/String", "ros1msg", ""},
    };
    b.channels = {
        {1, 1, "/livox/imu", "ros1"},
        {2, 2, "/livox/lidar", "ros1"},
        {3, 3, "/rtk/nmea", "ros1"},
        {4, 3, "/rtk/time", "ros1"},
        {5, 3, "/system_info", "ros1"},
    };
    b.chunks = {
        {.messages =
             {
                 {1, 0, t0, t0, serializeRos1Imu(t0, {0, 0, 0}, {0, 0, 1})},
                 {2, 0, t0, t0, serializeLivoxCustomMsg(t0, t0, {})},
                 {3, 0, t0, t0,
                  serializeRos1String(makeNmeaSentence(
                      "GNGGA,120000.00,4600.0000,N,00800.0000,E,4,20,0.8,400.0,M,48.0,M,,"))},
                 {4, 0, t0, t0,
                  serializeRos1String(
                      nlohmann::json{{"local_time", t0}, {"utc_time", t0}, {"gps_valid", true}}.dump())},
                 {5, 0, t0, t0, serializeRos1String(makeSysInfo("StateInit", false, 42.0, true, "24", "0.02"))},
             },
         .compression = ""},
    };
    writeBytes(mcap_path, b.build());

    {
        std::ofstream odom_out(cap_dir / "odom-realtime.csv", std::ios::binary);
        odom_out << "#timestamp, x, y, z, q_x, q_y, q_z, q_w, pts, rtk_ppk_fix, ctrl_pt_idx\n";
        odom_out << t0 << ", 0.0, 0.0, 0.0, 0, 0, 0, 1, 500, 1, 1\n";
        odom_out << (t0 + 100'000'000ULL) << ", 0.02, 0.0, 0.0, 0, 0, 0, 1, 510, 1, 1\n";
        odom_out << (t0 + 200'000'000ULL) << ", 1.0, 0.0, 0.0, 0, 0, 0, 1, 520, 0, 0\n";
    }

    const auto meta = readTersusMvpS1Metadata(cap_dir, CameraVendor::Auto);
    EXPECT_TRUE(meta.report.at("has_gnss").get<bool>());
    EXPECT_EQ(meta.report.at("rtk_nmea_messages").get<uint64_t>(), 1u);
    EXPECT_EQ(meta.report.at("rtk_time_messages").get<uint64_t>(), 1u);
    EXPECT_TRUE(meta.report.at("has_system_info").get<bool>());
    EXPECT_EQ(meta.report.at("system_info_messages").get<uint64_t>(), 1u);
    EXPECT_EQ(meta.report.at("rtk_ppk_fixed_samples").get<size_t>(), 2u);
    EXPECT_EQ(meta.report.at("control_point_count").get<size_t>(), 1u);
    EXPECT_FALSE(meta.report.at("system_info").at("lidar_time_sync_all_ok").get<bool>());
    EXPECT_EQ(meta.report.at("warnings").size(), 1u);
}

TEST(ReflectivityPipelineTest, SurfelReflectivityLoopRejectionCorridorWeightingAndExport) {
    // 1. VoxelSurfelMap accumulates mean reflectivity and keeps backward compatibility when omitted.
    VoxelSurfelMap refl_map(0.40, 20, 0.08, 1000);
    std::vector<Eigen::Vector3d> patch_pts;
    std::vector<uint8_t> patch_refl;
    for (int ix = 0; ix < 4; ++ix) {
        for (int iy = 0; iy < 4; ++iy) {
            patch_pts.emplace_back(0.05 + 0.08 * double(ix), 0.05 + 0.08 * double(iy), 0.20);
            patch_refl.push_back((ix + iy) % 2 == 0 ? 100u : 140u);
        }
    }
    refl_map.insert(patch_pts, &patch_refl);
    refl_map.finalizePlanes();
    Eigen::Vector3d c, n;
    float r_mean = 0.0f;
    bool has_r = false;
    ASSERT_TRUE(refl_map.findNearestPlane({0.20, 0.20, 0.20}, 0.2 * 0.2, c, n, 1, nullptr, &r_mean, &has_r));
    EXPECT_TRUE(has_r);
    EXPECT_NEAR(r_mean, 120.0f, 1.0f);

    VoxelSurfelMap plain_map(0.40, 20, 0.08, 1000);
    plain_map.insert(patch_pts);
    plain_map.finalizePlanes();
    has_r = true;
    ASSERT_TRUE(plain_map.findNearestPlane({0.20, 0.20, 0.20}, 0.2 * 0.2, c, n, 1, nullptr, &r_mean, &has_r));
    EXPECT_FALSE(has_r);

    // 2. False-loop discrimination on identical-geometry room twins with contrasting surface materials.
    const auto room = makeSyntheticRoomCloud();
    std::vector<uint8_t> refl_room_a(room.size());
    std::vector<uint8_t> refl_room_a_noisy(room.size());
    std::vector<uint8_t> refl_room_twin_inverted(room.size());
    std::vector<uint8_t> refl_uniform(room.size(), 128u);
    for (size_t i = 0; i < room.size(); ++i) {
        const bool bright = (room[i].x() + room[i].y() > 0.0) ^ (room[i].z() > 0.0);
        const uint8_t ra = bright ? 190u : 25u;
        refl_room_a[i] = ra;
        // Modest +/- 10 intensity variation simulating different incidence angle on a valid revisit.
        refl_room_a_noisy[i] = static_cast<uint8_t>(std::clamp<int>(int(ra) + ((i % 3 == 0) ? 10 : -8), 0, 255));
        refl_room_twin_inverted[i] = bright ? 25u : 190u;
    }

    VoxelSurfelMap room_map(0.25, 20, 0.08, 100'000);
    room_map.insert(room, &refl_room_a);
    room_map.finalizePlanes();

    const Eigen::Matrix3d true_R = engine::expSO3(Eigen::Vector3d(0.01, -0.02, 0.05));
    const Eigen::Vector3d true_t(0.18, -0.14, 0.09);
    std::vector<Eigen::Vector3d> src_room;
    src_room.reserve(room.size());
    for (const auto& pw : room)
        src_room.push_back(true_R.transpose() * (pw - true_t));

    // Valid revisit with matching material pattern (+ angle noise) MUST pass!
    const auto icp_valid = runPointToPlaneIcp(
        room_map, src_room, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 3.5, 0.28, &refl_room_a_noisy);
    EXPECT_TRUE(icp_valid.accepted);
    EXPECT_FALSE(icp_valid.rejected_by_reflectivity);
    EXPECT_GT(icp_valid.reflectivity_corr, 0.80);
    EXPECT_LT(icp_valid.reflectivity_mad, 20.0);
    EXPECT_LT((icp_valid.t_target_from_src - true_t).norm(), 0.02);

    // Identical-geometry twin with inverted material reflectivity MUST be rejected by both ICP and tryLoopClosure!
    const auto icp_twin = runPointToPlaneIcp(
        room_map, src_room, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 3.5, 0.28, &refl_room_twin_inverted);
    EXPECT_FALSE(icp_twin.accepted);
    EXPECT_TRUE(icp_twin.rejected_by_reflectivity);
    EXPECT_GT(icp_twin.reflectivity_mad, 100.0);

    {
        auto ds_a = voxelDownsampleWithReflectivity(room, refl_room_a, 0.20);
        auto ds_inv = voxelDownsampleWithReflectivity(room, refl_room_twin_inverted, 0.20);
        std::vector<LidarKeyframe> twin_kfs(32);
        for (size_t i = 0; i < twin_kfs.size(); ++i) {
            twin_kfs[i].id = i;
            twin_kfs[i].t_ns = uint64_t(i) * 1'000'000'000ULL;
            twin_kfs[i].R_WI = Eigen::Matrix3d::Identity();
            twin_kfs[i].p_WI = (i <= 6 || i == 31) ? Eigen::Vector3d(0.0, 0.0, 0.0)
                                                   : Eigen::Vector3d(30.0 + double(i), 0.0, 0.0);
            twin_kfs[i].scan_imu_icp = ds_a.points;
            twin_kfs[i].scan_imu_icp_refl = (i == 31) ? ds_inv.reflectivity : ds_a.reflectivity;
        }
        IcpResult lc_icp;
        bool lc_had_cand = false;
        const auto twin_edge = tryLoopClosure(twin_kfs, 31, 20, 5.0, &lc_icp, &lc_had_cand);
        EXPECT_TRUE(lc_had_cand);
        EXPECT_FALSE(twin_edge.has_value());
        EXPECT_TRUE(lc_icp.rejected_by_reflectivity);

        // Switching query reflectivity back to matching material allows tryLoopClosure to accept!
        const auto valid_edge = tryLoopClosure(twin_kfs, 31, 20, 5.0, &lc_icp, &lc_had_cand,
                                               5.0, 3.5, nullptr, &ds_a.reflectivity);
        EXPECT_TRUE(valid_edge.has_value());
        EXPECT_FALSE(lc_icp.rejected_by_reflectivity);
    }

    // Uniform reflectivity (e.g. featureless concrete) MUST NEVER cause false rejection!
    VoxelSurfelMap uniform_map(0.25, 20, 0.08, 100'000);
    uniform_map.insert(room, &refl_uniform);
    uniform_map.finalizePlanes();
    const auto icp_unif = runPointToPlaneIcp(
        uniform_map, src_room, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 3.5, 0.28, &refl_uniform);
    EXPECT_TRUE(icp_unif.accepted);
    EXPECT_FALSE(icp_unif.rejected_by_reflectivity);

    // 3. Corridor-degeneracy weighting: retroreflective pillar/baffle locks onto matching-reflectivity
    //    surfel instead of sliding onto a closer mismatched-material distractor baffle along the corridor.
    std::vector<Eigen::Vector3d> corr_target_pts;
    std::vector<uint8_t> corr_target_refl;
    // Corridor floor (z=-1.5) & side walls (y=+/-2.0) across x in [-4, 4] (diffuse r=60).
    for (int ix = -40; ix <= 40; ++ix) {
        const double x = 0.10 * double(ix);
        for (int iy = -18; iy <= 18; ++iy) {
            corr_target_pts.emplace_back(x, 0.10 * double(iy), -1.5);
            corr_target_refl.push_back(60u);
        }
        for (int iz = -12; iz <= 12; ++iz) {
            corr_target_pts.emplace_back(x, -2.0, 0.10 * double(iz));
            corr_target_refl.push_back(60u);
            corr_target_pts.emplace_back(x, 2.0, 0.10 * double(iz));
            corr_target_refl.push_back(60u);
        }
    }
    // Three transverse vertical panels along X:
    // - True retroreflective metal fixture A at x = 0.0 (r = 220)
    // - Distractor dark rubber baffle at x = 0.58 (r = 10)
    // - True retroreflective metal fixture B at x = 2.0 (r = 220)
    std::vector<Eigen::Vector3d> src_corr_pts;
    std::vector<uint8_t> src_corr_refl;
    for (int iy = -14; iy <= 14; ++iy) {
        for (int iz = -10; iz <= 10; ++iz) {
            const double y = 0.10 * double(iy);
            const double z = 0.10 * double(iz);
            corr_target_pts.emplace_back(0.0, y, z);
            corr_target_refl.push_back(220u);
            corr_target_pts.emplace_back(0.58, y, z);
            corr_target_refl.push_back(10u);
            corr_target_pts.emplace_back(2.0, y, z);
            corr_target_refl.push_back(220u);
            // Source observes corridor walls/floor + both true retroreflective fixtures (x = 0.0 and x = 2.0).
            src_corr_pts.emplace_back(0.0, y, z);
            src_corr_refl.push_back(220u);
            src_corr_pts.emplace_back(2.0, y, z);
            src_corr_refl.push_back(220u);
        }
    }
    for (size_t i = 0; i < corr_target_pts.size(); i += 3) {
        if (corr_target_refl[i] == 60u) {
            src_corr_pts.push_back(corr_target_pts[i]);
            src_corr_refl.push_back(60u);
        }
    }

    VoxelSurfelMap corr_map(0.25, 25, 0.08, 100'000);
    corr_map.insert(corr_target_pts, &corr_target_refl);
    corr_map.finalizePlanes();

    // Start shifted by +0.34 m along X: fixture A lands at x=0.34 (closer to the x=0.58 dark distractor),
    // while fixture B lands at x=2.34 (matching the x=2.0 metal panel). Geometry-only ICP fights 50/50
    // between distractor and true panel, whereas reflectivity weighting downweights (220 vs 10) by >25x
    // and converges cleanly to x ~ 0.0.
    const Eigen::Vector3d init_shift(0.34, 0.0, 0.0);
    const auto icp_geom_only = runPointToPlaneIcp(
        corr_map, src_corr_pts, Eigen::Matrix3d::Identity(), init_shift, 3.5, 0.28, nullptr);
    const auto icp_with_refl = runPointToPlaneIcp(
        corr_map, src_corr_pts, Eigen::Matrix3d::Identity(), init_shift, 3.5, 0.28, &src_corr_refl);
    EXPECT_TRUE(icp_with_refl.accepted);
    EXPECT_LT(std::abs(icp_with_refl.t_target_from_src.x()), 0.02);
    EXPECT_LT(std::abs(icp_with_refl.t_target_from_src.x()), std::abs(icp_geom_only.t_target_from_src.x()));

    // 4. End-to-end session preserves Livox reflectivity into Snapshot::depth_reflectivity.
    ScopedTempDir tmp("e2e_refl");
    const auto cap_dir = tmp.path / "refl_capture";
    const auto mcap_path = cap_dir / "data" / "data_raw.mcap";
    const auto cal_path = cap_dir / "info" / "calibration.json";
    const std::string cal_json = makeCalibrationJson(
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    writeBytes(cal_path, std::vector<uint8_t>(cal_json.begin(), cal_json.end()));

    std::vector<LivoxPoint> refl_livox;
    refl_livox.reserve(room.size());
    for (size_t i = 0; i < room.size(); ++i) {
        LivoxPoint lp;
        lp.offset_time_ns = static_cast<uint32_t>((i * 90'000'000ULL) / room.size());
        lp.x = static_cast<float>(room[i].x());
        lp.y = static_cast<float>(room[i].y());
        lp.z = static_cast<float>(room[i].z());
        lp.reflectivity = refl_room_a[i];
        lp.tag = 0;
        lp.line = 0;
        refl_livox.push_back(lp);
    }

    SyntheticMcapBuilder b;
    b.schemas = {
        {1, "sensor_msgs/Imu", "ros1msg", ""},
        {2, "livox_msgs/CustomMsg", "ros1msg", ""},
        {3, "std_msgs/String", "ros1msg", ""},
    };
    b.channels = {
        {2, 1, "/livox/imu", "ros1"},
        {3, 2, "/livox/lidar", "ros1"},
        {4, 3, "/system_info", "ros1"},
    };
    SyntheticChunkSpec chunk;
    const uint64_t t0 = 1'700'000'000'000'000'000ULL;
    const std::string sys_ok =
        nlohmann::json{{"controller", {{"project_name", "ReflTest"}, {"status", {{"name", "StateInit"}}}}},
                       {"module", {{"status", {{"LiDAR", {{"data", {{"model", "mid360s"}, {"time_sync", true}}}}}}}}}}
            .dump();
    for (int i = 0; i < 360; ++i) {
        const uint64_t ti = t0 + uint64_t(i) * 5'000'000ULL;
        chunk.messages.push_back({2, uint32_t(i), ti, ti, serializeRos1Imu(ti, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0})});
        if (i >= 100 && i % 20 == 0)
            chunk.messages.push_back({3, uint32_t(i / 20), ti, ti, serializeLivoxCustomMsg(ti, ti, refl_livox)});
        if (i % 40 == 0)
            chunk.messages.push_back({4, uint32_t(i / 40), ti, ti, serializeRos1String(sys_ok)});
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

    ASSERT_EQ(state.state, "Finished");
    ASSERT_TRUE(state.depth_reflectivity.is_valid());
    ASSERT_EQ(state.depth_reflectivity.shape()[0], state.depth_point_count);
    const float* rp = state.depth_reflectivity.ptr<float>();
    size_t low_cnt = 0;
    size_t high_cnt = 0;
    for (size_t i = 0; i < state.depth_point_count; ++i) {
        EXPECT_GE(rp[i], 0.0f);
        EXPECT_LE(rp[i], 1.0f);
        if (rp[i] < 0.25f)
            ++low_cnt;
        else if (rp[i] > 0.60f)
            ++high_cnt;
    }
    EXPECT_GT(low_cnt, 100u);
    EXPECT_GT(high_cnt, 100u);
    EXPECT_TRUE(state.rig_telemetry.available);
    EXPECT_TRUE(state.rig_telemetry.lidar_time_sync_all_ok);
    EXPECT_EQ(state.rig_telemetry.lidar_model, "mid360s");
}

TEST(ReflectivityPipelineTest, ColmapExportAndInMemoryHandoffThreadReflectivityWithoutExtraSparseFiles) {
    ScopedTempDir tmp("colmap_refl");
    const auto img0 = tmp.path / "cam0.jpg";
    const auto img1 = tmp.path / "cam1.jpg";
    auto dummy_rgb = lfs::core::Tensor::empty({24, 32, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(dummy_rgb.ptr<uint8_t>(), 128, 24 * 32 * 3);
    lfs::core::save_image_u8(img0, dummy_rgb, 90);
    lfs::core::save_image_u8(img1, dummy_rgb, 90);

    Snapshot snap;
    snap.lens_count = 1;
    snap.lidar_rmse_m = 0.02;
    snap.image_width = 32;
    snap.image_height = 24;
    snap.fx = 24.0;
    snap.fy = 24.0;
    snap.cx = 16.0;
    snap.cy = 12.0;

    CameraSample cam0;
    cam0.id = 1;
    cam0.timestamp = 0.0;
    cam0.is_slam_keyframe = true;
    cam0.source_image_path = img0;
    cam0.image_path = img0;
    cam0.image_width = 32;
    cam0.image_height = 24;
    cam0.rotation = glm::dmat3(1.0);
    cam0.center = glm::dvec3(0.0, 0.0, 0.0);

    CameraSample cam1 = cam0;
    cam1.id = 2;
    cam1.timestamp = 1.0;
    cam1.source_image_path = img1;
    cam1.image_path = img1;
    cam1.center = glm::dvec3(2.0, 0.0, 0.0);
    snap.cameras = {cam0, cam1};

    constexpr size_t kN = 1200;
    std::vector<float> pts(kN * 3);
    std::vector<float> nrms(kN * 3);
    std::vector<uint8_t> cols(kN * 3, 110);
    std::vector<float> refl(kN);
    for (size_t i = 0; i < kN; ++i) {
        const size_t ix = i % 40;
        const size_t iz = i / 40;
        pts[i * 3 + 0] = static_cast<float>(ix) * 0.05f;
        pts[i * 3 + 1] = 1.2f;
        pts[i * 3 + 2] = 0.5f + static_cast<float>(iz) * 0.05f;
        nrms[i * 3 + 0] = 0.0f;
        nrms[i * 3 + 1] = -1.0f;
        nrms[i * 3 + 2] = 0.0f;
        refl[i] = static_cast<float>(i % 256) / 255.0f;
    }
    snap.depth_points = lfs::core::Tensor::from_vector(pts, {kN, 3}, lfs::core::Device::CPU);
    snap.depth_normals = lfs::core::Tensor::from_vector(nrms, {kN, 3}, lfs::core::Device::CPU);
    snap.depth_colors = lfs::core::Tensor::empty({kN, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memcpy(snap.depth_colors.ptr<uint8_t>(), cols.data(), cols.size());
    snap.depth_reflectivity = lfs::core::Tensor::from_vector(refl, {kN}, lfs::core::Device::CPU);

    // 1. COLMAP export writes standard sparse/0/ files ONLY (zero extra sidecars) and embeds PLY intensity.
    const auto out_with = tmp.path / "colmap_with_refl";
    exportColmapDataset(snap, out_with, 10'000);

    std::vector<std::string> sparse_entries;
    for (const auto& entry : std::filesystem::directory_iterator(out_with / "sparse" / "0")) {
        sparse_entries.push_back(entry.path().filename().string());
    }
    std::sort(sparse_entries.begin(), sparse_entries.end());
    const std::vector<std::string> expected_sparse = {"cameras.bin", "images.bin", "points3D.bin", "points3D.ply"};
    EXPECT_EQ(sparse_entries, expected_sparse);

    const auto loaded_with = load_ply_point_cloud(out_with / "sparse" / "0" / "points3D.ply");
    ASSERT_TRUE(loaded_with.has_value()) << loaded_with.error();
    ASSERT_EQ(loaded_with->size(), static_cast<int64_t>(kN));
    ASSERT_TRUE(loaded_with->reflectivity.is_valid());
    ASSERT_EQ(loaded_with->reflectivity.shape()[0], kN);
    for (size_t i = 0; i < kN; ++i) {
        EXPECT_NEAR(loaded_with->reflectivity.ptr<float>()[i], refl[i], 1e-6f);
    }

    // 2. In-memory handoff preserves reflectivity directly on LoadedScene::point_cloud.
    const auto handoff = buildLoadedSceneFromSnapshot(snap, tmp.path / "handoff_cache");
    EXPECT_EQ(handoff.point_count, kN);
    ASSERT_TRUE(std::holds_alternative<LoadedScene>(handoff.load_result.data));
    const auto& scene = std::get<LoadedScene>(handoff.load_result.data);
    ASSERT_NE(scene.point_cloud, nullptr);
    ASSERT_TRUE(scene.point_cloud->reflectivity.is_valid());
    ASSERT_EQ(scene.point_cloud->reflectivity.shape()[0], kN);
    for (size_t i = 0; i < kN; ++i) {
        EXPECT_NEAR(scene.point_cloud->reflectivity.ptr<float>()[i], refl[i], 1e-6f);
    }

    // 3. When Snapshot::depth_reflectivity is absent, exported points3D.ply omits intensity completely.
    snap.depth_reflectivity = {};
    const auto out_plain = tmp.path / "colmap_without_refl";
    exportColmapDataset(snap, out_plain, 10'000);
    {
        std::ifstream ply_in(out_plain / "sparse" / "0" / "points3D.ply", std::ios::binary);
        std::string hdr, line;
        while (std::getline(ply_in, line)) {
            hdr += line + "\n";
            if (line == "end_header" || line == "end_header\r")
                break;
        }
        EXPECT_EQ(hdr.find("intensity"), std::string::npos);
    }
    const auto loaded_plain = load_ply_point_cloud(out_plain / "sparse" / "0" / "points3D.ply");
    ASSERT_TRUE(loaded_plain.has_value()) << loaded_plain.error();
    EXPECT_FALSE(loaded_plain->reflectivity.is_valid());

    const auto handoff_plain = buildLoadedSceneFromSnapshot(snap, tmp.path / "handoff_plain_cache");
    ASSERT_TRUE(std::holds_alternative<LoadedScene>(handoff_plain.load_result.data));
    const auto& scene_plain = std::get<LoadedScene>(handoff_plain.load_result.data);
    ASSERT_NE(scene_plain.point_cloud, nullptr);
    EXPECT_FALSE(scene_plain.point_cloud->reflectivity.is_valid());
}

TEST(IeskfAndColorTest, StateCloneRelativeCovarianceAndBiasVarianceFaithfulness) {
    // 1. Build a 6-plane room surfel map and initialize a static NavState.
    std::vector<Eigen::Vector3d> room;
    for (double a = -4.0; a <= 4.0; a += 0.25) {
        for (double b = -4.0; b <= 4.0; b += 0.25) {
            room.emplace_back(a, b, -1.5);
            room.emplace_back(a, b, 2.5);
        }
        for (double z = -1.5; z <= 2.5; z += 0.25) {
            room.emplace_back(-4.0, a, z);
            room.emplace_back(4.0, a, z);
            room.emplace_back(a, -4.0, z);
            room.emplace_back(a, 4.0, z);
        }
    }
    VoxelSurfelMap map(0.30, 20, 0.08, 50'000);
    map.insert(room);
    map.finalizePlanes();

    LioParams params;
    std::vector<Ros1ImuSample> init_samples;
    const uint64_t t0 = 10'000'000'000ULL;
    for (int i = 0; i < 80; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = t0 + uint64_t(i) * 5'000'000ULL;
        s.accel = {0.0, 0.0, params.gravity_mag};
        s.gyro = {0.0, 0.0, 0.0};
        init_samples.push_back(s);
    }
    NavState nav;
    const auto init = initImuFromStatic(init_samples, params, nav, false);
    ASSERT_TRUE(init.initialized);
    ASSERT_TRUE(init.static_verified);

    // 2. Verify IMU gap sub-stepping (> 0.2 s) propagates smoothly and updates KeyframePoseClone.
    KeyframePoseClone clone;
    clone.resetFrom(nav);
    Ros1ImuSample gap_imu;
    gap_imu.timestamp_ns = t0 + 1'000'000'000ULL;
    gap_imu.accel = {0.0, 0.0, params.gravity_mag};
    gap_imu.gyro = {0.0, 0.0, 0.10};
    propagateImuStep(nav, gap_imu, init.accel_scale, 0.35, &clone);
    EXPECT_TRUE(nav.R.allFinite());
    EXPECT_TRUE(nav.p.allFinite());
    EXPECT_NEAR(engine::logSO3(nav.R).z(), 0.035, 1e-3);

    Eigen::Matrix<double, 6, 6> Sigma_rel = Eigen::Matrix<double, 6, 6>::Zero();
    ASSERT_TRUE(computeRelativePoseCovariance(clone, nav, Sigma_rel));
    EXPECT_TRUE(Sigma_rel.allFinite());
    EXPECT_LT((Sigma_rel - Sigma_rel.transpose()).norm(), 1e-12);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(Sigma_rel);
    ASSERT_EQ(es.info(), Eigen::Success);
    EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);

    // 3. Run 30 stationary scans and verify bias covariance stays tightly bounded (no 1e-7 * I inflation).
    nav.R.setIdentity();
    nav.p.setZero();
    nav.v.setZero();
    nav.P.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * 1e-7;
    nav.P.block<3, 3>(12, 12) = Eigen::Matrix3d::Identity() * 1e-6;
    const double ba_var_start = nav.P.block<3, 3>(12, 12).diagonal().maxCoeff();

    std::deque<Ros1ImuSample> imu_q;
    uint64_t last_end = t0;
    for (int s_idx = 0; s_idx < 30; ++s_idx) {
        const uint64_t scan_start = last_end;
        const uint64_t scan_end = scan_start + 100'000'000ULL;
        for (int k = 1; k <= 20; ++k) {
            Ros1ImuSample im;
            im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
            im.accel = {0.0, 0.0, params.gravity_mag};
            im.gyro = {0.0, 0.0, 0.0};
            imu_q.push_back(im);
        }
        LivoxLidarScan scan;
        scan.timebase_ns = scan_start;
        scan.points.reserve(room.size());
        for (size_t i = 0; i < room.size(); ++i) {
            scan.points.push_back({static_cast<uint32_t>((i * 95'000'000ULL) / room.size()),
                                   float(room[i].x()), float(room[i].y()), float(room[i].z()),
                                   80u, 0u, 0u});
        }
        const auto upd = propagateDeskewAndUpdateIeskf(
            scan, imu_q, last_end, init.accel_scale,
            Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav, &clone);
        ASSERT_TRUE(upd.accepted);
    }
    const double ba_var_end = nav.P.block<3, 3>(12, 12).diagonal().maxCoeff();
    EXPECT_LT(ba_var_end, ba_var_start * 1.5);
    EXPECT_LT(nav.v.norm(), 0.05);
}

TEST(GnssRtkTest, LeverArmAnisotropicSigmaMissingGeoidAndMultipathRejection) {
    // 1. GGA missing geoid separation must mark has_altitude = false.
    {
        auto makeNmea = [](const std::string& body) {
            uint8_t x = 0;
            for (const char c : body)
                x ^= static_cast<uint8_t>(c);
            char buf[8];
            std::snprintf(buf, sizeof(buf), "*%02X\r\n", x);
            return "$" + body + buf;
        };
        TersusGnssParser parser;
        parser.feedNmea(makeNmea("GNGGA,120001.00,4700.0000,N,00800.0000,E,4,12,0.8,450.0,M,,M,1.0,0000"),
                        1'000'000'000ULL);
        const auto epochs = parser.finalize();
        ASSERT_EQ(epochs.size(), 1u);
        EXPECT_FALSE(epochs.front().has_altitude);
    }

    // 2. Verify lever-arm, anisotropic sigma_e/sigma_n, stationary jump rejection, and pruning.
    const LocalEnuFrame enu = LocalEnuFrame::fromOrigin(47.0, 8.0, 450.0);
    const Eigen::Vector3d lever_imu(0.15, -0.05, 0.30);
    const double yaw = 0.4;
    const Eigen::Matrix3d R_ew = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();

    std::vector<LidarKeyframe> kfs;
    std::vector<GnssEpoch> epochs;
    const uint64_t t0 = 100'000'000'000ULL;
    for (size_t i = 0; i < 30; ++i) {
        LidarKeyframe kf;
        kf.id = i;
        kf.t_ns = t0 + i * 1'000'000'000ULL;
        kf.end_t_ns = kf.t_ns;
        kf.R_WI = Eigen::AngleAxisd(0.05 * double(i), Eigen::Vector3d::UnitZ()).toRotationMatrix();
        // Hold stationary on keyframes 14 and 15 to test stationary GNSS jump rejection.
        const double x = (i == 15) ? 14.0 : double(i);
        kf.p_WI = Eigen::Vector3d(x, 0.2 * std::sin(0.2 * double(i)), 0.0);
        kfs.push_back(kf);

        Eigen::Vector3d p_ant_enu = R_ew * (kf.p_WI + kf.R_WI * lever_imu);
        if (i == 15) {
            // Inject a 0.45 m multipath jump while physically stationary at kf 14/15.
            p_ant_enu += Eigen::Vector3d(0.45, 0.0, 0.0);
        }
        double lat = 0.0, lon = 0.0, alt = 0.0;
        enu.enuToGeodetic(p_ant_enu, lat, lon, alt);

        GnssEpoch ge;
        ge.timestamp_ns = kf.t_ns;
        ge.log_time_ns = kf.t_ns;
        ge.latitude_deg = lat;
        ge.longitude_deg = lon;
        ge.altitude_ellipsoid_m = alt;
        ge.has_altitude = true;
        ge.fix_quality = 4;
        ge.has_gst = true;
        ge.sigma_lon_m = 0.02;
        ge.sigma_lat_m = 0.06;
        ge.sigma_alt_m = 0.04;
        epochs.push_back(ge);
    }

    EnuAlignmentResult align;
    auto priors = buildRtkPoseGraphFactors(kfs, epochs, &align, lever_imu);
    ASSERT_TRUE(align.valid);
    ASSERT_GE(priors.size(), 25u);
    for (const auto& f : priors) {
        EXPECT_NE(f.kf_id, 15u) << "Stationary multipath jump must be rejected";
        EXPECT_NEAR(f.sigma_e_m, 0.02, 1e-6);
        EXPECT_NEAR(f.sigma_n_m, 0.06, 1e-6);
        EXPECT_NEAR((f.lever_arm_imu - lever_imu).norm(), 0.0, 1e-9);
    }

    // Inject one post-hoc inconsistent GNSS prior and verify pruneInconsistentGnssPriors drops only it.
    std::vector<Eigen::Matrix3d> R_list;
    std::vector<Eigen::Vector3d> p_list;
    for (const auto& kf : kfs) {
        R_list.push_back(kf.R_WI);
        p_list.push_back(kf.p_WI);
    }
    GnssPriorFactor bad = priors.front();
    bad.p_world_target += Eigen::Vector3d(2.0, 0.0, 0.0);
    priors.push_back(bad);
    const size_t n_pruned = pruneInconsistentGnssPriors(R_list, p_list, priors);
    EXPECT_EQ(n_pruned, 1u);
}

TEST(LoopClosureAndGravityTest, FullInfo6x6PoseGraphAndStationarySubmapRegistration) {
    // Build a textured 6-plane room and simulate two stationary dwells whose odometry drifted by 0.45 m.
    std::vector<Eigen::Vector3d> room;
    for (double a = -5.0; a <= 5.0; a += 0.11) {
        for (double b = -5.0; b <= 5.0; b += 0.11) {
            room.emplace_back(a, b, -1.5);
            room.emplace_back(a, b, 3.0);
        }
        for (double z = -1.5; z <= 3.0; z += 0.11) {
            room.emplace_back(-5.0, a, z);
            room.emplace_back(5.0, a, z);
            room.emplace_back(a, -5.0, z);
            room.emplace_back(a, 5.0, z);
        }
    }

    const Eigen::Vector3d p_true_0(0.0, 0.0, 0.0);
    const Eigen::Vector3d p_true_1(2.5, 0.4, 0.0);
    const Eigen::Vector3d odom_drift(0.45, -0.10, 0.05);

    constexpr size_t kNumKfs = 16;
    std::vector<LidarKeyframe> kfs(kNumKfs);
    const uint64_t t0 = 1'000'000'000ULL;
    for (size_t i = 0; i < kNumKfs; ++i) {
        const double alpha = double(i) / double(kNumKfs - 1);
        kfs[i].id = i;
        kfs[i].t_ns = t0 + i * 2'000'000'000ULL;
        kfs[i].end_t_ns = kfs[i].t_ns;
        kfs[i].R_WI = Eigen::Matrix3d::Identity();
        kfs[i].p_WI = (1.0 - alpha) * p_true_0 + alpha * (p_true_1 + odom_drift);
    }

    auto scanFromPose = [&](const Eigen::Vector3d& p_true) {
        std::vector<Eigen::Vector3d> pts;
        pts.reserve(room.size());
        for (const auto& pw : room)
            pts.push_back(pw - p_true);
        return pts;
    };
    const auto scan0 = scanFromPose(p_true_0);
    const auto scan1 = scanFromPose(p_true_1);

    StationarySubmapBuilder builder;
    const Eigen::Vector3d calm_up(0.0, 0.0, 9.80665 * 10.0);
    for (int i = 0; i < 20; ++i) {
        builder.feedScan(t0 + uint64_t(i) * 100'000'000ULL, scan0, kfs.front().R_WI, kfs.front().p_WI,
                         static_cast<uint32_t>(i + 1), 10, calm_up, kfs.front());
    }
    // Moving scan closes dwell 0 cleanly.
    builder.feedScan(t0 + 5'000'000'000ULL, scan0, kfs[1].R_WI, kfs[1].p_WI, 0, 0, Eigen::Vector3d::Zero(), kfs[1]);
    for (int i = 0; i < 20; ++i) {
        builder.feedScan(kfs.back().t_ns + uint64_t(i) * 100'000'000ULL, scan1, kfs.back().R_WI, kfs.back().p_WI,
                         static_cast<uint32_t>(i + 1), 10, calm_up, kfs.back());
    }
    builder.flush();
    const auto& submaps = builder.submaps();
    ASSERT_EQ(submaps.size(), 2u);

    const auto stat_edges = registerStationarySubmaps(kfs, submaps);
    ASSERT_EQ(stat_edges.size(), 1u);
    const auto& se = stat_edges.front();
    EXPECT_TRUE(se.use_info_6x6);
    EXPECT_LT((se.t_from_to - (p_true_1 - p_true_0)).norm(), 0.04);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> es(se.info_6x6);
    ASSERT_EQ(es.info(), Eigen::Success);
    EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);

    // Feed odometry + stationary 6x6 constraint into optimizePoseGraph (both cold and warm_start).
    std::vector<PoseGraphEdge> edges;
    for (size_t i = 1; i < kNumKfs; ++i)
        edges.push_back(makeOdometryEdge(kfs[i - 1], kfs[i]));
    edges.push_back(se);

    std::vector<Eigen::Matrix3d> R_opt;
    std::vector<Eigen::Vector3d> p_opt;
    for (const auto& kf : kfs) {
        R_opt.push_back(kf.R_WI);
        p_opt.push_back(kf.p_WI);
    }
    const std::vector<Eigen::Vector3d> grav_b(kNumKfs, Eigen::Vector3d(0.0, 0.0, -1.0));
    const std::vector<uint8_t> has_grav(kNumKfs, 1u);
    optimizePoseGraph(R_opt, p_opt, edges, grav_b, &has_grav, nullptr, false);
    optimizePoseGraph(R_opt, p_opt, edges, grav_b, &has_grav, nullptr, true);
    EXPECT_LT(((p_opt.back() - p_opt.front()) - (p_true_1 - p_true_0)).norm(), 0.15);
}

TEST(IeskfAndColorTest, GalileanZuptAndCalmGravityUnderHorizontalAccelConstantVelAndWalkingOscillation) {
    // Build a corridor surfel map (floor, ceiling, side walls, front wall) so translation along +X
    // is observable while testing horizontal acceleration, constant velocity, and footstep vibration.
    std::vector<Eigen::Vector3d> world_pts;
    for (double x = -4.0; x <= 12.0; x += 0.25) {
        for (double y = -3.0; y <= 3.0; y += 0.25) {
            world_pts.emplace_back(x, y, -1.5);
            world_pts.emplace_back(x, y, 2.5);
        }
        for (double z = -1.5; z <= 2.5; z += 0.25) {
            world_pts.emplace_back(x, -3.0, z);
            world_pts.emplace_back(x, 3.0, z);
        }
    }
    for (double y = -3.0; y <= 3.0; y += 0.25)
        for (double z = -1.5; z <= 2.5; z += 0.25)
            world_pts.emplace_back(12.0, y, z);

    VoxelSurfelMap map(0.30, 20, 0.08, 100'000);
    map.insert(world_pts);
    map.finalizePlanes();

    LioParams params;
    const uint64_t t0 = 10'000'000'000ULL;
    std::vector<Ros1ImuSample> init_samples;
    for (int i = 0; i < 80; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = t0 + uint64_t(i) * 5'000'000ULL;
        s.accel = {0.0, 0.0, params.gravity_mag};
        s.gyro = {0.0, 0.0, 0.0};
        init_samples.push_back(s);
    }
    NavState nav;
    const auto init = initImuFromStatic(init_samples, params, nav, false);
    ASSERT_TRUE(init.initialized);
    ASSERT_TRUE(init.static_verified);

    // 1. Accelerate at +1.0 m/s^2 for 1.0 s, then cruise smoothly at constant velocity 1.0 m/s for 1.5 s.
    // Neither phase may trigger ZUPT or freeze the trajectory.
    auto true_pos = [](double dt) {
        if (dt <= 1.0)
            return Eigen::Vector3d(0.5 * dt * dt, 0.0, 0.0);
        return Eigen::Vector3d(0.5 + (dt - 1.0), 0.0, 0.0);
    };
    std::deque<Ros1ImuSample> imu_q;
    uint64_t last_end = t0 + 400'000'000ULL;
    for (int s_idx = 0; s_idx < 25; ++s_idx) {
        const uint64_t scan_start = last_end;
        for (int k = 1; k <= 20; ++k) {
            const uint64_t ts = scan_start + uint64_t(k) * 5'000'000ULL;
            const double dt = double(ts - (t0 + 400'000'000ULL)) * 1e-9;
            Ros1ImuSample im;
            im.timestamp_ns = ts;
            im.accel = {dt <= 1.0 ? 1.0 : 0.0, 0.0, params.gravity_mag};
            im.gyro = {0.0, 0.0, 0.0};
            imu_q.push_back(im);
        }
        const double t_end = double((scan_start + 100'000'000ULL) - (t0 + 400'000'000ULL)) * 1e-9;
        const Eigen::Vector3d p_true = true_pos(t_end);
        LivoxLidarScan scan;
        scan.timebase_ns = scan_start;
        scan.points.reserve(world_pts.size());
        for (size_t i = 0; i < world_pts.size(); ++i) {
            const Eigen::Vector3d lp = world_pts[i] - p_true;
            scan.points.push_back({static_cast<uint32_t>((i * 95'000'000ULL) / world_pts.size()),
                                   float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
        }
        const auto upd = propagateDeskewAndUpdateIeskf(
            scan, imu_q, last_end, init.accel_scale,
            Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
        ASSERT_TRUE(upd.accepted);
        EXPECT_EQ(nav.static_imu_streak, 0u) << "ZUPT must never trigger during motion (scan " << s_idx << ")";
    }
    EXPECT_NEAR(nav.p.x(), 2.0, 0.25);
    EXPECT_GT(nav.v.x(), 0.70);

    // 2. Handheld walking footstep vibration (+/- 1.2 m/s^2 alternating lateral oscillation) with a
    // real accelerometer bias (+0.20, 0, -0.25) must still accumulate calm gravity observations.
    nav.ba = Eigen::Vector3d::Zero();
    nav.v = Eigen::Vector3d(0.8, 0.0, 0.0);
    nav.static_imu_streak = 0;
    const uint64_t walk_start = last_end;
    for (int k = 1; k <= 20; ++k) {
        Ros1ImuSample im;
        im.timestamp_ns = walk_start + uint64_t(k) * 5'000'000ULL;
        const double vib = (k % 2 == 0) ? 1.2 : -1.2;
        im.accel = {0.20 + vib, 0.0, params.gravity_mag - 0.25};
        im.gyro = {0.0, 0.0, 0.0};
        imu_q.push_back(im);
    }
    LivoxLidarScan walk_scan;
    walk_scan.timebase_ns = walk_start;
    for (size_t i = 0; i < world_pts.size(); ++i) {
        const Eigen::Vector3d lp = world_pts[i] - nav.p;
        walk_scan.points.push_back({static_cast<uint32_t>((i * 95'000'000ULL) / world_pts.size()),
                                    float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
    }
    const auto walk_upd = propagateDeskewAndUpdateIeskf(
        walk_scan, imu_q, last_end, init.accel_scale,
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
    EXPECT_GE(walk_upd.calm_accel_count, 10u);
    EXPECT_EQ(nav.static_imu_streak, 0u);
}

TEST(GnssRtkTest, VerticalSpikeDoesNotDropNeighborsAndGeoRefCountsMatchedKeyframes) {
    const LocalEnuFrame enu = LocalEnuFrame::fromOrigin(47.0, 8.0, 450.0);
    const Eigen::Matrix3d R_ew = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const uint64_t t0 = 200'000'000'000ULL;

    std::vector<LidarKeyframe> kfs;
    std::vector<GnssEpoch> epochs;
    for (size_t i = 0; i < 20; ++i) {
        LidarKeyframe kf;
        kf.id = i;
        kf.t_ns = t0 + i * 1'000'000'000ULL;
        kf.end_t_ns = kf.t_ns;
        kf.R_WI = Eigen::Matrix3d::Identity();
        kf.p_WI = Eigen::Vector3d(double(i), 0.1 * double(i), 0.0);
        kfs.push_back(kf);

        Eigen::Vector3d p_enu = R_ew * kf.p_WI;
        // Inject a pure +2.5 m altitude spike on kf 10 (clean horizontal) and a 2-point multipath
        // burst on kf 5 and kf 7 flanking clean kf 6.
        if (i == 10)
            p_enu.z() += 2.5;
        if (i == 5 || i == 7)
            p_enu += Eigen::Vector3d(3.0, 0.0, 0.0);

        double lat = 0.0, lon = 0.0, alt = 0.0;
        enu.enuToGeodetic(p_enu, lat, lon, alt);
        GnssEpoch ge;
        ge.timestamp_ns = kf.t_ns;
        ge.log_time_ns = kf.t_ns;
        ge.latitude_deg = lat;
        ge.longitude_deg = lon;
        ge.altitude_ellipsoid_m = alt;
        ge.has_altitude = true;
        ge.fix_quality = 4;
        ge.has_gst = true;
        ge.sigma_lon_m = 0.02;
        ge.sigma_lat_m = 0.02;
        ge.sigma_alt_m = 0.04;
        epochs.push_back(ge);
    }

    EnuAlignmentResult align;
    const auto priors = buildRtkPoseGraphFactors(kfs, epochs, &align);
    ASSERT_TRUE(align.valid);
    bool has_6 = false, has_9 = false, has_11 = false, has_10 = false, has_5 = false, has_7 = false;
    for (const auto& f : priors) {
        if (f.kf_id == 5u)
            has_5 = true;
        if (f.kf_id == 6u)
            has_6 = true;
        if (f.kf_id == 7u)
            has_7 = true;
        if (f.kf_id == 9u)
            has_9 = true;
        if (f.kf_id == 10u)
            has_10 = true;
        if (f.kf_id == 11u)
            has_11 = true;
    }
    EXPECT_FALSE(has_10) << "Pure vertical spike must be rejected";
    EXPECT_TRUE(has_9 && has_11) << "Clean neighbors of vertical spike must survive";
    EXPECT_FALSE(has_5 || has_7) << "Multipath burst epochs must be rejected";
    EXPECT_TRUE(has_6) << "Clean epoch flanked by rejected multipath burst epochs must survive";

    const auto geo = buildGeoReferenceInfo(kfs, epochs, true, priors.size(), Eigen::Vector3d::Zero(), &align);
    EXPECT_TRUE(geo.valid);
    EXPECT_EQ(geo.gnss_matched_keyframes, align.matches.size());
    EXPECT_GE(geo.gnss_matched_keyframes, 15u);
}

TEST(IeskfGravityAndDegeneracyTest, OpenParkGeometryIsNonDegenerateAndTiltedStaticDwellLocksZupt) {
    // Build an open-park surfel map: extensive flat ground + surrounding orthogonal facades
    // (dominant vertical Fisher eigenvalue, healthy horizontal eigenvalues > 300).
    std::vector<Eigen::Vector3d> park;
    for (double x = -14.0; x <= 14.0; x += 0.16)
        for (double y = -14.0; y <= 14.0; y += 0.16)
            park.emplace_back(x, y, -1.5);
    for (double a = -8.0; a <= 8.0; a += 0.16) {
        for (double z = -1.5; z <= 3.5; z += 0.16) {
            park.emplace_back(13.0, a, z);
            park.emplace_back(-13.0, a, z);
            park.emplace_back(a, 13.0, z);
            park.emplace_back(a, -13.0, z);
        }
    }
    VoxelSurfelMap map(0.40, 20, 0.08, 120'000);
    map.insert(park);
    map.finalizePlanes();

    LioParams params;
    const uint64_t t0 = 50'000'000'000ULL;
    std::vector<Ros1ImuSample> init_samples;
    for (int i = 0; i < 80; ++i) {
        Ros1ImuSample s;
        s.timestamp_ns = t0 + uint64_t(i) * 5'000'000ULL;
        s.accel = {0.0, 0.0, params.gravity_mag};
        s.gyro = {0.0, 0.0, 0.0};
        init_samples.push_back(s);
    }
    NavState nav;
    const auto init = initImuFromStatic(init_samples, params, nav, false);
    ASSERT_TRUE(init.initialized);
    ASSERT_TRUE(init.static_verified);

    // Inject a 3.0 deg pitch error (a_world_err ~= 0.51 m/s^2) and small velocity slip (0.35 m/s)
    // while physically stationary: must NOT lock out ZUPT or falsely flag open park as degenerate.
    const double tilt_rad = 3.0 * std::numbers::pi / 180.0;
    nav.R = engine::expSO3(Eigen::Vector3d(0.0, tilt_rad, 0.0));
    nav.p.setZero();
    nav.v = Eigen::Vector3d(0.35, 0.0, 0.0);

    std::deque<Ros1ImuSample> imu_q;
    uint64_t last_end = t0 + 400'000'000ULL;
    for (int s_idx = 0; s_idx < 8; ++s_idx) {
        const uint64_t scan_start = last_end;
        for (int k = 1; k <= 20; ++k) {
            Ros1ImuSample im;
            im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
            im.accel = {0.0, 0.0, params.gravity_mag};
            im.gyro = {0.0, 0.0, 0.0};
            imu_q.push_back(im);
        }
        LivoxLidarScan scan;
        scan.timebase_ns = scan_start;
        scan.points.reserve(park.size());
        for (size_t i = 0; i < park.size(); ++i) {
            const Eigen::Vector3d lp = nav.R.transpose() * park[i];
            scan.points.push_back({static_cast<uint32_t>((i * 95'000'000ULL) / park.size()),
                                   float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
        }
        const auto upd = propagateDeskewAndUpdateIeskf(
            scan, imu_q, last_end, init.accel_scale,
            Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
        ASSERT_TRUE(upd.accepted);
        EXPECT_FALSE(upd.degenerate_translation) << "Open park must not trigger false degeneracy (scan " << s_idx << ")";
        EXPECT_TRUE(upd.imu_calm_gravity);
    }
    EXPECT_GE(nav.static_imu_streak, 5u);
    EXPECT_LT(nav.v.norm(), 0.05);

    // Walking oscillation (+/- 1.2 m/s^2) must NOT mark imu_calm_gravity true while keeping calm_accel_count.
    nav.v = Eigen::Vector3d(0.9, 0.0, 0.0);
    nav.static_imu_streak = 0;
    const uint64_t walk_start = last_end;
    for (int k = 1; k <= 20; ++k) {
        Ros1ImuSample im;
        im.timestamp_ns = walk_start + uint64_t(k) * 5'000'000ULL;
        const double vib = (k % 2 == 0) ? 1.2 : -1.2;
        im.accel = {vib, 0.0, params.gravity_mag};
        im.gyro = {0.0, 0.0, 0.0};
        imu_q.push_back(im);
    }
    LivoxLidarScan walk_scan;
    walk_scan.timebase_ns = walk_start;
    for (size_t i = 0; i < park.size(); ++i) {
        walk_scan.points.push_back({static_cast<uint32_t>((i * 95'000'000ULL) / park.size()),
                                    float(park[i].x()), float(park[i].y()), float(park[i].z()), 80u, 0u, 0u});
    }
    const auto walk_upd = propagateDeskewAndUpdateIeskf(
        walk_scan, imu_q, last_end, init.accel_scale,
        Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
    EXPECT_FALSE(walk_upd.imu_calm_gravity);
    EXPECT_EQ(nav.static_imu_streak, 0u);
}

TEST(LoopClosureAndGravityTest, CoarseBevClosesLargeDriftGrandLoopAndPathGateRejectsShortSpanShift) {
    // Build an asymmetric outdoor plaza with dense ground + L-shaped walls + 2 offset towers so
    // both 0.25 m planar surfels (>= 4 pts/voxel) and BEV vertical structure are well-populated.
    std::vector<Eigen::Vector3d> plaza;
    for (double x = -14.0; x <= 14.0; x += 0.16)
        for (double y = -14.0; y <= 14.0; y += 0.16)
            plaza.emplace_back(x, y, -1.5);
    auto addBox = [&](double x0, double x1, double y0, double y1, double z0, double z1, double step) {
        for (double z = z0; z <= z1; z += step) {
            for (double x = x0; x <= x1; x += step) {
                plaza.emplace_back(x, y0, z);
                plaza.emplace_back(x, y1, z);
            }
            for (double y = y0; y <= y1; y += step) {
                plaza.emplace_back(x0, y, z);
                plaza.emplace_back(x1, y, z);
            }
        }
    };
    addBox(8.0, 14.0, -9.0, 6.0, -1.5, 4.5, 0.14);
    addBox(-13.0, -3.0, 7.0, 13.0, -1.5, 4.0, 0.14);
    addBox(-11.0, -8.0, -11.5, -8.5, -1.5, 4.5, 0.14);
    addBox(1.0, 3.8, 9.5, 12.5, -1.5, 4.2, 0.14);
    const auto plaza_ds = voxelDownsample(plaza, 0.12);

    // 1. Long-range grand loop (~1000 m path length) with 5.8 m XY + 1.5 m Z + 4.0 deg yaw drift.
    constexpr size_t kN = 86;
    const Eigen::Vector3d drift_t(4.6, -3.5, 1.5);
    const double drift_yaw = 4.0 * std::numbers::pi / 180.0;
    const Eigen::Matrix3d drift_R = engine::expSO3(Eigen::Vector3d(0.0, 0.0, drift_yaw));

    auto buildLoopKfs = [&](const double radius_m) {
        std::vector<LidarKeyframe> kfs(kN);
        for (size_t i = 0; i < kN; ++i) {
            kfs[i].id = i;
            kfs[i].t_ns = uint64_t(i) * 1'000'000'000ULL;
            kfs[i].end_t_ns = kfs[i].t_ns;
            const double ang = 2.0 * std::numbers::pi * double(i) / double(kN - 1);
            kfs[i].R_WI = Eigen::Matrix3d::Identity();
            kfs[i].p_WI = Eigen::Vector3d(radius_m * (1.0 - std::cos(ang)), radius_m * std::sin(ang), 0.0);
        }
        // Populate dense plaza scans around start (0..6) at true origin.
        for (size_t k = 0; k <= 6; ++k) {
            kfs[k].scan_imu_icp.reserve(plaza_ds.size());
            for (const auto& pw : plaza_ds)
                kfs[k].scan_imu_icp.push_back(kfs[k].R_WI.transpose() * (pw - kfs[k].p_WI));
        }
        // Final KFs (kN-5..kN-1) physically revisit origin, but odometry drifted by (drift_R, drift_t).
        for (size_t k = kN - 5; k < kN; ++k) {
            const Eigen::Vector3d p_true = kfs[k].p_WI;
            kfs[k].p_WI = p_true + drift_t;
            kfs[k].R_WI = drift_R;
            kfs[k].scan_imu_icp.reserve(plaza_ds.size());
            for (const auto& pw : plaza_ds)
                kfs[k].scan_imu_icp.push_back(pw - p_true);
        }
        return kfs;
    };

    const auto long_kfs = buildLoopKfs(160.0); // path length ~= 2*pi*160 ~= 1005 m
    IcpResult icp_long;
    bool had_cand = false;
    const auto long_edge = tryLoopClosure(long_kfs, kN - 1, 20, 20.0, &icp_long, &had_cand, 15.0, 12.0);
    ASSERT_TRUE(had_cand);
    ASSERT_TRUE(long_edge.has_value()) << "BEV coarse-to-fine must close 6 m / 4 deg grand loop";
    EXPECT_TRUE(icp_long.accepted);
    EXPECT_LE(long_edge->from, 6u);
    EXPECT_EQ(long_edge->to, kN - 1);
    const Eigen::Vector3d est_p = long_kfs[long_edge->from].R_WI * long_edge->t_from_to + long_kfs[long_edge->from].p_WI;
    const Eigen::Matrix3d est_R = long_kfs[long_edge->from].R_WI * long_edge->R_from_to;
    EXPECT_LT(est_p.norm(), 0.08);
    EXPECT_LT(engine::logSO3(est_R).norm(), 0.015);

    // 2. Short-span trajectory (~45 m path length) with the same 6 m shift MUST be rejected by path gate.
    const auto short_kfs = buildLoopKfs(7.0); // path length ~= 44 m -> gate ~= 1.33 m
    IcpResult icp_short;
    const auto short_edge = tryLoopClosure(short_kfs, kN - 1, 20, 20.0, &icp_short, nullptr, 15.0, 12.0);
    EXPECT_FALSE(short_edge.has_value()) << "Short-span path gate must reject 6 m shift";

    // 3. Stationary submap grand return: both 6 m drift AND < 1 m drift (d_odom < 2.0) must register!
    auto makeStationaryPair = [&](const std::vector<LidarKeyframe>& kfs_in) {
        StationarySubmapBuilder b;
        const Eigen::Vector3d calm_up(0.0, 0.0, 9.80665 * 10.0);
        for (int i = 0; i < 20; ++i) {
            b.feedScan(kfs_in.front().t_ns + uint64_t(i) * 100'000'000ULL, plaza,
                       kfs_in.front().R_WI, kfs_in.front().p_WI, static_cast<uint32_t>(i + 1),
                       10, calm_up, kfs_in.front());
        }
        b.feedScan(kfs_in[1].t_ns, plaza, kfs_in[1].R_WI, kfs_in[1].p_WI, 0, 0, Eigen::Vector3d::Zero(), kfs_in[1]);
        for (int i = 0; i < 20; ++i) {
            b.feedScan(kfs_in.back().t_ns + uint64_t(i) * 100'000'000ULL, plaza,
                       kfs_in.back().R_WI, kfs_in.back().p_WI, static_cast<uint32_t>(i + 1),
                       10, calm_up, kfs_in.back());
        }
        b.flush();
        return b.submaps();
    };
    const auto sm_far = makeStationaryPair(long_kfs);
    ASSERT_EQ(sm_far.size(), 2u);
    const auto stat_far = registerStationarySubmaps(long_kfs, sm_far);
    ASSERT_EQ(stat_far.size(), 1u) << "Stationary submap BEV must close 6 m grand revisit";
    EXPECT_LT(stat_far.front().t_from_to.norm(), 0.08);
    EXPECT_LT(engine::logSO3(stat_far.front().R_from_to).norm(), 0.015);

    auto close_return_kfs = long_kfs;
    close_return_kfs.back().p_WI = Eigen::Vector3d(0.35, -0.25, 0.10);
    close_return_kfs.back().R_WI = Eigen::Matrix3d::Identity();
    const auto sm_close = makeStationaryPair(close_return_kfs);
    ASSERT_EQ(sm_close.size(), 2u);
    const auto stat_close = registerStationarySubmaps(close_return_kfs, sm_close);
    ASSERT_EQ(stat_close.size(), 1u) << "Grand return with d_odom < 2.0 m must never be skipped";
    EXPECT_LT(stat_close.front().t_from_to.norm(), 0.06);
}

TEST(LoopClosureAndGravityTest, YawOnlyGaugeUnbendsTiltedKeyframeZeroWhilePreservingYawAndOrigin) {
    // 60-KF straight 120 m trajectory whose initial pose R[0] is tilted by 2.5 deg in pitch/roll
    // (creating a 5.2 m Z ramp), with true calm gravity observations on all keyframes and NO RTK.
    constexpr size_t kN = 60;
    const double init_yaw = 37.0 * std::numbers::pi / 180.0;
    const Eigen::Matrix3d R_yaw = engine::expSO3(Eigen::Vector3d(0.0, 0.0, init_yaw));
    const Eigen::Matrix3d R_tilt = engine::expSO3(Eigen::Vector3d(0.025, -0.036, 0.0)); // ~2.5 deg
    const Eigen::Matrix3d R0_tilted = R_tilt * R_yaw;
    const Eigen::Vector3d p0_orig(3.0, -2.0, 1.0);

    std::vector<LidarKeyframe> kfs(kN);
    std::vector<Eigen::Matrix3d> R_opt(kN);
    std::vector<Eigen::Vector3d> p_opt(kN);
    std::vector<Eigen::Vector3d> grav_b(kN);
    std::vector<uint8_t> has_grav(kN, 1u);
    for (size_t i = 0; i < kN; ++i) {
        kfs[i].id = i;
        kfs[i].t_ns = uint64_t(i) * 1'000'000'000ULL;
        kfs[i].R_WI = R0_tilted;
        kfs[i].p_WI = p0_orig + R0_tilted * Eigen::Vector3d(2.0 * double(i), 0.0, 0.0);
        R_opt[i] = kfs[i].R_WI;
        p_opt[i] = kfs[i].p_WI;
        // True body-frame gravity down for the level trajectory (R_true = R_yaw):
        grav_b[i] = R_yaw.transpose() * Eigen::Vector3d(0.0, 0.0, -1.0);
    }
    ASSERT_GT(std::abs(p_opt.back().z() - p_opt.front().z()), 4.0);

    std::vector<PoseGraphEdge> edges;
    for (size_t i = 1; i < kN; ++i)
        edges.push_back(makeOdometryEdge(kfs[i - 1], kfs[i]));

    optimizePoseGraph(R_opt, p_opt, edges, grav_b, &has_grav, nullptr, false);

    // Origin p[0] and world-Z yaw of R[0] remain tightly anchored.
    EXPECT_LT((p_opt[0] - p0_orig).norm(), 1e-4);
    const Eigen::Matrix3d E0 = R_opt[0] * R0_tilted.transpose();
    const double yaw_shift = std::atan2(E0(1, 0) - E0(0, 1), E0(0, 0) + E0(1, 1));
    EXPECT_LT(std::abs(yaw_shift), 1e-3);

    // KF 0 and all subsequent keyframes must unbend to true level Z-up!
    for (size_t i = 0; i < kN; ++i) {
        const Eigen::Vector3d g_err = R_opt[i] * grav_b[i] - Eigen::Vector3d(0.0, 0.0, -1.0);
        EXPECT_LT(g_err.norm(), 0.003) << "KF " << i << " did not unbend to gravity";
    }
    EXPECT_LT(std::abs(p_opt.back().z() - p_opt.front().z()), 0.25);
}

TEST(IeskfGravityAndDegeneracyTest, FrozenAnchorVetoesSlowConstantVelocitySmoothAccelAndSlowTripodPan) {
    // Structured room with floor, side walls, end walls, and staggered alcoves so all 3
    // translational and rotational axes are observable in LiDAR.
    std::vector<Eigen::Vector3d> room;
    for (double x = -5.0; x <= 35.0; x += 0.25)
        for (double y = -6.0; y <= 6.0; y += 0.25)
            room.emplace_back(x, y, -1.5);
    for (double x = -5.0; x <= 35.0; x += 0.25) {
        for (double z = -1.5; z <= 3.0; z += 0.25) {
            room.emplace_back(x, -6.0, z);
            room.emplace_back(x, 6.0, z);
        }
    }
    for (double y = -6.0; y <= 6.0; y += 0.25) {
        for (double z = -1.5; z <= 3.0; z += 0.25) {
            room.emplace_back(-5.0, y, z);
            room.emplace_back(35.0, y, z);
        }
    }
    for (double bx = 4.0; bx <= 30.0; bx += 5.0) {
        for (double y = 2.0; y <= 6.0; y += 0.20)
            for (double z = -1.5; z <= 3.0; z += 0.20)
                room.emplace_back(bx, y, z);
        for (double y = -6.0; y <= -2.0; y += 0.20)
            for (double z = -1.5; z <= 3.0; z += 0.20)
                room.emplace_back(bx + 2.5, y, z);
    }
    VoxelSurfelMap map(0.40, 20, 0.08, 120'000);
    map.insert(room);
    map.finalizePlanes();

    LioParams params;
    auto initClean = [&](NavState& nav_out, uint64_t& last_end_out) {
        const uint64_t t0 = 10'000'000'000ULL;
        std::vector<Ros1ImuSample> init_samples;
        for (int i = 0; i < 80; ++i) {
            Ros1ImuSample s;
            s.timestamp_ns = t0 + uint64_t(i) * 5'000'000ULL;
            s.accel = {0.0, 0.0, params.gravity_mag};
            s.gyro = {0.0, 0.0, 0.0};
            init_samples.push_back(s);
        }
        const auto init = initImuFromStatic(init_samples, params, nav_out, false);
        EXPECT_TRUE(init.initialized);
        EXPECT_TRUE(init.static_verified);
        last_end_out = t0 + 400'000'000ULL;
        return init.accel_scale;
    };

    // 1. Smooth slow constant velocity (0.35 m/s and 0.18 m/s) with zero IMU vibration must NEVER trigger ZUPT.
    for (const double v_true : {0.35, 0.18}) {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        nav.v = Eigen::Vector3d(v_true, 0.0, 0.0);
        nav.p.setZero();
        nav.R.setIdentity();
        std::deque<Ros1ImuSample> imu_q;
        uint32_t zupt_triggers = 0;
        for (int s_idx = 0; s_idx < 40; ++s_idx) {
            const uint64_t scan_start = last_end;
            const double t_s = double(s_idx) * 0.1;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, 0.0};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); ++i) {
                const double dt_pt = (double(i) / double(room.size())) * 0.095;
                const Eigen::Vector3d lp = room[i] - Eigen::Vector3d(v_true * (t_s + dt_pt), 0.0, 0.0);
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
            if (nav.static_imu_streak >= 3u)
                ++zupt_triggers;
        }
        EXPECT_EQ(zupt_triggers, 0u) << "Slow CV (" << v_true << " m/s) must not latch ZUPT";
        EXPECT_NEAR(nav.p.x(), v_true * 4.0, 0.15);
        EXPECT_GT(nav.v.x(), 0.70 * v_true);
    }

    // 2. Smooth 0.5 m/s^2 acceleration from rest after a locked dwell must exit ZUPT cleanly without re-latching.
    {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        std::deque<Ros1ImuSample> imu_q;
        for (int s_idx = 0; s_idx < 25; ++s_idx) {
            const uint64_t scan_start = last_end;
            const bool accel_phase = (s_idx >= 5);
            const double t_a0 = accel_phase ? double(s_idx - 5) * 0.1 : 0.0;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {accel_phase ? 0.5 : 0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, 0.0};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); ++i) {
                const double dt_pt = (double(i) / double(room.size())) * 0.095;
                const double ta = accel_phase ? (t_a0 + dt_pt) : 0.0;
                const Eigen::Vector3d lp = room[i] - Eigen::Vector3d(0.25 * ta * ta, 0.0, 0.0);
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
        }
        EXPECT_NEAR(nav.p.x(), 1.0, 0.15);
        EXPECT_GT(nav.v.x(), 0.85);
        EXPECT_EQ(nav.static_imu_streak, 0u);
    }

    // 3. Slow 0.025 rad/s tripod pan (below raw 0.035 rad/s IMU gate) must not absorb true rotation into bg.
    {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        nav.P.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (3e-3 * 3e-3);
        std::deque<Ros1ImuSample> imu_q;
        constexpr double kWz = 0.025;
        for (int s_idx = 0; s_idx < 80; ++s_idx) {
            const uint64_t scan_start = last_end;
            const double t_s = double(s_idx) * 0.1;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, kWz};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); i += 2) {
                const double dt_pt = (double(i) / double(room.size())) * 0.095;
                const Eigen::Matrix3d R_true = engine::expSO3(Eigen::Vector3d(0.0, 0.0, kWz * (t_s + dt_pt)));
                const Eigen::Vector3d lp = R_true.transpose() * room[i];
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
        }
        EXPECT_LT(std::abs(nav.bg.z()), 0.001) << "Slow tripod pan must not corrupt gyro bias even over 8 s";
    }

    // 4. Physically stationary sensor with an injected 0.80 m/s velocity slip must recover ZUPT in <= 6 scans
    //    (including exempting zupt_active from the 0.30 m/s per-scan dv clamp).
    {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        nav.v = Eigen::Vector3d(0.80, 0.0, 0.0);
        std::deque<Ros1ImuSample> imu_q;
        for (int s_idx = 0; s_idx < 8; ++s_idx) {
            const uint64_t scan_start = last_end;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, 0.0};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); i += 2) {
                const Eigen::Vector3d& lp = room[i];
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>((i * 95'000'000ULL) / room.size()),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
        }
        EXPECT_GE(nav.static_imu_streak, 3u);
        EXPECT_LT(nav.v.norm(), 0.08);
    }

    // 5. Featureless infinite corridor at 1.0 m/s (floor + parallel walls only, zero X observability)
    //    must NEVER falsely declare proven_still_recovery.
    {
        std::vector<Eigen::Vector3d> tube;
        for (double x = -10.0; x <= 40.0; x += 0.25) {
            for (double y = -3.0; y <= 3.0; y += 0.25) {
                tube.emplace_back(x, y, -1.5);
                tube.emplace_back(x, y, 2.5);
            }
            for (double z = -1.5; z <= 2.5; z += 0.25) {
                tube.emplace_back(x, -3.0, z);
                tube.emplace_back(x, 3.0, z);
            }
        }
        VoxelSurfelMap tube_map(0.40, 20, 0.08, 120'000);
        tube_map.insert(tube);
        tube_map.finalizePlanes();

        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        nav.v = Eigen::Vector3d(1.0, 0.0, 0.0);
        std::deque<Ros1ImuSample> imu_q;
        for (int s_idx = 0; s_idx < 10; ++s_idx) {
            const uint64_t scan_start = last_end;
            const double t_s = double(s_idx) * 0.1;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, 0.0};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < tube.size(); i += 2) {
                const double dt_pt = (double(i) / double(tube.size())) * 0.095;
                const Eigen::Vector3d lp = tube[i] - Eigen::Vector3d(1.0 * (t_s + dt_pt), 0.0, 0.0);
                if (lp.squaredNorm() > 15.0 * 15.0 || lp.squaredNorm() < 1.2 * 1.2)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, tube_map, nav);
            ASSERT_TRUE(upd.accepted);
            EXPECT_EQ(nav.static_imu_streak, 0u) << "Corridor 1.0 m/s cruise must not falsely trigger ZUPT";
        }
        EXPECT_GT(nav.v.x(), 0.85);
    }

    // 6. Diagonal 45-deg slow constant velocity (0.15 m/s): subspace displacement veto must stay
    //    rotation-invariant and block ZUPT even when each individual axis moves < 12 mm per scan.
    {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        const Eigen::Vector3d v_diag(0.15 * std::sqrt(0.5), 0.15 * std::sqrt(0.5), 0.0);
        nav.v = v_diag;
        std::deque<Ros1ImuSample> imu_q;
        uint32_t zupt_triggers = 0;
        for (int s_idx = 0; s_idx < 30; ++s_idx) {
            const uint64_t scan_start = last_end;
            const double t_s = double(s_idx) * 0.1;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, 0.0};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); i += 2) {
                const double dt_pt = (double(i) / double(room.size())) * 0.095;
                const Eigen::Vector3d lp = room[i] - v_diag * (t_s + dt_pt);
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
            if (nav.static_imu_streak >= 3u)
                ++zupt_triggers;
        }
        EXPECT_EQ(zupt_triggers, 0u);
        EXPECT_NEAR(nav.p.head<2>().norm(), 0.45, 0.06);
    }

    // 7. Smooth 0.5 m/s^2 deceleration followed by genuine stationary dwell must NOT permanently
    //    suppress ZUPT recovery (an unverified decelerating anchor must never poison f_world_rest).
    {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        nav.v = Eigen::Vector3d(0.45, 0.0, 0.0);
        std::deque<Ros1ImuSample> imu_q;
        double x_cur = 0.0;
        double v_cur = 0.45;
        for (int s_idx = 0; s_idx < 25; ++s_idx) {
            const uint64_t scan_start = last_end;
            const bool decel = (s_idx < 9); // 0.9 s at -0.5 m/s^2 brings v from 0.45 -> 0.0
            const double ax = decel ? -0.5 : 0.0;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {ax, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, 0.0};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); i += 2) {
                const double dt_pt = (double(i) / double(room.size())) * 0.095;
                const double xp = x_cur + v_cur * dt_pt + 0.5 * ax * dt_pt * dt_pt;
                const Eigen::Vector3d lp = room[i] - Eigen::Vector3d(xp, 0.0, 0.0);
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
            x_cur += v_cur * 0.1 + 0.5 * ax * 0.01;
            v_cur = std::max(0.0, v_cur + ax * 0.1);
        }
        EXPECT_GE(nav.static_imu_streak, 5u) << "Genuine rest after smooth deceleration must re-lock ZUPT";
        EXPECT_LT(nav.v.norm(), 0.05);
    }

    // 8. 20-second static dwell followed immediately by an 8-second slow tripod pan (0.025 rad/s):
    //    rolling pan-onset reference must prevent ZARU from corrupting bg_z.
    {
        NavState nav;
        uint64_t last_end = 0;
        const double accel_scale = initClean(nav, last_end);
        nav.P.block<3, 3>(9, 9) = Eigen::Matrix3d::Identity() * (3e-3 * 3e-3);
        std::deque<Ros1ImuSample> imu_q;
        constexpr double kPanRate = 0.025;
        for (int s_idx = 0; s_idx < 280; ++s_idx) {
            const uint64_t scan_start = last_end;
            const bool panning = (s_idx >= 200);
            const double t_pan0 = panning ? double(s_idx - 200) * 0.1 : 0.0;
            const double wz = panning ? kPanRate : 0.0;
            for (int k = 1; k <= 20; ++k) {
                Ros1ImuSample im;
                im.timestamp_ns = scan_start + uint64_t(k) * 5'000'000ULL;
                im.accel = {0.0, 0.0, params.gravity_mag};
                im.gyro = {0.0, 0.0, wz};
                imu_q.push_back(im);
            }
            LivoxLidarScan scan;
            scan.timebase_ns = scan_start;
            for (size_t i = 0; i < room.size(); i += 3) {
                const double dt_pt = (double(i) / double(room.size())) * 0.095;
                const double yaw = panning ? (kPanRate * (t_pan0 + dt_pt)) : 0.0;
                const Eigen::Matrix3d R_true = engine::expSO3(Eigen::Vector3d(0.0, 0.0, yaw));
                const Eigen::Vector3d lp = R_true.transpose() * room[i];
                if (lp.squaredNorm() > 25.0 * 25.0 || lp.squaredNorm() < 1.5 * 1.5)
                    continue;
                scan.points.push_back({static_cast<uint32_t>(dt_pt * 1e9),
                                       float(lp.x()), float(lp.y()), float(lp.z()), 80u, 0u, 0u});
            }
            const auto upd = propagateDeskewAndUpdateIeskf(
                scan, imu_q, last_end, accel_scale,
                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), params, map, nav);
            ASSERT_TRUE(upd.accepted);
        }
        EXPECT_LT(std::abs(nav.bg.z()), 0.002)
            << "Slow tripod pan after 20 s static dwell must not corrupt bg_z via ZARU";
    }
}

TEST(LoopClosureAndGravityTest, MultiFloorSlabClearanceAndMicroSplitFlush) {
    // 1. Multi-floor identical floor plans separated by dz = 3.5 m must NEVER falsely snap
    //    either at moderate path length (L = 800 m, horizontal Z budget) or at very long path
    //    length (L = 2000 m) when an indoor flat overhead ceiling slab (H_c = 3.0 m) is present.
    auto runMultiFloor = [](const double radius_m, const bool with_ceiling) {
        std::vector<Eigen::Vector3d> floor_plan;
        for (double x = -12.0; x <= 12.0; x += 0.18) {
            for (double y = -12.0; y <= 12.0; y += 0.18) {
                floor_plan.emplace_back(x, y, -1.5);
                if (with_ceiling)
                    floor_plan.emplace_back(x, y, 1.5);
            }
        }
        auto addWallBox = [&](double x0, double x1, double y0, double y1, double z0, double z1, double step) {
            for (double z = z0; z <= z1; z += step) {
                for (double x = x0; x <= x1; x += step) {
                    floor_plan.emplace_back(x, y0, z);
                    floor_plan.emplace_back(x, y1, z);
                }
                for (double y = y0; y <= y1; y += step) {
                    floor_plan.emplace_back(x0, y, z);
                    floor_plan.emplace_back(x1, y, z);
                }
            }
        };
        addWallBox(6.0, 12.0, -8.0, 5.0, -1.5, 1.4, 0.15);
        addWallBox(-11.0, -3.0, 6.0, 11.0, -1.5, 1.4, 0.15);
        addWallBox(-9.0, -6.5, -9.5, -7.0, -1.5, 1.4, 0.15);
        const auto plan_ds = voxelDownsample(floor_plan, 0.12);

        constexpr size_t kN = 86;
        std::vector<LidarKeyframe> kfs(kN);
        for (size_t i = 0; i < kN; ++i) {
            kfs[i].id = i;
            kfs[i].t_ns = uint64_t(i) * 1'000'000'000ULL;
            kfs[i].end_t_ns = kfs[i].t_ns;
            const double ang = 2.0 * std::numbers::pi * double(i) / double(kN - 1);
            kfs[i].R_WI = Eigen::Matrix3d::Identity();
            kfs[i].p_WI = Eigen::Vector3d(radius_m * (1.0 - std::cos(ang)),
                                          radius_m * std::sin(ang),
                                          3.5 * double(i) / double(kN - 1));
        }
        for (size_t k = 0; k <= 6; ++k)
            for (const auto& pw : plan_ds)
                kfs[k].scan_imu_icp.push_back(pw - kfs[k].p_WI);
        for (size_t k = kN - 5; k < kN; ++k)
            for (const auto& pw : plan_ds)
                kfs[k].scan_imu_icp.push_back((pw + Eigen::Vector3d(0.0, 0.0, 3.5)) - kfs[k].p_WI);

        bool had_cand = false;
        const auto edge = tryLoopClosure(kfs, kN - 1, 20, 20.0, nullptr, &had_cand, 15.0, 12.0);
        EXPECT_TRUE(had_cand);
        EXPECT_FALSE(edge.has_value());
    };
    runMultiFloor(128.0, false); // L ~= 800 m: rejected by horizontal Z gate
    runMultiFloor(320.0, true);  // L ~= 2000 m with 3.0 m ceiling slab: rejected by overhead slab clearance veto

    // 2. StationarySubmapBuilder::flush() must extend end_t_ns across micro-splits within 10 s,
    //    while preserving a separate submap on a genuine return > 10 s later.
    std::vector<Eigen::Vector3d> dense_scan;
    for (double x = -4.0; x <= 4.0; x += 0.20)
        for (double y = -4.0; y <= 4.0; y += 0.20)
            dense_scan.emplace_back(x, y, -1.0);
    LidarKeyframe kf0;
    kf0.id = 0;
    kf0.R_WI = Eigen::Matrix3d::Identity();
    kf0.p_WI = Eigen::Vector3d::Zero();
    StationarySubmapBuilder builder;
    const Eigen::Vector3d calm_up(0.0, 0.0, 98.0);
    // Dwell A: 24 scans (t = 0..2.3 s)
    for (int i = 0; i < 24; ++i)
        builder.feedScan(uint64_t(i) * 100'000'000ULL, dense_scan, kf0.R_WI, kf0.p_WI, uint32_t(i + 6), 10, calm_up, kf0);
    builder.flush();
    ASSERT_EQ(builder.submaps().size(), 1u);
    const uint64_t end_a = builder.submaps().front().end_t_ns;
    // Micro-split B (smaller, 14 scans) 6 s later (t = 8.0..9.3 s): must merge and extend end_t_ns!
    for (int i = 0; i < 14; ++i)
        builder.feedScan(8'000'000'000ULL + uint64_t(i) * 100'000'000ULL, dense_scan, kf0.R_WI, kf0.p_WI, uint32_t(i + 6), 10, calm_up, kf0);
    builder.flush();
    ASSERT_EQ(builder.submaps().size(), 1u);
    EXPECT_GT(builder.submaps().front().end_t_ns, end_a);
    EXPECT_EQ(builder.submaps().front().end_t_ns, 9'300'000'000ULL);
    // Genuine revisit C 30 s later (t = 40.0..41.9 s): must create a 2nd distinct submap!
    for (int i = 0; i < 20; ++i)
        builder.feedScan(40'000'000'000ULL + uint64_t(i) * 100'000'000ULL, dense_scan, kf0.R_WI, kf0.p_WI, uint32_t(i + 6), 10, calm_up, kf0);
    builder.flush();
    EXPECT_EQ(builder.submaps().size(), 2u);
}

namespace {
    struct SyntheticRosbagMsg {
        uint32_t conn_id = 0;
        uint64_t log_time_ns = 0;
        std::vector<uint8_t> data;
    };

    struct SyntheticRosbagConn {
        uint32_t id = 0;
        std::string topic;
        std::string type;
    };

    std::vector<uint8_t> makeRosbagHeaderField(const std::string& key, const std::vector<uint8_t>& val) {
        std::vector<uint8_t> out;
        const uint32_t flen = static_cast<uint32_t>(key.size() + 1 + val.size());
        appendLe<uint32_t>(out, flen);
        out.insert(out.end(), key.begin(), key.end());
        out.push_back('=');
        out.insert(out.end(), val.begin(), val.end());
        return out;
    }

    std::vector<uint8_t> makeRosbagHeaderFieldU8(const std::string& k, const uint8_t v) {
        return makeRosbagHeaderField(k, {v});
    }
    std::vector<uint8_t> makeRosbagHeaderFieldU32(const std::string& k, const uint32_t v) {
        std::vector<uint8_t> b(4);
        std::memcpy(b.data(), &v, 4);
        return makeRosbagHeaderField(k, b);
    }
    std::vector<uint8_t> makeRosbagHeaderFieldU64(const std::string& k, const uint64_t v) {
        std::vector<uint8_t> b(8);
        std::memcpy(b.data(), &v, 8);
        return makeRosbagHeaderField(k, b);
    }
    std::vector<uint8_t> makeRosbagHeaderFieldTime(const std::string& k, const uint64_t ns) {
        std::vector<uint8_t> b(8);
        const uint32_t sec = static_cast<uint32_t>(ns / 1'000'000'000ULL);
        const uint32_t nsec = static_cast<uint32_t>(ns % 1'000'000'000ULL);
        std::memcpy(b.data(), &sec, 4);
        std::memcpy(b.data() + 4, &nsec, 4);
        return makeRosbagHeaderField(k, b);
    }
    std::vector<uint8_t> makeRosbagHeaderFieldStr(const std::string& k, const std::string& s) {
        return makeRosbagHeaderField(k, std::vector<uint8_t>(s.begin(), s.end()));
    }

    void appendRosbagRecord(std::vector<uint8_t>& dst, const std::vector<uint8_t>& hdr, const std::vector<uint8_t>& data) {
        appendLe<uint32_t>(dst, static_cast<uint32_t>(hdr.size()));
        dst.insert(dst.end(), hdr.begin(), hdr.end());
        appendLe<uint32_t>(dst, static_cast<uint32_t>(data.size()));
        dst.insert(dst.end(), data.begin(), data.end());
    }

    void writeSyntheticRos1Bag(
        const std::filesystem::path& path,
        const std::vector<SyntheticRosbagConn>& conns,
        const std::vector<std::vector<SyntheticRosbagMsg>>& chunks) {
        std::vector<uint8_t> out;
        const std::string magic = "#ROSBAG V2.0\n";
        out.insert(out.end(), magic.begin(), magic.end());

        // Reserve fixed-size bag header record (updated once index_pos is known).
        const size_t bag_hdr_pos = out.size();
        auto makeBagHeader = [&](const uint64_t index_pos) {
            std::vector<uint8_t> h;
            auto add = [&](const std::vector<uint8_t>& f) { h.insert(h.end(), f.begin(), f.end()); };
            add(makeRosbagHeaderFieldU8("op", 0x03));
            add(makeRosbagHeaderFieldU64("index_pos", index_pos));
            add(makeRosbagHeaderFieldU32("conn_count", static_cast<uint32_t>(conns.size())));
            add(makeRosbagHeaderFieldU32("chunk_count", static_cast<uint32_t>(chunks.size())));
            return h;
        };
        const auto placeholder_hdr = makeBagHeader(0);
        appendRosbagRecord(out, placeholder_hdr, {});

        struct BuiltChunkInfo {
            uint64_t chunk_pos = 0;
            uint64_t start_ns = 0;
            uint64_t end_ns = 0;
            std::map<uint32_t, std::vector<std::pair<uint64_t, uint32_t>>> per_conn_index;
        };
        std::vector<BuiltChunkInfo> built_chunks;
        built_chunks.reserve(chunks.size());

        for (const auto& cmsgs : chunks) {
            BuiltChunkInfo bi;
            bi.chunk_pos = out.size();
            bi.start_ns = std::numeric_limits<uint64_t>::max();
            bi.end_ns = 0;

            std::vector<uint8_t> inner;
            for (const auto& m : cmsgs) {
                const uint32_t off = static_cast<uint32_t>(inner.size());
                bi.start_ns = std::min(bi.start_ns, m.log_time_ns);
                bi.end_ns = std::max(bi.end_ns, m.log_time_ns);
                bi.per_conn_index[m.conn_id].emplace_back(m.log_time_ns, off);

                std::vector<uint8_t> mh;
                auto add = [&](const std::vector<uint8_t>& f) { mh.insert(mh.end(), f.begin(), f.end()); };
                add(makeRosbagHeaderFieldU8("op", 0x02));
                add(makeRosbagHeaderFieldU32("conn", m.conn_id));
                add(makeRosbagHeaderFieldTime("time", m.log_time_ns));
                appendRosbagRecord(inner, mh, m.data);
            }
            if (bi.start_ns == std::numeric_limits<uint64_t>::max())
                bi.start_ns = 0;

            std::vector<uint8_t> ch;
            auto addc = [&](const std::vector<uint8_t>& f) { ch.insert(ch.end(), f.begin(), f.end()); };
            addc(makeRosbagHeaderFieldU8("op", 0x05));
            addc(makeRosbagHeaderFieldStr("compression", "none"));
            addc(makeRosbagHeaderFieldU32("size", static_cast<uint32_t>(inner.size())));
            appendRosbagRecord(out, ch, inner);

            // Emit op=0x04 IndexData records right after chunk for O(index) random access.
            for (const auto& [cid, entries] : bi.per_conn_index) {
                std::vector<uint8_t> ih;
                auto addi = [&](const std::vector<uint8_t>& f) { ih.insert(ih.end(), f.begin(), f.end()); };
                addi(makeRosbagHeaderFieldU8("op", 0x04));
                addi(makeRosbagHeaderFieldU32("ver", 1));
                addi(makeRosbagHeaderFieldU32("conn", cid));
                addi(makeRosbagHeaderFieldU32("count", static_cast<uint32_t>(entries.size())));
                std::vector<uint8_t> ibuf;
                for (const auto& [ts, off] : entries) {
                    appendLe<uint32_t>(ibuf, static_cast<uint32_t>(ts / 1'000'000'000ULL));
                    appendLe<uint32_t>(ibuf, static_cast<uint32_t>(ts % 1'000'000'000ULL));
                    appendLe<uint32_t>(ibuf, off);
                }
                appendRosbagRecord(out, ih, ibuf);
            }
            built_chunks.push_back(std::move(bi));
        }

        const uint64_t index_pos = out.size();
        // Patch bag header with real index_pos.
        const auto final_hdr = makeBagHeader(index_pos);
        ASSERT_EQ(final_hdr.size(), placeholder_hdr.size());
        std::memcpy(out.data() + bag_hdr_pos + 4, final_hdr.data(), final_hdr.size());

        // Write Connection records.
        for (const auto& c : conns) {
            std::vector<uint8_t> ch;
            auto addc = [&](const std::vector<uint8_t>& f) { ch.insert(ch.end(), f.begin(), f.end()); };
            addc(makeRosbagHeaderFieldU8("op", 0x07));
            addc(makeRosbagHeaderFieldU32("conn", c.id));
            addc(makeRosbagHeaderFieldStr("topic", c.topic));
            std::vector<uint8_t> cdata;
            auto addd = [&](const std::vector<uint8_t>& f) { cdata.insert(cdata.end(), f.begin(), f.end()); };
            addd(makeRosbagHeaderFieldStr("topic", c.topic));
            addd(makeRosbagHeaderFieldStr("type", c.type));
            addd(makeRosbagHeaderFieldStr("md5sum", "00000000000000000000000000000000"));
            appendRosbagRecord(out, ch, cdata);
        }
        // Write ChunkInfo records.
        for (const auto& bi : built_chunks) {
            std::vector<uint8_t> cih;
            auto addci = [&](const std::vector<uint8_t>& f) { cih.insert(cih.end(), f.begin(), f.end()); };
            addci(makeRosbagHeaderFieldU8("op", 0x06));
            addci(makeRosbagHeaderFieldU32("ver", 1));
            addci(makeRosbagHeaderFieldU64("chunk_pos", bi.chunk_pos));
            addci(makeRosbagHeaderFieldTime("start_time", bi.start_ns));
            addci(makeRosbagHeaderFieldTime("end_time", bi.end_ns));
            addci(makeRosbagHeaderFieldU32("count", static_cast<uint32_t>(bi.per_conn_index.size())));
            std::vector<uint8_t> cibuf;
            for (const auto& [cid, entries] : bi.per_conn_index) {
                appendLe<uint32_t>(cibuf, cid);
                appendLe<uint32_t>(cibuf, static_cast<uint32_t>(entries.size()));
            }
            appendRosbagRecord(out, cih, cibuf);
        }

        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    }

    void appendShareSignatureTrailer(const std::filesystem::path& path) {
        std::ofstream f(path, std::ios::binary | std::ios::app);
        f << "\n===SCXOS_BAG_SIGNATURE_V2===\n"
          << R"({"device_sn":"EC1TEST001","version":"2.0"})"
          << "\n===SCXOS_BAG_SIGNATURE_V2===\n";
    }

    std::vector<uint8_t> encodeRos1HeaderPayload(const uint32_t seq, const uint64_t stamp_ns,
                                                 const std::string& frame_id) {
        std::vector<uint8_t> b;
        appendLe<uint32_t>(b, seq);
        appendLe<uint32_t>(b, static_cast<uint32_t>(stamp_ns / 1'000'000'000ULL));
        appendLe<uint32_t>(b, static_cast<uint32_t>(stamp_ns % 1'000'000'000ULL));
        appendStr(b, frame_id);
        return b;
    }

    std::vector<uint8_t> encodeShareSyncMsg(const uint64_t sync_ns, const uint64_t pps_ns) {
        auto b = encodeRos1HeaderPayload(1, pps_ns, "sync");
        appendLe<uint16_t>(b, 1);
        appendLe<uint16_t>(b, 2);
        appendLe<uint32_t>(b, static_cast<uint32_t>(sync_ns / 1'000'000'000ULL));
        appendLe<uint32_t>(b, static_cast<uint32_t>(sync_ns % 1'000'000'000ULL));
        appendStr(b, "sync");
        appendLe<uint32_t>(b, 0);
        appendLe<uint32_t>(b, 0);
        appendStr(b, "");
        appendLe<uint32_t>(b, static_cast<uint32_t>(pps_ns / 1'000'000'000ULL));
        appendLe<uint32_t>(b, static_cast<uint32_t>(pps_ns % 1'000'000'000ULL));
        appendStr(b, "pps");
        return b;
    }

    std::vector<uint8_t> encodeShareLidarBaseInfo(const uint64_t stamp_ns, const int16_t core_temp_raw,
                                                  const int16_t time_sync_type) {
        auto b = encodeRos1HeaderPayload(1, stamp_ns, "livox");
        appendLe<int16_t>(b, 1);              // cur_work_state
        appendLe<int16_t>(b, core_temp_raw);  // core_temp (0.01 C)
        appendLe<int64_t>(b, 0);              // last_sync_time
        appendLe<int64_t>(b, 0);              // local_time_now
        appendLe<int64_t>(b, -7950);          // time_offset
        appendLe<int16_t>(b, time_sync_type); // 2 = GPS/PPS
        appendLe<uint16_t>(b, 0);             // lidar_diag_status
        for (int i = 0; i < 8; ++i)
            appendLe<uint32_t>(b, 0);
        return b;
    }

    std::vector<uint8_t> encodeRos1CompressedImagePayload(const uint64_t stamp_ns,
                                                          const std::vector<uint8_t>& jpeg_bytes) {
        auto b = encodeRos1HeaderPayload(1, stamp_ns, "cam");
        appendStr(b, "jpeg");
        appendLe<uint32_t>(b, static_cast<uint32_t>(jpeg_bytes.size()));
        b.insert(b.end(), jpeg_bytes.begin(), jpeg_bytes.end());
        return b;
    }
} // namespace

TEST(SlamLidarTest, ShareC1PolyFisheyeFitDomainAndRectangularColorization) {
    // Exact factory POLYFISHEYE parameters from SHARE C1 StAndrews calibration.yaml.
    const std::array<double, 6> k_left = {
        -1.4030199487616990e-02, 3.1807189284775481e-02, -9.2075770146589825e-02,
        8.1478001158531363e-02, -3.8017135085772265e-02, 5.4661279251991789e-03};
    const std::array<double, 6> k_right = {
        6.2427827414271919e-03, -4.7126249167536625e-02, 6.1470911547403924e-02,
        -7.4913589091253119e-02, 4.2342678679588838e-02, -1.0884105069880306e-02};

    TersusCameraCalibration left, right;
    ASSERT_TRUE(fitPolyFisheyeToOpenCvFisheye(
        k_left, 636.96450423255123, -0.017671144159044461, 636.96801724603415,
        961.49358628954531, 594.51938204973385, 1920, 1200, 120.0, left));
    ASSERT_TRUE(fitPolyFisheyeToOpenCvFisheye(
        k_right, 638.13494931286232, -0.00030204732851442742, 638.12328651852988,
        971.17679545559406, 594.10582562826505, 1920, 1200, 120.0, right));

    for (const auto& cam : {left, right}) {
        EXPECT_TRUE(cam.cropped_rectangular_fisheye);
        EXPECT_LT(cam.poly_fit_rms_px, 0.03);
        EXPECT_LT(cam.poly_fit_max_px, 0.06);
        EXPECT_GT(cam.circle_radius_fraction, 0.78);
        EXPECT_GT(cam.validCircleRadiusPx(), 940.0);
        EXPECT_GT(cam.theta_max, 1.75);
        // Domain helper used by Visual-LiDAR BA MUST NOT crush 1920x1200 to 0.97 rad!
        EXPECT_GT(cam.computeDomainThetaMax(cam.k, std::min(cam.fx, cam.fy)), 1.75);
    }

    // Rectangular colorization MUST sample pixels at wide horizontal offsets (u ~ 1800, r ~ 840 px)
    // that the old Tersus 0.455*min(W,H) = 546 px mask would wrongly reject.
    PreviewImageBuffer img;
    img.width = 480;
    img.height = 300;
    img.rgb.assign(size_t(img.width) * size_t(img.height) * 3, 200);
    img.R_WC = Eigen::Matrix3d::Identity();
    img.C_W = Eigen::Vector3d::Zero();

    std::vector<uint8_t> lowres_mask;
    int mw = 0, mh = 0;
    const auto native_mask = buildNativeFisheyeMask(left, {&img}, lowres_mask, mw, mh);
    ASSERT_EQ(native_mask.shape()[0], 1200u);
    ASSERT_EQ(native_mask.shape()[1], 1920u);
    // Horizontal edge (x=1850, y=600) is inside the lens barrel (r=889 < 969) -> valid!
    EXPECT_EQ(native_mask.ptr<uint8_t>()[600 * 1920 + 1850], 255u);
    // Far dark barrel corner (x=10, y=10) is outside (r=1119 > 969) -> masked!
    EXPECT_EQ(native_mask.ptr<uint8_t>()[10 * 1920 + 10], 0u);

    // Unproject a wide-angle horizontal pixel (1820, 600) and verify sampleColorFromImage accepts it.
    const auto ray = rig::unproject(left.toRigLensCalibration(), Eigen::Vector2d(1820.0, 600.0));
    ASSERT_TRUE(ray.has_value());
    Eigen::Vector3f rgb;
    float weight = 0.0f;
    EXPECT_TRUE(sampleColorFromImage(img, left, (*ray) * 5.0, lowres_mask.data(), mw, mh, rgb, weight));
    EXPECT_GT(weight, 0.0f);
}

TEST(SlamLidarTest, ShareC1ClockMappingPpsInterpolationAndFallback) {
    LidarRigClock clk;
    clk.first_log_ns = 1'792'889'598'000'000'000ULL;
    clk.has_split_clock = true;
    const uint64_t mcu0 = 1'735'725'826'000'000'000ULL;
    const uint64_t off0 = 57'163'771'810'000'000ULL;
    // Simulate 10 ms drift over 400 s
    clk.pps_anchors = {
        {mcu0, mcu0 + off0},
        {mcu0 + 400'000'000'000ULL, mcu0 + 400'000'000'000ULL + off0 + 10'000'000ULL},
    };
    // Midpoint at +200 s should interpolate +5 ms offset cleanly.
    const uint64_t mid_mcu = mcu0 + 200'000'000'000ULL;
    const auto mapped = clk.sensorToHostNs(mid_mcu);
    ASSERT_TRUE(mapped.has_value());
    EXPECT_EQ(*mapped, mid_mcu + off0 + 5'000'000ULL);
    EXPECT_NEAR(clk.sensorSeconds(mid_mcu), 199.815, 1e-6);

    // Fallback when auxiliary info bag is absent.
    LidarRigClock fb;
    fb.first_log_ns = clk.first_log_ns;
    fb.has_split_clock = true;
    fb.setFallbackAnchorIfEmpty(mcu0, clk.first_log_ns + 500'000ULL);
    EXPECT_NEAR(fb.sensorSeconds(mcu0 + 12'500'000'000ULL), 12.5005, 1e-6);
}

TEST(SlamLidarTest, ShareC1ExposureOffsetVisualBaConvergence) {
    // Verify Visual-LiDAR BA preserves individual exposure poses (frame_dR/frame_dp) under stereo skew.
    TersusCameraCalibration cam_l, cam_r;
    cam_l.name = "left";
    cam_l.width = 1920;
    cam_l.height = 1200;
    cam_l.fx = 640.0;
    cam_l.fy = 640.0;
    cam_l.cx = 960.0;
    cam_l.cy = 600.0;
    cam_l.k = {0.0, 0.0, 0.0, 0.0};
    cam_l.theta_max = 1.85;
    cam_l.cropped_rectangular_fisheye = true;
    cam_l.circle_radius_fraction = 0.80;
    cam_l.R_cam_imu = Eigen::Matrix3d::Identity();
    cam_l.t_cam_imu = Eigen::Vector3d(-0.05, 0.0, 0.0);

    cam_r = cam_l;
    cam_r.name = "right";
    cam_r.t_cam_imu = Eigen::Vector3d(0.05, 0.0, 0.0);

    // 12 rig pairs moving forward along +Z with a large 1.5 deg yaw skew between left and right exposures.
    const Eigen::Matrix3d dR_skew_l = Eigen::AngleAxisd(-0.013, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Matrix3d dR_skew_r = Eigen::AngleAxisd(+0.013, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d dp_skew_l(0.0, 0.0, -0.02);
    const Eigen::Vector3d dp_skew_r(0.0, 0.0, +0.02);

    std::vector<CapturedRigPair> pairs(12);
    for (size_t k = 0; k < pairs.size(); ++k) {
        pairs[k].pair_index = k;
        pairs[k].timestamp_ns = uint64_t(k) * 500'000'000ULL;
        pairs[k].R_WI_lidar = Eigen::AngleAxisd(0.05 * double(k), Eigen::Vector3d::UnitY()).toRotationMatrix();
        pairs[k].p_WI_lidar = Eigen::Vector3d(0.2 * std::sin(0.4 * double(k)), 0.0, 0.6 * double(k));
        pairs[k].R_WI = pairs[k].R_WI_lidar;
        pairs[k].p_WI = pairs[k].p_WI_lidar;
        pairs[k].frame_dR = {dR_skew_l, dR_skew_r};
        pairs[k].frame_dp = {dp_skew_l, dp_skew_r};
    }

    // Generate 80 3D points observed cleanly at each lens's exact exposure pose, then perturb initial poses.
    std::vector<VisualTrack> tracks;
    const std::vector<TersusCameraCalibration> cams = {cam_l, cam_r};
    for (int ix = -4; ix <= 4; ++ix) {
        for (int iy = -2; iy <= 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const Eigen::Vector3d X_gt(double(ix) * 1.1 + 0.15, double(iy) * 0.9 - 0.1, 4.0 + double(iz) * 4.5);
                VisualTrack tr;
                tr.X = X_gt + Eigen::Vector3d(0.02, -0.01, 0.02);
                tr.active = true;
                for (size_t k = 0; k < pairs.size(); ++k) {
                    for (size_t l = 0; l < 2; ++l) {
                        Eigen::Matrix3d R_wc;
                        Eigen::Vector3d C_w;
                        computeLensPoseWorld(pairs[k], l, cams[l], R_wc, C_w);
                        const Eigen::Vector3d p_c = R_wc.transpose() * (X_gt - C_w);
                        double u = 0.0, v = 0.0;
                        if (projectFisheyeWithJacobian(cams[l], p_c, u, v, nullptr))
                            tr.obs.push_back({k, l, Eigen::Vector2d(u, v)});
                    }
                }
                if (tr.obs.size() >= 6)
                    tracks.push_back(std::move(tr));
            }
        }
    }
    ASSERT_GE(tracks.size(), 40u);

    // Perturb rig translations slightly (1.5 cm) and confirm BA converges cleanly below 0.1 px.
    for (size_t k = 1; k < pairs.size(); ++k)
        pairs[k].p_WI += Eigen::Vector3d(0.012, -0.008, 0.010);

    const auto stats = optimizeVisualLidarBa(pairs, cams, tracks, {}, nullptr);
    EXPECT_GT(stats.reproj_before_median_px, 0.5);
    EXPECT_LT(stats.reproj_after_median_px, 0.10);
    EXPECT_LT(stats.reproj_after_rmse_px, 0.15);
}

TEST(SlamLidarTest, ShareC1SyntheticCaptureDetectionMetadataCaptureSourceAndEndToEndSlam) {
    ScopedTempDir tmp("share_c1_e2e");
    const auto root = tmp.path / "StAndrews_synth";
    const auto info_dir = root / "info";
    const auto pcd_dir = root / "pointcloud.pcd";
    const auto decoy_dir = root / "Q3U3D180";
    std::filesystem::create_directories(info_dir);
    std::filesystem::create_directories(pcd_dir);
    std::filesystem::create_directories(decoy_dir);

    // Decoy nested MP4 must never hijack SHARE C1 capture discovery.
    {
        std::ofstream decoy(decoy_dir / "stray.mp4", std::ios::binary);
        decoy << "not a real mp4";
    }

    // Write calibration.yaml matching real SHARE C1 OpenCV YAML schema (with CRLF).
    {
        std::ofstream cal(info_dir / "calibration.yaml", std::ios::binary);
        cal << "%YAML:1.0\r\n---\r\n"
               "intrinsic:\r\n"
               "   fisheye_left:\r\n"
               "      model_type: POLYFISHEYE\r\n"
               "      camera_name: left\r\n"
               "      image_width: 1920\r\n"
               "      image_height: 1200\r\n"
               "      projection_parameters:\r\n"
               "         k2: -1.4030199487616990e-02\r\n"
               "         k3: 3.1807189284775481e-02\r\n"
               "         k4: -9.2075770146589825e-02\r\n"
               "         k5: 8.1478001158531363e-02\r\n"
               "         k6: -3.8017135085772265e-02\r\n"
               "         k7: 5.4661279251991789e-03\r\n"
               "         p1: 0.\r\n"
               "         p2: 0.\r\n"
               "         A11: 6.3696450423255123e+02\r\n"
               "         A12: -1.7671144159044461e-02\r\n"
               "         A22: 6.3696801724603415e+02\r\n"
               "         u0: 9.6149358628954531e+02\r\n"
               "         v0: 5.9451938204973385e+02\r\n"
               "         maxIncidentAngle: 120.\r\n"
               "   fisheye_right:\r\n"
               "      model_type: POLYFISHEYE\r\n"
               "      camera_name: right\r\n"
               "      image_width: 1920\r\n"
               "      image_height: 1200\r\n"
               "      projection_parameters:\r\n"
               "         k2: 6.2427827414271919e-03\r\n"
               "         k3: -4.7126249167536625e-02\r\n"
               "         k4: 6.1470911547403924e-02\r\n"
               "         k5: -7.4913589091253119e-02\r\n"
               "         k6: 4.2342678679588838e-02\r\n"
               "         k7: -1.0884105069880306e-02\r\n"
               "         p1: 0.\r\n"
               "         p2: 0.\r\n"
               "         A11: 6.3813494931286232e+02\r\n"
               "         A12: -3.0204732851442742e-04\r\n"
               "         A22: 6.3812328651852988e+02\r\n"
               "         u0: 9.7117679545559406e+02\r\n"
               "         v0: 5.9410582562826505e+02\r\n"
               "         maxIncidentAngle: 120.\r\n"
               "extrinsic:\r\n"
               "   lidar_leftcamera: !!opencv-matrix\r\n"
               "      rows: 4\r\n"
               "      cols: 4\r\n"
               "      dt: d\r\n"
               "      data: [ 0., -1., 0., 0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\r\n"
               "   lidar_rightcamera: !!opencv-matrix\r\n"
               "      rows: 4\r\n"
               "      cols: 4\r\n"
               "      dt: d\r\n"
               "      data: [ 0., -1., 0., -0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\r\n"
               "RTK_offset: [ -0.06, 0., 0.039 ]\r\n"
               "LIDAR_BASE_offset: [ 0.138, 0., -0.242 ]\r\n"
               "LIDAR_IMU_T: [ -0.011, -0.02329, 0.04412 ]\r\n"
               "LIDAR_IMU_R: !!opencv-matrix\r\n"
               "   rows: 3\r\n"
               "   cols: 3\r\n"
               "   dt: d\r\n"
               "   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\r\n"
               "IMU_time_offset: -1.1e-02\r\n";
    }

    // Write project_info.json (matching real SHARE C1 schema where create_time is an integer Unix epoch).
    {
        std::ofstream pj(root / "project_info.json", std::ios::binary);
        pj << R"({"device_model":"SHARE C1","device_sn":"EC1TEST001","lidar_model":"MID-360","project_name":"StAndrewsSynth","create_time":1792889580,"rk_app_ver":"1.2.3","valid_rtk_count":0,"human-readable":{"create_time":"2026-10-25 08:53:00"}})";
    }

    // Write pointcloud.pcd/{0.pcd, 1.pcd}
    for (int f = 0; f < 2; ++f) {
        std::ofstream pcd(pcd_dir / (std::to_string(f) + ".pcd"), std::ios::binary);
        pcd << "VERSION .7\nFIELDS x y z rgba\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
               "WIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA binary\n";
        for (int i = 0; i < 3; ++i) {
            const float xyz[3] = {float(f * 3 + i), 1.0f, 0.5f};
            const uint32_t rgba = 0xFF80A0C0u;
            pcd.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            pcd.write(reinterpret_cast<const char*>(&rgba), sizeof(rgba));
        }
    }

    // Split clocks: 57.16M s offset between 2026 host clock and 2025 MCU sensor clock!
    const uint64_t host_t0 = 1'792'889'598'000'000'000ULL;
    const uint64_t mcu_t0 = 1'735'725'826'000'000'000ULL;
    const uint64_t clock_off = host_t0 - mcu_t0;

    // Write frame_pose.txt on host clock (including negative preroll sample)
    {
        std::ofstream fp(root / "frame_pose.txt", std::ios::binary);
        fp << "# timestamp tx ty tz qx qy qz qw rtk_status\n";
        fp << "1792889595.000000000 0.0 0.0 0.0 0.0 0.0 0.0 1.0 0\n";
        for (int i = 0; i < 20; ++i) {
            const double t = 1792889598.0 + 0.1 * double(i);
            char buf[128];
            std::snprintf(buf, sizeof(buf), "%.9f %.3f 0.0 0.0 0.0 0.0 0.0 1.0 0\n", t, 0.1 * double(i));
            fp << buf;
        }
    }

    // Write info/info_2026-10-25-08-53-17.bag with PPS anchors and Livox base_info.
    const auto info_bag_path = info_dir / "info_2026-10-25-08-53-17.bag";
    {
        const std::vector<SyntheticRosbagConn> info_conns = {
            {0, "/ssync/sync_time", "share_sync/ShareSyncMsg"},
            {1, "/livox/base_info", "app_osd/LidarBaseInfoMsg"},
            {2, "/app_osd/sys_info", "app_osd/AppSysInfoMsg"},
        };
        std::vector<SyntheticRosbagMsg> imsgs;
        for (int s = 0; s <= 4; ++s) {
            const uint64_t dt = uint64_t(s) * 1'000'000'000ULL;
            imsgs.push_back({0, host_t0 + dt, encodeShareSyncMsg(mcu_t0 + dt, host_t0 + dt)});
            imsgs.push_back({1, host_t0 + dt, encodeShareLidarBaseInfo(host_t0 + dt, 5425, 2)});
        }
        imsgs.push_back({2, host_t0, encodeRos1HeaderPayload(1, host_t0, "SHARE C1")});
        writeSyntheticRos1Bag(info_bag_path, info_conns, {imsgs});
    }

    // Create a valid tiny JPEG in memory using core::save_image_u8.
    std::vector<uint8_t> valid_jpeg;
    {
        const auto jpg_tmp = tmp.path / "tiny.jpg";
        auto img = lfs::core::Tensor::full({64, 96, 3}, uint8_t(140), lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        lfs::core::save_image_u8(jpg_tmp, img, 85);
        std::ifstream jin(jpg_tmp, std::ios::binary | std::ios::ate);
        const auto sz = jin.tellg();
        ASSERT_GT(sz, 0);
        valid_jpeg.resize(static_cast<size_t>(sz));
        jin.seekg(0, std::ios::beg);
        jin.read(reinterpret_cast<char*>(valid_jpeg.data()), sz);
    }

    // Build main all_2026-10-25-08-53-17.bag with 2 overlapping chunks and connection ID 0 = IMU.
    const auto main_bag_path = root / "all_2026-10-25-08-53-17.bag";
    {
        const std::vector<SyntheticRosbagConn> conns = {
            {0, "/livox/imu", "sensor_msgs/Imu"},
            {1, "/livox/lidar", "livox_ros_driver2/CustomMsg"},
            {2, "/camera_agent/img_left/compressed", "sensor_msgs/CompressedImage"},
            {3, "/camera_agent/img_right/compressed", "sensor_msgs/CompressedImage"},
        };

        // 2.2 s synthetic stationary box room at 200 Hz IMU (in g units!) + 10 Hz LiDAR + 2 Hz stereo cameras.
        std::vector<SyntheticRosbagMsg> all_msgs;
        for (int i = 0; i <= 440; ++i) {
            const uint64_t dt = uint64_t(i) * 5'000'000ULL;
            // Raw IMU header has +11 ms offset so applying IMU_time_offset (-11 ms) aligns it to mcu_t0 + dt.
            const uint64_t raw_imu_ts = mcu_t0 + dt + 11'000'000ULL;
            std::vector<uint8_t> b = encodeRos1HeaderPayload(uint32_t(i), raw_imu_ts, "livox_frame");
            // orientation (4 doubles) + cov (9 doubles) = 104 bytes
            for (int k = 0; k < 13; ++k)
                appendLe<double>(b, k == 3 ? 1.0 : 0.0);
            // angular velocity (3 doubles) + cov (9 doubles)
            for (int k = 0; k < 12; ++k)
                appendLe<double>(b, 0.0);
            // linear accel in g units: (0, 0, +1.0) + cov (9 doubles)
            appendLe<double>(b, 0.0);
            appendLe<double>(b, 0.0);
            appendLe<double>(b, 1.0);
            for (int k = 0; k < 9; ++k)
                appendLe<double>(b, 0.0);
            all_msgs.push_back({0, mcu_t0 + dt + clock_off + 600'000ULL, std::move(b)});
        }

        // Box room walls + floor for IESKF planar surfels.
        std::vector<Eigen::Vector3f> room_pts;
        for (float u = -3.0f; u <= 3.0f; u += 0.35f) {
            for (float v = -1.5f; v <= 1.5f; v += 0.35f) {
                room_pts.emplace_back(4.0f, u, v);
                room_pts.emplace_back(-4.0f, u, v);
                room_pts.emplace_back(u, 4.0f, v);
                room_pts.emplace_back(u, -4.0f, v);
                room_pts.emplace_back(u, v, -1.5f);
            }
        }
        for (int s = 0; s < 20; ++s) {
            const uint64_t dt = uint64_t(s) * 100'000'000ULL;
            const uint64_t scan_ts = mcu_t0 + dt;
            std::vector<uint8_t> b = encodeRos1HeaderPayload(uint32_t(s), scan_ts, "livox_frame");
            appendLe<uint64_t>(b, scan_ts); // timebase
            appendLe<uint32_t>(b, static_cast<uint32_t>(room_pts.size()));
            appendLe<uint8_t>(b, 0);
            appendLe<uint8_t>(b, 0);
            appendLe<uint8_t>(b, 0);
            appendLe<uint8_t>(b, 0);
            appendLe<uint32_t>(b, static_cast<uint32_t>(room_pts.size())); // vector length
            for (size_t pi = 0; pi < room_pts.size(); ++pi) {
                const uint32_t off_ns = static_cast<uint32_t>((pi * 90'000'000ULL) / std::max<size_t>(1, room_pts.size()));
                appendLe<uint32_t>(b, off_ns);
                appendLe<float>(b, room_pts[pi].x());
                appendLe<float>(b, room_pts[pi].y());
                appendLe<float>(b, room_pts[pi].z());
                appendLe<uint8_t>(b, 128);
                appendLe<uint8_t>(b, 0);
                appendLe<uint8_t>(b, 0);
            }
            all_msgs.push_back({1, scan_ts + 95'000'000ULL + clock_off, std::move(b)});
        }

        // 3 stereo camera pairs (0.8 s, 1.3 s, 1.8 s) with 6.5 ms L-R skew (keeps <4 pairs so GPU PopSIFT is skipped on CPU).
        for (int c = 0; c < 3; ++c) {
            const uint64_t dt_l = 800'000'000ULL + uint64_t(c) * 500'000'000ULL;
            const uint64_t dt_r = dt_l + 6'500'000ULL;
            all_msgs.push_back({2, mcu_t0 + dt_l + clock_off + 50'000'000ULL,
                                encodeRos1CompressedImagePayload(mcu_t0 + dt_l, valid_jpeg)});
            all_msgs.push_back({3, mcu_t0 + dt_r + clock_off + 56'000'000ULL,
                                encodeRos1CompressedImagePayload(mcu_t0 + dt_r, valid_jpeg)});
        }

        std::sort(all_msgs.begin(), all_msgs.end(),
                  [](const SyntheticRosbagMsg& a, const SyntheticRosbagMsg& b) { return a.log_time_ns < b.log_time_ns; });

        // Split into 2 slightly overlapping chunks (chunk 0 takes even indices in overlap zone, chunk 1 odd).
        const size_t mid = all_msgs.size() / 2;
        std::vector<SyntheticRosbagMsg> c0(all_msgs.begin(), all_msgs.begin() + ptrdiff_t(mid - 4));
        std::vector<SyntheticRosbagMsg> c1;
        for (size_t i = mid - 4; i < mid + 4; ++i) {
            if ((i & 1u) == 0u)
                c0.push_back(all_msgs[i]);
            else
                c1.push_back(all_msgs[i]);
        }
        c1.insert(c1.end(), all_msgs.begin() + ptrdiff_t(mid + 4), all_msgs.end());
        writeSyntheticRos1Bag(main_bag_path, conns, {c0, c1});
        // Real SHARE C1 bags append an SCXOS_BAG_SIGNATURE_V2 trailer after the declared ROS1 index records.
        appendShareSignatureTrailer(main_bag_path);
    }

    // 1. Capture detection & precedence (decoy MP4 subfolder ignored; info_*.bag rejected).
    EXPECT_TRUE(isShareC1Capture(root));
    EXPECT_TRUE(isShareC1Capture(main_bag_path));
    EXPECT_TRUE(isLidarRigCapture(root));
    EXPECT_FALSE(isShareC1Capture(info_bag_path));
    EXPECT_FALSE(isTersusMvpS1Capture(root));
    const auto resolved = lfs::core::resolve_slam_capture_path(root);
    ASSERT_TRUE(resolved.has_value());
    EXPECT_EQ(*resolved, root);

    // 2. Load capture & metadata.
    const auto cap = loadLidarRigCapture(root);
    EXPECT_TRUE(cap.isShareC1());
    EXPECT_TRUE(cap.isRos1Bag());
    EXPECT_EQ(cap.imu_time_offset_ns, -11'000'000LL);
    EXPECT_FALSE(cap.has_gnss_lever_arm);
    ASSERT_EQ(cap.cameras.size(), 2u);
    EXPECT_GT(cap.cameras[0].circle_radius_fraction, 0.78);

    const auto meta = readLidarRigMetadata(root, CameraVendor::Auto);
    EXPECT_EQ(meta.report.at("vendor").get<std::string>(), "share_c1");
    EXPECT_EQ(meta.report.at("container_kind").get<std::string>(), "ros1_bag");
    EXPECT_EQ(meta.report.at("input_kind").get<std::string>(), "lidar_rig_mcap");
    EXPECT_EQ(meta.report.at("device_model").get<std::string>(), "SHARE C1");
    EXPECT_TRUE(meta.report.at("has_lidar").get<bool>());
    EXPECT_TRUE(meta.report.at("has_imu").get<bool>());
    EXPECT_FALSE(meta.report.at("has_gnss").get<bool>());
    EXPECT_TRUE(meta.report.at("has_system_info").get<bool>());
    EXPECT_TRUE(meta.report.at("tracking_calibration_ready").get<bool>());
    EXPECT_TRUE(meta.report.at("rig_extrinsics_validated").get<bool>());
    EXPECT_EQ(meta.report.at("clock_source").get<std::string>(), "pps_sync");
    EXPECT_EQ(meta.report.at("active_camera_streams").get<size_t>(), 2u);
    EXPECT_EQ(meta.report.at("pps_anchor_count").get<size_t>(), 5u);
    EXPECT_NEAR(meta.report.at("system_info").at("lidar_temp_min_c").get<double>(), 54.25, 1e-3);

    // 3. CaptureSource random access over ROS 1 bag + multi-PCD preview + clipped odometry.
    const auto src = CaptureSource::open(root);
    ASSERT_NE(src, nullptr);
    EXPECT_EQ(src->kind(), CaptureSourceKind::TersusMcap);
    EXPECT_EQ(src->lensCount(), 2u);
    EXPECT_EQ(src->frameCount(0), 3u);
    EXPECT_EQ(src->frameCount(1), 3u);
    EXPECT_GT(src->lenses()[0].circle_radius_fraction, 0.78);
    EXPECT_EQ(src->readEncoded(0, 0), valid_jpeg);
    EXPECT_EQ(src->readEncoded(1, 2), valid_jpeg);
    EXPECT_TRUE(src->hasPreviewPointCloud());
    const auto [pc_pos, pc_col] = src->loadPreviewPointCloud(1);
    EXPECT_EQ(pc_pos.shape()[0], 6u);
    ASSERT_TRUE(src->odometry().has_value());
    EXPECT_GE(src->odometry()->times_s.front(), 0.0);
    EXPECT_NEAR(src->odometry()->path_length_m, 1.9, 0.05);

    // 4. End-to-end LiDAR-Inertial-Visual SLAM over split-clock ROS 1 bag!
    Options opts;
    opts.video = root;
    opts.realtime = false;
    opts.work_directory = tmp.path / "work";
    Snapshot state;
    std::stop_source stop_src;
    runLidarInertialSession(
        opts, meta, state, stop_src.get_token(), std::chrono::steady_clock::now(),
        [](Snapshot&) {}, [](std::stop_token) {}, nullptr);

    EXPECT_EQ(state.phase, SlamPhase::Finished);
    EXPECT_NE(state.calibration_source.find("SHARE"), std::string::npos);
    EXPECT_NE(state.calibration_source.find("LiDAR"), std::string::npos);
    EXPECT_TRUE(state.rig_telemetry.available);
    EXPECT_NEAR(state.rig_telemetry.lidar_temp_min_c, 54.25, 1e-3);
    EXPECT_FALSE(state.trajectory.empty());
    ASSERT_EQ(state.cameras.size(), 6u);
    // Split clock MUST map exact exposure timestamps (within 2 ms of host-aligned schedule:
    // left = 0.800, 1.300, 1.800 s; right = 0.8065, 1.3065, 1.8065 s; first bag msg is at host_t0 + 0.6 ms).
    for (const auto& cam_s : state.cameras) {
        const double expected_t =
            0.800 + 0.500 * double(cam_s.source_frame_index) + (cam_s.lens_index == 1 ? 0.0065 : 0.0) - 0.0006;
        EXPECT_NEAR(cam_s.timestamp, expected_t, 0.002);
        EXPECT_GT(cam_s.theta_max_rad, 1.75);
        EXPECT_EQ(cam_s.colmap_model_id, 5);
        EXPECT_EQ(cam_s.colmap_params.size(), 8u);
        EXPECT_TRUE(std::filesystem::is_regular_file(cam_s.source_image_path));
    }
    EXPECT_GT(state.depth_point_count, 50u);

    // 5. Missing info_*.bag fallback: remove info bag and verify IMU-median clock aligns exact timestamps within 3 ms!
    std::filesystem::remove(info_bag_path);
    const auto meta_fallback = readLidarRigMetadata(root, CameraVendor::Auto);
    EXPECT_EQ(meta_fallback.report.at("clock_source").get<std::string>(), "imu_fallback");
    Snapshot state_fallback;
    runLidarInertialSession(
        opts, meta_fallback, state_fallback, stop_src.get_token(), std::chrono::steady_clock::now(),
        [](Snapshot&) {}, [](std::stop_token) {}, nullptr);
    EXPECT_EQ(state_fallback.phase, SlamPhase::Finished);
    ASSERT_EQ(state_fallback.cameras.size(), 6u);
    for (const auto& cam_s : state_fallback.cameras) {
        const double expected_t =
            0.800 + 0.500 * double(cam_s.source_frame_index) + (cam_s.lens_index == 1 ? 0.0065 : 0.0);
        EXPECT_NEAR(cam_s.timestamp, expected_t, 0.003);
    }

    // 6. Ambiguous multiple main bags in one directory must be detected as SHARE C1 and rejected explicitly on load.
    const auto second_bag = root / "all_2026-10-25-09-00-00.bag";
    std::filesystem::copy_file(main_bag_path, second_bag);
    EXPECT_TRUE(isShareC1Capture(root));
    EXPECT_THROW((void)loadShareC1Capture(root), std::runtime_error);
}

TEST(SlamLidarTest, ShareC1RealDatasetMetadataAndCaptureSourceSmoke) {
    const char* env_dir = std::getenv("LFS_TEST_SHARE_C1_DIR");
    if (!env_dir || env_dir[0] == '\0')
        GTEST_SKIP() << "Set LFS_TEST_SHARE_C1_DIR to run real SHARE C1 read-only smoke test";
    const std::filesystem::path root(env_dir);
    ASSERT_TRUE(std::filesystem::exists(root));

    EXPECT_TRUE(isShareC1Capture(root));
    EXPECT_TRUE(isLidarRigCapture(root));
    const auto resolved = lfs::core::resolve_slam_capture_path(root);
    ASSERT_TRUE(resolved.has_value());
    EXPECT_EQ(*resolved, root);

    const auto cap = loadLidarRigCapture(root);
    EXPECT_TRUE(cap.isShareC1());
    EXPECT_TRUE(cap.isRos1Bag());
    EXPECT_EQ(cap.imu_time_offset_ns, -11'000'000LL);
    EXPECT_FALSE(cap.has_gnss_lever_arm);
    ASSERT_EQ(cap.cameras.size(), 2u);
    for (const auto& c : cap.cameras) {
        EXPECT_TRUE(c.cropped_rectangular_fisheye);
        EXPECT_LT(c.poly_fit_rms_px, 0.03);
        EXPECT_LT(c.poly_fit_max_px, 0.06);
        EXPECT_GT(c.circle_radius_fraction, 0.78);
    }

    const auto meta = readLidarRigMetadata(root, CameraVendor::Auto);
    EXPECT_EQ(meta.report.at("vendor").get<std::string>(), "share_c1");
    EXPECT_EQ(meta.report.at("container_kind").get<std::string>(), "ros1_bag");
    EXPECT_EQ(meta.report.at("input_kind").get<std::string>(), "lidar_rig_mcap");
    EXPECT_TRUE(meta.report.at("has_lidar").get<bool>());
    EXPECT_TRUE(meta.report.at("has_imu").get<bool>());
    EXPECT_FALSE(meta.report.at("has_gnss").get<bool>());
    EXPECT_TRUE(meta.report.at("has_system_info").get<bool>());
    EXPECT_EQ(meta.report.at("pps_anchor_count").get<size_t>(), 483u);
    EXPECT_EQ(meta.report.at("frame_count").get<uint64_t>(), 956u);

    const auto src = CaptureSource::open(root);
    ASSERT_NE(src, nullptr);
    EXPECT_EQ(src->lensCount(), 2u);
    EXPECT_EQ(src->frameCount(0), 956u);
    EXPECT_EQ(src->frameCount(1), 956u);
    EXPECT_GT(src->lenses()[0].circle_radius_fraction, 0.78);
    const auto jpg0 = src->readEncoded(0, 0);
    ASSERT_GT(jpg0.size(), 4096u);
    EXPECT_EQ(jpg0[0], 0xFFu);
    EXPECT_EQ(jpg0[1], 0xD8u);
    // Verify EXIF marker is preserved untouched in raw JPEG bytes.
    const std::string_view jpg_sv(reinterpret_cast<const char*>(jpg0.data()), std::min<size_t>(jpg0.size(), 4096));
    EXPECT_NE(jpg_sv.find("Exif"), std::string_view::npos);
    EXPECT_TRUE(src->hasPreviewPointCloud());
    const auto [pc_pos, pc_col] = src->loadPreviewPointCloud(10);
    EXPECT_EQ(pc_pos.shape()[0], 253427u);
    EXPECT_EQ(pc_col.shape()[0], 253427u);
    ASSERT_TRUE(src->odometry().has_value());
    EXPECT_GE(src->odometry()->times_s.front(), 0.0);
    EXPECT_GT(src->odometry()->path_length_m, 100.0);
}

TEST(SlamLidarTest, ShareC1ExposureAwareTrackFilterAndLandmarkExport) {
    // Regression test for P0.1: under ±0.013 rad stereo exposure skew (fx=640 -> ~8.32 px midpoint shift,
    // exceeding both the 8 px initial inlier filter and 4 px final landmark threshold), both Stage 5
    // filters MUST project through computeLensPoseWorld() and retain exposure-consistent observations.
    TersusCameraCalibration cam_l;
    cam_l.name = "left";
    cam_l.width = 1920;
    cam_l.height = 1200;
    cam_l.fx = 640.0;
    cam_l.fy = 640.0;
    cam_l.cx = 960.0;
    cam_l.cy = 600.0;
    cam_l.k = {0.0, 0.0, 0.0, 0.0};
    cam_l.theta_max = 1.85;
    cam_l.native_theta_max = 1.90;
    cam_l.cropped_rectangular_fisheye = true;
    cam_l.circle_radius_fraction = 0.80;
    cam_l.R_cam_imu = Eigen::Matrix3d::Identity();
    cam_l.t_cam_imu = Eigen::Vector3d(-0.05, 0.0, 0.0);

    TersusCameraCalibration cam_r = cam_l;
    cam_r.name = "right";
    cam_r.t_cam_imu = Eigen::Vector3d(0.05, 0.0, 0.0);
    const std::vector<TersusCameraCalibration> cams = {cam_l, cam_r};
    const std::array<TersusCameraCalibration, 2> cams_arr = {cam_l, cam_r};

    const Eigen::Matrix3d dR_l = Eigen::AngleAxisd(-0.013, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Matrix3d dR_r = Eigen::AngleAxisd(+0.013, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d dp_l(0.0, 0.0, -0.02);
    const Eigen::Vector3d dp_r(0.0, 0.0, +0.02);

    std::vector<CapturedRigPair> pairs(6);
    for (size_t k = 0; k < pairs.size(); ++k) {
        pairs[k].pair_index = k;
        pairs[k].timestamp_ns = uint64_t(k) * 500'000'000ULL;
        pairs[k].R_WI = Eigen::Matrix3d::Identity();
        pairs[k].p_WI = Eigen::Vector3d(0.6 * double(k), 0.0, 0.0);
        pairs[k].R_WI_lidar = pairs[k].R_WI;
        pairs[k].p_WI_lidar = pairs[k].p_WI;
        pairs[k].frame_dR = {dR_l, dR_r};
        pairs[k].frame_dp = {dp_l, dp_r};
    }

    const Eigen::Vector3d X_mid(1.5, 0.2, 12.0);
    const Eigen::Vector3d X_far(1.5, -0.3, 35.0);
    auto buildTrack = [&](const Eigen::Vector3d& X) {
        VisualTrack tr;
        tr.X = X;
        tr.active = true;
        tr.rgb = {120, 180, 220};
        for (size_t k = 0; k < pairs.size(); ++k) {
            for (size_t l = 0; l < 2; ++l) {
                Eigen::Matrix3d R_wc;
                Eigen::Vector3d C_w;
                computeLensPoseWorld(pairs[k], l, cams[l], R_wc, C_w);
                double u = 0.0, v = 0.0;
                if (projectFisheyeWithJacobian(cams[l], R_wc.transpose() * (X - C_w), u, v, nullptr))
                    tr.obs.push_back({k, l, Eigen::Vector2d(u, v)});
            }
        }
        return tr;
    };

    VisualTrack tr_mid = buildTrack(X_mid);
    VisualTrack tr_far = buildTrack(X_far);
    ASSERT_EQ(tr_mid.obs.size(), 12u);
    ASSERT_EQ(tr_far.obs.size(), 12u);

    // Add one gross outlier observation; exposure filter must keep all 12 inliers and drop only the outlier.
    std::vector<VisualTrackObs> with_outlier = tr_mid.obs;
    with_outlier.push_back({0, 0, tr_mid.obs[0].uv + Eigen::Vector2d(25.0, 0.0)});
    const auto filtered = filterTrackObservationsAtExposure(with_outlier, X_mid, pairs, cams, 8.0);
    EXPECT_EQ(filtered.size(), 12u);

    // Post-BA landmark selection must retain BOTH mid-field (12 m) and far-field (35 m) landmarks.
    std::vector<Eigen::Vector3f> vis_pts;
    std::vector<std::array<uint8_t, 3>> vis_cols;
    collectRefinedVisualLandmarks({tr_mid, tr_far}, pairs, cams_arr, vis_pts, vis_cols);
    ASSERT_EQ(vis_pts.size(), 2u);
    ASSERT_EQ(vis_cols.size(), 2u);
    EXPECT_NEAR(vis_pts[0].z(), 12.0f, 1e-4f);
    EXPECT_NEAR(vis_pts[1].z(), 35.0f, 1e-4f);
}

TEST(SlamLidarTest, ShareC1ClockContractPpsSlopeOverlapAndImuMedianFallback) {
    // 1. Checked integer arithmetic boundary contract (no UB on INT64_MIN, overflow, or underflow).
    uint64_t out_u64 = 0;
    EXPECT_FALSE(checkedAddSignedNs(100ULL, -101LL, out_u64));
    EXPECT_FALSE(checkedAddSignedNs(std::numeric_limits<uint64_t>::max() - 5ULL, 10LL, out_u64));
    EXPECT_FALSE(checkedAddSignedNs(100ULL, std::numeric_limits<int64_t>::min(), out_u64));
    EXPECT_TRUE(checkedAddSignedNs(std::numeric_limits<uint64_t>::max(), std::numeric_limits<int64_t>::min(), out_u64));
    EXPECT_EQ(out_u64, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));

    int64_t out_i64 = 0;
    EXPECT_FALSE(checkedSubNs(std::numeric_limits<uint64_t>::max(), 0ULL, out_i64));
    EXPECT_FALSE(checkedSubNs(0ULL, std::numeric_limits<uint64_t>::max(), out_i64));
    EXPECT_TRUE(checkedSubNs(1000ULL, 1500ULL, out_i64));
    EXPECT_EQ(out_i64, -500LL);

    // 2. hostToSensorNs exact inverse of sensorToHostNs across interpolated PPS segment.
    LidarRigClock clk;
    clk.first_log_ns = 1'792'889'598'000'000'000ULL;
    clk.has_split_clock = true;
    const uint64_t mcu0 = 1'735'725'826'000'000'000ULL;
    const uint64_t off0 = 57'163'771'810'000'000ULL;
    clk.pps_anchors = {
        {mcu0, mcu0 + off0},
        {mcu0 + 100'000'000'000ULL, mcu0 + 100'000'000'000ULL + off0 + 4'000'000ULL},
    };
    const uint64_t q_sensor = mcu0 + 25'000'000'000ULL;
    const auto q_host = clk.sensorToHostNs(q_sensor);
    ASSERT_TRUE(q_host.has_value());
    EXPECT_EQ(*q_host, q_sensor + off0 + 1'000'000ULL);
    const auto inv_sensor = clk.hostToSensorNs(*q_host);
    ASSERT_TRUE(inv_sensor.has_value());
    EXPECT_NEAR(double(int64_t(*inv_sensor) - int64_t(q_sensor)), 0.0, 2.0);

    // 3. Median-of-16 IMU fallback rejects a single 95 ms outlier delay.
    LidarRigClock fb;
    fb.first_log_ns = clk.first_log_ns;
    fb.has_split_clock = true;
    fb.recordFallbackImuSample(mcu0, mcu0 + off0 + 95'000'000ULL); // single outlier
    for (int i = 1; i <= 10; ++i) {
        const uint64_t s_ts = mcu0 + uint64_t(i) * 5'000'000ULL;
        fb.recordFallbackImuSample(s_ts, s_ts + off0 + 600'000ULL);
    }
    const auto fb_host = fb.sensorToHostNs(mcu0 + 1'000'000'000ULL);
    ASSERT_TRUE(fb_host.has_value());
    EXPECT_EQ(*fb_host, mcu0 + 1'000'000'000ULL + off0 + 600'000ULL);

    // 4. PPS host overlap gate rejects unrelated auxiliary bag and slope filter rejects >1% clock jump.
    EXPECT_TRUE(validateSharePpsOverlap(clk.pps_anchors, mcu0 + off0, mcu0 + off0 + 50'000'000'000ULL));
    EXPECT_FALSE(validateSharePpsOverlap(clk.pps_anchors, mcu0 + off0 + 500'000'000'000ULL,
                                         mcu0 + off0 + 600'000'000'000ULL));

    ScopedTempDir tmp("share_c1_pps_slope");
    const auto bad_info = tmp.path / "info_bad_slope.bag";
    const std::vector<SyntheticRosbagConn> conns = {{0, "/ssync/sync_time", "share_sync/ShareSyncMsg"}};
    std::vector<SyntheticRosbagMsg> msgs;
    msgs.push_back({0, mcu0 + off0, encodeShareSyncMsg(mcu0, mcu0 + off0)});
    // 200 ms clock jump over 1 s (> 1% + 50 ms limit -> MUST be rejected!)
    msgs.push_back({0, mcu0 + 1'000'000'000ULL + off0 + 200'000'000ULL,
                    encodeShareSyncMsg(mcu0 + 1'000'000'000ULL, mcu0 + 1'000'000'000ULL + off0 + 200'000'000ULL)});
    // Normal anchor 2 s later (within 10 ppm of first anchor -> accepted!)
    msgs.push_back({0, mcu0 + 2'000'000'000ULL + off0 + 20'000ULL,
                    encodeShareSyncMsg(mcu0 + 2'000'000'000ULL, mcu0 + 2'000'000'000ULL + off0 + 20'000ULL)});
    writeSyntheticRos1Bag(bad_info, conns, {msgs});
    const auto tel = readShareInfoBag(bad_info);
    EXPECT_EQ(tel.pps_anchors.size(), 2u);
}

TEST(SlamLidarTest, ShareC1CalibrationAndYamlHardeningRejections) {
    // 1. POLYFISHEYE fit rejects large tangential distortion (> 2 px 2D error) and honors immutable native_theta_max.
    const std::array<double, 6> k_left = {
        -1.4030199487616990e-02, 3.1807189284775481e-02, -9.2075770146589825e-02,
        8.1478001158531363e-02, -3.8017135085772265e-02, 5.4661279251991789e-03};
    TersusCameraCalibration cam;
    EXPECT_FALSE(fitPolyFisheyeToOpenCvFisheye(
        k_left, 636.96, 0.0, 636.96, 960.0, 600.0, 1920, 1200, 120.0, cam, /*p1=*/0.08, /*p2=*/0.0));
    ASSERT_TRUE(fitPolyFisheyeToOpenCvFisheye(
        k_left, 636.96, 0.0, 636.96, 960.0, 600.0, 1920, 1200, 120.0, cam));
    // Candidate domain must NEVER exceed native_theta_max and must return 0.0 when polynomial collapses.
    EXPECT_LE(cam.computeDomainThetaMax({0.0, 0.0, 0.0, 0.0}, cam.fx), cam.native_theta_max + 1e-12);
    EXPECT_DOUBLE_EQ(cam.computeDomainThetaMax({-5.0, 0.0, 0.0, 0.0}, cam.fx), 0.0);

    // Helper to build a minimal SHARE C1 directory with custom calibration.yaml.
    auto tryLoadYaml = [](const std::string& tag, const std::string& yaml_body) {
        ScopedTempDir tmp(tag);
        const auto root = tmp.path / "cap";
        std::filesystem::create_directories(root / "info");
        {
            std::ofstream cal(root / "info" / "calibration.yaml", std::ios::binary);
            cal << yaml_body;
        }
        const std::vector<SyntheticRosbagConn> conns = {
            {0, "/livox/imu", "sensor_msgs/Imu"},
            {1, "/livox/lidar", "livox_ros_driver2/CustomMsg"},
        };
        writeSyntheticRos1Bag(root / "all_2026-10-25-08-53-17.bag", conns, {{{0, 1'700'000'000'000'000'000ULL, {1}}}});
        return loadShareC1Capture(root);
    };

    const std::string base_intrinsics =
        "%YAML:1.0\n---\n"
        "intrinsic:\n"
        "   fisheye_left:\n"
        "      model_type: POLYFISHEYE\n"
        "      camera_name: \"left # \\\"escaped\\\"\"\n"
        "      image_width: 1920\n"
        "      image_height: 1200\n"
        "      projection_parameters:\n"
        "         k2: -1.4030199487616990e-02\n"
        "         k3: 3.1807189284775481e-02\n"
        "         k4: -9.2075770146589825e-02\n"
        "         k5: 8.1478001158531363e-02\n"
        "         k6: -3.8017135085772265e-02\n"
        "         k7: 5.4661279251991789e-03\n"
        "         p1: 0.\n"
        "         p2: 0.\n"
        "         A11: 636.9645\n"
        "         A12: 0.\n"
        "         A22: 636.9680\n"
        "         u0: 961.49\n"
        "         v0: 594.52\n"
        "         maxIncidentAngle: 120.\n"
        "   fisheye_right:\n"
        "      model_type: POLYFISHEYE\n"
        "      camera_name: right\n"
        "      image_width: 1920\n"
        "      image_height: 1200\n"
        "      projection_parameters:\n"
        "         k2: 6.2427827414271919e-03\n"
        "         k3: -4.7126249167536625e-02\n"
        "         k4: 6.1470911547403924e-02\n"
        "         k5: -7.4913589091253119e-02\n"
        "         k6: 4.2342678679588838e-02\n"
        "         k7: -1.0884105069880306e-02\n"
        "         p1: 0.\n"
        "         p2: 0.\n"
        "         A11: 638.1349\n"
        "         A12: 0.\n"
        "         A22: 638.1233\n"
        "         u0: 971.18\n"
        "         v0: 594.11\n"
        "         maxIncidentAngle: 120.\n"
        "extrinsic:\n"
        "   lidar_leftcamera: !!opencv-matrix\n"
        "      rows: 4\n"
        "      cols: 4\n"
        "      dt: d\n"
        "      data: [ 0., -1., 0., 0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\n"
        "   lidar_rightcamera: !!opencv-matrix\n"
        "      rows: 4\n"
        "      cols: 4\n"
        "      dt: d\n"
        "      data: [ 0., -1., 0., -0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\n";

    // Valid YAML with escaped quotes + '#' inside quoted camera_name + complete LIDAR_IMU_T & LIDAR_IMU_R.
    const auto valid_cap = tryLoadYaml(
        "share_yaml_ok",
        base_intrinsics +
            "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
            "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n");
    EXPECT_TRUE(valid_cap.imu_calibrated);
    EXPECT_EQ(valid_cap.cameras[0].name, "left # \"escaped\"");

    // Incomplete IMU extrinsics (LIDAR_IMU_T without LIDAR_IMU_R) MUST throw!
    EXPECT_THROW((void)tryLoadYaml("share_yaml_partial_imu", base_intrinsics + "LIDAR_IMU_T: [ 0., 0., 0. ]\n"),
                 std::runtime_error);

    // Reflection matrix (det = -1) MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_refl",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ -1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Non-orthogonal rotation MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_nonortho",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 2., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Unsupported matrix dt ('i') MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_bad_dt",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: i\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Trailing content after ']' MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_trailing",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ] trailing_junk\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Duplicate scoped key MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_dupkey",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Missing !!opencv-matrix tag MUST throw (even if a user scalar named __tag attempts to spoof it)!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_missing_tag",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R:\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_spoofed_tag",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R:\n   __tag: \"!!opencv-matrix\"\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Mixed video + ROS1 bag drop must be flagged as a conflicting LiDAR drop by native drop classification.
    {
        ScopedTempDir mix_tmp("share_mixed_drop");
        const auto vid_p = mix_tmp.path / "mixed_vid.mp4";
        const auto bag_p = mix_tmp.path / "mixed_capture.bag";
        {
            std::ofstream vf(vid_p, std::ios::binary);
            vf << "mp4";
            std::ofstream bf(bag_p, std::ios::binary);
            bf << "#ROSBAG V2.0\n";
        }
        const auto bundle = lfs::core::classify_slam_capture_drop({vid_p, bag_p});
        EXPECT_TRUE(bundle.has_conflicting_lidar_drop());
    }

    // Missing dt field on calibration matrix MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_missing_dt",
                          base_intrinsics +
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Repeated mapping scope with disjoint children MUST throw!
    EXPECT_THROW(
        (void)tryLoadYaml("share_yaml_dup_mapping_scope",
                          base_intrinsics +
                              "extrinsic:\n   extra_child: 1.0\n"
                              "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
                              "LIDAR_IMU_R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"),
        std::runtime_error);

    // Non-cropped lens computeDomainThetaMax must return 0.0 on a collapsed polynomial (never lower-clamp to 0.8).
    TersusCameraCalibration non_cropped;
    non_cropped.width = 2000;
    non_cropped.height = 2000;
    non_cropped.fx = 600.0;
    non_cropped.fy = 600.0;
    non_cropped.cx = 1000.0;
    non_cropped.cy = 1000.0;
    non_cropped.cropped_rectangular_fisheye = false;
    non_cropped.native_theta_max = 1.95;
    EXPECT_DOUBLE_EQ(non_cropped.computeDomainThetaMax({-50.0, 0.0, 0.0, 0.0}, 600.0), 0.0);
}

TEST(SlamLidarTest, ShareC1AsymmetricPerLensMaskPolicyAndStage4Consistency) {
    const std::array<double, 6> k_left = {
        -1.4030199487616990e-02, 3.1807189284775481e-02, -9.2075770146589825e-02,
        8.1478001158531363e-02, -3.8017135085772265e-02, 5.4661279251991789e-03};
    TersusCameraCalibration left;
    ASSERT_TRUE(fitPolyFisheyeToOpenCvFisheye(
        k_left, 636.9645, -0.01767, 636.9680, 961.49, 594.52, 1920, 1200, 120.0, left));

    CaptureMaskSpec spec;
    // Untouched default spec preserves calibrated per-lens fractions.
    EXPECT_NEAR(spec.effectiveCircleRadiusFraction(0, left.circle_radius_fraction), left.circle_radius_fraction, 1e-9);
    // Asymmetric per-lens overrides preserve exact left vs right fractions AND allow intentional narrow (<0.50) overrides!
    spec.setLensCircleRadiusFraction(0, 0.35);
    spec.setLensCircleRadiusFraction(1, 0.801755);
    EXPECT_DOUBLE_EQ(spec.effectiveCircleRadiusFraction(0, left.circle_radius_fraction), 0.35);
    EXPECT_DOUBLE_EQ(spec.effectiveCircleRadiusFraction(1, 0.808), 0.801755);

    const CaptureMaskSpec cloned = spec.clone();
    EXPECT_DOUBLE_EQ(cloned.effectiveCircleRadiusFraction(0, left.circle_radius_fraction), 0.35);
    EXPECT_DOUBLE_EQ(cloned.effectiveCircleRadiusFraction(1, 0.808), 0.801755);

    // Stage 4 buildNativeFisheyeMask and sampleColorFromImage honor the narrow 0.35 override (r = 420 px)!
    PreviewImageBuffer img;
    img.width = 480;
    img.height = 300;
    img.rgb.assign(size_t(img.width) * size_t(img.height) * 3, 200);
    img.R_WC = Eigen::Matrix3d::Identity();
    img.C_W = Eigen::Vector3d::Zero();

    std::vector<uint8_t> lowres;
    int mw = 0, mh = 0;
    const auto narrow_mask = buildNativeFisheyeMask(left, {&img}, lowres, mw, mh, /*override=*/0.35);
    // x=1500, y=595 -> r ~ 538 px (> 420 px) -> MUST be masked under 0.35 override!
    EXPECT_EQ(narrow_mask.ptr<uint8_t>()[595 * 1920 + 1500], 0u);
    // x=1200, y=595 -> r ~ 238 px (< 420 px) -> MUST remain valid!
    EXPECT_EQ(narrow_mask.ptr<uint8_t>()[595 * 1920 + 1200], 255u);

    const auto ray_out = rig::unproject(left.toRigLensCalibration(), Eigen::Vector2d(1500.0, 595.0));
    const auto ray_in = rig::unproject(left.toRigLensCalibration(), Eigen::Vector2d(1200.0, 595.0));
    ASSERT_TRUE(ray_out.has_value());
    ASSERT_TRUE(ray_in.has_value());
    Eigen::Vector3f rgb;
    float w = 0.0f;
    EXPECT_FALSE(sampleColorFromImage(img, left, (*ray_out) * 5.0, nullptr, 0, 0, rgb, w, nullptr, 0.35));
    EXPECT_TRUE(sampleColorFromImage(img, left, (*ray_in) * 5.0, nullptr, 0, 0, rgb, w, nullptr, 0.35));

    // When enable_lens_circle is disabled (0.0 passed to sampleColorFromImage), even pixels outside both
    // explicit per-lens override (0.35) and camera default circle must remain colorizable!
    spec.enable_lens_circle = false;
    const double disabled_frac = spec.enable_lens_circle ? spec.effectiveCircleRadiusFraction(0, left.circle_radius_fraction) : 0.0;
    EXPECT_DOUBLE_EQ(disabled_frac, 0.0);
    EXPECT_TRUE(sampleColorFromImage(img, left, (*ray_out) * 5.0, nullptr, 0, 0, rgb, w, nullptr, disabled_frac));
}

TEST(SlamLidarTest, ShareC1ChannelReadinessRightOnlyAndZeroCamTimestampFallback) {
    ScopedTempDir tmp("share_c1_channels_zero_ts");
    const auto root = tmp.path / "cap_right_only";
    std::filesystem::create_directories(root / "info");
    {
        std::ofstream cal(root / "info" / "calibration.yaml", std::ios::binary);
        cal << "%YAML:1.0\n---\n"
               "intrinsic:\n"
               "   fisheye_left:\n"
               "      model_type: POLYFISHEYE\n"
               "      camera_name: left\n"
               "      image_width: 1920\n"
               "      image_height: 1200\n"
               "      projection_parameters:\n"
               "         k2: -1.4030199487616990e-02\n"
               "         k3: 3.1807189284775481e-02\n"
               "         k4: -9.2075770146589825e-02\n"
               "         k5: 8.1478001158531363e-02\n"
               "         k6: -3.8017135085772265e-02\n"
               "         k7: 5.4661279251991789e-03\n"
               "         p1: 0.\n"
               "         p2: 0.\n"
               "         A11: 636.9645\n"
               "         A12: 0.\n"
               "         A22: 636.9680\n"
               "         u0: 961.49\n"
               "         v0: 594.52\n"
               "         maxIncidentAngle: 120.\n"
               "   fisheye_right:\n"
               "      model_type: POLYFISHEYE\n"
               "      camera_name: right\n"
               "      image_width: 1920\n"
               "      image_height: 1200\n"
               "      projection_parameters:\n"
               "         k2: 6.2427827414271919e-03\n"
               "         k3: -4.7126249167536625e-02\n"
               "         k4: 6.1470911547403924e-02\n"
               "         k5: -7.4913589091253119e-02\n"
               "         k6: 4.2342678679588838e-02\n"
               "         k7: -1.0884105069880306e-02\n"
               "         p1: 0.\n"
               "         p2: 0.\n"
               "         A11: 638.1349\n"
               "         A12: 0.\n"
               "         A22: 638.1233\n"
               "         u0: 971.18\n"
               "         v0: 594.11\n"
               "         maxIncidentAngle: 120.\n"
               "extrinsic:\n"
               "   lidar_leftcamera: !!opencv-matrix\n"
               "      rows: 4\n"
               "      cols: 4\n"
               "      dt: d\n"
               "      data: [ 0., -1., 0., 0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\n"
               "   lidar_rightcamera: !!opencv-matrix\n"
               "      rows: 4\n"
               "      cols: 4\n"
               "      dt: d\n"
               "      data: [ 0., -1., 0., -0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\n"
               "LIDAR_IMU_T: [ 0., 0., 0. ]\n"
               "LIDAR_IMU_R: !!opencv-matrix\n"
               "   rows: 3\n"
               "   cols: 3\n"
               "   dt: d\n"
               "   data: [ 1., 0., 0., 0., 1., 0., 0., 0., 1. ]\n"
               "IMU_time_offset: -1.1e-02\n";
    }

    std::vector<uint8_t> valid_jpeg;
    {
        const auto jpg_tmp = tmp.path / "tiny.jpg";
        auto img = lfs::core::Tensor::full({64, 96, 3}, uint8_t(120), lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        lfs::core::save_image_u8(jpg_tmp, img, 85);
        std::ifstream jin(jpg_tmp, std::ios::binary | std::ios::ate);
        const auto sz = jin.tellg();
        valid_jpeg.resize(static_cast<size_t>(sz));
        jin.seekg(0, std::ios::beg);
        jin.read(reinterpret_cast<char*>(valid_jpeg.data()), sz);
    }

    const uint64_t host_t0 = 1'792'889'598'000'000'000ULL;
    const uint64_t mcu_t0 = 1'735'725'826'000'000'000ULL;
    const uint64_t clock_off = host_t0 - mcu_t0;

    // 1. Right-only bag where left topic has WRONG message type (std_msgs/String) and right camera frames
    //    have ZERO ROS header timestamp (must resolve via hostToSensorNs(log_time_ns)!).
    const auto bag_path = root / "all_2026-10-25-08-53-17.bag";
    {
        const std::vector<SyntheticRosbagConn> conns = {
            {0, "/livox/imu", "sensor_msgs/Imu"},
            {1, "/livox/lidar", "livox_ros_driver2/CustomMsg"},
            {2, "/camera_agent/img_left/compressed", "std_msgs/String"}, // invalid type -> MUST be rejected!
            {3, "/camera_agent/img_right/compressed", "sensor_msgs/CompressedImage"},
        };
        std::vector<SyntheticRosbagMsg> msgs;
        for (int i = 0; i <= 400; ++i) {
            const uint64_t dt = uint64_t(i) * 5'000'000ULL;
            std::vector<uint8_t> b = encodeRos1HeaderPayload(uint32_t(i), mcu_t0 + dt + 11'000'000ULL, "livox");
            for (int k = 0; k < 13; ++k)
                appendLe<double>(b, k == 3 ? 1.0 : 0.0);
            for (int k = 0; k < 12; ++k)
                appendLe<double>(b, 0.0);
            appendLe<double>(b, 0.0);
            appendLe<double>(b, 0.0);
            appendLe<double>(b, 1.0);
            for (int k = 0; k < 9; ++k)
                appendLe<double>(b, 0.0);
            msgs.push_back({0, mcu_t0 + dt + clock_off + 600'000ULL, std::move(b)});
        }
        std::vector<Eigen::Vector3f> room_pts;
        for (float u = -3.0f; u <= 3.0f; u += 0.4f) {
            for (float v = -1.5f; v <= 1.5f; v += 0.4f) {
                room_pts.emplace_back(4.0f, u, v);
                room_pts.emplace_back(-4.0f, u, v);
                room_pts.emplace_back(u, 4.0f, v);
                room_pts.emplace_back(u, -4.0f, v);
                room_pts.emplace_back(u, v, -1.5f);
            }
        }
        for (int s = 0; s < 18; ++s) {
            const uint64_t scan_ts = mcu_t0 + uint64_t(s) * 100'000'000ULL;
            std::vector<uint8_t> b = encodeRos1HeaderPayload(uint32_t(s), scan_ts, "livox");
            appendLe<uint64_t>(b, scan_ts);
            appendLe<uint32_t>(b, static_cast<uint32_t>(room_pts.size()));
            appendLe<uint8_t>(b, 0);
            appendLe<uint8_t>(b, 0);
            appendLe<uint8_t>(b, 0);
            appendLe<uint8_t>(b, 0);
            appendLe<uint32_t>(b, static_cast<uint32_t>(room_pts.size()));
            for (size_t pi = 0; pi < room_pts.size(); ++pi) {
                appendLe<uint32_t>(b, static_cast<uint32_t>((pi * 80'000'000ULL) / room_pts.size()));
                appendLe<float>(b, room_pts[pi].x());
                appendLe<float>(b, room_pts[pi].y());
                appendLe<float>(b, room_pts[pi].z());
                appendLe<uint8_t>(b, 128);
                appendLe<uint8_t>(b, 0);
                appendLe<uint8_t>(b, 0);
            }
            msgs.push_back({1, scan_ts + 95'000'000ULL + clock_off, std::move(b)});
        }
        // Right camera frames with ZERO header stamp (0ULL); log_time_ns is at 0.900s and 1.400s on host clock.
        msgs.push_back({3, host_t0 + 900'000'000ULL, encodeRos1CompressedImagePayload(0ULL, valid_jpeg)});
        msgs.push_back({3, host_t0 + 1'400'000'000ULL, encodeRos1CompressedImagePayload(0ULL, valid_jpeg)});
        std::sort(msgs.begin(), msgs.end(),
                  [](const SyntheticRosbagMsg& a, const SyntheticRosbagMsg& b) { return a.log_time_ns < b.log_time_ns; });
        writeSyntheticRos1Bag(bag_path, conns, {msgs});
    }

    const auto meta = readLidarRigMetadata(root, CameraVendor::Auto);
    EXPECT_TRUE(meta.report.at("tracking_calibration_ready").get<bool>());
    EXPECT_TRUE(meta.report.at("rig_extrinsics_validated").get<bool>());
    EXPECT_EQ(meta.report.at("active_camera_streams").get<size_t>(), 1u);

    const auto src = CaptureSource::open(root);
    ASSERT_NE(src, nullptr);
    EXPECT_EQ(src->frameCount(0), 0u);
    EXPECT_EQ(src->frameCount(1), 2u);

    // Right-only frame selection and export must write BOTH right-lens frames even though lens 0 has 0 frames!
    lfs::io::CaptureRange full_range;
    full_range.reset(src->duration());
    EXPECT_EQ(src->selectFrames(full_range, 0).size(), 0u);
    EXPECT_EQ(src->selectFrames(full_range, 1).size(), 2u);
    const auto export_dir = tmp.path / "exported_right_only";
    const auto exp = src->exportFrames(full_range, export_dir, "jpg", 90);
    EXPECT_EQ(exp.written_frames, 2u);
    EXPECT_TRUE(std::filesystem::is_regular_file(export_dir / "rig_000000_lens2.jpg"));
    EXPECT_TRUE(std::filesystem::is_regular_file(export_dir / "rig_000001_lens2.jpg"));

    // End-to-end SLAM must recover BOTH zero-timestamp right camera frames via hostToSensorNs()!
    Options opts;
    opts.video = root;
    opts.realtime = false;
    opts.work_directory = tmp.path / "work_zero_ts";
    Snapshot state;
    std::stop_source stop_src;
    runLidarInertialSession(
        opts, meta, state, stop_src.get_token(), std::chrono::steady_clock::now(),
        [](Snapshot&) {}, [](std::stop_token) {}, nullptr);
    EXPECT_EQ(state.phase, SlamPhase::Finished);
    ASSERT_EQ(state.cameras.size(), 2u);
    EXPECT_EQ(state.cameras[0].lens_index, 1u);
    EXPECT_EQ(state.cameras[1].lens_index, 1u);
    EXPECT_NEAR(state.cameras[0].timestamp, 0.900, 0.005);
    EXPECT_NEAR(state.cameras[1].timestamp, 1.400, 0.005);

    // 2. LiDAR+IMU-only bag (no usable camera streams) -> tracking_calibration_ready=true, rig_extrinsics_validated=false.
    {
        const std::vector<SyntheticRosbagConn> conns_no_cam = {
            {0, "/livox/imu", "sensor_msgs/Imu"},
            {1, "/livox/lidar", "livox_ros_driver2/CustomMsg"},
        };
        writeSyntheticRos1Bag(bag_path, conns_no_cam,
                              {{{0, host_t0, {1}}, {1, host_t0 + 10'000'000ULL, {1}}}});
    }
    const auto meta_no_cam = readLidarRigMetadata(root, CameraVendor::Auto);
    EXPECT_TRUE(meta_no_cam.report.at("tracking_calibration_ready").get<bool>());
    EXPECT_FALSE(meta_no_cam.report.at("rig_extrinsics_validated").get<bool>());
    EXPECT_EQ(meta_no_cam.report.at("active_camera_streams").get<size_t>(), 0u);

    // 3. Omitting BOTH LIDAR_IMU_T and LIDAR_IMU_R allows metadata inspection (tracking_calibration_ready=false)
    //    but MUST reject actual SLAM execution in runLidarInertialSession()!
    const auto uncal_root = tmp.path / "cap_uncal_imu";
    std::filesystem::create_directories(uncal_root / "info");
    std::filesystem::copy_file(bag_path, uncal_root / bag_path.filename());
    {
        std::ofstream cal(uncal_root / "info" / "calibration.yaml", std::ios::binary);
        cal << "%YAML:1.0\n---\n"
               "intrinsic:\n"
               "   fisheye_left:\n"
               "      model_type: POLYFISHEYE\n"
               "      camera_name: left\n"
               "      image_width: 1920\n"
               "      image_height: 1200\n"
               "      projection_parameters:\n"
               "         k2: -1.4030199487616990e-02\n"
               "         k3: 3.1807189284775481e-02\n"
               "         k4: -9.2075770146589825e-02\n"
               "         k5: 8.1478001158531363e-02\n"
               "         k6: -3.8017135085772265e-02\n"
               "         k7: 5.4661279251991789e-03\n"
               "         p1: 0.\n"
               "         p2: 0.\n"
               "         A11: 636.9645\n"
               "         A12: 0.\n"
               "         A22: 636.9680\n"
               "         u0: 961.49\n"
               "         v0: 594.52\n"
               "         maxIncidentAngle: 120.\n"
               "extrinsic:\n"
               "   lidar_leftcamera: !!opencv-matrix\n"
               "      rows: 4\n"
               "      cols: 4\n"
               "      dt: d\n"
               "      data: [ 0., -1., 0., 0.02, 0., 0., -1., -0.08, 1., 0., 0., -0.03, 0., 0., 0., 1. ]\n";
    }
    const auto uncal_cap = loadShareC1Capture(uncal_root);
    EXPECT_FALSE(uncal_cap.imu_calibrated);
    const auto uncal_meta = readLidarRigMetadata(uncal_root, CameraVendor::Auto);
    EXPECT_FALSE(uncal_meta.report.at("tracking_calibration_ready").get<bool>());

    Options uncal_opts;
    uncal_opts.video = uncal_root;
    uncal_opts.realtime = false;
    uncal_opts.work_directory = tmp.path / "work_uncal_imu";
    Snapshot uncal_state;
    std::stop_source uncal_stop;
    EXPECT_THROW(
        runLidarInertialSession(
            uncal_opts, uncal_meta, uncal_state, uncal_stop.get_token(), std::chrono::steady_clock::now(),
            [](Snapshot&) {}, [](std::stop_token) {}, nullptr),
        std::runtime_error);
}

TEST(TersusLidarCalibrationGuard, VisualCalibrationPolishCannotModifyLidarExtrinsics) {
    // Construct a Tersus MVP-S1 / LiDAR-calibrated dual-fisheye rig with realistic physical extrinsics
    // and populate a metric SlamMap with observations generated by slightly perturbed extrinsics.
    // Visual calibration polish MUST NEVER modify LiDAR-calibrated extrinsics (R_sr or t_sr),
    // whether called with explicit LidarCalibrated policy OR with policy=nullptr via provenance guard.
    rig::RigFrontendOptions lidar_rig;
    for (unsigned s = 0; s < 2; ++s) {
        auto& cam = lidar_rig.cameras[s];
        cam.calibration.model = rig::LensModel::ThetaPolynomial4;
        cam.calibration.width = 2912;
        cam.calibration.height = 2912;
        cam.calibration.camera_matrix << 920.0, 0.0, 1456.0,
            0.0, 920.0, 1456.0,
            0.0, 0.0, 1.0;
        cam.calibration.theta_polynomial = {0.02, -0.01, 0.002, 0.0};
        cam.calibration.theta_max = 1.75;
        cam.calibration.provenance = "Tersus MVP-S1 LiDAR calibrated";
        cam.provenance = "fixed rig: tersus_mvp_s1_lidar";
        cam.image.scale_x = 1.0;
        cam.image.scale_y = 1.0;
        cam.image.output_width = 2912;
        cam.image.output_height = 2912;
    }
    const Eigen::Matrix3d orig_R1 =
        engine::orthonormalizeSO3(engine::expSO3(Eigen::Vector3d(0.01, -0.02, 0.005)) *
                                  Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix());
    const Eigen::Vector3d orig_t1(0.004, -0.003, -0.062);
    lidar_rig.cameras[1].R_sr = orig_R1;
    lidar_rig.cameras[1].t_sr = orig_t1;

    // Build a metric SlamMap with observations generated under slightly perturbed extrinsics so an
    // unguarded visual polish would attempt to alter R_sr and t_sr.
    rig::RigFrontendOptions perturbed_gt = lidar_rig;
    perturbed_gt.cameras[1].R_sr =
        engine::orthonormalizeSO3(engine::expSO3(Eigen::Vector3d(0.03, -0.025, 0.01)) * orig_R1);
    perturbed_gt.cameras[1].t_sr = orig_t1 + Eigen::Vector3d(0.005, 0.004, -0.012);

    engine::SlamMap map;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u_ang(-std::numbers::pi, std::numbers::pi);
    std::uniform_real_distribution<double> u_el(-0.6, 0.6);
    std::uniform_real_distribution<double> u_rad(1.8, 5.0);
    {
        std::lock_guard lock(map.mutex);
        for (uint32_t k = 0; k < 12; ++k) {
            auto kf = std::make_shared<engine::Keyframe>();
            kf->id = k + 1;
            kf->map_units_per_meter = 1.0;
            kf->pose_cw = engine::SE3{
                engine::expSO3(Eigen::Vector3d(0.0, 0.08 * double(k), 0.0)),
                Eigen::Vector3d(-0.35 * double(k), 0.0, 0.0),
            };
            map.keyframes[kf->id] = kf;
            map.keyframe_order.push_back(kf->id);
        }
        for (uint32_t p = 0; p < 240; ++p) {
            const double az = u_ang(rng);
            const double el = u_el(rng);
            const double rad = u_rad(rng);
            const Eigen::Vector3d pw(rad * std::cos(el) * std::cos(az) + 1.5,
                                     rad * std::sin(el),
                                     rad * std::cos(el) * std::sin(az));
            auto lm = std::make_shared<engine::Landmark>();
            lm->id = p + 1;
            lm->position = pw;
            for (const uint32_t kid : map.keyframe_order) {
                auto kf = map.keyframes[kid];
                for (unsigned s = 0; s < 2; ++s) {
                    const auto& c = perturbed_gt.cameras[s];
                    const Eigen::Vector3d ps = c.R_sr * (kf->pose_cw * pw) + c.t_sr;
                    const auto uv = rig::project(c.calibration, ps, c.image, true);
                    if (!uv)
                        continue;
                    engine::Observation obs;
                    obs.pixel = *uv;
                    obs.sensor = static_cast<uint8_t>(s);
                    kf->observations.push_back(obs);
                    kf->landmark_ids.push_back(lm->id);
                    lm->observations.emplace_back(kid, uint32_t(kf->observations.size() - 1));
                }
            }
            if (lm->observations.size() >= 2)
                map.landmarks[lm->id] = lm;
        }
    }

    // 1. Explicit LidarCalibrated policy must refuse to modify extrinsics or return true.
    {
        rig::RigFrontendOptions working = lidar_rig;
        RigCalibrationPolicy pol;
        pol.provenance = RigCalibrationProvenance::LidarCalibrated;
        pol.allow_intrinsics = false;
        pol.allow_extrinsic_rotation = true;    // Even if a caller misconfigures flags,
        pol.allow_extrinsic_translation = true; // LidarCalibrated provenance hard-locks extrinsics!
        RigSelfCalibrationReport report;
        EXPECT_FALSE(refineRigCalibrationFromSlamMap(
            map, working, /*optimize_intrinsics=*/false, &report, {}, /*factory_calibrated_priors=*/false, 0, &pol));
        EXPECT_TRUE(working.cameras[1].R_sr.isApprox(orig_R1, 1e-15));
        EXPECT_TRUE(working.cameras[1].t_sr.isApprox(orig_t1, 1e-15));
    }

    // 2. Even with policy=nullptr and optimize_intrinsics=true, LiDAR provenance hard-locks extrinsics.
    {
        rig::RigFrontendOptions working = lidar_rig;
        RigSelfCalibrationReport report;
        EXPECT_FALSE(refineRigCalibrationFromSlamMap(
            map, working, /*optimize_intrinsics=*/true, &report, {}, /*factory_calibrated_priors=*/false, 0, nullptr));
        EXPECT_TRUE(working.cameras[1].R_sr.isApprox(orig_R1, 1e-15));
        EXPECT_TRUE(working.cameras[1].t_sr.isApprox(orig_t1, 1e-15));
    }
}
