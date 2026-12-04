/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include <io/mcap_reader.hpp>

#include <zstd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

    using namespace lfs::io;

    void appendU16(std::vector<uint8_t>& out, uint16_t v) {
        out.push_back(uint8_t(v & 0xFF));
        out.push_back(uint8_t((v >> 8) & 0xFF));
    }

    void appendU32(std::vector<uint8_t>& out, uint32_t v) {
        for (int i = 0; i < 4; ++i)
            out.push_back(uint8_t((v >> (8 * i)) & 0xFF));
    }

    void appendU64(std::vector<uint8_t>& out, uint64_t v) {
        for (int i = 0; i < 8; ++i)
            out.push_back(uint8_t((v >> (8 * i)) & 0xFF));
    }

    void appendStr(std::vector<uint8_t>& out, const std::string& s) {
        appendU32(out, uint32_t(s.size()));
        out.insert(out.end(), s.begin(), s.end());
    }

    void appendRecord(std::vector<uint8_t>& out, uint8_t opcode, const std::vector<uint8_t>& body) {
        out.push_back(opcode);
        appendU64(out, uint64_t(body.size()));
        out.insert(out.end(), body.begin(), body.end());
    }

    std::filesystem::path writeSyntheticMcap(const std::filesystem::path& path,
                                             const bool compress_zstd,
                                             const bool include_message_index) {
        std::vector<uint8_t> file;
        const uint8_t magic[8] = {0x89, 'M', 'C', 'A', 'P', 0x30, '\r', '\n'};
        file.insert(file.end(), magic, magic + 8);

        // Header record (0x01)
        {
            std::vector<uint8_t> hdr;
            appendStr(hdr, "ros2");
            appendStr(hdr, "test");
            appendRecord(file, 0x01, hdr);
        }

        // Channel record (0x04) for channel 1 & channel 2
        auto makeChannel = [&](uint16_t id, const std::string& topic) {
            std::vector<uint8_t> ch;
            appendU16(ch, id);
            appendU16(ch, 0); // schema_id
            appendStr(ch, topic);
            appendStr(ch, "cdr");
            appendU32(ch, 0); // metadata map byte len
            return ch;
        };
        const auto ch1_body = makeChannel(1, "/cam_left/compressed");
        const auto ch2_body = makeChannel(2, "/cam_right/compressed");

        struct ChunkMeta {
            uint64_t start_ns = 0;
            uint64_t end_ns = 0;
            uint64_t chunk_offset = 0;
            uint64_t chunk_len = 0;
            uint64_t msg_idx_offset = 0;
            uint64_t msg_idx_len = 0;
            uint64_t uncomp_len = 0;
            uint64_t comp_len = 0;
            std::vector<std::pair<uint64_t, uint64_t>> ch1_entries;
        };
        std::vector<ChunkMeta> chunks;

        // Write 3 chunks with 4 messages each on channel 1 (+ 1 message on channel 2)
        for (int c = 0; c < 3; ++c) {
            std::vector<uint8_t> raw;
            if (c == 0) {
                appendRecord(raw, 0x04, ch1_body);
                appendRecord(raw, 0x04, ch2_body);
            }
            ChunkMeta cm;
            cm.start_ns = uint64_t(1'000'000'000ULL + c * 400'000'000ULL);
            cm.end_ns = cm.start_ns + 300'000'000ULL;

            for (int m = 0; m < 4; ++m) {
                const uint64_t ts = cm.start_ns + uint64_t(m) * 100'000'000ULL;
                const uint64_t rec_offset_in_chunk = raw.size();
                std::vector<uint8_t> msg;
                appendU16(msg, 1);
                appendU32(msg, uint32_t(c * 4 + m));
                appendU64(msg, ts);
                appendU64(msg, ts);
                const std::string payload = "FRAME_" + std::to_string(c) + "_" + std::to_string(m);
                msg.insert(msg.end(), payload.begin(), payload.end());
                appendRecord(raw, 0x05, msg);
                cm.ch1_entries.emplace_back(ts, rec_offset_in_chunk);
            }
            // Also interleave a channel 2 message
            {
                std::vector<uint8_t> msg;
                appendU16(msg, 2);
                appendU32(msg, uint32_t(c));
                appendU64(msg, cm.start_ns);
                appendU64(msg, cm.start_ns);
                const std::string payload = "OTHER_" + std::to_string(c);
                msg.insert(msg.end(), payload.begin(), payload.end());
                appendRecord(raw, 0x05, msg);
            }

            std::vector<uint8_t> stored = raw;
            std::string comp_name;
            if (compress_zstd) {
                comp_name = "zstd";
                stored.resize(ZSTD_compressBound(raw.size()));
                const size_t n = ZSTD_compress(stored.data(), stored.size(), raw.data(), raw.size(), 1);
                EXPECT_FALSE(ZSTD_isError(n));
                stored.resize(n);
            }

            std::vector<uint8_t> chunk_body;
            appendU64(chunk_body, cm.start_ns);
            appendU64(chunk_body, cm.end_ns);
            appendU64(chunk_body, uint64_t(raw.size()));
            appendU32(chunk_body, 0); // crc
            appendStr(chunk_body, comp_name);
            appendU64(chunk_body, uint64_t(stored.size()));
            chunk_body.insert(chunk_body.end(), stored.begin(), stored.end());

            cm.chunk_offset = file.size();
            appendRecord(file, 0x06, chunk_body);
            cm.chunk_len = file.size() - cm.chunk_offset;
            cm.uncomp_len = raw.size();
            cm.comp_len = stored.size();

            if (include_message_index) {
                std::vector<uint8_t> midx;
                appendU16(midx, 1);
                appendU32(midx, uint32_t(cm.ch1_entries.size() * 16));
                for (const auto& [ts, off] : cm.ch1_entries) {
                    appendU64(midx, ts);
                    appendU64(midx, off);
                }
                cm.msg_idx_offset = file.size();
                appendRecord(file, 0x07, midx);
                cm.msg_idx_len = file.size() - cm.msg_idx_offset;
            }
            chunks.push_back(std::move(cm));
        }

        // DataEnd (0x0F)
        {
            std::vector<uint8_t> de;
            appendU32(de, 0);
            appendRecord(file, 0x0F, de);
        }

        const uint64_t summary_start = file.size();
        appendRecord(file, 0x04, ch1_body);
        appendRecord(file, 0x04, ch2_body);

        // ChunkIndex records (0x08)
        for (const auto& cm : chunks) {
            std::vector<uint8_t> ci;
            appendU64(ci, cm.start_ns);
            appendU64(ci, cm.end_ns);
            appendU64(ci, cm.chunk_offset);
            appendU64(ci, cm.chunk_len);
            if (include_message_index) {
                appendU32(ci, 10); // map byte len: 1 entry * (2 + 8)
                appendU16(ci, 1);
                appendU64(ci, cm.msg_idx_offset);
            } else {
                appendU32(ci, 0);
            }
            appendU64(ci, cm.msg_idx_len);
            appendStr(ci, compress_zstd ? "zstd" : "");
            appendU64(ci, cm.comp_len);
            appendU64(ci, cm.uncomp_len);
            appendRecord(file, 0x08, ci);
        }

        // Footer (0x02)
        {
            std::vector<uint8_t> ft;
            appendU64(ft, summary_start);
            appendU64(ft, 0);
            appendU32(ft, 0);
            appendRecord(file, 0x02, ft);
        }
        file.insert(file.end(), magic, magic + 8);

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
        return path;
    }

    void verifyRandomAccessMatchesStream(const bool zstd, const bool with_index) {
        const auto dir = std::filesystem::temp_directory_path() / "lfs_test_mcap_ra";
        std::filesystem::create_directories(dir);
        const auto file = dir / (std::string("synth_") + (zstd ? "zstd_" : "raw_") + (with_index ? "idx" : "scan") + ".mcap");
        writeSyntheticMcap(file, zstd, with_index);

        const auto summary = readMcapSummary(file);
        ASSERT_EQ(summary.chunks.size(), 3u);

        // Collect ground truth via streaming
        std::vector<std::pair<uint64_t, std::string>> streamed;
        streamMcapMessages(
            file,
            summary,
            {1},
            [&](const McapMessageView& msg) {
                if (msg.channel_id == 1) {
                    streamed.emplace_back(msg.log_time_ns,
                                          std::string(reinterpret_cast<const char*>(msg.data.data()), msg.data.size()));
                }
                return true;
            });
        ASSERT_EQ(streamed.size(), 12u);

        const auto index = buildMcapChannelIndex(file, summary, 1);
        ASSERT_EQ(index.entries.size(), 12u);

        McapRandomReader reader(file, summary);
        // Verify out-of-order random seeks across all 3 chunks
        const std::vector<size_t> order = {11, 0, 5, 9, 2, 7, 3, 10, 1, 8, 4, 6};
        for (const size_t i : order) {
            EXPECT_EQ(index.entries[i].log_time_ns, streamed[i].first);
            std::vector<uint8_t> payload;
            uint64_t ts_out = 0;
            ASSERT_TRUE(reader.readMessagePayload(index.entries[i], payload, &ts_out));
            EXPECT_EQ(ts_out, streamed[i].first);
            const std::string text(reinterpret_cast<const char*>(payload.data()), payload.size());
            EXPECT_EQ(text, streamed[i].second) << "Mismatch at index " << i;
        }

        std::error_code ec;
        std::filesystem::remove(file, ec);
    }

    TEST(McapRandomAccessTest, UncompressedWithMessageIndex) {
        verifyRandomAccessMatchesStream(false, true);
    }

    TEST(McapRandomAccessTest, ZstdWithMessageIndex) {
        verifyRandomAccessMatchesStream(true, true);
    }

    TEST(McapRandomAccessTest, ZstdFallbackChunkScanWithoutMessageIndex) {
        verifyRandomAccessMatchesStream(true, false);
    }

} // namespace
