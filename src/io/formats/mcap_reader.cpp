/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "io/mcap_reader.hpp"

#include <core/logger.hpp>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace lfs::io {
    namespace {
        constexpr std::array<uint8_t, 8> kMcapMagic = {0x89, 'M', 'C', 'A', 'P', '0', '\r', '\n'};
        constexpr uint8_t kOpFooter = 0x02;
        constexpr uint8_t kOpSchema = 0x03;
        constexpr uint8_t kOpChannel = 0x04;
        constexpr uint8_t kOpMessage = 0x05;
        constexpr uint8_t kOpChunk = 0x06;
        constexpr uint8_t kOpMessageIndex = 0x07;
        constexpr uint8_t kOpChunkIndex = 0x08;
        constexpr uint8_t kOpStatistics = 0x0B;

        constexpr uint64_t kMaxSummaryBytes = 256ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kMaxChunkBytes = 256ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kMaxMessageIndexBytes = 64ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kMaxOverlapBufferBytes = 512ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kMaxTimebaseClockSkewNs = 50'000'000ULL;

        [[nodiscard]] bool hasBytes(const size_t size, const size_t offset, const uint64_t count) noexcept {
            return offset <= size && count <= static_cast<uint64_t>(size - offset);
        }

        template <typename T>
        bool readLe(const uint8_t* data, const size_t size, size_t& offset, T& out) noexcept {
            if (!hasBytes(size, offset, sizeof(T)))
                return false;
            std::memcpy(&out, data + offset, sizeof(T));
            offset += sizeof(T);
            return true;
        }

        bool readString(const uint8_t* data, const size_t size, size_t& offset, std::string& out) {
            uint32_t len = 0;
            if (!readLe(data, size, offset, len) || !hasBytes(size, offset, len))
                return false;
            out.assign(reinterpret_cast<const char*>(data + offset), len);
            offset += len;
            return true;
        }

        bool skipString(const uint8_t* data, const size_t size, size_t& offset) noexcept {
            uint32_t len = 0;
            if (!readLe(data, size, offset, len) || !hasBytes(size, offset, len))
                return false;
            offset += len;
            return true;
        }

        bool readU16U64Map(const uint8_t* data, const size_t size, size_t& offset,
                           std::map<uint16_t, uint64_t>& out) {
            uint32_t byte_len = 0;
            if (!readLe(data, size, offset, byte_len) || !hasBytes(size, offset, byte_len))
                return false;
            const size_t end = offset + byte_len;
            while (hasBytes(end, offset, 10)) {
                uint16_t key = 0;
                uint64_t val = 0;
                readLe(data, end, offset, key);
                readLe(data, end, offset, val);
                out[key] = val;
            }
            offset = end;
            return true;
        }

        struct DecodedChunk {
            std::vector<uint8_t> storage;
            const uint8_t* records_ptr = nullptr;
            size_t records_size = 0;
        };

        struct IndexedMessage {
            size_t chunk_slot = 0;
            size_t data_offset = 0;
            size_t data_size = 0;
            uint16_t channel_id = 0;
            uint32_t sequence = 0;
            uint64_t log_time_ns = 0;
            uint64_t publish_time_ns = 0;
        };

        DecodedChunk readAndDecodeChunk(
            std::ifstream& input,
            const uint64_t file_size,
            const McapChunkIndex& ci,
            ZSTD_DCtx* const dctx = nullptr,
            std::vector<uint8_t>* const raw_scratch = nullptr) {
            if (ci.chunk_length < 9 ||
                ci.chunk_start_offset > file_size ||
                ci.chunk_length > file_size - ci.chunk_start_offset) {
                throw std::runtime_error("MCAP chunk index points outside file bounds");
            }
            const uint64_t expected_body_len = ci.chunk_length - 9;
            if (expected_body_len > kMaxChunkBytes)
                throw std::runtime_error("MCAP chunk exceeds maximum permitted size");

            input.seekg(static_cast<std::streamoff>(ci.chunk_start_offset), std::ios::beg);
            std::array<uint8_t, 9> hdr{};
            input.read(reinterpret_cast<char*>(hdr.data()), 9);
            if (!input || input.gcount() != 9)
                throw std::runtime_error("Short read while reading MCAP chunk header");

            size_t hoff = 0;
            uint8_t op = 0;
            uint64_t rlen = 0;
            readLe(hdr.data(), hdr.size(), hoff, op);
            readLe(hdr.data(), hdr.size(), hoff, rlen);
            if (op != kOpChunk)
                throw std::runtime_error("Expected MCAP chunk record opcode at indexed offset");
            if (rlen != expected_body_len || rlen > kMaxChunkBytes)
                throw std::runtime_error("MCAP chunk record length does not match chunk index");

            std::vector<uint8_t> local_raw;
            std::vector<uint8_t>& raw_chunk = raw_scratch ? *raw_scratch : local_raw;
            raw_chunk.resize(static_cast<size_t>(rlen));
            if (rlen > 0) {
                input.read(reinterpret_cast<char*>(raw_chunk.data()), static_cast<std::streamsize>(rlen));
                if (!input || static_cast<uint64_t>(input.gcount()) != rlen)
                    throw std::runtime_error("Short read while reading MCAP chunk body");
            }

            // Chunk body: start_time(8) + end_time(8) + uncompressed_size(8) + uncompressed_crc(4)
            //             + compression(str) + records_len(8) + records
            size_t coff = 0;
            uint64_t st = 0, et = 0, uncomp_size = 0, recs_len = 0;
            uint32_t uncomp_crc = 0;
            std::string compression;
            if (!readLe(raw_chunk.data(), raw_chunk.size(), coff, st) ||
                !readLe(raw_chunk.data(), raw_chunk.size(), coff, et) ||
                !readLe(raw_chunk.data(), raw_chunk.size(), coff, uncomp_size) ||
                !readLe(raw_chunk.data(), raw_chunk.size(), coff, uncomp_crc) ||
                !readString(raw_chunk.data(), raw_chunk.size(), coff, compression) ||
                !readLe(raw_chunk.data(), raw_chunk.size(), coff, recs_len) ||
                !hasBytes(raw_chunk.size(), coff, recs_len)) {
                throw std::runtime_error("Malformed MCAP chunk header fields");
            }
            (void)st;
            (void)et;
            (void)uncomp_crc;

            DecodedChunk out;
            if (compression == "zstd") {
                if (uncomp_size > kMaxChunkBytes)
                    throw std::runtime_error("MCAP zstd chunk uncompressed_size exceeds safety cap");
                if (uncomp_size != ci.uncompressed_size)
                    throw std::runtime_error("MCAP zstd chunk uncompressed_size disagrees with chunk index");
                if (uncomp_size == 0) {
                    if (recs_len > 0) {
                        const unsigned long long fcs = ZSTD_getFrameContentSize(
                            raw_chunk.data() + coff, static_cast<size_t>(recs_len));
                        if (fcs != 0) {
                            throw std::runtime_error("MCAP zstd chunk declares zero uncompressed_size with non-empty payload");
                        }
                    }
                    out.records_ptr = nullptr;
                    out.records_size = 0;
                    return out;
                }
                out.storage.resize(static_cast<size_t>(uncomp_size));
                const size_t res =
                    dctx ? ZSTD_decompressDCtx(dctx, out.storage.data(), out.storage.size(),
                                               raw_chunk.data() + coff, static_cast<size_t>(recs_len))
                         : ZSTD_decompress(out.storage.data(), out.storage.size(),
                                           raw_chunk.data() + coff, static_cast<size_t>(recs_len));
                if (ZSTD_isError(res)) {
                    throw std::runtime_error(std::string("ZSTD decompression failed in MCAP chunk: ") +
                                             ZSTD_getErrorName(res));
                }
                if (res != uncomp_size)
                    throw std::runtime_error("MCAP zstd decompressed size does not match declared uncompressed_size");
                out.records_ptr = out.storage.data();
                out.records_size = out.storage.size();
            } else if (compression.empty()) {
                if (recs_len > kMaxChunkBytes || uncomp_size != recs_len || ci.uncompressed_size != recs_len)
                    throw std::runtime_error("MCAP uncompressed chunk size disagrees with header or index");
                if (raw_scratch) {
                    out.storage.assign(raw_chunk.begin() + static_cast<std::ptrdiff_t>(coff),
                                       raw_chunk.begin() + static_cast<std::ptrdiff_t>(coff + recs_len));
                    out.records_ptr = out.storage.data();
                } else {
                    out.storage = std::move(raw_chunk);
                    out.records_ptr = out.storage.data() + coff;
                }
                out.records_size = static_cast<size_t>(recs_len);
            } else {
                throw std::runtime_error("Unsupported MCAP chunk compression: " + compression);
            }
            return out;
        }

        void collectWantedMessages(
            const DecodedChunk& chunk,
            const size_t chunk_slot,
            const std::function<bool(uint16_t)>& channel_wanted,
            std::vector<IndexedMessage>& out) {
            const uint8_t* ptr = chunk.records_ptr;
            const size_t size = chunk.records_size;
            size_t p = 0;
            while (hasBytes(size, p, 9)) {
                uint8_t rop = 0;
                uint64_t rlen2 = 0;
                readLe(ptr, size, p, rop);
                readLe(ptr, size, p, rlen2);
                if (!hasBytes(size, p, rlen2))
                    throw std::runtime_error("Corrupt record length inside MCAP chunk");
                if (rop == kOpMessage && rlen2 >= 22) {
                    size_t moff = p;
                    IndexedMessage im;
                    im.chunk_slot = chunk_slot;
                    readLe(ptr, size, moff, im.channel_id);
                    readLe(ptr, size, moff, im.sequence);
                    readLe(ptr, size, moff, im.log_time_ns);
                    readLe(ptr, size, moff, im.publish_time_ns);
                    if (channel_wanted(im.channel_id)) {
                        im.data_offset = moff;
                        im.data_size = static_cast<size_t>(rlen2 - 22);
                        out.push_back(im);
                    }
                }
                p += static_cast<size_t>(rlen2);
            }
        }
    } // namespace

    std::optional<uint16_t> McapSummary::findChannelByTopic(const std::string& topic) const noexcept {
        for (const auto& [id, ch] : channels) {
            if (ch.topic == topic)
                return id;
        }
        return std::nullopt;
    }

    std::optional<uint16_t> McapSummary::findChannelBySchemaSuffix(const std::string& schema_suffix) const noexcept {
        for (const auto& [id, ch] : channels) {
            const auto sit = schemas.find(ch.schema_id);
            if (sit == schemas.end())
                continue;
            const auto& name = sit->second.name;
            if (name.size() >= schema_suffix.size() &&
                name.compare(name.size() - schema_suffix.size(), schema_suffix.size(), schema_suffix) == 0) {
                return id;
            }
        }
        return std::nullopt;
    }

    uint64_t McapSummary::channelMessageCount(const uint16_t channel_id) const noexcept {
        const auto it = channel_message_counts.find(channel_id);
        return it != channel_message_counts.end() ? it->second : 0;
    }

    std::string McapSummary::channelSchemaName(const uint16_t channel_id) const {
        const auto cit = channels.find(channel_id);
        if (cit == channels.end())
            return {};
        const auto sit = schemas.find(cit->second.schema_id);
        return sit != schemas.end() ? sit->second.name : std::string{};
    }

    bool isMcapFile(const std::filesystem::path& path) noexcept {
        std::error_code ec;
        if (!lfs::core::native_fs::is_regular_file(path, ec))
            return false;
        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!input)
            return false;
        std::array<uint8_t, 8> hdr{};
        input.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        return input.gcount() == 8 && hdr == kMcapMagic;
    }

    McapSummary readMcapSummary(const std::filesystem::path& path) {
        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!input)
            throw std::runtime_error("Cannot open MCAP file: " + core::path_to_utf8(path));
        const auto tell_size = input.tellg();
        if (tell_size < 0)
            throw std::runtime_error("Cannot determine MCAP file size: " + core::path_to_utf8(path));
        const auto file_size = static_cast<uint64_t>(tell_size);
        if (file_size < 8 + 29 + 8)
            throw std::runtime_error("MCAP file is truncated: " + core::path_to_utf8(path));

        std::array<uint8_t, 8> magic{};
        input.seekg(0, std::ios::beg);
        input.read(reinterpret_cast<char*>(magic.data()), 8);
        if (!input || input.gcount() != 8 || magic != kMcapMagic)
            throw std::runtime_error("Invalid MCAP header magic: " + core::path_to_utf8(path));

        input.seekg(static_cast<std::streamoff>(file_size - 8), std::ios::beg);
        input.read(reinterpret_cast<char*>(magic.data()), 8);
        if (!input || input.gcount() != 8 || magic != kMcapMagic)
            throw std::runtime_error("Invalid MCAP footer magic: " + core::path_to_utf8(path));

        // Footer record: op(1) + len(8) + summary_start(8) + summary_offset_start(8) + summary_crc(4)
        std::array<uint8_t, 29> footer{};
        input.seekg(static_cast<std::streamoff>(file_size - 8 - 29), std::ios::beg);
        input.read(reinterpret_cast<char*>(footer.data()), 29);
        if (!input || input.gcount() != 29)
            throw std::runtime_error("Failed to read MCAP footer");

        size_t foff = 0;
        uint8_t fop = 0;
        uint64_t flen = 0;
        uint64_t summary_start = 0;
        uint64_t summary_offset_start = 0;
        uint32_t summary_crc = 0;
        if (!readLe(footer.data(), footer.size(), foff, fop) ||
            !readLe(footer.data(), footer.size(), foff, flen) ||
            fop != kOpFooter || flen != 20 ||
            !readLe(footer.data(), footer.size(), foff, summary_start) ||
            !readLe(footer.data(), footer.size(), foff, summary_offset_start) ||
            !readLe(footer.data(), footer.size(), foff, summary_crc)) {
            throw std::runtime_error("Malformed MCAP footer record");
        }
        (void)summary_crc;

        if (summary_start == 0 || summary_start >= file_size - 37)
            throw std::runtime_error("MCAP file has no summary section; re-index or recover the recording");
        const uint64_t summary_end =
            (summary_offset_start > summary_start && summary_offset_start <= file_size - 37)
                ? summary_offset_start
                : (file_size - 37);
        const uint64_t summary_span = summary_end - summary_start;
        if (summary_span > kMaxSummaryBytes)
            throw std::runtime_error("MCAP summary section exceeds maximum permitted size");

        std::vector<uint8_t> buf(static_cast<size_t>(summary_span));
        input.seekg(static_cast<std::streamoff>(summary_start), std::ios::beg);
        input.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!input || static_cast<size_t>(input.gcount()) != buf.size())
            throw std::runtime_error("Failed to read MCAP summary section");

        McapSummary summary;
        std::unordered_set<uint64_t> seen_chunk_offsets;
        constexpr size_t kMaxMcapChunks = 1'000'000u;
        size_t pos = 0;
        while (hasBytes(buf.size(), pos, 9)) {
            uint8_t op = 0;
            uint64_t rlen = 0;
            readLe(buf.data(), buf.size(), pos, op);
            readLe(buf.data(), buf.size(), pos, rlen);
            if (!hasBytes(buf.size(), pos, rlen))
                throw std::runtime_error("Corrupt record length in MCAP summary section");
            const uint8_t* rec = buf.data() + pos;
            const size_t rec_len = static_cast<size_t>(rlen);
            pos += rec_len;

            size_t roff = 0;
            if (op == kOpSchema) {
                McapSchema s;
                if (readLe(rec, rec_len, roff, s.id) &&
                    readString(rec, rec_len, roff, s.name) &&
                    readString(rec, rec_len, roff, s.encoding) &&
                    readString(rec, rec_len, roff, s.data)) {
                    summary.schemas[s.id] = std::move(s);
                }
            } else if (op == kOpChannel) {
                McapChannel ch;
                if (readLe(rec, rec_len, roff, ch.id) &&
                    readLe(rec, rec_len, roff, ch.schema_id) &&
                    readString(rec, rec_len, roff, ch.topic) &&
                    readString(rec, rec_len, roff, ch.message_encoding)) {
                    summary.channels[ch.id] = std::move(ch);
                }
            } else if (op == kOpStatistics) {
                uint16_t schema_cnt = 0;
                uint32_t ch_cnt = 0, att_cnt = 0, meta_cnt = 0;
                if (readLe(rec, rec_len, roff, summary.message_count) &&
                    readLe(rec, rec_len, roff, schema_cnt) &&
                    readLe(rec, rec_len, roff, ch_cnt) &&
                    readLe(rec, rec_len, roff, att_cnt) &&
                    readLe(rec, rec_len, roff, meta_cnt) &&
                    readLe(rec, rec_len, roff, summary.chunk_count) &&
                    readLe(rec, rec_len, roff, summary.start_time_ns) &&
                    readLe(rec, rec_len, roff, summary.end_time_ns)) {
                    uint32_t map_bytes = 0;
                    if (readLe(rec, rec_len, roff, map_bytes) && hasBytes(rec_len, roff, map_bytes)) {
                        const size_t map_end = roff + map_bytes;
                        while (hasBytes(map_end, roff, 10)) {
                            uint16_t cid = 0;
                            uint64_t cnt = 0;
                            readLe(rec, rec_len, roff, cid);
                            readLe(rec, rec_len, roff, cnt);
                            summary.channel_message_counts[cid] = cnt;
                        }
                    }
                }
            } else if (op == kOpChunkIndex) {
                if (summary.chunks.size() >= kMaxMcapChunks)
                    throw std::runtime_error("MCAP chunk index count exceeds safety cap");
                McapChunkIndex ci;
                if (readLe(rec, rec_len, roff, ci.start_time_ns) &&
                    readLe(rec, rec_len, roff, ci.end_time_ns) &&
                    readLe(rec, rec_len, roff, ci.chunk_start_offset) &&
                    readLe(rec, rec_len, roff, ci.chunk_length) &&
                    readU16U64Map(rec, rec_len, roff, ci.message_index_offsets) &&
                    readLe(rec, rec_len, roff, ci.message_index_length) &&
                    readString(rec, rec_len, roff, ci.compression) &&
                    readLe(rec, rec_len, roff, ci.compressed_size) &&
                    readLe(rec, rec_len, roff, ci.uncompressed_size)) {
                    if (!seen_chunk_offsets.insert(ci.chunk_start_offset).second)
                        throw std::runtime_error("MCAP summary contains duplicate chunk_start_offset");
                    summary.chunks.push_back(std::move(ci));
                }
            }
        }

        std::sort(summary.chunks.begin(), summary.chunks.end(), [](const auto& a, const auto& b) {
            return a.start_time_ns != b.start_time_ns ? a.start_time_ns < b.start_time_ns
                                                      : a.chunk_start_offset < b.chunk_start_offset;
        });
        return summary;
    }

    McapChannelIndex buildMcapChannelIndex(
        const std::filesystem::path& path,
        const McapSummary& summary,
        const uint16_t channel_id) {
        McapChannelIndex out;
        out.channel_id = channel_id;
        out.start_time_ns = summary.start_time_ns;
        const std::string schema = summary.channelSchemaName(channel_id);
        out.is_foxglove_schema = (schema.find("foxglove") != std::string::npos || schema.empty());

        if (summary.chunks.empty())
            return out;

        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!input)
            throw std::runtime_error("Cannot open MCAP file for indexing: " + core::path_to_utf8(path));
        const auto tell_size = input.tellg();
        if (tell_size < 0)
            throw std::runtime_error("Cannot determine MCAP file size for indexing: " + core::path_to_utf8(path));
        const auto file_size = static_cast<uint64_t>(tell_size);

        bool any_chunk_has_message_indices = false;
        for (const auto& ci : summary.chunks) {
            if (!ci.message_index_offsets.empty()) {
                any_chunk_has_message_indices = true;
                break;
            }
        }

        constexpr size_t kMaxChannelIndexEntries = 10'000'000u;
        constexpr uint64_t kMaxFallbackDecodedBytes = 1024ULL * 1024ULL * 1024ULL;
        if (any_chunk_has_message_indices) {
            for (size_t cidx = 0; cidx < summary.chunks.size(); ++cidx) {
                const auto& ci = summary.chunks[cidx];
                const auto it = ci.message_index_offsets.find(channel_id);
                if (it == ci.message_index_offsets.end())
                    continue;
                const uint64_t off = it->second;
                if (off > file_size || file_size - off < 9)
                    continue;
                input.seekg(static_cast<std::streamoff>(off), std::ios::beg);
                std::array<uint8_t, 9> hdr{};
                input.read(reinterpret_cast<char*>(hdr.data()), 9);
                if (!input || input.gcount() != 9)
                    continue;
                size_t hoff = 0;
                uint8_t op = 0;
                uint64_t rlen = 0;
                readLe(hdr.data(), hdr.size(), hoff, op);
                readLe(hdr.data(), hdr.size(), hoff, rlen);
                if (op != kOpMessageIndex || rlen < 6 || rlen > kMaxMessageIndexBytes ||
                    rlen > file_size - off - 9)
                    continue;
                std::vector<uint8_t> body(static_cast<size_t>(rlen));
                input.read(reinterpret_cast<char*>(body.data()), static_cast<std::streamsize>(rlen));
                if (!input || static_cast<uint64_t>(input.gcount()) != rlen)
                    continue;
                size_t boff = 0;
                uint16_t rec_cid = 0;
                uint32_t records_bytes = 0;
                if (!readLe(body.data(), body.size(), boff, rec_cid) ||
                    !readLe(body.data(), body.size(), boff, records_bytes) ||
                    rec_cid != channel_id ||
                    !hasBytes(body.size(), boff, records_bytes)) {
                    continue;
                }
                const size_t count = records_bytes / 16;
                if (count > kMaxChannelIndexEntries - out.entries.size())
                    throw std::runtime_error("MCAP channel index exceeds cumulative entry cap");
                out.entries.reserve(out.entries.size() + count);
                for (size_t i = 0; i < count; ++i) {
                    uint64_t log_ns = 0;
                    uint64_t msg_off = 0;
                    readLe(body.data(), body.size(), boff, log_ns);
                    readLe(body.data(), body.size(), boff, msg_off);
                    out.entries.push_back({log_ns, cidx, msg_off});
                }
            }
        } else {
            // Fallback for MCAP files written without message index records: scan chunks once.
            uint64_t cumulative_decoded = 0;
            for (size_t cidx = 0; cidx < summary.chunks.size(); ++cidx) {
                const auto decoded = readAndDecodeChunk(input, file_size, summary.chunks[cidx]);
                if (decoded.storage.size() > kMaxFallbackDecodedBytes - cumulative_decoded)
                    throw std::runtime_error("MCAP fallback channel scan exceeds cumulative decoded byte cap");
                cumulative_decoded += decoded.storage.size();
                const uint8_t* ptr = decoded.records_ptr;
                const size_t sz = decoded.records_size;
                size_t p = 0;
                while (hasBytes(sz, p, 9)) {
                    const size_t record_start = p;
                    uint8_t rop = 0;
                    uint64_t rlen = 0;
                    readLe(ptr, sz, p, rop);
                    readLe(ptr, sz, p, rlen);
                    if (!hasBytes(sz, p, rlen))
                        break;
                    if (rop == kOpMessage && rlen >= 22) {
                        size_t moff = p;
                        uint16_t cid = 0;
                        uint32_t seq = 0;
                        uint64_t log_ns = 0;
                        readLe(ptr, sz, moff, cid);
                        readLe(ptr, sz, moff, seq);
                        readLe(ptr, sz, moff, log_ns);
                        if (cid == channel_id) {
                            if (out.entries.size() >= kMaxChannelIndexEntries)
                                throw std::runtime_error("MCAP channel index exceeds cumulative entry cap");
                            out.entries.push_back({log_ns, cidx, static_cast<uint64_t>(record_start)});
                        }
                    }
                    p += static_cast<size_t>(rlen);
                }
            }
        }

        std::stable_sort(out.entries.begin(), out.entries.end(),
                         [](const McapMessageLocation& a, const McapMessageLocation& b) {
                             return a.log_time_ns < b.log_time_ns;
                         });
        return out;
    }

    struct McapRandomReader::Impl {
        std::filesystem::path path;
        uint64_t file_size = 0;
        mutable std::mutex mutex;
        mutable std::ifstream input;
        struct UncompressedRange {
            uint64_t base = 0;
            uint64_t size = 0;
        };
        mutable std::unordered_map<size_t, UncompressedRange> uncompressed_records_range;
        struct CachedChunk {
            size_t chunk_index = 0;
            DecodedChunk chunk;
        };
        mutable std::deque<CachedChunk> zstd_lru;

        explicit Impl(std::filesystem::path p) : path(std::move(p)) {
            input.open(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!input)
                throw std::runtime_error("Cannot open MCAP file for random access: " + core::path_to_utf8(path));
            const auto sz = input.tellg();
            if (sz < 0)
                throw std::runtime_error("Cannot determine MCAP file size: " + core::path_to_utf8(path));
            file_size = static_cast<uint64_t>(sz);
        }

        std::optional<UncompressedRange> recordsRangeForUncompressed(
            const size_t chunk_index, const McapChunkIndex& ci) const {
            if (const auto it = uncompressed_records_range.find(chunk_index);
                it != uncompressed_records_range.end()) {
                return it->second;
            }
            if (ci.chunk_length < 9 + 40 || ci.chunk_start_offset > file_size ||
                ci.chunk_length > file_size - ci.chunk_start_offset) {
                return std::nullopt;
            }
            input.clear();
            input.seekg(static_cast<std::streamoff>(ci.chunk_start_offset), std::ios::beg);
            std::array<uint8_t, 9 + 40> head{};
            input.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
            if (!input || input.gcount() != static_cast<std::streamsize>(head.size()))
                return std::nullopt;
            size_t off = 0;
            uint8_t op = 0;
            uint64_t rlen = 0;
            readLe(head.data(), head.size(), off, op);
            readLe(head.data(), head.size(), off, rlen);
            if (op != kOpChunk || ci.chunk_length < 9 || rlen != ci.chunk_length - 9)
                return std::nullopt;
            // MCAP Chunk payload layout: msg_start(8), msg_end(8), uncompressed_size(8),
            // uncompressed_crc(4), compression_len(4), compression(comp_len), records_len(8).
            uint64_t uncompressed_size = 0;
            uint32_t comp_len = 0;
            uint64_t records_len = 0;
            size_t uoff = 9 + 16;
            readLe(head.data(), head.size(), uoff, uncompressed_size);
            size_t coff = 9 + 28;
            readLe(head.data(), head.size(), coff, comp_len);
            if (comp_len != 0)
                return std::nullopt;
            readLe(head.data(), head.size(), coff, records_len);
            if (uncompressed_size > kMaxChunkBytes || records_len > kMaxChunkBytes)
                return std::nullopt;
            if (records_len != uncompressed_size || ci.uncompressed_size != records_len)
                return std::nullopt;
            const uint64_t header_bytes = 9 + 28 + 4 + 8;
            if (ci.chunk_length < header_bytes)
                return std::nullopt;
            const uint64_t available = ci.chunk_length - header_bytes;
            if (records_len > available)
                return std::nullopt;
            const UncompressedRange range{ci.chunk_start_offset + header_bytes, records_len};
            uncompressed_records_range.emplace(chunk_index, range);
            return range;
        }

        const DecodedChunk* getDecodedChunk(const size_t chunk_index, const McapChunkIndex& ci) const {
            for (auto it = zstd_lru.begin(); it != zstd_lru.end(); ++it) {
                if (it->chunk_index == chunk_index) {
                    if (it != zstd_lru.begin()) {
                        auto item = std::move(*it);
                        zstd_lru.erase(it);
                        zstd_lru.push_front(std::move(item));
                    }
                    return &zstd_lru.front().chunk;
                }
            }
            input.clear();
            auto decoded = readAndDecodeChunk(input, file_size, ci);
            zstd_lru.push_front({chunk_index, std::move(decoded)});
            while (zstd_lru.size() > 4)
                zstd_lru.pop_back();
            return &zstd_lru.front().chunk;
        }
    };

    McapRandomReader::McapRandomReader(std::filesystem::path path, McapSummary summary)
        : impl_(std::make_unique<Impl>(std::move(path))), summary_(std::move(summary)) {}

    McapRandomReader::~McapRandomReader() = default;

    bool McapRandomReader::readMessagePayload(
        const McapMessageLocation& loc,
        std::vector<uint8_t>& payload_out,
        uint64_t* log_time_ns_out) const {
        if (loc.chunk_index >= summary_.chunks.size())
            return false;
        const auto& ci = summary_.chunks[loc.chunk_index];
        std::lock_guard lock(impl_->mutex);

        if (ci.compression.empty()) {
            const auto range = impl_->recordsRangeForUncompressed(loc.chunk_index, ci);
            if (!range)
                return false;
            if (loc.offset_in_chunk_records > range->size ||
                range->size - loc.offset_in_chunk_records < 9) {
                return false;
            }
            const uint64_t msg_pos = range->base + loc.offset_in_chunk_records;
            const uint64_t remaining_after_hdr = range->size - loc.offset_in_chunk_records - 9;

            impl_->input.clear();
            impl_->input.seekg(static_cast<std::streamoff>(msg_pos), std::ios::beg);
            std::array<uint8_t, 9> hdr{};
            impl_->input.read(reinterpret_cast<char*>(hdr.data()), 9);
            if (!impl_->input || impl_->input.gcount() != 9)
                return false;
            size_t hoff = 0;
            uint8_t op = 0;
            uint64_t rlen = 0;
            readLe(hdr.data(), hdr.size(), hoff, op);
            readLe(hdr.data(), hdr.size(), hoff, rlen);
            if (op != kOpMessage || rlen < 22 || rlen > kMaxChunkBytes || rlen > remaining_after_hdr)
                return false;

            std::array<uint8_t, 22> mhdr{};
            impl_->input.read(reinterpret_cast<char*>(mhdr.data()), 22);
            if (!impl_->input || impl_->input.gcount() != 22)
                return false;
            if (log_time_ns_out) {
                size_t moff = 6;
                readLe(mhdr.data(), mhdr.size(), moff, *log_time_ns_out);
            }
            const size_t data_len = static_cast<size_t>(rlen - 22);
            payload_out.resize(data_len);
            if (data_len > 0) {
                impl_->input.read(reinterpret_cast<char*>(payload_out.data()), static_cast<std::streamsize>(data_len));
                if (!impl_->input || static_cast<size_t>(impl_->input.gcount()) != data_len)
                    return false;
            }
            return true;
        }

        const DecodedChunk* decoded = impl_->getDecodedChunk(loc.chunk_index, ci);
        if (!decoded)
            return false;
        const uint8_t* ptr = decoded->records_ptr;
        const size_t sz = decoded->records_size;
        if (loc.offset_in_chunk_records >= sz)
            return false;
        size_t p = static_cast<size_t>(loc.offset_in_chunk_records);
        uint8_t op = 0;
        uint64_t rlen = 0;
        if (!readLe(ptr, sz, p, op) || !readLe(ptr, sz, p, rlen) || op != kOpMessage || rlen < 22 ||
            !hasBytes(sz, p, rlen)) {
            return false;
        }
        if (log_time_ns_out) {
            size_t moff = p + 6;
            readLe(ptr, sz, moff, *log_time_ns_out);
        }
        const size_t data_len = static_cast<size_t>(rlen - 22);
        payload_out.assign(ptr + p + 22, ptr + p + 22 + data_len);
        return true;
    }

    bool McapRandomReader::readCompressedImage(
        const McapChannelIndex& index,
        const size_t frame_index,
        Ros1CompressedImage& out) const {
        if (frame_index >= index.entries.size())
            return false;
        std::vector<uint8_t> payload;
        if (!readMessagePayload(index.entries[frame_index], payload))
            return false;
        return decodeRos1CompressedImage(payload, index.is_foxglove_schema, out);
    }

    void streamMcapMessages(
        const std::filesystem::path& path,
        const McapSummary& summary,
        const std::vector<uint16_t>& wanted_channels,
        const std::function<bool(const McapMessageView&)>& callback,
        const std::stop_token stop) {
        if (summary.chunks.empty())
            throw std::runtime_error("MCAP file has no chunk index; recover or re-index the recording");

        std::ifstream input(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!input)
            throw std::runtime_error("Cannot open MCAP file for streaming: " + core::path_to_utf8(path));
        const auto tell_size = input.tellg();
        if (tell_size < 0)
            throw std::runtime_error("Cannot determine MCAP file size for streaming: " + core::path_to_utf8(path));
        const auto file_size = static_cast<uint64_t>(tell_size);

        auto channel_wanted = [&](const uint16_t cid) {
            if (wanted_channels.empty())
                return true;
            return std::find(wanted_channels.begin(), wanted_channels.end(), cid) != wanted_channels.end();
        };

        // Group chunks whose [start_time_ns, end_time_ns] intervals overlap so messages across
        // overlapping chunks (and unsorted intra-chunk messages) are emitted in strict log_time order.
        struct DecodedGroup {
            std::vector<DecodedChunk> chunks;
            std::vector<IndexedMessage> msgs;
        };

        struct CarryoverChunk {
            size_t index = 0;
            DecodedChunk chunk;
        };
        std::optional<CarryoverChunk> carryover;

        auto decodeNextGroup = [&](std::ifstream& in,
                                   ZSTD_DCtx* const dctx,
                                   std::vector<uint8_t>& raw_scratch,
                                   size_t& idx,
                                   const std::function<bool()>& should_stop) -> std::optional<DecodedGroup> {
            if (idx >= summary.chunks.size() || should_stop())
                return std::nullopt;

            DecodedGroup group;
            uint64_t max_end_ns = summary.chunks[idx].end_time_ns;
            uint64_t actual_bytes = 0;

            for (size_t k = idx; k < summary.chunks.size(); ++k) {
                if (k > idx && summary.chunks[k].start_time_ns > max_end_ns)
                    break;
                if (should_stop())
                    return std::nullopt;

                DecodedChunk decoded;
                if (carryover && carryover->index == k) {
                    decoded = std::move(carryover->chunk);
                    carryover.reset();
                } else {
                    decoded = readAndDecodeChunk(in, file_size, summary.chunks[k], dctx, &raw_scratch);
                }

                const uint64_t chunk_mem = std::max<uint64_t>(decoded.storage.size(), decoded.records_size);
                if (!group.chunks.empty() &&
                    (chunk_mem > kMaxOverlapBufferBytes || actual_bytes > kMaxOverlapBufferBytes - chunk_mem)) {
                    carryover = CarryoverChunk{k, std::move(decoded)};
                    break;
                }

                actual_bytes += chunk_mem;
                max_end_ns = std::max(max_end_ns, summary.chunks[k].end_time_ns);
                const size_t slot = group.chunks.size();
                group.chunks.push_back(std::move(decoded));
                collectWantedMessages(group.chunks[slot], slot, channel_wanted, group.msgs);
                idx = k + 1;
            }

            std::stable_sort(group.msgs.begin(), group.msgs.end(), [](const IndexedMessage& a, const IndexedMessage& b) {
                return a.log_time_ns < b.log_time_ns;
            });
            return group;
        };

        auto emitGroup = [&](const DecodedGroup& group) -> bool {
            for (const auto& m : group.msgs) {
                if (stop.stop_requested())
                    return false;
                McapMessageView view;
                view.channel_id = m.channel_id;
                view.sequence = m.sequence;
                view.log_time_ns = m.log_time_ns;
                view.publish_time_ns = m.publish_time_ns;
                view.data = std::span<const uint8_t>(
                    group.chunks[m.chunk_slot].records_ptr + m.data_offset, m.data_size);
                if (!callback(view))
                    return false;
            }
            return true;
        };

        // Fast single-chunk path (avoids thread overhead on tiny recordings/tests).
        if (summary.chunks.size() <= 1) {
            std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
            std::vector<uint8_t> raw_scratch;
            size_t idx = 0;
            while (auto group = decodeNextGroup(input, dctx.get(), raw_scratch, idx,
                                                [&] { return stop.stop_requested(); })) {
                if (!emitGroup(*group))
                    return;
            }
            return;
        }

        // Double-buffered background prefetch: overlaps disk I/O + zstd decompression + sorting
        // with downstream SLAM processing while keeping bounded prefetch memory (<= 2 groups).
        constexpr size_t kMaxBufferedGroups = 2;
        std::mutex q_mtx;
        std::condition_variable q_cv;
        std::deque<DecodedGroup> ready_queue;
        bool producer_done = false;
        std::atomic<bool> consumer_stopped{false};
        std::exception_ptr prod_error;

        std::jthread producer([&] {
            try {
                std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> dctx(ZSTD_createDCtx(), &ZSTD_freeDCtx);
                std::vector<uint8_t> raw_scratch;
                size_t idx = 0;
                const auto should_stop = [&] {
                    return stop.stop_requested() || consumer_stopped.load(std::memory_order_relaxed);
                };
                while (!should_stop()) {
                    auto group = decodeNextGroup(input, dctx.get(), raw_scratch, idx, should_stop);
                    if (!group)
                        break;
                    std::unique_lock lock(q_mtx);
                    q_cv.wait(lock, [&] { return ready_queue.size() < kMaxBufferedGroups || should_stop(); });
                    if (should_stop())
                        break;
                    ready_queue.push_back(std::move(*group));
                    lock.unlock();
                    q_cv.notify_one();
                }
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): forward producer exception to caller via std::exception_ptr
                std::lock_guard lock(q_mtx);
                prod_error = std::current_exception();
            }
            {
                std::lock_guard lock(q_mtx);
                producer_done = true;
            }
            q_cv.notify_all();
        });

        // Ensure producer wakes and exits cleanly even if callback throws.
        struct StopGuard {
            std::atomic<bool>& flag;
            std::mutex& mtx;
            std::condition_variable& cv;
            ~StopGuard() {
                flag.store(true, std::memory_order_relaxed);
                {
                    std::lock_guard lock(mtx);
                }
                cv.notify_all();
            }
        } stop_guard{consumer_stopped, q_mtx, q_cv};

        while (true) {
            DecodedGroup group;
            {
                std::unique_lock lock(q_mtx);
                q_cv.wait(lock, [&] {
                    return !ready_queue.empty() || producer_done || stop.stop_requested();
                });
                if (ready_queue.empty()) {
                    if (prod_error && !stop.stop_requested())
                        std::rethrow_exception(prod_error);
                    break;
                }
                group = std::move(ready_queue.front());
                ready_queue.pop_front();
            }
            q_cv.notify_one();
            if (!emitGroup(group)) {
                consumer_stopped.store(true, std::memory_order_relaxed);
                q_cv.notify_all();
                break;
            }
        }
    }

    bool decodeRos1Imu(const std::span<const uint8_t> payload, Ros1ImuSample& out,
                       std::string* const frame_id_out) noexcept {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t seq = 0, sec = 0, nsec = 0;
        if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec))
            return false;
        (void)seq;
        if (frame_id_out) {
            uint32_t flen = 0;
            if (!readLe(p, n, off, flen) || !hasBytes(n, off, flen))
                return false;
            if (frame_id_out->empty() && flen > 0)
                frame_id_out->assign(reinterpret_cast<const char*>(p + off), flen);
            off += flen;
        } else if (!skipString(p, n, off)) {
            return false;
        }
        // Skip orientation (4*double = 32) + orientation_covariance (9*double = 72)
        constexpr size_t kImuBodyBytes = 32 + 72 + 24 + 72 + 24;
        if (!hasBytes(n, off, kImuBodyBytes))
            return false;
        off += 32 + 72;
        for (int i = 0; i < 3; ++i)
            readLe(p, n, off, out.gyro[i]);
        off += 72; // angular_velocity_covariance
        for (int i = 0; i < 3; ++i)
            readLe(p, n, off, out.accel[i]);
        out.timestamp_ns = uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
        return std::isfinite(out.gyro[0]) && std::isfinite(out.gyro[1]) && std::isfinite(out.gyro[2]) &&
               std::isfinite(out.accel[0]) && std::isfinite(out.accel[1]) && std::isfinite(out.accel[2]);
    }

    bool decodeRos1LivoxCustomMsg(const std::span<const uint8_t> payload, LivoxLidarScan& out) {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t seq = 0, sec = 0, nsec = 0;
        if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec))
            return false;
        (void)seq;
        if (!skipString(p, n, off))
            return false;
        uint64_t timebase = 0;
        uint32_t point_num = 0;
        uint8_t lidar_id = 0;
        if (!readLe(p, n, off, timebase) || !readLe(p, n, off, point_num) || !readLe(p, n, off, lidar_id))
            return false;
        (void)point_num;
        (void)lidar_id;
        if (!hasBytes(n, off, 3 + 4))
            return false;
        off += 3; // uint8[3] rsvd
        uint32_t arr_len = 0;
        readLe(p, n, off, arr_len);
        constexpr size_t kPointStride = 19;
        if (static_cast<size_t>(arr_len) > (n - off) / kPointStride)
            return false;

        out.header_timestamp_ns = uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
        out.timebase_fell_back_to_header = false;
        if (timebase == 0) {
            out.timebase_ns = out.header_timestamp_ns;
            out.timebase_fell_back_to_header = true;
        } else if (out.header_timestamp_ns > 0) {
            const uint64_t skew = timebase > out.header_timestamp_ns
                                      ? (timebase - out.header_timestamp_ns)
                                      : (out.header_timestamp_ns - timebase);
            if (skew > kMaxTimebaseClockSkewNs) {
                out.timebase_ns = out.header_timestamp_ns;
                out.timebase_fell_back_to_header = true;
            } else {
                out.timebase_ns = timebase;
            }
        } else {
            out.timebase_ns = timebase;
        }

        out.points.resize(arr_len);
        for (uint32_t i = 0; i < arr_len; ++i) {
            const uint8_t* q = p + off + size_t(i) * kPointStride;
            LivoxPoint pt;
            std::memcpy(&pt.offset_time_ns, q + 0, 4);
            std::memcpy(&pt.x, q + 4, 4);
            std::memcpy(&pt.y, q + 8, 4);
            std::memcpy(&pt.z, q + 12, 4);
            pt.reflectivity = q[16];
            pt.tag = q[17];
            pt.line = q[18];
            out.points[i] = pt;
        }
        return true;
    }

    bool decodeRos1CompressedImage(const std::span<const uint8_t> payload, const bool is_foxglove_schema,
                                   Ros1CompressedImage& out) {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t sec = 0, nsec = 0;
        if (is_foxglove_schema) {
            // foxglove_msgs/CompressedImage: time timestamp, string frame_id, uint8[] data, string format
            if (!readLe(p, n, off, sec) || !readLe(p, n, off, nsec) || !skipString(p, n, off))
                return false;
            uint32_t data_len = 0;
            if (!readLe(p, n, off, data_len) || !hasBytes(n, off, data_len))
                return false;
            out.data.assign(p + off, p + off + data_len);
            off += data_len;
            if (!readString(p, n, off, out.format))
                out.format = "jpeg";
        } else {
            // sensor_msgs/CompressedImage: Header(seq, sec, nsec, frame_id), string format, uint8[] data
            uint32_t seq = 0;
            if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec) ||
                !skipString(p, n, off) || !readString(p, n, off, out.format))
                return false;
            (void)seq;
            uint32_t data_len = 0;
            if (!readLe(p, n, off, data_len) || !hasBytes(n, off, data_len))
                return false;
            out.data.assign(p + off, p + off + data_len);
        }
        out.timestamp_ns = uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
        return !out.data.empty();
    }

    bool decodeRos1String(const std::span<const uint8_t> payload, std::string& out) {
        size_t off = 0;
        return readString(payload.data(), payload.size(), off, out);
    }

    namespace {
        struct CdrLeReader {
            std::span<const uint8_t> buf;
            size_t pos = 4;

            bool align(const size_t a) noexcept {
                if (pos < 4)
                    return false;
                const size_t rem = (pos - 4) % a;
                if (rem != 0)
                    pos += (a - rem);
                return pos <= buf.size();
            }

            template <typename T>
            bool read(T& out) noexcept {
                if (!align(sizeof(T)) || !hasBytes(buf.size(), pos, sizeof(T)))
                    return false;
                std::memcpy(&out, buf.data() + pos, sizeof(T));
                pos += sizeof(T);
                return true;
            }

            bool readString(std::string& out) {
                uint32_t len = 0;
                if (!read(len) || !hasBytes(buf.size(), pos, len))
                    return false;
                const size_t slen = (len > 0 && buf[pos + len - 1] == 0) ? (len - 1) : len;
                out.assign(reinterpret_cast<const char*>(buf.data() + pos), slen);
                pos += len;
                return true;
            }

            bool skipString() noexcept {
                uint32_t len = 0;
                if (!read(len) || !hasBytes(buf.size(), pos, len))
                    return false;
                pos += len;
                return true;
            }
        };

        bool isFiniteVec3(const std::array<double, 3>& v) noexcept {
            return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
        }

        bool isFiniteQuat(const std::array<double, 4>& q) noexcept {
            const double n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            return std::isfinite(n2) && n2 > 1e-12;
        }
    } // namespace

    bool decodeRos1RawImage(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                            RosRawImage& out) noexcept {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t seq = 0, sec = 0, nsec = 0;
        if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec) ||
            !skipString(p, n, off)) {
            return false;
        }
        (void)seq;
        uint32_t height = 0, width = 0, enc_len = 0, step = 0, data_len = 0;
        uint8_t is_bigendian = 0;
        if (!readLe(p, n, off, height) || !readLe(p, n, off, width) || !readLe(p, n, off, enc_len) ||
            !hasBytes(n, off, enc_len)) {
            return false;
        }
        const size_t enc_off = off;
        off += enc_len;
        if (!readLe(p, n, off, is_bigendian) || !readLe(p, n, off, step) || !readLe(p, n, off, data_len) ||
            !hasBytes(n, off, data_len)) {
            return false;
        }
        (void)is_bigendian;
        if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
            uint64_t(step) * uint64_t(height) > 256ULL * 1024ULL * 1024ULL ||
            uint64_t(step) * uint64_t(height) > data_len) {
            return false;
        }
        out.timestamp_ns = (sec > 0 || nsec > 0)
                               ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                               : fallback_log_ns;
        out.width = width;
        out.height = height;
        out.step = step;
        out.encoding.assign(reinterpret_cast<const char*>(p + enc_off), enc_len);
        out.data = payload.subspan(off, data_len);
        return true;
    }

    bool decodeRos1Odometry(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                            RosOdometrySample& out) {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t seq = 0, sec = 0, nsec = 0;
        if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec) ||
            !readString(p, n, off, out.frame_id) || !readString(p, n, off, out.child_frame_id)) {
            return false;
        }
        (void)seq;
        // PoseWithCovariance: 3*f64 pos + 4*f64 quat + 36*f64 cov = 344 bytes
        if (!hasBytes(n, off, (3 + 4 + 36) * 8))
            return false;
        for (int i = 0; i < 3; ++i)
            readLe(p, n, off, out.position[i]);
        for (int i = 0; i < 4; ++i)
            readLe(p, n, off, out.quat_xyzw[i]);
        off += 36 * 8;
        // Optional TwistWithCovariance: 3*f64 lin + 3*f64 ang + 36*f64 cov
        out.linear_vel = {0.0, 0.0, 0.0};
        out.angular_vel = {0.0, 0.0, 0.0};
        if (hasBytes(n, off, 6 * 8)) {
            for (int i = 0; i < 3; ++i)
                readLe(p, n, off, out.linear_vel[i]);
            for (int i = 0; i < 3; ++i)
                readLe(p, n, off, out.angular_vel[i]);
            if (!isFiniteVec3(out.linear_vel))
                out.linear_vel = {0.0, 0.0, 0.0};
            if (!isFiniteVec3(out.angular_vel))
                out.angular_vel = {0.0, 0.0, 0.0};
        }
        out.timestamp_ns = (sec > 0 || nsec > 0)
                               ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                               : fallback_log_ns;
        return isFiniteVec3(out.position) && isFiniteQuat(out.quat_xyzw);
    }

    bool decodeRos1CameraInfo(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                              RosCameraInfo& out) {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t seq = 0, sec = 0, nsec = 0;
        if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec) ||
            !readString(p, n, off, out.frame_id)) {
            return false;
        }
        (void)seq;
        if (!readLe(p, n, off, out.height) || !readLe(p, n, off, out.width) ||
            !readString(p, n, off, out.distortion_model)) {
            return false;
        }
        uint32_t d_len = 0;
        if (!readLe(p, n, off, d_len) || d_len > 64 || !hasBytes(n, off, uint64_t(d_len) * 8 + 9 * 8))
            return false;
        out.D.resize(d_len);
        for (uint32_t i = 0; i < d_len; ++i) {
            readLe(p, n, off, out.D[i]);
            if (!std::isfinite(out.D[i]))
                return false;
        }
        for (size_t i = 0; i < 9; ++i) {
            readLe(p, n, off, out.K[i]);
            if (!std::isfinite(out.K[i]))
                return false;
        }
        out.timestamp_ns = (sec > 0 || nsec > 0)
                               ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                               : fallback_log_ns;
        return out.width > 0 && out.height > 0 && out.width <= 16384 && out.height <= 16384 &&
               out.K[0] > 0.0 && out.K[4] > 0.0;
    }

    bool decodeRos1TfMessage(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                             std::vector<RosTransformStamped>& out) {
        size_t off = 0;
        const uint8_t* p = payload.data();
        const size_t n = payload.size();
        uint32_t count = 0;
        if (!readLe(p, n, off, count) || count == 0 || count > 4096)
            return false;
        out.clear();
        out.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            RosTransformStamped tf;
            uint32_t seq = 0, sec = 0, nsec = 0;
            if (!readLe(p, n, off, seq) || !readLe(p, n, off, sec) || !readLe(p, n, off, nsec) ||
                !readString(p, n, off, tf.parent_frame) || !readString(p, n, off, tf.child_frame) ||
                !hasBytes(n, off, 7 * 8)) {
                return false;
            }
            (void)seq;
            for (int k = 0; k < 3; ++k)
                readLe(p, n, off, tf.translation[k]);
            for (int k = 0; k < 4; ++k)
                readLe(p, n, off, tf.quat_xyzw[k]);
            tf.timestamp_ns = (sec > 0 || nsec > 0)
                                  ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                                  : fallback_log_ns;
            if (!tf.parent_frame.empty() && !tf.child_frame.empty() &&
                isFiniteVec3(tf.translation) && isFiniteQuat(tf.quat_xyzw)) {
                out.push_back(std::move(tf));
            }
        }
        return !out.empty();
    }

    bool decodeRos2RawImageCdr(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                               RosRawImage& out) noexcept {
        if (payload.size() < 28 || payload[0] != 0x00 || payload[1] != 0x01)
            return false;
        CdrLeReader r{payload, 4};
        int32_t sec = 0;
        uint32_t nsec = 0, height = 0, width = 0, step = 0, data_len = 0;
        uint8_t is_bigendian = 0;
        if (!r.read(sec) || !r.read(nsec) || !r.skipString() ||
            !r.read(height) || !r.read(width)) {
            return false;
        }
        uint32_t enc_len = 0;
        if (!r.read(enc_len) || !hasBytes(payload.size(), r.pos, enc_len))
            return false;
        const size_t enc_off = r.pos;
        const size_t enc_slen = (enc_len > 0 && payload[enc_off + enc_len - 1] == 0) ? (enc_len - 1) : enc_len;
        r.pos += enc_len;
        if (!r.read(is_bigendian) || !r.read(step) || !r.read(data_len) ||
            !hasBytes(payload.size(), r.pos, data_len)) {
            return false;
        }
        (void)is_bigendian;
        if (width == 0 || height == 0 || width > 16384 || height > 16384 ||
            uint64_t(step) * uint64_t(height) > 256ULL * 1024ULL * 1024ULL ||
            uint64_t(step) * uint64_t(height) > data_len) {
            return false;
        }
        out.timestamp_ns = (sec > 0 || (sec == 0 && nsec > 0))
                               ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                               : fallback_log_ns;
        out.width = width;
        out.height = height;
        out.step = step;
        out.encoding.assign(reinterpret_cast<const char*>(payload.data() + enc_off), enc_slen);
        out.data = payload.subspan(r.pos, data_len);
        return true;
    }

    bool decodeRos2OdometryCdr(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                               RosOdometrySample& out) {
        if (payload.size() < 360 || payload[0] != 0x00 || payload[1] != 0x01)
            return false;
        CdrLeReader r{payload, 4};
        int32_t sec = 0;
        uint32_t nsec = 0;
        if (!r.read(sec) || !r.read(nsec) || !r.readString(out.frame_id) ||
            !r.readString(out.child_frame_id)) {
            return false;
        }
        for (int i = 0; i < 3; ++i)
            if (!r.read(out.position[i]))
                return false;
        for (int i = 0; i < 4; ++i)
            if (!r.read(out.quat_xyzw[i]))
                return false;
        double skip = 0.0;
        for (int i = 0; i < 36; ++i)
            if (!r.read(skip))
                return false;
        out.linear_vel = {0.0, 0.0, 0.0};
        out.angular_vel = {0.0, 0.0, 0.0};
        if (r.align(8) && hasBytes(payload.size(), r.pos, 6 * 8)) {
            for (int i = 0; i < 3; ++i)
                r.read(out.linear_vel[i]);
            for (int i = 0; i < 3; ++i)
                r.read(out.angular_vel[i]);
            if (!isFiniteVec3(out.linear_vel))
                out.linear_vel = {0.0, 0.0, 0.0};
            if (!isFiniteVec3(out.angular_vel))
                out.angular_vel = {0.0, 0.0, 0.0};
        }
        out.timestamp_ns = (sec > 0 || (sec == 0 && nsec > 0))
                               ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                               : fallback_log_ns;
        return isFiniteVec3(out.position) && isFiniteQuat(out.quat_xyzw);
    }

    bool decodeRos2CameraInfoCdr(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                                 RosCameraInfo& out) {
        if (payload.size() < 96 || payload[0] != 0x00 || payload[1] != 0x01)
            return false;
        CdrLeReader r{payload, 4};
        int32_t sec = 0;
        uint32_t nsec = 0;
        if (!r.read(sec) || !r.read(nsec) || !r.readString(out.frame_id) ||
            !r.read(out.height) || !r.read(out.width) || !r.readString(out.distortion_model)) {
            return false;
        }
        uint32_t d_len = 0;
        if (!r.read(d_len) || d_len > 64)
            return false;
        out.D.resize(d_len);
        for (uint32_t i = 0; i < d_len; ++i) {
            if (!r.read(out.D[i]) || !std::isfinite(out.D[i]))
                return false;
        }
        for (size_t i = 0; i < 9; ++i) {
            if (!r.read(out.K[i]) || !std::isfinite(out.K[i]))
                return false;
        }
        out.timestamp_ns = (sec > 0 || (sec == 0 && nsec > 0))
                               ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                               : fallback_log_ns;
        return out.width > 0 && out.height > 0 && out.width <= 16384 && out.height <= 16384 &&
               out.K[0] > 0.0 && out.K[4] > 0.0;
    }

    bool decodeRos2TfMessageCdr(const std::span<const uint8_t> payload, const uint64_t fallback_log_ns,
                                std::vector<RosTransformStamped>& out) {
        if (payload.size() < 16 || payload[0] != 0x00 || payload[1] != 0x01)
            return false;
        CdrLeReader r{payload, 4};
        uint32_t count = 0;
        if (!r.read(count) || count == 0 || count > 4096)
            return false;
        out.clear();
        out.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            RosTransformStamped tf;
            int32_t sec = 0;
            uint32_t nsec = 0;
            if (!r.read(sec) || !r.read(nsec) || !r.readString(tf.parent_frame) ||
                !r.readString(tf.child_frame)) {
                return false;
            }
            for (int k = 0; k < 3; ++k)
                if (!r.read(tf.translation[k]))
                    return false;
            for (int k = 0; k < 4; ++k)
                if (!r.read(tf.quat_xyzw[k]))
                    return false;
            tf.timestamp_ns = (sec > 0 || (sec == 0 && nsec > 0))
                                  ? (uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec))
                                  : fallback_log_ns;
            if (!tf.parent_frame.empty() && !tf.child_frame.empty() &&
                isFiniteVec3(tf.translation) && isFiniteQuat(tf.quat_xyzw)) {
                out.push_back(std::move(tf));
            }
        }
        return !out.empty();
    }

} // namespace lfs::io
