/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "io/rosbag_reader.hpp"

#include "io/mcap_reader.hpp"

#include <bzlib.h>
#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace lfs::io {
    namespace {
        constexpr std::string_view kRosbagMagic = "#ROSBAG V2.0\n";
        constexpr uint8_t kOpMsgData = 0x02;
        constexpr uint8_t kOpBagHeader = 0x03;
        constexpr uint8_t kOpIndexData = 0x04;
        constexpr uint8_t kOpChunk = 0x05;
        constexpr uint8_t kOpChunkInfo = 0x06;
        constexpr uint8_t kOpConnection = 0x07;

        constexpr uint32_t kMaxHeaderBytes = 16u * 1024u * 1024u;
        constexpr uint64_t kMaxChunkBytes = 256ULL * 1024ULL * 1024ULL;
        constexpr uint64_t kMaxTotalDecodedIndexBytes = 1024ULL * 1024ULL * 1024ULL;
        constexpr size_t kMaxConnections = 4096u;
        constexpr size_t kMaxChunks = 1'000'000u;
        constexpr uint32_t kMaxIndexEntries = 10'000'000u;
        constexpr size_t kUnchunkedMarker = std::numeric_limits<size_t>::max();

        [[nodiscard]] bool hasBytes(const size_t size, const size_t off, const uint64_t count) noexcept {
            return off <= size && count <= static_cast<uint64_t>(size - off);
        }

        template <typename T>
        bool readLe(const uint8_t* p, const size_t n, size_t& off, T& out) noexcept {
            if (!hasBytes(n, off, sizeof(T)))
                return false;
            std::memcpy(&out, p + off, sizeof(T));
            off += sizeof(T);
            return true;
        }

        bool readFileLeU32(std::ifstream& in, uint32_t& out) noexcept {
            std::array<uint8_t, 4> b{};
            in.read(reinterpret_cast<char*>(b.data()), 4);
            if (!in || in.gcount() != 4)
                return false;
            std::memcpy(&out, b.data(), 4);
            return true;
        }

        struct HeaderFields {
            std::map<std::string, std::vector<uint8_t>, std::less<>> fields;

            std::optional<uint8_t> getU8(std::string_view key) const noexcept {
                const auto it = fields.find(key);
                if (it == fields.end() || it->second.size() != 1)
                    return std::nullopt;
                return it->second[0];
            }

            std::optional<uint32_t> getU32(std::string_view key) const noexcept {
                const auto it = fields.find(key);
                if (it == fields.end() || it->second.size() != 4)
                    return std::nullopt;
                uint32_t v = 0;
                std::memcpy(&v, it->second.data(), 4);
                return v;
            }

            std::optional<uint64_t> getU64(std::string_view key) const noexcept {
                const auto it = fields.find(key);
                if (it == fields.end() || it->second.size() != 8)
                    return std::nullopt;
                uint64_t v = 0;
                std::memcpy(&v, it->second.data(), 8);
                return v;
            }

            std::optional<uint64_t> getTimeNs(std::string_view key) const noexcept {
                const auto it = fields.find(key);
                if (it == fields.end() || it->second.size() != 8)
                    return std::nullopt;
                uint32_t sec = 0, nsec = 0;
                std::memcpy(&sec, it->second.data(), 4);
                std::memcpy(&nsec, it->second.data() + 4, 4);
                return uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
            }

            std::string getString(std::string_view key) const {
                const auto it = fields.find(key);
                if (it == fields.end())
                    return {};
                return std::string(reinterpret_cast<const char*>(it->second.data()), it->second.size());
            }
        };

        bool parseHeaderFields(std::span<const uint8_t> buf, HeaderFields& out) {
            out.fields.clear();
            size_t pos = 0;
            while (pos < buf.size()) {
                uint32_t flen = 0;
                if (!readLe(buf.data(), buf.size(), pos, flen) || !hasBytes(buf.size(), pos, flen))
                    return false;
                const uint8_t* fptr = buf.data() + pos;
                pos += flen;
                const uint8_t* eq = static_cast<const uint8_t*>(std::memchr(fptr, '=', flen));
                if (!eq || eq == fptr)
                    return false;
                std::string key(reinterpret_cast<const char*>(fptr), static_cast<size_t>(eq - fptr));
                const uint8_t* val_start = eq + 1;
                const size_t val_len = static_cast<size_t>((fptr + flen) - val_start);
                out.fields.emplace(std::move(key), std::vector<uint8_t>(val_start, val_start + val_len));
            }
            return true;
        }

        struct BagRecordHeader {
            HeaderFields header;
            uint32_t data_len = 0;
            uint64_t data_offset = 0;
            uint64_t next_record_offset = 0;
        };

        bool readBagRecordHeader(std::ifstream& in, const uint64_t file_size,
                                 const uint64_t offset, BagRecordHeader& out) {
            if (offset > file_size || file_size - offset < 8)
                return false;
            in.clear();
            in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            uint32_t hlen = 0;
            if (!readFileLeU32(in, hlen) || hlen > kMaxHeaderBytes ||
                uint64_t(hlen) + 8 > file_size - offset)
                return false;
            std::vector<uint8_t> hbuf(hlen);
            if (hlen > 0) {
                in.read(reinterpret_cast<char*>(hbuf.data()), static_cast<std::streamsize>(hlen));
                if (!in || static_cast<uint32_t>(in.gcount()) != hlen)
                    return false;
            }
            if (!parseHeaderFields(hbuf, out.header))
                return false;
            if (!readFileLeU32(in, out.data_len))
                return false;
            out.data_offset = offset + 4 + hlen + 4;
            if (uint64_t(out.data_len) > file_size - out.data_offset)
                return false;
            out.next_record_offset = out.data_offset + out.data_len;
            return true;
        }

        bool parseConnectionRecord(const HeaderFields& rec_hdr,
                                   std::span<const uint8_t> data,
                                   RosbagConnection& out) {
            const auto conn = rec_hdr.getU32("conn");
            if (!conn)
                return false;
            HeaderFields inner;
            if (!parseHeaderFields(data, inner))
                return false;
            out.id = *conn;
            out.topic = rec_hdr.getString("topic");
            if (out.topic.empty())
                out.topic = inner.getString("topic");
            out.type = inner.getString("type");
            out.md5sum = inner.getString("md5sum");
            return !out.topic.empty();
        }

        std::vector<uint8_t> decompressBz2Bounded(std::span<const uint8_t> compressed,
                                                  const std::optional<uint32_t> declared_size,
                                                  const uint64_t max_allowed_bytes = kMaxChunkBytes) {
            const uint64_t effective_cap = std::min<uint64_t>(kMaxChunkBytes, max_allowed_bytes);
            if (declared_size && static_cast<uint64_t>(*declared_size) > effective_cap)
                throw std::runtime_error("ROS1 bag bz2 chunk declared size exceeds memory budget");
            if (compressed.size() > static_cast<size_t>(kMaxChunkBytes) ||
                compressed.size() > std::numeric_limits<unsigned int>::max()) {
                throw std::runtime_error("ROS1 bag bz2 compressed payload exceeds safety cap");
            }
            const size_t max_out = declared_size ? static_cast<size_t>(*declared_size)
                                                 : static_cast<size_t>(effective_cap);
            bz_stream strm{};
            if (BZ2_bzDecompressInit(&strm, 0, 0) != BZ_OK)
                throw std::runtime_error("Failed to initialize bzip2 decoder for ROS1 bag");
            struct BzGuard {
                bz_stream& s;
                ~BzGuard() { BZ2_bzDecompressEnd(&s); }
            } guard{strm};

            // Allocate at least 1 probe byte when declared_size == 0 so BZ2 can detect any illegal nonempty output.
            const size_t initial_alloc = declared_size
                                             ? std::max<size_t>(static_cast<size_t>(*declared_size), 1u)
                                             : std::max<size_t>(1u, std::min<size_t>(65536u, max_out));
            std::vector<uint8_t> out(initial_alloc);
            strm.next_in = reinterpret_cast<char*>(const_cast<uint8_t*>(compressed.data()));
            strm.avail_in = static_cast<unsigned int>(compressed.size());

            size_t total = 0;
            while (true) {
                if (total >= out.size()) {
                    if (out.size() >= max_out)
                        throw std::runtime_error("ROS1 bag bz2 decompressed data exceeds declared/maximum chunk size");
                    out.resize(std::min(max_out, out.size() * 2));
                }
                const size_t room = (max_out == 0) ? 1u : (out.size() - total);
                strm.next_out = reinterpret_cast<char*>(out.data() + total);
                strm.avail_out = static_cast<unsigned int>(std::min<size_t>(
                    room, std::numeric_limits<unsigned int>::max()));
                const int ret = BZ2_bzDecompress(&strm);
                const size_t produced = room - strm.avail_out;
                total += produced;
                if (total > max_out)
                    throw std::runtime_error("ROS1 bag bz2 decompressed data exceeds declared chunk size");
                if (ret == BZ_STREAM_END)
                    break;
                if (ret != BZ_OK)
                    throw std::runtime_error("Corrupt bzip2 stream inside ROS1 bag chunk");
                if (strm.avail_in == 0 && strm.avail_out > 0)
                    throw std::runtime_error("Truncated bzip2 stream inside ROS1 bag chunk");
            }
            if (strm.avail_in != 0)
                throw std::runtime_error("ROS1 bag bz2 chunk contains trailing data after bzip2 stream end");
            if (declared_size && total != static_cast<size_t>(*declared_size))
                throw std::runtime_error("ROS1 bag bz2 decompressed size does not match declared chunk size");
            out.resize(total);
            return out;
        }

        std::vector<uint8_t> readAndDecodeRosbagChunk(std::ifstream& in,
                                                      const uint64_t file_size,
                                                      const RosbagChunkInfo& ci,
                                                      const uint64_t max_allowed_bytes = kMaxChunkBytes) {
            const uint64_t effective_cap = std::min<uint64_t>(kMaxChunkBytes, max_allowed_bytes);
            BagRecordHeader hdr;
            if (!readBagRecordHeader(in, file_size, ci.chunk_pos, hdr))
                throw std::runtime_error("Cannot read ROS1 bag chunk header");
            if (hdr.header.getU8("op") != kOpChunk)
                throw std::runtime_error("Expected ROS1 bag chunk record at indexed offset");
            if (hdr.data_len > kMaxChunkBytes)
                throw std::runtime_error("ROS1 bag chunk exceeds maximum permitted size");

            const std::string comp = hdr.header.getString("compression");
            const std::optional<uint32_t> declared_uncomp = hdr.header.getU32("size");
            if (declared_uncomp && static_cast<uint64_t>(*declared_uncomp) > effective_cap)
                throw std::runtime_error("ROS1 bag chunk uncompressed size exceeds memory budget");
            if ((comp.empty() || comp == "none") && static_cast<uint64_t>(hdr.data_len) > effective_cap)
                throw std::runtime_error("ROS1 bag uncompressed chunk exceeds memory budget");

            std::vector<uint8_t> raw(hdr.data_len);
            if (hdr.data_len > 0) {
                in.seekg(static_cast<std::streamoff>(hdr.data_offset), std::ios::beg);
                in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(hdr.data_len));
                if (!in || static_cast<uint32_t>(in.gcount()) != hdr.data_len)
                    throw std::runtime_error("Short read while reading ROS1 bag chunk");
            }
            if (comp.empty() || comp == "none") {
                if (declared_uncomp && *declared_uncomp != hdr.data_len)
                    throw std::runtime_error("ROS1 bag uncompressed chunk size does not match declared size");
                return raw;
            }
            if (comp == "bz2")
                return decompressBz2Bounded(raw, declared_uncomp, effective_cap);
            throw std::runtime_error("Unsupported ROS1 bag chunk compression: " + comp);
        }
    } // namespace

    std::optional<uint32_t> RosbagSummary::findConnectionByTopic(const std::string& topic) const noexcept {
        for (const auto& [id, c] : connections) {
            if (c.topic == topic)
                return id;
        }
        return std::nullopt;
    }

    std::optional<uint32_t> RosbagSummary::findConnectionByTypeSuffix(const std::string& suffix) const noexcept {
        for (const auto& [id, c] : connections) {
            if (c.type.size() >= suffix.size() &&
                c.type.compare(c.type.size() - suffix.size(), suffix.size(), suffix) == 0) {
                return id;
            }
        }
        return std::nullopt;
    }

    uint64_t RosbagSummary::connectionMessageCount(const uint32_t conn_id) const noexcept {
        const auto it = connection_message_counts.find(conn_id);
        return it != connection_message_counts.end() ? it->second : 0;
    }

    std::string RosbagSummary::connectionType(const uint32_t conn_id) const {
        const auto it = connections.find(conn_id);
        return it != connections.end() ? it->second.type : std::string{};
    }

    bool isRosbagFile(const std::filesystem::path& path) noexcept {
        std::error_code ec;
        if (!core::native_fs::is_regular_file(path, ec))
            return false;
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!in)
            return false;
        std::array<char, 13> hdr{};
        in.read(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        return in.gcount() == static_cast<std::streamsize>(kRosbagMagic.size()) &&
               std::string_view(hdr.data(), hdr.size()) == kRosbagMagic;
    }

    RosbagSummary readRosbagSummary(const std::filesystem::path& path) {
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("Cannot open ROS1 bag file: " + core::path_to_utf8(path));
        const auto tell_sz = in.tellg();
        if (tell_sz < static_cast<std::streamoff>(kRosbagMagic.size() + 8))
            throw std::runtime_error("ROS1 bag file is truncated: " + core::path_to_utf8(path));
        const uint64_t file_size = static_cast<uint64_t>(tell_sz);

        std::array<char, 13> magic{};
        in.seekg(0, std::ios::beg);
        in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
        if (!in || std::string_view(magic.data(), magic.size()) != kRosbagMagic)
            throw std::runtime_error("Invalid ROS1 bag v2.0 magic header: " + core::path_to_utf8(path));

        BagRecordHeader bag_hdr;
        if (!readBagRecordHeader(in, file_size, kRosbagMagic.size(), bag_hdr) ||
            bag_hdr.header.getU8("op") != kOpBagHeader) {
            throw std::runtime_error("Missing or malformed ROS1 bag header record");
        }

        RosbagSummary summary;
        summary.index_pos = bag_hdr.header.getU64("index_pos").value_or(0);
        const std::optional<uint32_t> expected_conns_opt = bag_hdr.header.getU32("conn_count");
        const std::optional<uint32_t> expected_chunks_opt = bag_hdr.header.getU32("chunk_count");
        const uint32_t expected_chunks = expected_chunks_opt.value_or(0);
        if (expected_chunks > kMaxChunks)
            throw std::runtime_error("ROS1 bag chunk_count exceeds safety cap");

        if (summary.index_pos != 0) {
            if (summary.index_pos < bag_hdr.next_record_offset || summary.index_pos >= file_size)
                throw std::runtime_error("ROS1 bag header index_pos points outside valid file bounds");
            std::unordered_set<uint64_t> seen_chunk_positions;
            std::unordered_set<uint32_t> seen_conn_ids;
            constexpr size_t kMaxTotalChunkConnEntries = 2'000'000;
            size_t total_chunk_conn_entries = 0;
            uint32_t parsed_conns = 0;
            uint32_t parsed_chunks = 0;
            uint64_t cur = summary.index_pos;
            while (cur < file_size) {
                BagRecordHeader rec;
                if (!readBagRecordHeader(in, file_size, cur, rec)) {
                    const bool declared_index_complete =
                        expected_conns_opt.has_value() && expected_chunks_opt.has_value() &&
                        (*expected_conns_opt > 0 || *expected_chunks_opt > 0) &&
                        parsed_conns == *expected_conns_opt && parsed_chunks == *expected_chunks_opt;
                    if (declared_index_complete) {
                        // Permit known vendor EOF signature trailers (e.g. SHARE C1 SCXOS_BAG_SIGNATURE_V2)
                        // only after every declared connection and chunk_info record has been verified.
                        const size_t probe_len = static_cast<size_t>(std::min<uint64_t>(file_size - cur, 64ULL));
                        std::string tail_probe(probe_len, '\0');
                        in.clear();
                        in.seekg(static_cast<std::streamoff>(cur), std::ios::beg);
                        in.read(tail_probe.data(), static_cast<std::streamsize>(probe_len));
                        if (in && tail_probe.find("SCXOS_BAG_SIGNATURE") != std::string::npos)
                            break;
                    }
                    throw std::runtime_error("Corrupt record in ROS1 bag index section");
                }
                const auto op_opt = rec.header.getU8("op");
                if (!op_opt)
                    throw std::runtime_error("ROS1 bag index record missing op field");
                const uint8_t op = *op_opt;
                if (op == kOpConnection) {
                    if (summary.connections.size() >= kMaxConnections)
                        throw std::runtime_error("ROS1 bag exceeds maximum connection count");
                    if (rec.data_len > kMaxHeaderBytes)
                        throw std::runtime_error("ROS1 bag connection header exceeds safety cap");
                    std::vector<uint8_t> data(rec.data_len);
                    in.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
                    if (!in || static_cast<uint32_t>(in.gcount()) != rec.data_len)
                        throw std::runtime_error("Short read in ROS1 bag connection record");
                    RosbagConnection conn;
                    if (!parseConnectionRecord(rec.header, data, conn))
                        throw std::runtime_error("Malformed ROS1 bag connection record");
                    if (!seen_conn_ids.insert(conn.id).second)
                        throw std::runtime_error("ROS1 bag index section contains duplicate connection id");
                    ++parsed_conns;
                    summary.connections.emplace(conn.id, std::move(conn));
                } else if (op == kOpChunkInfo) {
                    ++parsed_chunks;
                    if (summary.chunks.size() >= kMaxChunks)
                        throw std::runtime_error("ROS1 bag chunk info count exceeds safety cap");
                    const auto chunk_pos = rec.header.getU64("chunk_pos");
                    const auto st = rec.header.getTimeNs("start_time");
                    const auto et = rec.header.getTimeNs("end_time");
                    const uint32_t cnt = rec.header.getU32("count").value_or(0);
                    if (!chunk_pos || !st || !et || *et < *st || cnt > kMaxConnections ||
                        uint64_t(cnt) * 8 > rec.data_len) {
                        throw std::runtime_error("Malformed ROS1 bag chunk info record");
                    }
                    if (*chunk_pos < bag_hdr.next_record_offset || *chunk_pos >= file_size)
                        throw std::runtime_error("ROS1 bag chunk info points outside valid data region");
                    if (!seen_chunk_positions.insert(*chunk_pos).second)
                        throw std::runtime_error("ROS1 bag contains duplicate chunk_pos in chunk info");
                    RosbagChunkInfo ci;
                    ci.chunk_pos = *chunk_pos;
                    ci.start_time_ns = *st;
                    ci.end_time_ns = *et;
                    ci.has_time_bounds = true;
                    if (cnt > 0) {
                        if (cnt > kMaxTotalChunkConnEntries - total_chunk_conn_entries)
                            throw std::runtime_error("ROS1 bag aggregate chunk_info connection entries exceed safety limit");
                        total_chunk_conn_entries += cnt;
                        std::vector<uint8_t> buf(static_cast<size_t>(cnt) * 8);
                        in.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                        if (!in || static_cast<size_t>(in.gcount()) != buf.size())
                            throw std::runtime_error("Short read in ROS1 bag chunk info payload");
                        size_t off = 0;
                        for (uint32_t i = 0; i < cnt; ++i) {
                            uint32_t cid = 0, mc = 0;
                            readLe(buf.data(), buf.size(), off, cid);
                            readLe(buf.data(), buf.size(), off, mc);
                            ci.conn_counts[cid] += mc;
                            summary.connection_message_counts[cid] += mc;
                            summary.message_count += mc;
                        }
                    }
                    // Probe chunk record header to verify valid Chunk record and capture compression & sizes.
                    BagRecordHeader chdr;
                    if (!readBagRecordHeader(in, file_size, ci.chunk_pos, chdr) ||
                        chdr.header.getU8("op") != kOpChunk) {
                        throw std::runtime_error("ROS1 bag chunk info does not reference a valid chunk record");
                    }
                    ci.compression = chdr.header.getString("compression");
                    ci.compressed_size = chdr.data_len;
                    ci.uncompressed_size = chdr.header.getU32("size").value_or(chdr.data_len);
                    summary.chunks.push_back(std::move(ci));
                }
                cur = rec.next_record_offset;
            }
            if (expected_conns_opt && parsed_conns != *expected_conns_opt) {
                throw std::runtime_error(
                    "ROS1 bag index section connection count does not match bag header conn_count");
            }
            if (expected_chunks_opt && parsed_chunks != *expected_chunks_opt) {
                throw std::runtime_error(
                    "ROS1 bag index section chunk_info count does not match bag header chunk_count");
            }
        } else {
            // Unindexed or unchunked bag: scan top-level records safely.
            std::unordered_set<uint64_t> seen_chunk_positions;
            uint64_t cur = bag_hdr.next_record_offset;
            while (cur < file_size) {
                BagRecordHeader rec;
                if (!readBagRecordHeader(in, file_size, cur, rec))
                    break;
                const uint8_t op = rec.header.getU8("op").value_or(0);
                if (op == kOpConnection && summary.connections.size() < kMaxConnections &&
                    rec.data_len <= kMaxHeaderBytes) {
                    std::vector<uint8_t> data(rec.data_len);
                    in.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
                    RosbagConnection conn;
                    if (in && parseConnectionRecord(rec.header, data, conn))
                        summary.connections[conn.id] = std::move(conn);
                } else if (op == kOpChunk && summary.chunks.size() < kMaxChunks) {
                    if (!seen_chunk_positions.insert(cur).second)
                        throw std::runtime_error("ROS1 bag contains duplicate chunk offset");
                    RosbagChunkInfo ci;
                    ci.chunk_pos = cur;
                    ci.compression = rec.header.getString("compression");
                    ci.compressed_size = rec.data_len;
                    ci.uncompressed_size = rec.header.getU32("size").value_or(rec.data_len);
                    summary.chunks.push_back(std::move(ci));
                } else if (op == kOpMsgData) {
                    summary.unchunked = true;
                    const uint32_t cid = rec.header.getU32("conn").value_or(0);
                    const uint64_t ts = rec.header.getTimeNs("time").value_or(0);
                    summary.connection_message_counts[cid] += 1;
                    summary.message_count += 1;
                    if (summary.start_time_ns == 0 || ts < summary.start_time_ns)
                        summary.start_time_ns = ts;
                    if (ts > summary.end_time_ns)
                        summary.end_time_ns = ts;
                }
                cur = rec.next_record_offset;
            }
        }

        if (!summary.chunks.empty()) {
            std::sort(summary.chunks.begin(), summary.chunks.end(),
                      [](const RosbagChunkInfo& a, const RosbagChunkInfo& b) {
                          return a.start_time_ns != b.start_time_ns ? a.start_time_ns < b.start_time_ns
                                                                    : a.chunk_pos < b.chunk_pos;
                      });
            uint64_t min_t = std::numeric_limits<uint64_t>::max();
            uint64_t max_t = 0;
            for (const auto& c : summary.chunks) {
                if (c.start_time_ns > 0)
                    min_t = std::min(min_t, c.start_time_ns);
                max_t = std::max(max_t, c.end_time_ns);
            }
            if (min_t != std::numeric_limits<uint64_t>::max())
                summary.start_time_ns = min_t;
            summary.end_time_ns = max_t;
        }

        return summary;
    }

    RosbagChannelIndex buildRosbagChannelIndex(const std::filesystem::path& path,
                                               const RosbagSummary& summary,
                                               const uint32_t conn_id) {
        RosbagChannelIndex out;
        out.conn_id = conn_id;
        out.start_time_ns = summary.start_time_ns;

        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("Cannot open ROS1 bag for indexing: " + core::path_to_utf8(path));
        const auto tell_sz = in.tellg();
        if (tell_sz < 0)
            throw std::runtime_error("Cannot determine ROS1 bag size");
        const uint64_t file_size = static_cast<uint64_t>(tell_sz);

        if (summary.unchunked && summary.chunks.empty()) {
            BagRecordHeader bag_hdr;
            if (!readBagRecordHeader(in, file_size, kRosbagMagic.size(), bag_hdr))
                return out;
            uint64_t cur = bag_hdr.next_record_offset;
            while (cur < file_size) {
                BagRecordHeader rec;
                if (!readBagRecordHeader(in, file_size, cur, rec))
                    break;
                if (rec.header.getU8("op") == kOpMsgData && rec.header.getU32("conn") == conn_id) {
                    if (out.entries.size() >= kMaxIndexEntries)
                        throw std::runtime_error("ROS1 bag channel index exceeds cumulative entry cap");
                    const uint64_t ts = rec.header.getTimeNs("time").value_or(0);
                    out.entries.push_back({ts, kUnchunkedMarker, cur});
                }
                cur = rec.next_record_offset;
            }
        } else {
            std::unordered_set<uint64_t> seen_chunk_positions;
            uint64_t cumulative_decoded_bytes = 0;
            for (size_t cidx = 0; cidx < summary.chunks.size(); ++cidx) {
                const auto& ci = summary.chunks[cidx];
                if (!seen_chunk_positions.insert(ci.chunk_pos).second)
                    throw std::runtime_error("ROS1 bag summary contains duplicate chunk_pos during indexing");
                const auto cc_it = ci.conn_counts.find(conn_id);
                if (!ci.conn_counts.empty() && cc_it == ci.conn_counts.end())
                    continue;
                const std::optional<uint32_t> expected_chunk_count =
                    (cc_it != ci.conn_counts.end()) ? std::optional<uint32_t>(cc_it->second) : std::nullopt;

                // Try reading op=0x04 IndexData records right after the Chunk record first (O(index) fast path).
                BagRecordHeader chunk_hdr;
                if (!readBagRecordHeader(in, file_size, ci.chunk_pos, chunk_hdr) ||
                    chunk_hdr.header.getU8("op") != kOpChunk) {
                    throw std::runtime_error("ROS1 bag chunk info does not reference a valid chunk record");
                }
                bool found_conn_index = false;
                size_t chunk_indexed_count = 0;
                uint64_t cur = chunk_hdr.next_record_offset;
                while (cur < file_size) {
                    BagRecordHeader rec;
                    if (!readBagRecordHeader(in, file_size, cur, rec))
                        break;
                    const uint8_t op = rec.header.getU8("op").value_or(0);
                    if (op != kOpIndexData)
                        break;
                    if (rec.header.getU32("conn") == conn_id) {
                        found_conn_index = true;
                        const auto count_opt = rec.header.getU32("count");
                        if (!count_opt) {
                            throw std::runtime_error("ROS1 bag IndexData record missing count field at offset " +
                                                     std::to_string(cur));
                        }
                        const uint32_t count = *count_opt;
                        if (count > kMaxIndexEntries - out.entries.size())
                            throw std::runtime_error("ROS1 bag channel index exceeds cumulative entry cap");
                        if (uint64_t(count) * 12ULL > rec.data_len) {
                            throw std::runtime_error("ROS1 bag IndexData payload truncated at offset " +
                                                     std::to_string(cur));
                        }
                        if (count > 0) {
                            std::vector<uint8_t> buf(static_cast<size_t>(count) * 12);
                            in.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                            if (!in || static_cast<size_t>(in.gcount()) != buf.size()) {
                                throw std::runtime_error("Short read in ROS1 bag IndexData payload at offset " +
                                                         std::to_string(cur));
                            }
                            out.entries.reserve(out.entries.size() + count);
                            size_t off = 0;
                            for (uint32_t i = 0; i < count; ++i) {
                                uint32_t sec = 0, nsec = 0, msg_off = 0;
                                readLe(buf.data(), buf.size(), off, sec);
                                readLe(buf.data(), buf.size(), off, nsec);
                                readLe(buf.data(), buf.size(), off, msg_off);
                                const uint64_t ts = uint64_t(sec) * 1'000'000'000ULL + uint64_t(nsec);
                                out.entries.push_back({ts, cidx, msg_off});
                            }
                            chunk_indexed_count += count;
                        }
                    }
                    cur = rec.next_record_offset;
                }

                if (found_conn_index) {
                    if (expected_chunk_count && chunk_indexed_count != *expected_chunk_count) {
                        throw std::runtime_error(
                            "ROS1 bag IndexData entry count does not match ChunkInfo count at offset " +
                            std::to_string(ci.chunk_pos));
                    }
                } else {
                    // Fallback: decompress and scan chunk records under a cumulative byte cap.
                    const auto decoded = readAndDecodeRosbagChunk(in, file_size, ci);
                    if (decoded.size() > kMaxTotalDecodedIndexBytes - cumulative_decoded_bytes)
                        throw std::runtime_error("ROS1 bag fallback index scan exceeds cumulative decoded byte cap");
                    cumulative_decoded_bytes += decoded.size();
                    size_t chunk_scanned_count = 0;
                    size_t pos = 0;
                    while (pos < decoded.size()) {
                        const size_t rec_start = pos;
                        uint32_t hlen = 0;
                        if (!readLe(decoded.data(), decoded.size(), pos, hlen) ||
                            !hasBytes(decoded.size(), pos, uint64_t(hlen) + 4ULL)) {
                            throw std::runtime_error(
                                "Truncated ROS1 bag inner record header during fallback index scan at offset " +
                                std::to_string(ci.chunk_pos));
                        }
                        HeaderFields inner_hdr;
                        if (!parseHeaderFields(std::span<const uint8_t>(decoded.data() + pos, hlen), inner_hdr)) {
                            throw std::runtime_error(
                                "Corrupt ROS1 bag inner record header during fallback index scan at offset " +
                                std::to_string(ci.chunk_pos));
                        }
                        pos += hlen;
                        uint32_t dlen = 0;
                        if (!readLe(decoded.data(), decoded.size(), pos, dlen) ||
                            !hasBytes(decoded.size(), pos, dlen)) {
                            throw std::runtime_error(
                                "Truncated ROS1 bag inner record payload during fallback index scan at offset " +
                                std::to_string(ci.chunk_pos));
                        }
                        const auto op = inner_hdr.getU8("op");
                        if (!op) {
                            throw std::runtime_error(
                                "ROS1 bag inner record missing op field during fallback index scan at offset " +
                                std::to_string(ci.chunk_pos));
                        }
                        if (*op == kOpMsgData) {
                            const auto cid = inner_hdr.getU32("conn");
                            const auto ts = inner_hdr.getTimeNs("time");
                            if (!cid || !ts) {
                                throw std::runtime_error(
                                    "ROS1 bag message record missing conn/time during fallback index scan at offset " +
                                    std::to_string(ci.chunk_pos));
                            }
                            if (*cid == conn_id) {
                                if (out.entries.size() >= kMaxIndexEntries)
                                    throw std::runtime_error("ROS1 bag channel index exceeds cumulative entry cap");
                                out.entries.push_back({*ts, cidx, static_cast<uint64_t>(rec_start)});
                                ++chunk_scanned_count;
                            }
                        }
                        pos += dlen;
                    }
                    if (expected_chunk_count && chunk_scanned_count != *expected_chunk_count) {
                        throw std::runtime_error(
                            "ROS1 bag fallback chunk scan count does not match ChunkInfo count at offset " +
                            std::to_string(ci.chunk_pos));
                    }
                }
            }
        }

        std::stable_sort(out.entries.begin(), out.entries.end(),
                         [](const RosbagMessageLocation& a, const RosbagMessageLocation& b) {
                             return a.log_time_ns < b.log_time_ns;
                         });
        if (out.start_time_ns == 0 && !out.entries.empty())
            out.start_time_ns = out.entries.front().log_time_ns;
        return out;
    }

    struct RosbagRandomReader::Impl {
        std::filesystem::path path;
        uint64_t file_size = 0;
        mutable std::mutex mutex;
        mutable std::ifstream input;
        struct CachedChunk {
            size_t chunk_index = 0;
            std::vector<uint8_t> data;
        };
        mutable std::deque<CachedChunk> lru;
        mutable uint64_t lru_bytes = 0;

        explicit Impl(std::filesystem::path p) : path(std::move(p)) {
            input.open(core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!input)
                throw std::runtime_error("Cannot open ROS1 bag for random access: " + core::path_to_utf8(path));
            const auto sz = input.tellg();
            if (sz < 0)
                throw std::runtime_error("Cannot determine ROS1 bag size");
            file_size = static_cast<uint64_t>(sz);
        }

        const std::vector<uint8_t>* getChunk(const size_t chunk_index, const RosbagChunkInfo& ci) const {
            for (auto it = lru.begin(); it != lru.end(); ++it) {
                if (it->chunk_index == chunk_index) {
                    if (it != lru.begin()) {
                        auto item = std::move(*it);
                        lru.erase(it);
                        lru.push_front(std::move(item));
                    }
                    return &lru.front().data;
                }
            }
            input.clear();
            auto decoded = readAndDecodeRosbagChunk(input, file_size, ci);
            const uint64_t sz = decoded.size();
            lru.push_front({chunk_index, std::move(decoded)});
            lru_bytes += sz;
            while (lru.size() > 4 || (lru_bytes > kMaxChunkBytes && lru.size() > 1)) {
                lru_bytes -= lru.back().data.size();
                lru.pop_back();
            }
            return &lru.front().data;
        }
    };

    RosbagRandomReader::RosbagRandomReader(std::filesystem::path path, RosbagSummary summary)
        : impl_(std::make_unique<Impl>(std::move(path))), summary_(std::move(summary)) {}

    RosbagRandomReader::~RosbagRandomReader() = default;

    bool RosbagRandomReader::readMessagePayload(const RosbagMessageLocation& loc,
                                                std::vector<uint8_t>& payload_out,
                                                uint64_t* log_time_ns_out) const {
        std::lock_guard lock(impl_->mutex);
        if (loc.chunk_index == kUnchunkedMarker) {
            BagRecordHeader rec;
            if (!readBagRecordHeader(impl_->input, impl_->file_size, loc.offset_in_chunk, rec) ||
                rec.header.getU8("op") != kOpMsgData || rec.data_len > kMaxChunkBytes) {
                return false;
            }
            if (log_time_ns_out)
                *log_time_ns_out = rec.header.getTimeNs("time").value_or(loc.log_time_ns);
            payload_out.resize(rec.data_len);
            if (rec.data_len > 0) {
                impl_->input.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                impl_->input.read(reinterpret_cast<char*>(payload_out.data()),
                                  static_cast<std::streamsize>(rec.data_len));
                if (!impl_->input || static_cast<uint32_t>(impl_->input.gcount()) != rec.data_len)
                    return false;
            }
            return true;
        }

        if (loc.chunk_index >= summary_.chunks.size())
            return false;
        const auto* chunk = impl_->getChunk(loc.chunk_index, summary_.chunks[loc.chunk_index]);
        if (!chunk || loc.offset_in_chunk >= chunk->size())
            return false;
        size_t pos = static_cast<size_t>(loc.offset_in_chunk);
        uint32_t hlen = 0;
        if (!readLe(chunk->data(), chunk->size(), pos, hlen) || !hasBytes(chunk->size(), pos, hlen + 4ULL))
            return false;
        HeaderFields hdr;
        if (!parseHeaderFields(std::span<const uint8_t>(chunk->data() + pos, hlen), hdr) ||
            hdr.getU8("op") != kOpMsgData) {
            return false;
        }
        pos += hlen;
        uint32_t dlen = 0;
        if (!readLe(chunk->data(), chunk->size(), pos, dlen) || !hasBytes(chunk->size(), pos, dlen))
            return false;
        if (log_time_ns_out)
            *log_time_ns_out = hdr.getTimeNs("time").value_or(loc.log_time_ns);
        payload_out.assign(chunk->data() + pos, chunk->data() + pos + dlen);
        return true;
    }

    bool RosbagRandomReader::readCompressedImage(const RosbagChannelIndex& index,
                                                 const size_t frame_index,
                                                 Ros1CompressedImage& out) const {
        if (frame_index >= index.entries.size())
            return false;
        std::vector<uint8_t> payload;
        uint64_t log_ts = index.entries[frame_index].log_time_ns;
        if (!readMessagePayload(index.entries[frame_index], payload, &log_ts))
            return false;
        if (!decodeRos1CompressedImage(payload, /*is_foxglove_schema=*/false, out))
            return false;
        if (out.timestamp_ns == 0)
            out.timestamp_ns = log_ts;
        return true;
    }

    void streamRosbagMessages(const std::filesystem::path& path,
                              const RosbagSummary& summary,
                              const std::vector<uint32_t>& wanted_connections,
                              const std::function<bool(const RosbagMessageView&)>& callback,
                              const std::stop_token stop,
                              const uint64_t max_active_bytes) {
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("Cannot open ROS1 bag for streaming: " + core::path_to_utf8(path));
        const auto tell_sz = in.tellg();
        if (tell_sz < 0)
            throw std::runtime_error("Cannot determine ROS1 bag size");
        const uint64_t file_size = static_cast<uint64_t>(tell_sz);

        const std::unordered_set<uint32_t> wanted(wanted_connections.begin(), wanted_connections.end());
        auto is_wanted = [&](const uint32_t cid) { return wanted.empty() || wanted.contains(cid); };

        if (summary.unchunked && summary.chunks.empty()) {
            BagRecordHeader bag_hdr;
            if (!readBagRecordHeader(in, file_size, kRosbagMagic.size(), bag_hdr))
                return;
            uint64_t cur = bag_hdr.next_record_offset;
            std::vector<uint8_t> payload;
            while (cur < file_size && !stop.stop_requested()) {
                BagRecordHeader rec;
                if (!readBagRecordHeader(in, file_size, cur, rec))
                    break;
                if (rec.header.getU8("op") == kOpMsgData) {
                    const uint32_t cid = rec.header.getU32("conn").value_or(0);
                    if (is_wanted(cid) && rec.data_len <= kMaxChunkBytes) {
                        payload.resize(rec.data_len);
                        if (rec.data_len > 0) {
                            in.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                            in.read(reinterpret_cast<char*>(payload.data()),
                                    static_cast<std::streamsize>(rec.data_len));
                        }
                        if (in && static_cast<uint32_t>(in.gcount()) == rec.data_len) {
                            RosbagMessageView view{cid, rec.header.getTimeNs("time").value_or(0), payload};
                            if (!callback(view))
                                return;
                        }
                    }
                }
                cur = rec.next_record_offset;
            }
            return;
        }

        // Watermark-based chronological merge across overlapping chunks:
        // Never emits a message at time T while any unread eligible chunk starts at <= T.
        // Enforces an explicit combined allocated payload + metadata memory budget even for the first chunk.
        constexpr size_t kMaxActiveChunks = 16;
        struct InnerMsg {
            uint32_t conn_id = 0;
            uint64_t log_time_ns = 0;
            size_t offset = 0;
            size_t size = 0;
        };
        struct ActiveChunk {
            size_t chunk_order = 0;
            std::vector<uint8_t> buf;
            std::vector<InnerMsg> msgs;
            size_t cursor = 0;
            uint64_t mem_bytes = 0;
            bool in_use = false;
        };
        struct HeapEntry {
            uint64_t log_time_ns = 0;
            size_t chunk_order = 0;
            size_t msg_index = 0;
            size_t slot = 0;
            bool operator>(const HeapEntry& o) const noexcept {
                if (log_time_ns != o.log_time_ns)
                    return log_time_ns > o.log_time_ns;
                if (chunk_order != o.chunk_order)
                    return chunk_order > o.chunk_order;
                return msg_index > o.msg_index;
            }
        };

        auto chunkHasWanted = [&](const RosbagChunkInfo& ci) -> bool {
            if (wanted.empty() || ci.conn_counts.empty())
                return true;
            for (const uint32_t cid : wanted) {
                if (ci.conn_counts.contains(cid))
                    return true;
            }
            return false;
        };

        std::vector<ActiveChunk> slots;
        std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> heap;
        size_t active_chunk_count = 0;
        uint64_t active_mem_bytes = 0;
        size_t next_chunk_idx = 0;
        size_t next_chunk_order = 0;
        bool has_emitted = false;
        uint64_t last_emitted_ns = 0;

        auto advanceToNextEligibleChunk = [&]() {
            while (next_chunk_idx < summary.chunks.size() && !chunkHasWanted(summary.chunks[next_chunk_idx]))
                ++next_chunk_idx;
        };

        auto loadNextEligibleChunk = [&]() {
            if (active_chunk_count >= kMaxActiveChunks || active_mem_bytes >= max_active_bytes) {
                throw std::runtime_error("Overlapping ROS1 bag chunks exceed chronological merge memory budget");
            }
            const auto& ci = summary.chunks[next_chunk_idx++];
            const uint64_t remaining_budget = max_active_bytes - active_mem_bytes;
            if (static_cast<uint64_t>(ci.uncompressed_size) > remaining_budget) {
                throw std::runtime_error("ROS1 bag chunk exceeds chronological merge memory budget");
            }
            auto decoded = readAndDecodeRosbagChunk(in, file_size, ci, remaining_budget);
            const uint64_t decoded_cap_bytes = static_cast<uint64_t>(decoded.capacity());
            if (decoded_cap_bytes > remaining_budget) {
                throw std::runtime_error("ROS1 bag chunk allocation exceeds chronological merge memory budget");
            }

            const bool has_declared_bounds = ci.has_time_bounds || (summary.index_pos != 0);
            std::vector<InnerMsg> msgs;
            size_t pos = 0;
            while (pos < decoded.size()) {
                uint32_t hlen = 0;
                if (!readLe(decoded.data(), decoded.size(), pos, hlen) ||
                    !hasBytes(decoded.data() ? decoded.size() : 0, pos, uint64_t(hlen) + 4ULL)) {
                    throw std::runtime_error("Truncated ROS1 bag inner record header in chunk at offset " +
                                             std::to_string(ci.chunk_pos));
                }
                HeaderFields hdr;
                if (!parseHeaderFields(std::span<const uint8_t>(decoded.data() + pos, hlen), hdr)) {
                    throw std::runtime_error("Corrupt ROS1 bag inner record header in chunk at offset " +
                                             std::to_string(ci.chunk_pos));
                }
                pos += hlen;
                uint32_t dlen = 0;
                if (!readLe(decoded.data(), decoded.size(), pos, dlen) ||
                    !hasBytes(decoded.size(), pos, dlen)) {
                    throw std::runtime_error("Truncated ROS1 bag inner record payload in chunk at offset " +
                                             std::to_string(ci.chunk_pos));
                }
                const auto op = hdr.getU8("op");
                if (!op) {
                    throw std::runtime_error("ROS1 bag inner record missing op field in chunk at offset " +
                                             std::to_string(ci.chunk_pos));
                }
                if (*op == kOpMsgData) {
                    const auto cid = hdr.getU32("conn");
                    const auto ts = hdr.getTimeNs("time");
                    if (!cid || !ts) {
                        throw std::runtime_error("ROS1 bag message record missing required conn/time fields in chunk at offset " +
                                                 std::to_string(ci.chunk_pos));
                    }
                    if (has_declared_bounds && (*ts < ci.start_time_ns || *ts > ci.end_time_ns)) {
                        throw std::runtime_error(
                            "ROS1 bag inner message timestamp outside declared ChunkInfo bounds at offset " +
                            std::to_string(ci.chunk_pos));
                    }
                    if (is_wanted(*cid)) {
                        const size_t next_cap = msgs.size() < msgs.capacity()
                                                    ? msgs.capacity()
                                                    : std::max<size_t>(1u, msgs.capacity() * 2u);
                        const uint64_t est_msg_bytes = static_cast<uint64_t>(next_cap) * sizeof(InnerMsg);
                        if (est_msg_bytes > remaining_budget - decoded_cap_bytes) {
                            throw std::runtime_error(
                                "ROS1 bag chunk message index exceeds chronological merge memory budget");
                        }
                        msgs.push_back({*cid, *ts, pos, dlen});
                        const uint64_t actual_msg_bytes = static_cast<uint64_t>(msgs.capacity()) * sizeof(InnerMsg);
                        if (actual_msg_bytes > remaining_budget - decoded_cap_bytes) {
                            throw std::runtime_error(
                                "ROS1 bag chunk message index exceeds chronological merge memory budget");
                        }
                    }
                }
                pos += dlen;
            }
            if (msgs.empty())
                return;

            std::stable_sort(msgs.begin(), msgs.end(),
                             [](const InnerMsg& a, const InnerMsg& b) { return a.log_time_ns < b.log_time_ns; });

            if (has_emitted && msgs.front().log_time_ns < last_emitted_ns) {
                throw std::runtime_error("ROS1 bag ChunkInfo start_time inconsistent with inner message timestamps at offset " +
                                         std::to_string(ci.chunk_pos));
            }

            const uint64_t chunk_mem =
                static_cast<uint64_t>(decoded.capacity()) + static_cast<uint64_t>(msgs.capacity()) * sizeof(InnerMsg);
            if (active_chunk_count >= kMaxActiveChunks || chunk_mem > remaining_budget) {
                throw std::runtime_error("Overlapping ROS1 bag chunks exceed chronological merge memory budget");
            }

            size_t slot_idx = slots.size();
            for (size_t i = 0; i < slots.size(); ++i) {
                if (!slots[i].in_use) {
                    slot_idx = i;
                    break;
                }
            }
            if (slot_idx == slots.size())
                slots.emplace_back();

            auto& sl = slots[slot_idx];
            sl.chunk_order = next_chunk_order++;
            sl.buf = std::move(decoded);
            sl.msgs = std::move(msgs);
            sl.cursor = 0;
            sl.mem_bytes = chunk_mem;
            sl.in_use = true;
            ++active_chunk_count;
            active_mem_bytes += chunk_mem;
            heap.push({sl.msgs[0].log_time_ns, sl.chunk_order, 0, slot_idx});
        };

        advanceToNextEligibleChunk();
        while (!stop.stop_requested()) {
            const uint64_t watermark_ns =
                next_chunk_idx < summary.chunks.size()
                    ? summary.chunks[next_chunk_idx].start_time_ns
                    : std::numeric_limits<uint64_t>::max();

            if (heap.empty()) {
                if (next_chunk_idx >= summary.chunks.size())
                    break;
                loadNextEligibleChunk();
                advanceToNextEligibleChunk();
                continue;
            }

            if (next_chunk_idx < summary.chunks.size() && heap.top().log_time_ns >= watermark_ns) {
                loadNextEligibleChunk();
                advanceToNextEligibleChunk();
                continue;
            }

            const HeapEntry top = heap.top();
            heap.pop();
            auto& sl = slots[top.slot];
            const auto& m = sl.msgs[top.msg_index];
            has_emitted = true;
            last_emitted_ns = m.log_time_ns;
            RosbagMessageView view{m.conn_id, m.log_time_ns,
                                   std::span<const uint8_t>(sl.buf.data() + m.offset, m.size)};
            const bool keep_going = callback(view);
            sl.cursor = top.msg_index + 1;
            if (sl.cursor < sl.msgs.size()) {
                heap.push({sl.msgs[sl.cursor].log_time_ns, sl.chunk_order, sl.cursor, top.slot});
            } else {
                active_mem_bytes -= std::min(active_mem_bytes, sl.mem_bytes);
                --active_chunk_count;
                sl.buf.clear();
                sl.buf.shrink_to_fit();
                sl.msgs.clear();
                sl.msgs.shrink_to_fit();
                sl.mem_bytes = 0;
                sl.in_use = false;
            }
            if (!keep_going)
                return;
        }
    }

} // namespace lfs::io
