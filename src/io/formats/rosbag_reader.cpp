/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "io/rosbag_reader.hpp"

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
                                                  const std::optional<uint32_t> declared_size) {
            if (declared_size && *declared_size > kMaxChunkBytes)
                throw std::runtime_error("ROS1 bag bz2 chunk declared size exceeds safety cap");
            if (compressed.size() > static_cast<size_t>(kMaxChunkBytes) ||
                compressed.size() > std::numeric_limits<unsigned int>::max()) {
                throw std::runtime_error("ROS1 bag bz2 compressed payload exceeds safety cap");
            }
            const size_t max_out = declared_size ? static_cast<size_t>(*declared_size)
                                                 : static_cast<size_t>(kMaxChunkBytes);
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
                                             : 65536u;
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
                                                      const RosbagChunkInfo& ci) {
            BagRecordHeader hdr;
            if (!readBagRecordHeader(in, file_size, ci.chunk_pos, hdr))
                throw std::runtime_error("Cannot read ROS1 bag chunk header");
            if (hdr.header.getU8("op") != kOpChunk)
                throw std::runtime_error("Expected ROS1 bag chunk record at indexed offset");
            if (hdr.data_len > kMaxChunkBytes)
                throw std::runtime_error("ROS1 bag chunk exceeds maximum permitted size");

            const std::string comp = hdr.header.getString("compression");
            const std::optional<uint32_t> declared_uncomp = hdr.header.getU32("size");
            if (declared_uncomp && *declared_uncomp > kMaxChunkBytes)
                throw std::runtime_error("ROS1 bag chunk uncompressed size exceeds safety cap");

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
                return decompressBz2Bounded(raw, declared_uncomp);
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
        const uint32_t expected_chunks = bag_hdr.header.getU32("chunk_count").value_or(0);
        if (expected_chunks > kMaxChunks)
            throw std::runtime_error("ROS1 bag chunk_count exceeds safety cap");

        if (summary.index_pos >= bag_hdr.next_record_offset && summary.index_pos < file_size) {
            std::unordered_set<uint64_t> seen_chunk_positions;
            constexpr size_t kMaxTotalChunkConnEntries = 2'000'000;
            size_t total_chunk_conn_entries = 0;
            uint64_t cur = summary.index_pos;
            while (cur < file_size) {
                BagRecordHeader rec;
                if (!readBagRecordHeader(in, file_size, cur, rec))
                    throw std::runtime_error("Corrupt record in ROS1 bag index section");
                const uint8_t op = rec.header.getU8("op").value_or(0);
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
                    if (parseConnectionRecord(rec.header, data, conn))
                        summary.connections[conn.id] = std::move(conn);
                } else if (op == kOpChunkInfo) {
                    if (summary.chunks.size() >= kMaxChunks)
                        throw std::runtime_error("ROS1 bag chunk info count exceeds safety cap");
                    const auto chunk_pos = rec.header.getU64("chunk_pos");
                    const auto st = rec.header.getTimeNs("start_time");
                    const auto et = rec.header.getTimeNs("end_time");
                    const uint32_t cnt = rec.header.getU32("count").value_or(0);
                    if (!chunk_pos || !st || !et || cnt > kMaxConnections || uint64_t(cnt) * 8 > rec.data_len)
                        throw std::runtime_error("Malformed ROS1 bag chunk info record");
                    if (*chunk_pos < bag_hdr.next_record_offset || *chunk_pos >= file_size)
                        throw std::runtime_error("ROS1 bag chunk info points outside valid data region");
                    if (!seen_chunk_positions.insert(*chunk_pos).second)
                        throw std::runtime_error("ROS1 bag contains duplicate chunk_pos in chunk info");
                    RosbagChunkInfo ci;
                    ci.chunk_pos = *chunk_pos;
                    ci.start_time_ns = *st;
                    ci.end_time_ns = *et;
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
                            ci.conn_counts[cid] = mc;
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
                if (!ci.conn_counts.empty() && !ci.conn_counts.contains(conn_id))
                    continue;

                // Try reading op=0x04 IndexData records right after the Chunk record first (O(index) fast path).
                BagRecordHeader chunk_hdr;
                if (!readBagRecordHeader(in, file_size, ci.chunk_pos, chunk_hdr) ||
                    chunk_hdr.header.getU8("op") != kOpChunk) {
                    continue;
                }
                bool found_index_records = false;
                uint64_t cur = chunk_hdr.next_record_offset;
                while (cur < file_size) {
                    BagRecordHeader rec;
                    if (!readBagRecordHeader(in, file_size, cur, rec))
                        break;
                    const uint8_t op = rec.header.getU8("op").value_or(0);
                    if (op != kOpIndexData)
                        break;
                    found_index_records = true;
                    if (rec.header.getU32("conn") == conn_id) {
                        const uint32_t count = rec.header.getU32("count").value_or(0);
                        if (count > kMaxIndexEntries - out.entries.size())
                            throw std::runtime_error("ROS1 bag channel index exceeds cumulative entry cap");
                        if (uint64_t(count) * 12 <= rec.data_len) {
                            std::vector<uint8_t> buf(static_cast<size_t>(count) * 12);
                            in.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
                            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                            if (in && static_cast<size_t>(in.gcount()) == buf.size()) {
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
                            }
                        }
                    }
                    cur = rec.next_record_offset;
                }

                if (!found_index_records) {
                    // Fallback: decompress and scan chunk records under a cumulative byte cap.
                    const auto decoded = readAndDecodeRosbagChunk(in, file_size, ci);
                    if (decoded.size() > kMaxTotalDecodedIndexBytes - cumulative_decoded_bytes)
                        throw std::runtime_error("ROS1 bag fallback index scan exceeds cumulative decoded byte cap");
                    cumulative_decoded_bytes += decoded.size();
                    size_t pos = 0;
                    while (hasBytes(decoded.size(), pos, 8)) {
                        const size_t rec_start = pos;
                        uint32_t hlen = 0;
                        if (!readLe(decoded.data(), decoded.size(), pos, hlen) ||
                            !hasBytes(decoded.size(), pos, hlen + 4ULL))
                            break;
                        HeaderFields inner_hdr;
                        if (!parseHeaderFields(std::span<const uint8_t>(decoded.data() + pos, hlen), inner_hdr))
                            break;
                        pos += hlen;
                        uint32_t dlen = 0;
                        if (!readLe(decoded.data(), decoded.size(), pos, dlen) ||
                            !hasBytes(decoded.size(), pos, dlen))
                            break;
                        if (inner_hdr.getU8("op") == kOpMsgData && inner_hdr.getU32("conn") == conn_id) {
                            if (out.entries.size() >= kMaxIndexEntries)
                                throw std::runtime_error("ROS1 bag channel index exceeds cumulative entry cap");
                            const uint64_t ts = inner_hdr.getTimeNs("time").value_or(0);
                            out.entries.push_back({ts, cidx, static_cast<uint64_t>(rec_start)});
                        }
                        pos += dlen;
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

    void streamRosbagMessages(const std::filesystem::path& path,
                              const RosbagSummary& summary,
                              const std::vector<uint32_t>& wanted_connections,
                              const std::function<bool(const RosbagMessageView&)>& callback,
                              const std::stop_token stop) {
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

        for (const auto& ci : summary.chunks) {
            if (stop.stop_requested())
                return;
            if (!wanted.empty() && !ci.conn_counts.empty()) {
                bool any = false;
                for (const uint32_t cid : wanted) {
                    if (ci.conn_counts.contains(cid)) {
                        any = true;
                        break;
                    }
                }
                if (!any)
                    continue;
            }
            const auto decoded = readAndDecodeRosbagChunk(in, file_size, ci);
            struct MsgRef {
                uint32_t conn_id = 0;
                uint64_t log_time_ns = 0;
                size_t offset = 0;
                size_t size = 0;
            };
            std::vector<MsgRef> msgs;
            size_t pos = 0;
            while (hasBytes(decoded.size(), pos, 8)) {
                uint32_t hlen = 0;
                if (!readLe(decoded.data(), decoded.size(), pos, hlen) ||
                    !hasBytes(decoded.size(), pos, hlen + 4ULL))
                    break;
                HeaderFields hdr;
                if (!parseHeaderFields(std::span<const uint8_t>(decoded.data() + pos, hlen), hdr))
                    break;
                pos += hlen;
                uint32_t dlen = 0;
                if (!readLe(decoded.data(), decoded.size(), pos, dlen) ||
                    !hasBytes(decoded.size(), pos, dlen))
                    break;
                if (hdr.getU8("op") == kOpMsgData) {
                    const uint32_t cid = hdr.getU32("conn").value_or(0);
                    if (is_wanted(cid)) {
                        msgs.push_back({cid, hdr.getTimeNs("time").value_or(0), pos, dlen});
                    }
                }
                pos += dlen;
            }
            std::stable_sort(msgs.begin(), msgs.end(),
                             [](const MsgRef& a, const MsgRef& b) { return a.log_time_ns < b.log_time_ns; });
            for (const auto& m : msgs) {
                if (stop.stop_requested())
                    return;
                RosbagMessageView view{m.conn_id, m.log_time_ns,
                                       std::span<const uint8_t>(decoded.data() + m.offset, m.size)};
                if (!callback(view))
                    return;
            }
        }
    }

} // namespace lfs::io
