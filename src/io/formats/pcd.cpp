/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/pcd.hpp"

#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::io {
    namespace {
        std::string trimAscii(std::string_view sv) {
            while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n'))
                sv.remove_prefix(1);
            while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n'))
                sv.remove_suffix(1);
            return std::string(sv);
        }

        std::string toLowerAscii(std::string s) {
            for (char& c : s) {
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            }
            return s;
        }

        bool naturalStringLess(std::string_view a, std::string_view b) noexcept {
            size_t ia = 0;
            size_t ib = 0;
            auto isDigit = [](const char c) noexcept { return c >= '0' && c <= '9'; };
            while (ia < a.size() && ib < b.size()) {
                if (isDigit(a[ia]) && isDigit(b[ib])) {
                    size_t ea = ia;
                    size_t eb = ib;
                    while (ea < a.size() && isDigit(a[ea]))
                        ++ea;
                    while (eb < b.size() && isDigit(b[eb]))
                        ++eb;
                    size_t za = ia;
                    size_t zb = ib;
                    while (za + 1 < ea && a[za] == '0')
                        ++za;
                    while (zb + 1 < eb && b[zb] == '0')
                        ++zb;
                    const size_t la = ea - za;
                    const size_t lb = eb - zb;
                    if (la != lb)
                        return la < lb;
                    const int cmp = a.substr(za, la).compare(b.substr(zb, lb));
                    if (cmp != 0)
                        return cmp < 0;
                    if ((ea - ia) != (eb - ib))
                        return (ea - ia) < (eb - ib);
                    ia = ea;
                    ib = eb;
                } else {
                    const unsigned char ca = static_cast<unsigned char>(a[ia]);
                    const unsigned char cb = static_cast<unsigned char>(b[ib]);
                    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca - 'A' + 'a') : ca;
                    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb - 'A' + 'a') : cb;
                    if (la != lb)
                        return la < lb;
                    if (ca != cb)
                        return ca < cb;
                    ++ia;
                    ++ib;
                }
            }
            return a.size() < b.size();
        }

        struct ParsedPcdHeader {
            size_t point_count = 0;
            size_t stride = 0;
            size_t ox = 0;
            size_t oy = 0;
            size_t oz = 0;
            bool has_rgb = false;
            size_t orgb = 0;
            std::streampos data_offset = 0;
        };

        bool parseStrictSizeT(std::string_view sv, size_t& out) noexcept {
            const std::string t = trimAscii(sv);
            if (t.empty())
                return false;
            size_t val = 0;
            const auto [ptr, ec] = std::from_chars(t.data(), t.data() + t.size(), val);
            if (ec != std::errc{} || ptr != t.data() + t.size())
                return false;
            out = val;
            return true;
        }

        ParsedPcdHeader parseBinaryPcdHeader(std::ifstream& in, const std::filesystem::path& path) {
            std::unordered_map<std::string, std::string> header;
            std::string line;
            while (std::getline(in, line)) {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                const std::string t = trimAscii(line);
                if (t.empty() || t[0] == '#')
                    continue;
                const size_t sp = t.find_first_of(" \t");
                if (sp == std::string::npos)
                    continue;
                const std::string key = t.substr(0, sp);
                const std::string val = trimAscii(std::string_view(t).substr(sp + 1));
                header[key] = val;
                if (key == "DATA")
                    break;
            }

            if (header["DATA"] != "binary")
                throw std::runtime_error("Unsupported PCD DATA mode: " + header["DATA"]);

            std::vector<std::string> fields;
            {
                std::stringstream fs(header["FIELDS"]);
                std::string f;
                while (fs >> f)
                    fields.push_back(f);
            }
            int idx_x = -1, idx_y = -1, idx_z = -1, idx_rgb = -1;
            for (size_t i = 0; i < fields.size(); ++i) {
                if (fields[i] == "x")
                    idx_x = int(i);
                else if (fields[i] == "y")
                    idx_y = int(i);
                else if (fields[i] == "z")
                    idx_z = int(i);
                else if (fields[i] == "rgb" || fields[i] == "rgba")
                    idx_rgb = int(i);
            }
            if (idx_x < 0 || idx_y < 0 || idx_z < 0)
                throw std::runtime_error("PCD missing x/y/z fields: " + header["FIELDS"]);

            std::vector<size_t> field_sizes;
            {
                std::stringstream ss(header["SIZE"]);
                std::string tok;
                while (ss >> tok) {
                    size_t sz = 0;
                    if (!parseStrictSizeT(tok, sz))
                        throw std::runtime_error("Invalid PCD SIZE token '" + tok + "' in " + core::path_to_utf8(path));
                    field_sizes.push_back(sz);
                }
            }
            if (field_sizes.size() != fields.size())
                throw std::runtime_error("PCD SIZE field count mismatch");

            std::vector<size_t> field_counts(fields.size(), 1);
            if (!header["COUNT"].empty()) {
                field_counts.clear();
                std::stringstream cs(header["COUNT"]);
                std::string tok;
                while (cs >> tok) {
                    size_t cnt = 0;
                    if (!parseStrictSizeT(tok, cnt))
                        throw std::runtime_error("Invalid PCD COUNT token '" + tok + "' in " + core::path_to_utf8(path));
                    field_counts.push_back(cnt);
                }
                if (field_counts.size() != fields.size())
                    throw std::runtime_error("PCD COUNT field count mismatch");
                for (const size_t cnt : field_counts) {
                    if (cnt == 0 || cnt > 1024)
                        throw std::runtime_error("Invalid PCD COUNT entry in " + core::path_to_utf8(path));
                }
            }

            if (header["TYPE"].empty())
                throw std::runtime_error("PCD missing TYPE header: " + core::path_to_utf8(path));
            {
                std::vector<std::string> field_types;
                std::stringstream ts(header["TYPE"]);
                std::string ty;
                while (ts >> ty)
                    field_types.push_back(ty);
                if (field_types.size() != fields.size())
                    throw std::runtime_error("PCD TYPE field count mismatch");
                if (field_types[size_t(idx_x)] != "F" || field_types[size_t(idx_y)] != "F" ||
                    field_types[size_t(idx_z)] != "F") {
                    throw std::runtime_error("PCD x/y/z must be float (TYPE F)");
                }
            }

            if (field_counts[size_t(idx_x)] != 1 || field_counts[size_t(idx_y)] != 1 ||
                field_counts[size_t(idx_z)] != 1) {
                throw std::runtime_error("PCD x/y/z must have COUNT 1");
            }

            constexpr size_t kMaxPointStrideBytes = 65536u;
            std::vector<size_t> field_offsets(fields.size(), 0);
            size_t stride = 0;
            for (size_t i = 0; i < fields.size(); ++i) {
                field_offsets[i] = stride;
                if (field_sizes[i] == 0 || field_sizes[i] > kMaxPointStrideBytes ||
                    field_counts[i] > kMaxPointStrideBytes / field_sizes[i]) {
                    throw std::runtime_error("Invalid PCD field size in " + core::path_to_utf8(path));
                }
                const size_t field_bytes = field_sizes[i] * field_counts[i];
                if (stride > kMaxPointStrideBytes - field_bytes)
                    throw std::runtime_error("PCD point stride exceeds safety limit in " + core::path_to_utf8(path));
                stride += field_bytes;
            }
            if (stride == 0 ||
                field_sizes[size_t(idx_x)] != 4 || field_sizes[size_t(idx_y)] != 4 || field_sizes[size_t(idx_z)] != 4)
                throw std::runtime_error("PCD x/y/z must be 4-byte float32");

            constexpr size_t kMaxPoints = 100'000'000ULL;
            size_t wh_points = 0;
            bool has_wh = false;
            if (!header["WIDTH"].empty()) {
                size_t w = 0, h = 1;
                if (!parseStrictSizeT(header["WIDTH"], w))
                    throw std::runtime_error("Invalid PCD WIDTH in " + core::path_to_utf8(path));
                if (!header["HEIGHT"].empty() && !parseStrictSizeT(header["HEIGHT"], h))
                    throw std::runtime_error("Invalid PCD HEIGHT in " + core::path_to_utf8(path));
                if (w == 0 || h == 0 || w > kMaxPoints || h > kMaxPoints / w)
                    throw std::runtime_error("Invalid PCD WIDTH*HEIGHT in " + core::path_to_utf8(path));
                wh_points = w * h;
                has_wh = true;
            }
            size_t point_count = 0;
            if (!header["POINTS"].empty()) {
                if (!parseStrictSizeT(header["POINTS"], point_count))
                    throw std::runtime_error("Invalid PCD POINTS in " + core::path_to_utf8(path));
                if (has_wh && point_count != wh_points)
                    throw std::runtime_error("PCD POINTS does not match WIDTH*HEIGHT in " + core::path_to_utf8(path));
            } else if (has_wh) {
                point_count = wh_points;
            }
            if (point_count == 0 || point_count > kMaxPoints)
                throw std::runtime_error("Invalid PCD point count in " + core::path_to_utf8(path));

            const std::streampos data_offset = in.tellg();
            if (data_offset < 0)
                throw std::runtime_error("Cannot determine PCD data offset in " + core::path_to_utf8(path));
            in.seekg(0, std::ios::end);
            const std::streampos end_pos = in.tellg();
            in.seekg(data_offset, std::ios::beg);
            if (end_pos < data_offset)
                throw std::runtime_error("Cannot determine PCD file size in " + core::path_to_utf8(path));
            const uint64_t payload_avail = static_cast<uint64_t>(end_pos - data_offset);
            const uint64_t payload_needed = static_cast<uint64_t>(point_count) * static_cast<uint64_t>(stride);
            if (payload_avail < payload_needed) {
                throw std::runtime_error("Truncated binary PCD payload in " + core::path_to_utf8(path) +
                                         ": expected " + std::to_string(payload_needed) + " bytes, got " +
                                         std::to_string(payload_avail));
            }

            ParsedPcdHeader out;
            out.point_count = point_count;
            out.stride = stride;
            out.ox = field_offsets[size_t(idx_x)];
            out.oy = field_offsets[size_t(idx_y)];
            out.oz = field_offsets[size_t(idx_z)];
            out.has_rgb = idx_rgb >= 0 && field_sizes[size_t(idx_rgb)] == 4 && field_counts[size_t(idx_rgb)] == 1;
            out.orgb = out.has_rgb ? field_offsets[size_t(idx_rgb)] : 0;
            out.data_offset = data_offset;
            return out;
        }

        void streamBinaryPcdPoints(
            std::ifstream& in,
            const ParsedPcdHeader& hdr,
            const int keep_every,
            const std::array<float, 9>& R,
            float* pos_dst,
            uint8_t* col_dst,
            const size_t max_kept,
            size_t& global_avail_pts,
            size_t& global_next_keep,
            size_t& kept) {
            constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
            const size_t chunk_pts = std::max<size_t>(1, kChunkBytes / hdr.stride);
            std::vector<uint8_t> buf(chunk_pts * hdr.stride);

            size_t file_avail = 0;
            while (file_avail < hdr.point_count) {
                const size_t want = std::min(chunk_pts, hdr.point_count - file_avail);
                in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want * hdr.stride));
                const size_t got = static_cast<size_t>(in.gcount()) / hdr.stride;
                if (got == 0)
                    break;
                for (size_t local = global_next_keep - global_avail_pts;
                     local < got && kept < max_kept;
                     local += size_t(keep_every)) {
                    const uint8_t* p = buf.data() + local * hdr.stride;
                    float x = 0.0f, y = 0.0f, z = 0.0f;
                    std::memcpy(&x, p + hdr.ox, 4);
                    std::memcpy(&y, p + hdr.oy, 4);
                    std::memcpy(&z, p + hdr.oz, 4);
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                        continue;
                    pos_dst[3 * kept + 0] = R[0] * x + R[1] * y + R[2] * z;
                    pos_dst[3 * kept + 1] = R[3] * x + R[4] * y + R[5] * z;
                    pos_dst[3 * kept + 2] = R[6] * x + R[7] * y + R[8] * z;
                    if (hdr.has_rgb) {
                        uint32_t packed = 0;
                        std::memcpy(&packed, p + hdr.orgb, 4);
                        col_dst[3 * kept + 0] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
                        col_dst[3 * kept + 1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
                        col_dst[3 * kept + 2] = static_cast<uint8_t>(packed & 0xFFu);
                    } else {
                        col_dst[3 * kept + 0] = 180;
                        col_dst[3 * kept + 1] = 180;
                        col_dst[3 * kept + 2] = 180;
                    }
                    ++kept;
                }
                file_avail += got;
                global_avail_pts += got;
                if (global_next_keep < global_avail_pts) {
                    const size_t rem = (global_avail_pts - global_next_keep) % size_t(keep_every);
                    global_next_keep = rem == 0 ? global_avail_pts : (global_avail_pts + size_t(keep_every) - rem);
                }
            }
            if (file_avail < hdr.point_count)
                throw std::runtime_error("Truncated binary PCD payload: expected " +
                                         std::to_string(hdr.point_count) + " points, got " +
                                         std::to_string(file_avail));
        }
    } // namespace

    BinaryPcdCloud loadBinaryPcd(
        const std::filesystem::path& path,
        int keep_every,
        const std::array<float, 9>& R) {
        keep_every = std::max(1, keep_every);
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open PCD file: " + core::path_to_utf8(path));

        const ParsedPcdHeader hdr = parseBinaryPcdHeader(in, path);
        const size_t est = (hdr.point_count + size_t(keep_every) - 1) / size_t(keep_every);
        auto pos_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::Float32);
        auto col_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::UInt8);
        float* pos_dst = pos_t.ptr<float>();
        uint8_t* col_dst = col_t.ptr<uint8_t>();

        size_t avail_pts = 0;
        size_t kept = 0;
        size_t next_keep = 0;
        streamBinaryPcdPoints(in, hdr, keep_every, R, pos_dst, col_dst, est, avail_pts, next_keep, kept);

        BinaryPcdCloud result;
        result.total_points_in_file = avail_pts;
        if (kept == est) {
            result.positions = std::move(pos_t);
            result.colors = std::move(col_t);
        } else {
            result.positions = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::Float32);
            result.colors = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::UInt8);
            if (kept > 0) {
                std::memcpy(result.positions.ptr<float>(), pos_dst, kept * 3 * sizeof(float));
                std::memcpy(result.colors.ptr<uint8_t>(), col_dst, kept * 3);
            }
        }
        return result;
    }

    BinaryPcdCloud loadBinaryPcdDirectory(
        const std::filesystem::path& dir,
        int keep_every,
        const std::array<float, 9>& R) {
        keep_every = std::max(1, keep_every);
        std::error_code ec;
        if (!lfs::core::native_fs::is_directory(dir, ec))
            throw std::runtime_error("Not a PCD directory: " + core::path_to_utf8(dir));

        std::vector<std::filesystem::path> files;
        auto it = lfs::core::native_fs::directory_iterator(dir, ec);
        if (ec)
            throw std::runtime_error("Failed enumerating PCD directory " + core::path_to_utf8(dir) + ": " + ec.message());
        for (; !ec && it != std::filesystem::directory_iterator{}; it.increment(ec)) {
            std::error_code f_ec;
            if (!it->is_regular_file(f_ec) || f_ec)
                continue;
            const auto name = core::path_to_utf8(it->path().filename());
            if (name.empty() || name[0] == '.')
                continue;
            if (toLowerAscii(core::path_to_utf8(it->path().extension())) == ".pcd")
                files.push_back(lfs::core::native_fs::entry_path(dir, it->path()));
        }
        if (ec)
            throw std::runtime_error("Failed iterating PCD directory " + core::path_to_utf8(dir) + ": " + ec.message());
        if (files.empty())
            throw std::runtime_error("No .pcd files found in directory: " + core::path_to_utf8(dir));

        std::sort(files.begin(), files.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
            return naturalStringLess(core::path_to_utf8(a.filename()), core::path_to_utf8(b.filename()));
        });

        constexpr size_t kMaxTotalPoints = 100'000'000ULL;
        std::vector<ParsedPcdHeader> headers;
        headers.reserve(files.size());
        size_t total_declared = 0;
        for (const auto& f : files) {
            std::ifstream in(lfs::core::native_fs::native_path(f), std::ios::binary);
            if (!in)
                throw std::runtime_error("Cannot open PCD file: " + core::path_to_utf8(f));
            const ParsedPcdHeader hdr = parseBinaryPcdHeader(in, f);
            if (hdr.point_count > kMaxTotalPoints - total_declared)
                throw std::runtime_error("Combined PCD directory point count exceeds safety limit");
            total_declared += hdr.point_count;
            headers.push_back(hdr);
        }

        const size_t est = (total_declared + size_t(keep_every) - 1) / size_t(keep_every);
        auto pos_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::Float32);
        auto col_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::UInt8);
        float* pos_dst = pos_t.ptr<float>();
        uint8_t* col_dst = col_t.ptr<uint8_t>();

        size_t avail_pts = 0;
        size_t next_keep = 0;
        size_t kept = 0;
        for (size_t i = 0; i < files.size(); ++i) {
            std::ifstream in(lfs::core::native_fs::native_path(files[i]), std::ios::binary);
            if (!in)
                throw std::runtime_error("Cannot reopen PCD file: " + core::path_to_utf8(files[i]));
            in.seekg(headers[i].data_offset, std::ios::beg);
            streamBinaryPcdPoints(in, headers[i], keep_every, R, pos_dst, col_dst, est, avail_pts, next_keep, kept);
        }

        BinaryPcdCloud result;
        result.total_points_in_file = avail_pts;
        if (kept == est) {
            result.positions = std::move(pos_t);
            result.colors = std::move(col_t);
        } else {
            result.positions = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::Float32);
            result.colors = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::UInt8);
            if (kept > 0) {
                std::memcpy(result.positions.ptr<float>(), pos_dst, kept * 3 * sizeof(float));
                std::memcpy(result.colors.ptr<uint8_t>(), col_dst, kept * 3);
            }
        }
        return result;
    }

    BinaryPcdCloud loadBinaryLas(
        const std::filesystem::path& path,
        int keep_every,
        const std::array<float, 9>& R) {
        keep_every = std::max(1, keep_every);
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("Cannot open LAS file: " + core::path_to_utf8(path));

        const std::streamoff file_size_off = in.tellg();
        if (file_size_off < 227)
            throw std::runtime_error("LAS file too small for header: " + core::path_to_utf8(path));
        const uint64_t file_size = static_cast<uint64_t>(file_size_off);
        in.seekg(0, std::ios::beg);

        uint8_t hdr[375]{};
        const size_t hdr_read_len = static_cast<size_t>(std::min<uint64_t>(file_size, sizeof(hdr)));
        in.read(reinterpret_cast<char*>(hdr), static_cast<std::streamsize>(hdr_read_len));
        if (static_cast<size_t>(in.gcount()) < 227 || std::memcmp(hdr, "LASF", 4) != 0)
            throw std::runtime_error("Invalid LAS header signature: " + core::path_to_utf8(path));

        auto readLe = [&](const size_t off, auto& out_val) {
            std::memcpy(&out_val, hdr + off, sizeof(out_val));
        };

        const uint8_t ver_major = hdr[24];
        const uint8_t ver_minor = hdr[25];
        uint16_t header_size = 0;
        uint32_t offset_to_points = 0;
        uint16_t record_len = 0;
        uint32_t legacy_count = 0;
        readLe(94, header_size);
        readLe(96, offset_to_points);
        const uint8_t raw_fmt = hdr[104];
        if ((raw_fmt & 0x80u) != 0)
            throw std::runtime_error("Compressed LAZ is not supported by streaming LAS reader: " + core::path_to_utf8(path));
        const uint8_t fmt = raw_fmt & 0x3Fu;
        readLe(105, record_len);
        readLe(107, legacy_count);

        double sx = 1.0, sy = 1.0, sz = 1.0;
        double ox = 0.0, oy = 0.0, oz = 0.0;
        readLe(131, sx);
        readLe(139, sy);
        readLe(147, sz);
        readLe(155, ox);
        readLe(163, oy);
        readLe(171, oz);

        uint64_t point_count = legacy_count;
        if ((ver_major > 1 || (ver_major == 1 && ver_minor >= 4)) && header_size >= 375 && hdr_read_len >= 255) {
            uint64_t ext_count = 0;
            readLe(247, ext_count);
            if (ext_count > 0)
                point_count = ext_count;
        }

        if (record_len < 12 || offset_to_points >= file_size)
            throw std::runtime_error("Invalid LAS record length or point data offset");

        const uint64_t max_file_pts = (file_size - offset_to_points) / record_len;
        if (point_count == 0 || point_count > max_file_pts)
            point_count = max_file_pts;
        constexpr uint64_t kMaxPoints = 200'000'000ULL;
        if (point_count == 0 || point_count > kMaxPoints)
            throw std::runtime_error("Invalid LAS point count");

        size_t rgb_off = SIZE_MAX;
        switch (fmt) {
        case 2: rgb_off = 20; break;
        case 3:
        case 5: rgb_off = 28; break;
        case 7:
        case 8:
        case 10: rgb_off = 30; break;
        default: break;
        }
        const bool has_rgb = (rgb_off != SIZE_MAX) && (rgb_off + 6 <= record_len);

        const size_t est = static_cast<size_t>((point_count + uint64_t(keep_every) - 1ULL) / uint64_t(keep_every));
        auto pos_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::Float32);
        auto col_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::UInt8);
        float* pos_dst = pos_t.ptr<float>();
        uint8_t* col_dst = col_t.ptr<uint8_t>();

        constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
        const size_t chunk_pts = std::max<size_t>(1, kChunkBytes / record_len);
        std::vector<uint8_t> buf(chunk_pts * record_len);

        // Probe first chunk to distinguish standard 16-bit LAS RGB (0..65535) from legacy 8-bit (0..255).
        in.seekg(static_cast<std::streamoff>(offset_to_points), std::ios::beg);
        bool rgb_is_16bit = true;
        if (has_rgb) {
            const size_t probe_want = static_cast<size_t>(std::min<uint64_t>(point_count, 4096ULL));
            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(probe_want * record_len));
            const size_t probe_got = static_cast<size_t>(in.gcount()) / record_len;
            uint16_t max_c = 0;
            for (size_t i = 0; i < probe_got; ++i) {
                const uint8_t* p = buf.data() + i * record_len + rgb_off;
                uint16_t r = 0, g = 0, b = 0;
                std::memcpy(&r, p + 0, 2);
                std::memcpy(&g, p + 2, 2);
                std::memcpy(&b, p + 4, 2);
                max_c = std::max({max_c, r, g, b});
                if (max_c > 255)
                    break;
            }
            rgb_is_16bit = (max_c > 255 || max_c == 0);
            in.clear();
            in.seekg(static_cast<std::streamoff>(offset_to_points), std::ios::beg);
        }

        size_t avail_pts = 0;
        size_t kept = 0;
        size_t next_keep = 0;
        while (avail_pts < point_count) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk_pts, point_count - avail_pts));
            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want * record_len));
            const size_t got = static_cast<size_t>(in.gcount()) / record_len;
            if (got == 0)
                break;
            for (size_t local = next_keep - avail_pts; local < got; local += size_t(keep_every)) {
                const uint8_t* p = buf.data() + local * record_len;
                int32_t xi = 0, yi = 0, zi = 0;
                std::memcpy(&xi, p + 0, 4);
                std::memcpy(&yi, p + 4, 4);
                std::memcpy(&zi, p + 8, 4);
                const float x = static_cast<float>(static_cast<double>(xi) * sx + ox);
                const float y = static_cast<float>(static_cast<double>(yi) * sy + oy);
                const float z = static_cast<float>(static_cast<double>(zi) * sz + oz);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    continue;
                pos_dst[3 * kept + 0] = R[0] * x + R[1] * y + R[2] * z;
                pos_dst[3 * kept + 1] = R[3] * x + R[4] * y + R[5] * z;
                pos_dst[3 * kept + 2] = R[6] * x + R[7] * y + R[8] * z;
                if (has_rgb) {
                    uint16_t r = 0, g = 0, b = 0;
                    std::memcpy(&r, p + rgb_off + 0, 2);
                    std::memcpy(&g, p + rgb_off + 2, 2);
                    std::memcpy(&b, p + rgb_off + 4, 2);
                    if (rgb_is_16bit) {
                        col_dst[3 * kept + 0] = static_cast<uint8_t>(r >> 8);
                        col_dst[3 * kept + 1] = static_cast<uint8_t>(g >> 8);
                        col_dst[3 * kept + 2] = static_cast<uint8_t>(b >> 8);
                    } else {
                        col_dst[3 * kept + 0] = static_cast<uint8_t>(r & 0xFFu);
                        col_dst[3 * kept + 1] = static_cast<uint8_t>(g & 0xFFu);
                        col_dst[3 * kept + 2] = static_cast<uint8_t>(b & 0xFFu);
                    }
                } else {
                    col_dst[3 * kept + 0] = 180;
                    col_dst[3 * kept + 1] = 180;
                    col_dst[3 * kept + 2] = 180;
                }
                ++kept;
            }
            avail_pts += got;
            if (next_keep < avail_pts) {
                const size_t rem = (avail_pts - next_keep) % size_t(keep_every);
                next_keep = rem == 0 ? avail_pts : (avail_pts + size_t(keep_every) - rem);
            }
        }

        BinaryPcdCloud result;
        result.total_points_in_file = avail_pts;
        if (kept == est) {
            result.positions = std::move(pos_t);
            result.colors = std::move(col_t);
        } else {
            result.positions = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::Float32);
            result.colors = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::UInt8);
            if (kept > 0) {
                std::memcpy(result.positions.ptr<float>(), pos_dst, kept * 3 * sizeof(float));
                std::memcpy(result.colors.ptr<uint8_t>(), col_dst, kept * 3);
            }
        }
        return result;
    }

} // namespace lfs::io
