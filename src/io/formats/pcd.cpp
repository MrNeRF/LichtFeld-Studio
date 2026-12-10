/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/pcd.hpp"

#include <core/native_fs.hpp>
#include <core/path_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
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
    } // namespace

    BinaryPcdCloud loadBinaryPcd(
        const std::filesystem::path& path,
        int keep_every,
        const std::array<float, 9>& R) {
        keep_every = std::max(1, keep_every);
        std::ifstream in(lfs::core::native_fs::native_path(path), std::ios::binary);
        if (!in)
            throw std::runtime_error("Cannot open PCD file: " + core::path_to_utf8(path));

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
            size_t sz = 0;
            while (ss >> sz)
                field_sizes.push_back(sz);
        }
        if (field_sizes.size() != fields.size())
            throw std::runtime_error("PCD SIZE field count mismatch");

        std::vector<size_t> field_offsets(fields.size(), 0);
        size_t stride = 0;
        for (size_t i = 0; i < fields.size(); ++i) {
            field_offsets[i] = stride;
            stride += field_sizes[i];
        }
        if (field_sizes[size_t(idx_x)] != 4 || field_sizes[size_t(idx_y)] != 4 || field_sizes[size_t(idx_z)] != 4)
            throw std::runtime_error("PCD x/y/z must be 4-byte float32");

        size_t point_count = 0;
        if (!header["POINTS"].empty()) {
            point_count = std::stoull(header["POINTS"]);
        } else if (!header["WIDTH"].empty()) {
            const size_t w = std::stoull(header["WIDTH"]);
            const size_t h = header["HEIGHT"].empty() ? 1 : std::stoull(header["HEIGHT"]);
            point_count = w * h;
        }
        constexpr size_t kMaxPoints = 100'000'000ULL;
        if (point_count == 0 || point_count > kMaxPoints)
            throw std::runtime_error("Invalid PCD point count");

        const size_t est = (point_count + size_t(keep_every) - 1) / size_t(keep_every);
        auto pos_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::Float32);
        auto col_t = core::Tensor::empty({est, 3}, core::Device::CPU, core::DataType::UInt8);
        float* pos_dst = pos_t.ptr<float>();
        uint8_t* col_dst = col_t.ptr<uint8_t>();

        const size_t ox = field_offsets[size_t(idx_x)];
        const size_t oy = field_offsets[size_t(idx_y)];
        const size_t oz = field_offsets[size_t(idx_z)];
        const bool has_rgb = idx_rgb >= 0 && field_sizes[size_t(idx_rgb)] == 4;
        const size_t orgb = has_rgb ? field_offsets[size_t(idx_rgb)] : 0;

        constexpr size_t kChunkBytes = 4ULL * 1024ULL * 1024ULL;
        const size_t chunk_pts = std::max<size_t>(1, kChunkBytes / stride);
        std::vector<uint8_t> buf(chunk_pts * stride);

        size_t avail_pts = 0;
        size_t kept = 0;
        size_t next_keep = 0;
        while (avail_pts < point_count) {
            const size_t want = std::min(chunk_pts, point_count - avail_pts);
            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want * stride));
            const size_t got = static_cast<size_t>(in.gcount()) / stride;
            if (got == 0)
                break;
            for (size_t local = next_keep - avail_pts; local < got; local += size_t(keep_every)) {
                const uint8_t* p = buf.data() + local * stride;
                float x = 0.0f, y = 0.0f, z = 0.0f;
                std::memcpy(&x, p + ox, 4);
                std::memcpy(&y, p + oy, 4);
                std::memcpy(&z, p + oz, 4);
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    continue;
                pos_dst[3 * kept + 0] = R[0] * x + R[1] * y + R[2] * z;
                pos_dst[3 * kept + 1] = R[3] * x + R[4] * y + R[5] * z;
                pos_dst[3 * kept + 2] = R[6] * x + R[7] * y + R[8] * z;
                if (has_rgb) {
                    uint32_t packed = 0;
                    std::memcpy(&packed, p + orgb, 4);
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
