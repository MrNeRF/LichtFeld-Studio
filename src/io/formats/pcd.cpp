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

        std::vector<uint8_t> raw(point_count * stride);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        const size_t avail_pts = static_cast<size_t>(in.gcount()) / stride;

        const size_t est = (avail_pts + size_t(keep_every) - 1) / size_t(keep_every);
        std::vector<float> xyz;
        std::vector<uint8_t> rgb;
        xyz.reserve(est * 3);
        rgb.reserve(est * 3);

        const size_t ox = field_offsets[size_t(idx_x)];
        const size_t oy = field_offsets[size_t(idx_y)];
        const size_t oz = field_offsets[size_t(idx_z)];
        const bool has_rgb = idx_rgb >= 0 && field_sizes[size_t(idx_rgb)] == 4;
        const size_t orgb = has_rgb ? field_offsets[size_t(idx_rgb)] : 0;

        for (size_t i = 0; i < avail_pts; i += size_t(keep_every)) {
            const uint8_t* p = raw.data() + i * stride;
            float x = 0.0f, y = 0.0f, z = 0.0f;
            std::memcpy(&x, p + ox, 4);
            std::memcpy(&y, p + oy, 4);
            std::memcpy(&z, p + oz, 4);
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            xyz.push_back(R[0] * x + R[1] * y + R[2] * z);
            xyz.push_back(R[3] * x + R[4] * y + R[5] * z);
            xyz.push_back(R[6] * x + R[7] * y + R[8] * z);
            if (has_rgb) {
                uint32_t packed = 0;
                std::memcpy(&packed, p + orgb, 4);
                rgb.push_back(static_cast<uint8_t>((packed >> 16) & 0xFFu));
                rgb.push_back(static_cast<uint8_t>((packed >> 8) & 0xFFu));
                rgb.push_back(static_cast<uint8_t>(packed & 0xFFu));
            } else {
                rgb.push_back(180);
                rgb.push_back(180);
                rgb.push_back(180);
            }
        }

        const size_t kept = xyz.size() / 3;
        BinaryPcdCloud result;
        result.total_points_in_file = avail_pts;
        result.positions = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::Float32);
        result.colors = core::Tensor::empty({kept, 3}, core::Device::CPU, core::DataType::UInt8);
        if (kept > 0) {
            std::memcpy(result.positions.ptr<float>(), xyz.data(), xyz.size() * sizeof(float));
            std::memcpy(result.colors.ptr<uint8_t>(), rgb.data(), rgb.size());
        }
        return result;
    }

} // namespace lfs::io
