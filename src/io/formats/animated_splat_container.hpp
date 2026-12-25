// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>

namespace lfs::io::animated {
    // All supported hosts are little-endian. Both reference writers put the
    // manifest and payload extents at bytes 16..47 of a 64-byte header.
    static_assert(std::endian::native == std::endian::little);
    struct Header {
        std::array<char, 8> magic{};
        uint32_t version{};
        uint32_t header_bytes{};
        uint64_t manifest_offset{}, manifest_bytes{}, payload_offset{}, payload_bytes{};
        uint64_t alignment{}, reserved{};
    };
    static_assert(sizeof(Header) == 64);

    inline bool fits(uint64_t offset, uint64_t bytes, uint64_t extent) {
        return offset <= extent && bytes <= extent - offset;
    }

    inline int64_t integer(const nlohmann::json& value) {
        if (!value.is_number_integer() || (value.is_number_unsigned() && value.get<uint64_t>() > INT32_MAX))
            throw std::runtime_error("Invalid animated splat timeline or row count");
        const auto v = value.get<int64_t>();
        if (v < INT32_MIN || v > INT32_MAX)
            throw std::runtime_error("Invalid animated splat timeline index");
        return v;
    }

    struct Container {
        Header header;
        nlohmann::json manifest;

        static Container open(std::istream& in, std::array<char, 8> magic, uint32_t version, uint32_t header_bytes) {
            Header h{};
            in.seekg(0, std::ios::end);
            const auto end = in.tellg();
            in.seekg(0);
            if (end < 0 || !in.read(reinterpret_cast<char*>(&h), sizeof(h)) || h.magic != magic ||
                h.version != version || h.header_bytes != header_bytes)
                throw std::runtime_error("Invalid animated splat header");
            if (h.manifest_offset < sizeof(h) || !fits(h.manifest_offset, h.manifest_bytes, h.payload_offset) ||
                !fits(h.payload_offset, h.payload_bytes, static_cast<uint64_t>(end)) ||
                h.manifest_bytes > 64 * 1024 * 1024)
                throw std::runtime_error("Invalid animated splat manifest or payload extent");
            std::string json(h.manifest_bytes, '\0');
            in.seekg(h.manifest_offset);
            if (!in.read(json.data(), json.size()))
                throw std::runtime_error("Incomplete animated splat manifest");
            return {h, nlohmann::json::parse(json)};
        }

        void read(std::istream& in, uint64_t offset, std::span<std::byte> destination) const {
            if (!fits(offset, destination.size(), header.payload_bytes))
                throw std::runtime_error("Animated splat stream outside payload");
            in.seekg(header.payload_offset + offset);
            if (!in.read(reinterpret_cast<char*>(destination.data()), destination.size()))
                throw std::runtime_error("Incomplete animated splat stream");
        }
    };
} // namespace lfs::io::animated
