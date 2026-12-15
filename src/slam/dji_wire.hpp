/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::slam::dji {
    struct Field {
        unsigned number, wire;
        uint64_t integer = 0;
        std::string_view bytes;
    };

    inline uint64_t varint(std::string_view data, size_t& offset) {
        uint64_t result = 0;
        for (unsigned shift = 0; shift < 64 && offset < data.size(); shift += 7) {
            const auto byte = static_cast<uint8_t>(data[offset++]);
            if (shift == 63 && (byte & 0xfe))
                throw std::runtime_error("Invalid DJI metadata integer");
            result |= uint64_t(byte & 127) << shift;
            if (!(byte & 128))
                return result;
        }
        throw std::runtime_error("Truncated DJI metadata integer");
    }

    inline std::vector<Field> fields(std::string_view data) {
        std::vector<Field> result;
        size_t offset = 0;
        while (offset < data.size()) {
            const auto tag = varint(data, offset);
            Field field{static_cast<unsigned>(tag >> 3), static_cast<unsigned>(tag & 7)};
            if (!field.number)
                throw std::runtime_error("Invalid DJI metadata field");
            if (field.wire == 0) {
                field.integer = varint(data, offset);
            } else {
                const auto size = field.wire == 1 ? 8u : field.wire == 5 ? 4u
                                                     : field.wire == 2   ? varint(data, offset)
                                                                         : uint64_t(-1);
                if (size > data.size() - offset)
                    throw std::runtime_error("Truncated or unsupported DJI metadata field");
                field.bytes = data.substr(offset, size);
                offset += size;
            }
            result.push_back(field);
        }
        return result;
    }

    inline Field field(std::string_view data, unsigned number) {
        for (auto value : fields(data))
            if (value.number == number)
                return value;
        return Field{0, 0};
    }

    inline double readFloat(std::string_view bytes) {
        if (bytes.size() != 4)
            throw std::runtime_error("Invalid DJI metadata float");
        uint32_t bits = 0;
        for (unsigned i = 0; i < 4; ++i)
            bits |= uint32_t(static_cast<uint8_t>(bytes[i])) << (8 * i);
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }

    inline double readDouble(std::string_view bytes) {
        if (bytes.size() != 8)
            throw std::runtime_error("Invalid DJI metadata double");
        uint64_t bits = 0;
        for (unsigned i = 0; i < 8; ++i)
            bits |= uint64_t(static_cast<uint8_t>(bytes[i])) << (8 * i);
        double result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
    }

    inline int64_t readSigned64(uint64_t raw) {
        return static_cast<int64_t>(raw);
    }

    inline std::string parseDeviceSerial(std::string_view header) {
        auto serial = field(header, 5).bytes;
        while (!serial.empty() && serial.back() == '\0')
            serial.remove_suffix(1);
        if (serial.empty() || serial.size() > 64)
            return {};
        if (!std::all_of(serial.begin(), serial.end(), [](const unsigned char ch) {
                return ch >= 0x21 && ch <= 0x7E;
            })) {
            return {};
        }
        return std::string(serial);
    }

} // namespace lfs::slam::dji
