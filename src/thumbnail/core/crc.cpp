/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "crc.hpp"

#include <array>

namespace lfs::thumbnail {

    namespace {

        constexpr std::array<uint32_t, 256> makeCrcTable(const uint32_t reflected_poly) noexcept {
            std::array<uint32_t, 256> table{};
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t crc = i;
                for (int bit = 0; bit < 8; ++bit) {
                    crc = (crc & 1u) != 0 ? ((crc >> 1) ^ reflected_poly) : (crc >> 1);
                }
                table[i] = crc;
            }
            return table;
        }

        // Castagnoli polynomial (reflected) for .licht container records.
        inline constexpr auto kCrc32cTable = makeCrcTable(0x82F63B78u);
        // IEEE 802.3 polynomial (reflected) for PNG chunks.
        inline constexpr auto kCrc32IeeeTable = makeCrcTable(0xEDB88320u);

        uint32_t updateCrc(const std::array<uint32_t, 256>& table,
                           const void* data, const size_t len, const uint32_t seed) noexcept {
            if (data == nullptr || len == 0) {
                return seed;
            }
            const auto* bytes = static_cast<const uint8_t*>(data);
            uint32_t crc = ~seed;
            for (size_t i = 0; i < len; ++i) {
                crc = table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8);
            }
            return ~crc;
        }

    } // namespace

    uint32_t crc32c(const void* data, const size_t len, const uint32_t seed) noexcept {
        return updateCrc(kCrc32cTable, data, len, seed);
    }

    uint32_t crc32_ieee(const void* data, const size_t len, const uint32_t seed) noexcept {
        return updateCrc(kCrc32IeeeTable, data, len, seed);
    }

} // namespace lfs::thumbnail
