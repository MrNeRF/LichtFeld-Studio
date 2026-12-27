/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "png_validator.hpp"

#include "crc.hpp"
#include "limits.hpp"

#include <array>
#include <cstring>

namespace lfs::thumbnail {

    namespace {

        constexpr std::array<uint8_t, 8> kPngSignature = {
            0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};

        uint16_t readU16Be(const uint8_t* p) noexcept {
            return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) |
                                         static_cast<uint16_t>(p[1]));
        }

        uint32_t readU32Be(const uint8_t* p) noexcept {
            return (static_cast<uint32_t>(p[0]) << 24) |
                   (static_cast<uint32_t>(p[1]) << 16) |
                   (static_cast<uint32_t>(p[2]) << 8) |
                   static_cast<uint32_t>(p[3]);
        }

        constexpr uint32_t makeChunkTag(const char a, const char b, const char c, const char d) noexcept {
            return (static_cast<uint32_t>(static_cast<uint8_t>(a)) << 24) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 16) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 8) |
                   static_cast<uint32_t>(static_cast<uint8_t>(d));
        }

        constexpr uint32_t kTagIHDR = makeChunkTag('I', 'H', 'D', 'R');
        constexpr uint32_t kTagPLTE = makeChunkTag('P', 'L', 'T', 'E');
        constexpr uint32_t kTagIDAT = makeChunkTag('I', 'D', 'A', 'T');
        constexpr uint32_t kTagIEND = makeChunkTag('I', 'E', 'N', 'D');
        constexpr uint32_t kTagTRNS = makeChunkTag('t', 'R', 'N', 'S');
        constexpr uint32_t kTagACTL = makeChunkTag('a', 'c', 'T', 'L');
        constexpr uint32_t kTagFCTL = makeChunkTag('f', 'c', 'T', 'L');
        constexpr uint32_t kTagFDAT = makeChunkTag('f', 'd', 'A', 'T');

        bool isAsciiLetter(const uint8_t c) noexcept {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        }

        bool isValidBitDepthForColorType(const uint8_t color_type, const uint8_t bit_depth) noexcept {
            switch (color_type) {
            case 0: // Grayscale
                return bit_depth == 1 || bit_depth == 2 || bit_depth == 4 ||
                       bit_depth == 8 || bit_depth == 16;
            case 2: // RGB
            case 4: // Grayscale + Alpha
            case 6: // RGBA
                return bit_depth == 8 || bit_depth == 16;
            case 3: // Indexed
                return bit_depth == 1 || bit_depth == 2 || bit_depth == 4 || bit_depth == 8;
            default:
                return false;
            }
        }

        uint32_t channelsForColorType(const uint8_t color_type) noexcept {
            switch (color_type) {
            case 0:
            case 3:
                return 1u;
            case 2:
                return 3u;
            case 4:
                return 2u;
            case 6:
                return 4u;
            default:
                return 0u;
            }
        }

        bool validateFilteredScanlineArithmetic(const uint32_t width, const uint32_t height,
                                                const uint8_t bit_depth, const uint8_t color_type,
                                                const uint8_t interlace) noexcept {
            const uint32_t channels = channelsForColorType(color_type);
            if (channels == 0) {
                return false;
            }
            const uint64_t bpp = static_cast<uint64_t>(channels) * static_cast<uint64_t>(bit_depth);

            auto addPassBytes = [bpp](const uint32_t pass_w, const uint32_t pass_h,
                                      uint64_t& total) noexcept -> bool {
                if (pass_w == 0 || pass_h == 0) {
                    return true;
                }
                uint64_t row_bits = 0;
                if (!checkedMul(static_cast<uint64_t>(pass_w), bpp, row_bits)) {
                    return false;
                }
                uint64_t row_bits_padded = 0;
                if (!checkedAdd(row_bits, 7ull, row_bits_padded)) {
                    return false;
                }
                const uint64_t row_bytes = row_bits_padded / 8ull;
                uint64_t filtered_row = 0;
                if (!checkedAdd(row_bytes, 1ull, filtered_row)) {
                    return false;
                }
                uint64_t pass_bytes = 0;
                if (!checkedMul(filtered_row, static_cast<uint64_t>(pass_h), pass_bytes)) {
                    return false;
                }
                return checkedAdd(total, pass_bytes, total);
            };

            uint64_t total_filtered = 0;
            if (interlace == 0) {
                return addPassBytes(width, height, total_filtered);
            }

            static constexpr uint32_t kStartX[7] = {0, 4, 0, 2, 0, 1, 0};
            static constexpr uint32_t kStepX[7] = {8, 8, 4, 4, 2, 2, 1};
            static constexpr uint32_t kStartY[7] = {0, 0, 4, 0, 2, 0, 1};
            static constexpr uint32_t kStepY[7] = {8, 8, 8, 4, 4, 2, 2};
            for (int pass = 0; pass < 7; ++pass) {
                const uint32_t pw = (width > kStartX[pass])
                                        ? ((width - 1u - kStartX[pass]) / kStepX[pass] + 1u)
                                        : 0u;
                const uint32_t ph = (height > kStartY[pass])
                                        ? ((height - 1u - kStartY[pass]) / kStepY[pass] + 1u)
                                        : 0u;
                if (!addPassBytes(pw, ph, total_filtered)) {
                    return false;
                }
            }
            return total_filtered > 0;
        }

    } // namespace

    bool validateAndStripPng(const uint8_t* data, const size_t len,
                             PngInfo& out_info,
                             std::vector<uint8_t>* out_stripped) {
        out_info = {};
        if (out_stripped != nullptr) {
            out_stripped->clear();
        }

        if (data == nullptr || len < kPngSignature.size() + 12u ||
            static_cast<uint64_t>(len) > kMaxLichtPreviewBytes) {
            return false;
        }
        if (std::memcmp(data, kPngSignature.data(), kPngSignature.size()) != 0) {
            return false;
        }

        std::vector<uint8_t> stripped;

        PngInfo info{};
        bool seen_ihdr = false;
        bool seen_plte = false;
        uint32_t plte_entries = 0;
        bool seen_trns = false;
        bool seen_idat = false;
        bool idat_ended = false;
        bool seen_iend = false;
        uint64_t total_idat_bytes = 0;
        uint32_t chunk_count = 0;

        size_t pos = kPngSignature.size();
        while (pos < len) {
            if (len - pos < 12u) {
                return false;
            }
            ++chunk_count;
            if (chunk_count > kMaxPngChunks) {
                return false;
            }

            const uint32_t chunk_len = readU32Be(data + pos);
            if (chunk_len > 0x7FFFFFFFu) {
                return false;
            }
            if (static_cast<size_t>(chunk_len) > len - pos - 12u) {
                return false;
            }

            const uint8_t* type_ptr = data + pos + 4u;
            if (!isAsciiLetter(type_ptr[0]) || !isAsciiLetter(type_ptr[1]) ||
                !isAsciiLetter(type_ptr[2]) || !isAsciiLetter(type_ptr[3])) {
                return false;
            }

            const uint32_t stored_crc = readU32Be(data + pos + 8u + chunk_len);
            const uint32_t actual_crc = crc32_ieee(type_ptr, 4u + static_cast<size_t>(chunk_len));
            if (actual_crc != stored_crc) {
                return false;
            }

            const uint32_t tag = readU32Be(type_ptr);
            const uint8_t* body = data + pos + 8u;
            const size_t total_chunk_bytes = 12u + static_cast<size_t>(chunk_len);
            const bool is_critical = (type_ptr[0] & 0x20u) == 0;

            bool keep_chunk = false;

            if (!seen_ihdr) {
                if (tag != kTagIHDR || chunk_len != 13u) {
                    return false;
                }
                const uint32_t width = readU32Be(body + 0);
                const uint32_t height = readU32Be(body + 4);
                const uint8_t bit_depth = body[8];
                const uint8_t color_type = body[9];
                const uint8_t compression = body[10];
                const uint8_t filter = body[11];
                const uint8_t interlace = body[12];

                if (width < 1u || width > kMaxPngSide ||
                    height < 1u || height > kMaxPngSide) {
                    return false;
                }
                uint64_t pixels = 0;
                if (!checkedMul(static_cast<uint64_t>(width), static_cast<uint64_t>(height), pixels) ||
                    pixels > kMaxPngSourcePixels) {
                    return false;
                }
                if (!isValidBitDepthForColorType(color_type, bit_depth) ||
                    compression != 0u || filter != 0u || interlace > 1u) {
                    return false;
                }
                if (!validateFilteredScanlineArithmetic(width, height, bit_depth, color_type, interlace)) {
                    return false;
                }

                info.width = width;
                info.height = height;
                info.bit_depth = bit_depth;
                info.color_type = color_type;
                info.has_transparency = (color_type == 4u || color_type == 6u);
                seen_ihdr = true;
                keep_chunk = true;
                if (out_stripped != nullptr) {
                    // Stripped output is strictly <= len; reserving len once avoids
                    // geometric vector growth beyond the caller's input-length budget.
                    stripped.reserve(len);
                    stripped.insert(stripped.end(), kPngSignature.begin(), kPngSignature.end());
                }
            } else if (tag == kTagIHDR) {
                return false;
            } else if (tag == kTagPLTE) {
                if (seen_plte || seen_idat || seen_trns) {
                    return false;
                }
                if (info.color_type == 0u || info.color_type == 4u) {
                    return false;
                }
                if (chunk_len == 0u || (chunk_len % 3u) != 0u) {
                    return false;
                }
                plte_entries = chunk_len / 3u;
                const uint32_t max_entries =
                    (info.color_type == 3u) ? (1u << info.bit_depth) : 256u;
                if (plte_entries > max_entries) {
                    return false;
                }
                seen_plte = true;
                keep_chunk = true;
            } else if (tag == kTagTRNS) {
                if (seen_trns || seen_idat) {
                    return false;
                }
                if (info.color_type == 4u || info.color_type == 6u) {
                    return false;
                }
                const uint32_t max_sample = (1u << info.bit_depth) - 1u;
                if (info.color_type == 0u) {
                    if (chunk_len != 2u) {
                        return false;
                    }
                    if (readU16Be(body) > max_sample) {
                        return false;
                    }
                } else if (info.color_type == 2u) {
                    if (chunk_len != 6u) {
                        return false;
                    }
                    if (readU16Be(body + 0) > max_sample ||
                        readU16Be(body + 2) > max_sample ||
                        readU16Be(body + 4) > max_sample) {
                        return false;
                    }
                } else if (info.color_type == 3u) {
                    if (!seen_plte || chunk_len < 1u || chunk_len > plte_entries) {
                        return false;
                    }
                }
                seen_trns = true;
                info.has_transparency = true;
                keep_chunk = true;
            } else if (tag == kTagIDAT) {
                if (idat_ended || chunk_len == 0u) {
                    return false;
                }
                if (info.color_type == 3u && !seen_plte) {
                    return false;
                }
                if (!checkedAdd(total_idat_bytes, static_cast<uint64_t>(chunk_len), total_idat_bytes)) {
                    return false;
                }
                seen_idat = true;
                keep_chunk = true;
            } else if (tag == kTagIEND) {
                if (chunk_len != 0u) {
                    return false;
                }
                if (pos + total_chunk_bytes != len) {
                    return false;
                }
                seen_iend = true;
                keep_chunk = true;
            } else {
                // Reject unknown critical chunks and unsupported APNG animation chunks.
                if (is_critical || tag == kTagACTL || tag == kTagFCTL || tag == kTagFDAT) {
                    return false;
                }
                if (seen_idat) {
                    idat_ended = true;
                }
                keep_chunk = false;
            }

            if (out_stripped != nullptr && keep_chunk) {
                stripped.insert(stripped.end(), data + pos, data + pos + total_chunk_bytes);
            }

            pos += total_chunk_bytes;
            if (seen_iend) {
                break;
            }
        }

        if (!seen_ihdr || !seen_idat || total_idat_bytes == 0u || !seen_iend || pos != len) {
            return false;
        }
        if (info.color_type == 3u && !seen_plte) {
            return false;
        }

        out_info = info;
        if (out_stripped != nullptr) {
            *out_stripped = std::move(stripped);
        }
        return true;
    }

} // namespace lfs::thumbnail
