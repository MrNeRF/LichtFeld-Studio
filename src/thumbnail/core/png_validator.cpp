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

        bool computeFilteredScanlineBytes(const uint32_t width, const uint32_t height,
                                          const uint8_t bit_depth, const uint8_t color_type,
                                          const uint8_t interlace,
                                          uint64_t& out_total_filtered) noexcept {
            out_total_filtered = 0;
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
                if (!addPassBytes(width, height, total_filtered) || total_filtered == 0) {
                    return false;
                }
                out_total_filtered = total_filtered;
                return true;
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
            if (total_filtered == 0) {
                return false;
            }
            out_total_filtered = total_filtered;
            return true;
        }

        struct IdatSpan {
            const uint8_t* ptr = nullptr;
            size_t len = 0;
        };

        class IdatBitReader {
        public:
            explicit IdatBitReader(const std::vector<IdatSpan>& spans) noexcept : spans_(spans) {}

            [[nodiscard]] bool readByteRaw(uint8_t& out) noexcept {
                if (bit_count_ != 0u) {
                    return false;
                }
                while (span_idx_ < spans_.size()) {
                    const auto& span = spans_[span_idx_];
                    if (byte_idx_ < span.len) {
                        out = span.ptr[byte_idx_++];
                        return true;
                    }
                    ++span_idx_;
                    byte_idx_ = 0u;
                }
                return false;
            }

            [[nodiscard]] bool readBits(const uint32_t n, uint32_t& out) noexcept {
                if (n == 0u) {
                    out = 0u;
                    return true;
                }
                while (bit_count_ < n) {
                    uint8_t next = 0u;
                    bool got = false;
                    while (span_idx_ < spans_.size()) {
                        const auto& span = spans_[span_idx_];
                        if (byte_idx_ < span.len) {
                            next = span.ptr[byte_idx_++];
                            got = true;
                            break;
                        }
                        ++span_idx_;
                        byte_idx_ = 0u;
                    }
                    if (!got) {
                        return false;
                    }
                    bit_buf_ |= static_cast<uint32_t>(next) << bit_count_;
                    bit_count_ += 8u;
                }
                out = bit_buf_ & ((1u << n) - 1u);
                bit_buf_ >>= n;
                bit_count_ -= n;
                return true;
            }

            void alignToByte() noexcept {
                // Invariant: readBits() leaves 0 <= bit_count_ <= 7, so clearing
                // bit_buf_ discards only the remaining padding bits of the current byte.
                bit_buf_ = 0u;
                bit_count_ = 0u;
            }

        private:
            const std::vector<IdatSpan>& spans_;
            size_t span_idx_ = 0u;
            size_t byte_idx_ = 0u;
            uint32_t bit_buf_ = 0u;
            uint32_t bit_count_ = 0u;
        };

        class HuffmanTable {
        public:
            static constexpr uint32_t kMaxBits = 15u;

            [[nodiscard]] bool build(const uint8_t* lengths, const uint32_t n,
                                     const bool allow_empty) noexcept {
                count_.fill(0u);
                num_symbols_ = 0u;
                if (n > symbols_.size()) {
                    return false;
                }

                uint32_t total = 0u;
                for (uint32_t sym = 0u; sym < n; ++sym) {
                    const uint8_t len = lengths[sym];
                    if (len > kMaxBits) {
                        return false;
                    }
                    if (len > 0u) {
                        ++count_[len];
                        ++total;
                    }
                }
                if (total == 0u) {
                    return allow_empty;
                }

                int32_t left = 1;
                for (uint32_t len = 1u; len <= kMaxBits; ++len) {
                    left <<= 1;
                    left -= static_cast<int32_t>(count_[len]);
                    if (left < 0) {
                        return false;
                    }
                }
                // Reject incomplete multi-symbol trees; RFC 1951 allows a 1-symbol
                // tree of code length 1 (e.g., single-distance or EOB-only blocks).
                if (left > 0 && !(total == 1u && count_[1] == 1u)) {
                    return false;
                }

                std::array<uint16_t, kMaxBits + 1> offsets{};
                uint16_t next_off = 0u;
                for (uint32_t len = 1u; len <= kMaxBits; ++len) {
                    offsets[len] = next_off;
                    next_off = static_cast<uint16_t>(next_off + count_[len]);
                }
                for (uint32_t sym = 0u; sym < n; ++sym) {
                    const uint8_t len = lengths[sym];
                    if (len > 0u) {
                        symbols_[offsets[len]++] = static_cast<uint16_t>(sym);
                    }
                }
                num_symbols_ = total;
                return true;
            }

            [[nodiscard]] bool decode(IdatBitReader& br, uint32_t& out_sym) const noexcept {
                if (num_symbols_ == 0u) {
                    return false;
                }
                int32_t code = 0;
                int32_t first = 0;
                int32_t index = 0;
                for (uint32_t len = 1u; len <= kMaxBits; ++len) {
                    uint32_t bit = 0u;
                    if (!br.readBits(1u, bit)) {
                        return false;
                    }
                    code |= static_cast<int32_t>(bit);
                    const int32_t cnt = static_cast<int32_t>(count_[len]);
                    if (code - cnt < first) {
                        out_sym = symbols_[static_cast<size_t>(index + (code - first))];
                        return true;
                    }
                    index += cnt;
                    first += cnt;
                    first <<= 1;
                    code <<= 1;
                }
                return false;
            }

        private:
            std::array<uint16_t, kMaxBits + 1> count_{};
            std::array<uint16_t, 288> symbols_{};
            uint32_t num_symbols_ = 0u;
        };

        bool buildFixedHuffmanTables(HuffmanTable& litlen_table,
                                     HuffmanTable& dist_table) noexcept {
            std::array<uint8_t, 288> lit_lengths{};
            for (uint32_t i = 0u; i <= 143u; ++i) {
                lit_lengths[i] = 8u;
            }
            for (uint32_t i = 144u; i <= 255u; ++i) {
                lit_lengths[i] = 9u;
            }
            for (uint32_t i = 256u; i <= 279u; ++i) {
                lit_lengths[i] = 7u;
            }
            for (uint32_t i = 280u; i <= 287u; ++i) {
                lit_lengths[i] = 8u;
            }
            std::array<uint8_t, 32> dist_lengths{};
            dist_lengths.fill(5u);
            return litlen_table.build(lit_lengths.data(), 288u, false) &&
                   dist_table.build(dist_lengths.data(), 32u, false);
        }

        bool buildDynamicHuffmanTables(IdatBitReader& br, HuffmanTable& litlen_table,
                                       HuffmanTable& dist_table) noexcept {
            static constexpr std::array<uint8_t, 19> kCodeLenOrder = {
                16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

            uint32_t hlit_raw = 0u;
            uint32_t hdist_raw = 0u;
            uint32_t hclen_raw = 0u;
            if (!br.readBits(5u, hlit_raw) || !br.readBits(5u, hdist_raw) ||
                !br.readBits(4u, hclen_raw)) {
                return false;
            }
            const uint32_t hlit = hlit_raw + 257u;
            const uint32_t hdist = hdist_raw + 1u;
            const uint32_t hclen = hclen_raw + 4u;
            if (hlit > 286u || hdist > 32u || hclen > 19u) {
                return false;
            }

            std::array<uint8_t, 19> cl_lengths{};
            for (uint32_t i = 0u; i < hclen; ++i) {
                uint32_t bits = 0u;
                if (!br.readBits(3u, bits)) {
                    return false;
                }
                cl_lengths[kCodeLenOrder[i]] = static_cast<uint8_t>(bits);
            }

            HuffmanTable cl_table;
            if (!cl_table.build(cl_lengths.data(), 19u, false)) {
                return false;
            }

            const uint32_t total_codes = hlit + hdist;
            std::array<uint8_t, 320> lengths{};
            uint32_t idx = 0u;
            while (idx < total_codes) {
                uint32_t sym = 0u;
                if (!cl_table.decode(br, sym)) {
                    return false;
                }
                if (sym < 16u) {
                    lengths[idx++] = static_cast<uint8_t>(sym);
                } else if (sym == 16u) {
                    if (idx == 0u) {
                        return false;
                    }
                    uint32_t extra = 0u;
                    if (!br.readBits(2u, extra)) {
                        return false;
                    }
                    const uint32_t repeat = 3u + extra;
                    if (repeat > total_codes - idx) {
                        return false;
                    }
                    const uint8_t prev_len = lengths[idx - 1u];
                    for (uint32_t r = 0u; r < repeat; ++r) {
                        lengths[idx++] = prev_len;
                    }
                } else if (sym == 17u) {
                    uint32_t extra = 0u;
                    if (!br.readBits(3u, extra)) {
                        return false;
                    }
                    const uint32_t repeat = 3u + extra;
                    if (repeat > total_codes - idx) {
                        return false;
                    }
                    for (uint32_t r = 0u; r < repeat; ++r) {
                        lengths[idx++] = 0u;
                    }
                } else if (sym == 18u) {
                    uint32_t extra = 0u;
                    if (!br.readBits(7u, extra)) {
                        return false;
                    }
                    const uint32_t repeat = 11u + extra;
                    if (repeat > total_codes - idx) {
                        return false;
                    }
                    for (uint32_t r = 0u; r < repeat; ++r) {
                        lengths[idx++] = 0u;
                    }
                } else {
                    return false;
                }
            }

            // End-of-block symbol 256 must have a non-zero code length.
            if (lengths[256] == 0u) {
                return false;
            }
            return litlen_table.build(lengths.data(), hlit, false) &&
                   dist_table.build(lengths.data() + hlit, hdist, true);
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
                uint64_t expected_filtered = 0;
                if (!computeFilteredScanlineBytes(width, height, bit_depth, color_type, interlace,
                                                  expected_filtered)) {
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

    bool verifyPngIdatStream(const uint8_t* data, const size_t len) {
        if (data == nullptr || len < kPngSignature.size() + 12u ||
            static_cast<uint64_t>(len) > kMaxLichtPreviewBytes) {
            return false;
        }
        if (std::memcmp(data, kPngSignature.data(), kPngSignature.size()) != 0) {
            return false;
        }

        uint64_t expected_filtered_bytes = 0;
        bool seen_ihdr = false;
        bool seen_idat = false;
        bool idat_ended = false;
        bool seen_iend = false;
        uint32_t chunk_count = 0u;
        std::vector<IdatSpan> idat_spans;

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
            if (chunk_len > 0x7FFFFFFFu || static_cast<size_t>(chunk_len) > len - pos - 12u) {
                return false;
            }
            const uint32_t tag = readU32Be(data + pos + 4u);
            const uint8_t* body = data + pos + 8u;
            const size_t total_chunk_bytes = 12u + static_cast<size_t>(chunk_len);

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
                if (width < 1u || width > kMaxPngSide || height < 1u || height > kMaxPngSide) {
                    return false;
                }
                uint64_t pixels = 0;
                if (!checkedMul(static_cast<uint64_t>(width), static_cast<uint64_t>(height),
                                pixels) ||
                    pixels > kMaxPngSourcePixels) {
                    return false;
                }
                if (!isValidBitDepthForColorType(color_type, bit_depth) || compression != 0u ||
                    filter != 0u || interlace > 1u) {
                    return false;
                }
                if (!computeFilteredScanlineBytes(width, height, bit_depth, color_type, interlace,
                                                  expected_filtered_bytes)) {
                    return false;
                }
                seen_ihdr = true;
            } else if (tag == kTagIDAT) {
                if (idat_ended || chunk_len == 0u) {
                    return false;
                }
                seen_idat = true;
                idat_spans.push_back(IdatSpan{body, static_cast<size_t>(chunk_len)});
            } else if (tag == kTagIEND) {
                if (chunk_len != 0u || pos + total_chunk_bytes != len) {
                    return false;
                }
                seen_iend = true;
                pos += total_chunk_bytes;
                break;
            } else if (seen_idat) {
                idat_ended = true;
            }

            pos += total_chunk_bytes;
        }

        if (!seen_ihdr || !seen_idat || idat_spans.empty() || !seen_iend || pos != len ||
            expected_filtered_bytes == 0u) {
            return false;
        }

        IdatBitReader br(idat_spans);
        uint8_t cmf = 0u;
        uint8_t flg = 0u;
        if (!br.readByteRaw(cmf) || !br.readByteRaw(flg)) {
            return false;
        }
        if ((cmf & 0x0Fu) != 8u) {
            return false;
        }
        const uint32_t cinfo = (cmf >> 4) & 0x0Fu;
        if (cinfo > 7u) {
            return false;
        }
        if (((static_cast<uint32_t>(cmf) << 8) | static_cast<uint32_t>(flg)) % 31u != 0u) {
            return false;
        }
        if ((flg & 0x20u) != 0u) {
            // PNG prohibits preset zlib dictionaries (FDICT).
            return false;
        }

        const size_t window_size = size_t{1} << (cinfo + 8u);
        const size_t window_mask = window_size - 1u;
        std::vector<uint8_t> window(window_size, 0u);
        size_t win_pos = 0u;
        uint64_t total_out = 0u;
        uint32_t adler_s1 = 1u;
        uint32_t adler_s2 = 0u;

        auto emitByte = [&](const uint8_t b) noexcept -> bool {
            if (total_out >= expected_filtered_bytes) {
                return false;
            }
            window[win_pos] = b;
            win_pos = (win_pos + 1u) & window_mask;
            ++total_out;
            adler_s1 += b;
            if (adler_s1 >= 65521u) {
                adler_s1 -= 65521u;
            }
            adler_s2 += adler_s1;
            if (adler_s2 >= 65521u) {
                adler_s2 -= 65521u;
            }
            return true;
        };

        static constexpr std::array<uint16_t, 29> kLenBase = {
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
            31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static constexpr std::array<uint8_t, 29> kLenExtra = {
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
            2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static constexpr std::array<uint16_t, 30> kDistBase = {
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25,
            33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
            1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static constexpr std::array<uint8_t, 30> kDistExtra = {
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
            6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

        HuffmanTable litlen_table;
        HuffmanTable dist_table;
        uint32_t bfinal = 0u;
        do {
            uint32_t btype = 0u;
            if (!br.readBits(1u, bfinal) || !br.readBits(2u, btype)) {
                return false;
            }
            if (btype == 0u) {
                br.alignToByte();
                uint8_t hdr[4]{};
                for (uint8_t& b : hdr) {
                    if (!br.readByteRaw(b)) {
                        return false;
                    }
                }
                const uint16_t block_len =
                    static_cast<uint16_t>(hdr[0] | (static_cast<uint16_t>(hdr[1]) << 8));
                const uint16_t block_nlen =
                    static_cast<uint16_t>(hdr[2] | (static_cast<uint16_t>(hdr[3]) << 8));
                if (static_cast<uint16_t>(block_len ^ block_nlen) != 0xFFFFu) {
                    return false;
                }
                if (static_cast<uint64_t>(block_len) > expected_filtered_bytes - total_out) {
                    return false;
                }
                for (uint16_t i = 0u; i < block_len; ++i) {
                    uint8_t raw_byte = 0u;
                    if (!br.readByteRaw(raw_byte) || !emitByte(raw_byte)) {
                        return false;
                    }
                }
            } else if (btype == 1u || btype == 2u) {
                const bool built = (btype == 1u)
                                       ? buildFixedHuffmanTables(litlen_table, dist_table)
                                       : buildDynamicHuffmanTables(br, litlen_table, dist_table);
                if (!built) {
                    return false;
                }
                for (;;) {
                    uint32_t sym = 0u;
                    if (!litlen_table.decode(br, sym)) {
                        return false;
                    }
                    if (sym < 256u) {
                        if (!emitByte(static_cast<uint8_t>(sym))) {
                            return false;
                        }
                    } else if (sym == 256u) {
                        break;
                    } else if (sym <= 285u) {
                        const uint32_t len_idx = sym - 257u;
                        uint32_t extra_len = 0u;
                        if (!br.readBits(kLenExtra[len_idx], extra_len)) {
                            return false;
                        }
                        const uint32_t match_len =
                            static_cast<uint32_t>(kLenBase[len_idx]) + extra_len;

                        uint32_t dist_sym = 0u;
                        if (!dist_table.decode(br, dist_sym) || dist_sym >= 30u) {
                            return false;
                        }
                        uint32_t extra_dist = 0u;
                        if (!br.readBits(kDistExtra[dist_sym], extra_dist)) {
                            return false;
                        }
                        const uint32_t dist =
                            static_cast<uint32_t>(kDistBase[dist_sym]) + extra_dist;
                        if (dist == 0u || static_cast<uint64_t>(dist) > total_out ||
                            static_cast<size_t>(dist) > window_size) {
                            return false;
                        }
                        if (static_cast<uint64_t>(match_len) > expected_filtered_bytes - total_out) {
                            return false;
                        }
                        for (uint32_t i = 0u; i < match_len; ++i) {
                            const uint8_t b =
                                window[(win_pos - static_cast<size_t>(dist)) & window_mask];
                            if (!emitByte(b)) {
                                return false;
                            }
                        }
                    } else {
                        return false;
                    }
                }
            } else {
                return false;
            }
        } while (bfinal == 0u);

        if (total_out != expected_filtered_bytes) {
            return false;
        }

        br.alignToByte();
        uint8_t adler_bytes[4]{};
        for (uint8_t& b : adler_bytes) {
            if (!br.readByteRaw(b)) {
                return false;
            }
        }
        const uint32_t stored_adler = readU32Be(adler_bytes);
        const uint32_t actual_adler = (adler_s2 << 16) | adler_s1;
        return stored_adler == actual_adler;
    }

} // namespace lfs::thumbnail
