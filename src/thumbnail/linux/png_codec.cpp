/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "png_codec.hpp"

#include "core/crc.hpp"
#include "core/png_validator.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

    constexpr size_t kAllocMagic = static_cast<size_t>(0x4C465354484D4221ull);

    struct alignas(std::max_align_t) AllocHeader {
        size_t size = 0;
        size_t magic = 0;
    };

    struct AllocContext {
        size_t max_live_bytes = 0;
        size_t max_single_alloc_bytes = 0;
        size_t live_bytes = 0;
        size_t peak_bytes = 0;
        size_t live_allocs = 0;
        bool limit_exceeded = false;
    };

    thread_local AllocContext* g_alloc_ctx = nullptr;

    class ScopedAllocContext {
    public:
        ScopedAllocContext(const size_t max_live_bytes, const size_t max_single_alloc_bytes) noexcept
            : prev_(g_alloc_ctx) {
            ctx_.max_live_bytes = max_live_bytes;
            ctx_.max_single_alloc_bytes = max_single_alloc_bytes;
            g_alloc_ctx = &ctx_;
        }

        ~ScopedAllocContext() noexcept {
            g_alloc_ctx = prev_;
        }

        ScopedAllocContext(const ScopedAllocContext&) = delete;
        ScopedAllocContext& operator=(const ScopedAllocContext&) = delete;

        AllocContext& context() noexcept { return ctx_; }

    private:
        AllocContext ctx_{};
        AllocContext* prev_ = nullptr;
    };

    bool reserveBudget(AllocContext* ctx, const size_t bytes, const bool check_single = true) noexcept {
        if (ctx == nullptr) {
            return false;
        }
        if (check_single && bytes > ctx->max_single_alloc_bytes) {
            ctx->limit_exceeded = true;
            return false;
        }
        if (bytes > ctx->max_live_bytes || ctx->live_bytes > ctx->max_live_bytes - bytes) {
            ctx->limit_exceeded = true;
            return false;
        }
        ctx->live_bytes += bytes;
        ctx->peak_bytes = std::max(ctx->peak_bytes, ctx->live_bytes);
        return true;
    }

    void releaseBudget(AllocContext* ctx, const size_t bytes) noexcept {
        if (ctx != nullptr) {
            ctx->live_bytes = (ctx->live_bytes >= bytes) ? (ctx->live_bytes - bytes) : 0u;
        }
    }

    class ScopedBudgetCharge {
    public:
        ScopedBudgetCharge() = default;

        ~ScopedBudgetCharge() noexcept {
            release();
        }

        ScopedBudgetCharge(const ScopedBudgetCharge&) = delete;
        ScopedBudgetCharge& operator=(const ScopedBudgetCharge&) = delete;

        [[nodiscard]] bool acquire(AllocContext* ctx, const size_t bytes,
                                   const bool check_single = true) noexcept {
            release();
            if (bytes == 0u) {
                return true;
            }
            if (!reserveBudget(ctx, bytes, check_single)) {
                return false;
            }
            ctx_ = ctx;
            bytes_ = bytes;
            return true;
        }

        void release() noexcept {
            if (ctx_ != nullptr && bytes_ > 0u) {
                releaseBudget(ctx_, bytes_);
            }
            ctx_ = nullptr;
            bytes_ = 0u;
        }

    private:
        AllocContext* ctx_ = nullptr;
        size_t bytes_ = 0u;
    };

    template <typename T>
    void releaseVectorAndCharge(std::vector<T>& vec, ScopedBudgetCharge& charge) noexcept {
        std::vector<T>().swap(vec);
        charge.release();
    }

    void* boundedMalloc(const size_t sz) noexcept {
        AllocContext* ctx = g_alloc_ctx;
        if (ctx == nullptr) {
            return nullptr;
        }
        if (sz > ctx->max_single_alloc_bytes ||
            sz > ctx->max_live_bytes ||
            ctx->live_bytes > ctx->max_live_bytes - sz ||
            sz > std::numeric_limits<size_t>::max() - sizeof(AllocHeader)) {
            ctx->limit_exceeded = true;
            return nullptr;
        }
        void* raw = std::malloc(sizeof(AllocHeader) + sz);
        if (raw == nullptr) {
            return nullptr;
        }
        auto* hdr = static_cast<AllocHeader*>(raw);
        hdr->size = sz;
        hdr->magic = kAllocMagic;
        ctx->live_bytes += sz;
        ctx->peak_bytes = std::max(ctx->peak_bytes, ctx->live_bytes);
        ++ctx->live_allocs;
        return static_cast<uint8_t*>(raw) + sizeof(AllocHeader);
    }

    void boundedFree(void* ptr) noexcept {
        if (ptr == nullptr) {
            return;
        }
        auto* hdr = reinterpret_cast<AllocHeader*>(
            static_cast<uint8_t*>(ptr) - sizeof(AllocHeader));
        if (hdr->magic != kAllocMagic) {
            return;
        }
        AllocContext* ctx = g_alloc_ctx;
        if (ctx != nullptr) {
            releaseBudget(ctx, hdr->size);
            if (ctx->live_allocs > 0) {
                --ctx->live_allocs;
            }
        }
        hdr->magic = 0;
        std::free(hdr);
    }

    void* boundedReallocSized(void* ptr, const size_t /*old_size*/, const size_t new_size) noexcept {
        if (ptr == nullptr) {
            return boundedMalloc(new_size);
        }
        if (new_size == 0) {
            boundedFree(ptr);
            return nullptr;
        }
        AllocContext* ctx = g_alloc_ctx;
        if (ctx == nullptr) {
            return nullptr;
        }
        auto* hdr = reinterpret_cast<AllocHeader*>(
            static_cast<uint8_t*>(ptr) - sizeof(AllocHeader));
        if (hdr->magic != kAllocMagic) {
            return nullptr;
        }
        const size_t actual_old = hdr->size;
        if (new_size > ctx->max_single_alloc_bytes ||
            new_size > std::numeric_limits<size_t>::max() - sizeof(AllocHeader)) {
            ctx->limit_exceeded = true;
            return nullptr;
        }
        if (new_size > actual_old) {
            const size_t delta = new_size - actual_old;
            if (delta > ctx->max_live_bytes || ctx->live_bytes > ctx->max_live_bytes - delta) {
                ctx->limit_exceeded = true;
                return nullptr;
            }
        }
        void* raw = std::realloc(hdr, sizeof(AllocHeader) + new_size);
        if (raw == nullptr) {
            return nullptr;
        }
        auto* new_hdr = static_cast<AllocHeader*>(raw);
        new_hdr->size = new_size;
        new_hdr->magic = kAllocMagic;
        if (new_size >= actual_old) {
            ctx->live_bytes += (new_size - actual_old);
        } else {
            releaseBudget(ctx, actual_old - new_size);
        }
        ctx->peak_bytes = std::max(ctx->peak_bytes, ctx->live_bytes);
        return static_cast<uint8_t*>(raw) + sizeof(AllocHeader);
    }

} // namespace

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS                 32768
#define STBI_MALLOC(sz)                     boundedMalloc(sz)
#define STBI_REALLOC_SIZED(p, oldsz, newsz) boundedReallocSized((p), (oldsz), (newsz))
#define STBI_FREE(p)                        boundedFree(p)

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

#include "stb_image.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace lfs::thumbnail {

    namespace {

        constexpr std::array<uint8_t, 8> kPngSignature = {
            0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};

        constexpr uint32_t kAdam7StartX[7] = {0, 4, 0, 2, 0, 1, 0};
        constexpr uint32_t kAdam7StepX[7] = {8, 8, 4, 4, 2, 2, 1};
        constexpr uint32_t kAdam7StartY[7] = {0, 0, 4, 0, 2, 0, 1};
        constexpr uint32_t kAdam7StepY[7] = {8, 8, 8, 4, 4, 2, 2};

        void setError(std::string* out_error, const char* msg) {
            if (out_error != nullptr) {
                *out_error = msg;
            }
        }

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

        void writeU32Be(uint8_t* dst, const uint32_t v) noexcept {
            dst[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            dst[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            dst[3] = static_cast<uint8_t>(v & 0xFFu);
        }

        void appendU32Be(std::vector<uint8_t>& out, const uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
        }

        uint32_t bitReverse(uint32_t code, int bits) noexcept {
            uint32_t out = 0;
            while (bits-- > 0) {
                out = (out << 1) | (code & 1u);
                code >>= 1;
            }
            return out;
        }

        uint32_t computeAdler32(const uint8_t* data, const size_t len) noexcept {
            uint32_t s1 = 1u;
            uint32_t s2 = 0u;
            size_t pos = 0;
            while (pos < len) {
                const size_t chunk = std::min<size_t>(5552u, len - pos);
                for (size_t i = 0; i < chunk; ++i) {
                    s1 += data[pos + i];
                    s2 += s1;
                }
                s1 %= 65521u;
                s2 %= 65521u;
                pos += chunk;
            }
            return (s2 << 16) | s1;
        }

        uint8_t paethPredictor(const int a, const int b, const int c) noexcept {
            const int p = a + b - c;
            const int pa = std::abs(p - a);
            const int pb = std::abs(p - b);
            const int pc = std::abs(p - c);
            if (pa <= pb && pa <= pc) {
                return static_cast<uint8_t>(a);
            }
            if (pb <= pc) {
                return static_cast<uint8_t>(b);
            }
            return static_cast<uint8_t>(c);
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

        bool computeExpectedFilteredBytes(const uint32_t width, const uint32_t height,
                                          const uint8_t bit_depth, const uint8_t color_type,
                                          const uint8_t interlace, uint64_t& out_bytes) noexcept {
            out_bytes = 0;
            const uint32_t channels = channelsForColorType(color_type);
            if (channels == 0u) {
                return false;
            }
            const uint64_t bpp = static_cast<uint64_t>(channels) * static_cast<uint64_t>(bit_depth);

            auto addPass = [bpp](const uint32_t pw, const uint32_t ph, uint64_t& total) noexcept -> bool {
                if (pw == 0u || ph == 0u) {
                    return true;
                }
                uint64_t row_bits = 0;
                uint64_t row_bits_padded = 0;
                uint64_t filtered_row = 0;
                uint64_t pass_bytes = 0;
                if (!checkedMul(pw, bpp, row_bits) ||
                    !checkedAdd(row_bits, 7ull, row_bits_padded) ||
                    !checkedAdd(row_bits_padded / 8ull, 1ull, filtered_row) ||
                    !checkedMul(filtered_row, ph, pass_bytes) ||
                    !checkedAdd(total, pass_bytes, total)) {
                    return false;
                }
                return true;
            };

            if (interlace == 0u) {
                return addPass(width, height, out_bytes) && out_bytes > 0u;
            }
            for (int pass = 0; pass < 7; ++pass) {
                const uint32_t pw = (width > kAdam7StartX[pass])
                                        ? ((width - 1u - kAdam7StartX[pass]) / kAdam7StepX[pass] + 1u)
                                        : 0u;
                const uint32_t ph = (height > kAdam7StartY[pass])
                                        ? ((height - 1u - kAdam7StartY[pass]) / kAdam7StepY[pass] + 1u)
                                        : 0u;
                if (!addPass(pw, ph, out_bytes)) {
                    return false;
                }
            }
            return out_bytes > 0u;
        }

        // Strict RFC 1950 + RFC 1951 decompression using stb_image's static DEFLATE
        // decoder with a fixed exact-size buffer (no expansion), exact stream end
        // validation, and mandatory Adler-32 verification.
        bool inflateZlibStrict(const std::vector<uint8_t>& idat,
                               uint8_t* expanded, const size_t expected_len) noexcept {
            if (idat.size() < 6u || expected_len == 0u ||
                expected_len > static_cast<size_t>(INT_MAX)) {
                return false;
            }
            // RFC 1950 section 2.2: CM must be 8 (DEFLATE) and CINFO <= 7 (32 KiB max window).
            if ((idat[0] & 0x0Fu) != 8u || (idat[0] >> 4) > 7u) {
                return false;
            }

            stbi__zbuf z{};
            z.zbuffer = const_cast<stbi_uc*>(idat.data());
            z.zbuffer_end = const_cast<stbi_uc*>(idat.data() + idat.size());
            if (!stbi__do_zlib(&z, reinterpret_cast<char*>(expanded),
                               static_cast<int>(expected_len),
                               /*exp=*/0, /*parse_header=*/1)) {
                return false;
            }
            if (static_cast<size_t>(z.zout - z.zout_start) != expected_len) {
                return false;
            }

            // A valid RFC 1950 stream always leaves the 4-byte Adler-32 trailer after the
            // final DEFLATE block, so stbi__fill_bits (which reads at most 32 bits ahead)
            // never exhausts zbuffer_end before EOB is decoded.
            if (z.hit_zeof_once != 0 || z.zbuffer >= z.zbuffer_end || z.num_bits < 0) {
                return false;
            }

            const int pad_bits = z.num_bits & 7;
            const int bytes_in_bitbuf = z.num_bits >> 3;
            const size_t bytes_in_zbuf = static_cast<size_t>(z.zbuffer_end - z.zbuffer);
            if (bytes_in_bitbuf < 0 || bytes_in_bitbuf > 4 ||
                static_cast<size_t>(bytes_in_bitbuf) + bytes_in_zbuf != 4u) {
                return false;
            }

            uint8_t adler_bytes[4] = {};
            size_t idx = 0;
            uint32_t cb = z.code_buffer >> pad_bits;
            for (int b = 0; b < bytes_in_bitbuf; ++b) {
                adler_bytes[idx++] = static_cast<uint8_t>(cb & 0xFFu);
                cb >>= 8;
            }
            for (size_t b = 0; b < bytes_in_zbuf; ++b) {
                adler_bytes[idx++] = z.zbuffer[b];
            }

            const uint32_t stored_adler = readU32Be(adler_bytes);
            return stored_adler == computeAdler32(expanded, expected_len);
        }

        struct DecodedChunks {
            uint8_t interlace = 0;
            std::vector<uint8_t> plte;
            std::vector<uint8_t> trns;
            std::vector<uint8_t> idat;
        };

        bool extractStrippedChunks(const std::vector<uint8_t>& stripped,
                                   AllocContext* ctx,
                                   ScopedBudgetCharge& plte_charge,
                                   ScopedBudgetCharge& trns_charge,
                                   ScopedBudgetCharge& idat_charge,
                                   DecodedChunks& out) {
            out = {};
            size_t total_plte = 0;
            size_t total_trns = 0;
            size_t total_idat = 0;
            size_t pos = kPngSignature.size();
            while (pos + 12u <= stripped.size()) {
                const uint32_t chunk_len = readU32Be(stripped.data() + pos);
                const uint8_t* type = stripped.data() + pos + 4u;
                if (std::memcmp(type, "PLTE", 4) == 0) {
                    total_plte = chunk_len;
                } else if (std::memcmp(type, "tRNS", 4) == 0) {
                    total_trns = chunk_len;
                } else if (std::memcmp(type, "IDAT", 4) == 0) {
                    total_idat += chunk_len;
                }
                pos += 12u + static_cast<size_t>(chunk_len);
            }
            if (total_idat == 0u) {
                return false;
            }
            if (!plte_charge.acquire(ctx, total_plte) ||
                !trns_charge.acquire(ctx, total_trns) ||
                !idat_charge.acquire(ctx, total_idat)) {
                return false;
            }
            if (total_plte > 0u) {
                out.plte.reserve(total_plte);
            }
            if (total_trns > 0u) {
                out.trns.reserve(total_trns);
            }
            out.idat.reserve(total_idat);

            pos = kPngSignature.size();
            while (pos + 12u <= stripped.size()) {
                const uint32_t chunk_len = readU32Be(stripped.data() + pos);
                const uint8_t* type = stripped.data() + pos + 4u;
                const uint8_t* body = stripped.data() + pos + 8u;
                if (std::memcmp(type, "IHDR", 4) == 0 && chunk_len == 13u) {
                    out.interlace = body[12];
                } else if (std::memcmp(type, "PLTE", 4) == 0) {
                    out.plte.assign(body, body + chunk_len);
                } else if (std::memcmp(type, "tRNS", 4) == 0) {
                    out.trns.assign(body, body + chunk_len);
                } else if (std::memcmp(type, "IDAT", 4) == 0) {
                    out.idat.insert(out.idat.end(), body, body + chunk_len);
                }
                pos += 12u + static_cast<size_t>(chunk_len);
            }
            return out.idat.size() == total_idat &&
                   out.plte.size() == total_plte &&
                   out.trns.size() == total_trns;
        }

        bool unfilterAndDecodePass(uint8_t* pass_data,
                                   const uint32_t pass_w, const uint32_t pass_h,
                                   const uint32_t start_x, const uint32_t step_x,
                                   const uint32_t start_y, const uint32_t step_y,
                                   const PngInfo& info,
                                   const std::vector<uint8_t>& plte,
                                   const std::vector<uint8_t>& trns,
                                   RgbaImage& out_image) noexcept {
            if (pass_w == 0u || pass_h == 0u) {
                return true;
            }
            const uint32_t channels = channelsForColorType(info.color_type);
            const size_t bpp_bits = static_cast<size_t>(channels) * static_cast<size_t>(info.bit_depth);
            const size_t row_bytes = (static_cast<size_t>(pass_w) * bpp_bits + 7u) / 8u;
            const size_t filter_stride = std::max<size_t>(1u, (bpp_bits + 7u) / 8u);
            const size_t plte_entries = plte.size() / 3u;

            const bool has_gray_trns = (info.color_type == 0u && trns.size() == 2u);
            const uint16_t trns_gray = has_gray_trns ? readU16Be(trns.data()) : 0u;
            const bool has_rgb_trns = (info.color_type == 2u && trns.size() == 6u);
            const uint16_t trns_r = has_rgb_trns ? readU16Be(trns.data() + 0) : 0u;
            const uint16_t trns_g = has_rgb_trns ? readU16Be(trns.data() + 2) : 0u;
            const uint16_t trns_b = has_rgb_trns ? readU16Be(trns.data() + 4) : 0u;

            uint8_t* prev_row = nullptr;
            for (uint32_t py = 0; py < pass_h; ++py) {
                uint8_t* scan = pass_data + static_cast<size_t>(py) * (row_bytes + 1u);
                const uint8_t filter_type = scan[0];
                uint8_t* cur = scan + 1u;

                switch (filter_type) {
                case 0:
                    break;
                case 1:
                    for (size_t i = filter_stride; i < row_bytes; ++i) {
                        cur[i] = static_cast<uint8_t>(cur[i] + cur[i - filter_stride]);
                    }
                    break;
                case 2:
                    if (prev_row != nullptr) {
                        for (size_t i = 0; i < row_bytes; ++i) {
                            cur[i] = static_cast<uint8_t>(cur[i] + prev_row[i]);
                        }
                    }
                    break;
                case 3:
                    for (size_t i = 0; i < row_bytes; ++i) {
                        const int a = (i >= filter_stride) ? cur[i - filter_stride] : 0;
                        const int b = (prev_row != nullptr) ? prev_row[i] : 0;
                        cur[i] = static_cast<uint8_t>(cur[i] + ((a + b) >> 1));
                    }
                    break;
                case 4:
                    for (size_t i = 0; i < row_bytes; ++i) {
                        const int a = (i >= filter_stride) ? cur[i - filter_stride] : 0;
                        const int b = (prev_row != nullptr) ? prev_row[i] : 0;
                        const int c = (prev_row != nullptr && i >= filter_stride)
                                          ? prev_row[i - filter_stride]
                                          : 0;
                        cur[i] = static_cast<uint8_t>(cur[i] + paethPredictor(a, b, c));
                    }
                    break;
                default:
                    return false;
                }
                prev_row = cur;

                const uint32_t dst_y = start_y + py * step_y;
                uint8_t* dst_row = out_image.rgba.data() + static_cast<size_t>(dst_y) * out_image.width * 4u;

                for (uint32_t px = 0; px < pass_w; ++px) {
                    const uint32_t dst_x = start_x + px * step_x;
                    uint8_t* dst = dst_row + static_cast<size_t>(dst_x) * 4u;

                    switch (info.color_type) {
                    case 0: { // Grayscale
                        uint16_t raw_sample = 0;
                        uint8_t g8 = 0;
                        switch (info.bit_depth) {
                        case 1:
                            raw_sample = static_cast<uint16_t>((cur[px >> 3] >> (7u - (px & 7u))) & 0x01u);
                            g8 = static_cast<uint8_t>(raw_sample * 255u);
                            break;
                        case 2:
                            raw_sample = static_cast<uint16_t>((cur[px >> 2] >> ((3u - (px & 3u)) * 2u)) & 0x03u);
                            g8 = static_cast<uint8_t>(raw_sample * 85u);
                            break;
                        case 4:
                            raw_sample = static_cast<uint16_t>((cur[px >> 1] >> ((1u - (px & 1u)) * 4u)) & 0x0Fu);
                            g8 = static_cast<uint8_t>(raw_sample * 17u);
                            break;
                        case 8:
                            raw_sample = cur[px];
                            g8 = static_cast<uint8_t>(raw_sample);
                            break;
                        case 16:
                            raw_sample = readU16Be(cur + static_cast<size_t>(px) * 2u);
                            g8 = static_cast<uint8_t>(raw_sample >> 8);
                            break;
                        default:
                            return false;
                        }
                        dst[0] = g8;
                        dst[1] = g8;
                        dst[2] = g8;
                        dst[3] = (has_gray_trns && raw_sample == trns_gray) ? 0u : 255u;
                        break;
                    }
                    case 2: { // RGB
                        uint16_t r16 = 0;
                        uint16_t g16 = 0;
                        uint16_t b16 = 0;
                        if (info.bit_depth == 8u) {
                            const uint8_t* p = cur + static_cast<size_t>(px) * 3u;
                            r16 = p[0];
                            g16 = p[1];
                            b16 = p[2];
                            dst[0] = p[0];
                            dst[1] = p[1];
                            dst[2] = p[2];
                        } else {
                            const uint8_t* p = cur + static_cast<size_t>(px) * 6u;
                            r16 = readU16Be(p + 0);
                            g16 = readU16Be(p + 2);
                            b16 = readU16Be(p + 4);
                            dst[0] = static_cast<uint8_t>(r16 >> 8);
                            dst[1] = static_cast<uint8_t>(g16 >> 8);
                            dst[2] = static_cast<uint8_t>(b16 >> 8);
                        }
                        dst[3] = (has_rgb_trns && r16 == trns_r && g16 == trns_g && b16 == trns_b)
                                     ? 0u
                                     : 255u;
                        break;
                    }
                    case 3: { // Indexed (strict palette entry bounds check!)
                        uint32_t pal_idx = 0;
                        switch (info.bit_depth) {
                        case 1:
                            pal_idx = (cur[px >> 3] >> (7u - (px & 7u))) & 0x01u;
                            break;
                        case 2:
                            pal_idx = (cur[px >> 2] >> ((3u - (px & 3u)) * 2u)) & 0x03u;
                            break;
                        case 4:
                            pal_idx = (cur[px >> 1] >> ((1u - (px & 1u)) * 4u)) & 0x0Fu;
                            break;
                        case 8:
                            pal_idx = cur[px];
                            break;
                        default:
                            return false;
                        }
                        if (pal_idx >= plte_entries) {
                            return false;
                        }
                        dst[0] = plte[pal_idx * 3u + 0u];
                        dst[1] = plte[pal_idx * 3u + 1u];
                        dst[2] = plte[pal_idx * 3u + 2u];
                        dst[3] = (pal_idx < trns.size()) ? trns[pal_idx] : 255u;
                        break;
                    }
                    case 4: { // Grayscale + Alpha
                        if (info.bit_depth == 8u) {
                            const uint8_t* p = cur + static_cast<size_t>(px) * 2u;
                            dst[0] = p[0];
                            dst[1] = p[0];
                            dst[2] = p[0];
                            dst[3] = p[1];
                        } else {
                            const uint8_t* p = cur + static_cast<size_t>(px) * 4u;
                            dst[0] = p[0];
                            dst[1] = p[0];
                            dst[2] = p[0];
                            dst[3] = p[2];
                        }
                        break;
                    }
                    case 6: { // RGBA
                        if (info.bit_depth == 8u) {
                            const uint8_t* p = cur + static_cast<size_t>(px) * 4u;
                            dst[0] = p[0];
                            dst[1] = p[1];
                            dst[2] = p[2];
                            dst[3] = p[3];
                        } else {
                            const uint8_t* p = cur + static_cast<size_t>(px) * 8u;
                            dst[0] = p[0];
                            dst[1] = p[2];
                            dst[2] = p[4];
                            dst[3] = p[6];
                        }
                        break;
                    }
                    default:
                        return false;
                    }
                }
            }
            return true;
        }

        // Bounded RFC 1950 + RFC 1951 compressor (LZ77 + Fixed Huffman with stored-block
        // fallback). Writes directly into out under the thread-local AllocContext
        // budget with RAII lifetime and zero assertion/leak risk.
        bool compressZlibBounded(const uint8_t* data, const size_t len,
                                 AllocContext* ctx,
                                 ScopedBudgetCharge& out_charge,
                                 std::vector<uint8_t>& out) noexcept {
            std::vector<uint8_t>().swap(out);
            out_charge.release();
            if (ctx == nullptr || (len > 0u && data == nullptr)) {
                return false;
            }
            try {
                const size_t stored_blocks = (len == 0u) ? 1u : ((len + 65534u) / 65535u);
                const size_t stored_total = 2u + len + stored_blocks * 5u + 4u;
                constexpr size_t kPngFramingOverhead = 57u;
                if (stored_total > static_cast<size_t>(INT_MAX) - kPngFramingOverhead) {
                    return false;
                }
                if (!out_charge.acquire(ctx, stored_total)) {
                    return false;
                }
                out.reserve(stored_total);

                auto writeStoredBlocks = [&]() {
                    out.clear();
                    out.push_back(0x78u);
                    out.push_back(0x01u);
                    if (len == 0u) {
                        out.push_back(0x01u);
                        out.push_back(0x00u);
                        out.push_back(0x00u);
                        out.push_back(0xFFu);
                        out.push_back(0xFFu);
                        return;
                    }
                    size_t offset = 0;
                    while (offset < len) {
                        const size_t blk = std::min<size_t>(65535u, len - offset);
                        const uint8_t bfinal = (offset + blk == len) ? 1u : 0u;
                        const uint16_t nlen = static_cast<uint16_t>(~static_cast<uint16_t>(blk));
                        out.push_back(bfinal);
                        out.push_back(static_cast<uint8_t>(blk & 0xFFu));
                        out.push_back(static_cast<uint8_t>((blk >> 8) & 0xFFu));
                        out.push_back(static_cast<uint8_t>(nlen & 0xFFu));
                        out.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
                        out.insert(out.end(), data + offset, data + offset + blk);
                        offset += blk;
                    }
                };

                constexpr size_t kHashSize = 16384u;
                constexpr size_t kWindowSize = 32768u;
                constexpr size_t kHeadBytes = kHashSize * sizeof(int32_t);
                constexpr size_t kPrevBytes = kWindowSize * sizeof(int32_t);

                ScopedBudgetCharge head_charge;
                ScopedBudgetCharge prev_charge;
                if (len < 64u ||
                    !head_charge.acquire(ctx, kHeadBytes) ||
                    !prev_charge.acquire(ctx, kPrevBytes)) {
                    head_charge.release();
                    prev_charge.release();
                    writeStoredBlocks();
                } else {
                    static constexpr std::array<uint16_t, 29> kLengthBase = {
                        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
                    static constexpr std::array<uint8_t, 29> kLengthExtra = {
                        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
                    static constexpr std::array<uint16_t, 30> kDistBase = {
                        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
                    static constexpr std::array<uint8_t, 30> kDistExtra = {
                        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

                    std::vector<int32_t> head(kHashSize, -1);
                    std::vector<int32_t> prev(kWindowSize, -1);

                    const size_t max_deflate_bytes = stored_total - 4u;
                    out.push_back(0x78u);
                    out.push_back(0x5Eu);

                    uint64_t bitbuf = 0;
                    int bitcount = 0;
                    bool overflowed = false;

                    auto pushBits = [&](const uint32_t bits, const int count) {
                        bitbuf |= (static_cast<uint64_t>(bits) << bitcount);
                        bitcount += count;
                        while (bitcount >= 8) {
                            if (out.size() >= max_deflate_bytes) {
                                overflowed = true;
                                bitcount = 0;
                                bitbuf = 0;
                                return;
                            }
                            out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                            bitbuf >>= 8;
                            bitcount -= 8;
                        }
                    };

                    auto pushHuff = [&](const uint32_t sym) {
                        if (sym <= 143u) {
                            pushBits(bitReverse(0x30u + sym, 8), 8);
                        } else if (sym <= 255u) {
                            pushBits(bitReverse(0x190u + (sym - 144u), 9), 9);
                        } else if (sym <= 279u) {
                            pushBits(bitReverse(sym - 256u, 7), 7);
                        } else {
                            pushBits(bitReverse(0xC0u + (sym - 280u), 8), 8);
                        }
                    };

                    auto hash3 = [&](const size_t pos) noexcept -> uint32_t {
                        uint32_t h = static_cast<uint32_t>(data[pos]) |
                                     (static_cast<uint32_t>(data[pos + 1]) << 8) |
                                     (static_cast<uint32_t>(data[pos + 2]) << 16);
                        h *= 0x1E35A7BDu;
                        return (h >> 18) & (kHashSize - 1u);
                    };

                    pushBits(1u, 1);
                    pushBits(1u, 2);

                    size_t i = 0;
                    while (i < len && !overflowed) {
                        size_t best_len = 0;
                        size_t best_dist = 0;

                        if (i + 3u <= len) {
                            const uint32_t h = hash3(i);
                            int32_t cand = head[h];
                            prev[i & (kWindowSize - 1u)] = cand;
                            head[h] = static_cast<int32_t>(i);

                            const size_t max_match = std::min<size_t>(258u, len - i);
                            int steps = 0;
                            while (cand >= 0 && steps < 16) {
                                const size_t dist = i - static_cast<size_t>(cand);
                                if (dist == 0u || dist > kWindowSize) {
                                    break;
                                }
                                if (data[cand] == data[i] &&
                                    data[cand + 1] == data[i + 1] &&
                                    data[cand + 2] == data[i + 2]) {
                                    size_t mlen = 3u;
                                    while (mlen < max_match && data[cand + mlen] == data[i + mlen]) {
                                        ++mlen;
                                    }
                                    if (mlen > best_len) {
                                        best_len = mlen;
                                        best_dist = dist;
                                        if (best_len == max_match) {
                                            break;
                                        }
                                    }
                                }
                                const int32_t next_cand = prev[static_cast<size_t>(cand) & (kWindowSize - 1u)];
                                if (next_cand >= cand) {
                                    break;
                                }
                                cand = next_cand;
                                ++steps;
                            }
                        }

                        if (best_len >= 3u) {
                            size_t l_idx = 0;
                            while (l_idx + 1u < kLengthBase.size() && kLengthBase[l_idx + 1u] <= best_len) {
                                ++l_idx;
                            }
                            pushHuff(257u + static_cast<uint32_t>(l_idx));
                            if (kLengthExtra[l_idx] > 0) {
                                pushBits(static_cast<uint32_t>(best_len - kLengthBase[l_idx]), kLengthExtra[l_idx]);
                            }

                            size_t d_idx = 0;
                            while (d_idx + 1u < kDistBase.size() && kDistBase[d_idx + 1u] <= best_dist) {
                                ++d_idx;
                            }
                            pushBits(bitReverse(static_cast<uint32_t>(d_idx), 5), 5);
                            if (kDistExtra[d_idx] > 0) {
                                pushBits(static_cast<uint32_t>(best_dist - kDistBase[d_idx]), kDistExtra[d_idx]);
                            }

                            for (size_t k = i + 1u; k < i + best_len && k + 3u <= len; ++k) {
                                const uint32_t hk = hash3(k);
                                prev[k & (kWindowSize - 1u)] = head[hk];
                                head[hk] = static_cast<int32_t>(k);
                            }
                            i += best_len;
                        } else {
                            pushHuff(data[i]);
                            ++i;
                        }
                    }

                    if (!overflowed) {
                        pushHuff(256u);
                        if (bitcount > 0) {
                            if (out.size() >= max_deflate_bytes) {
                                overflowed = true;
                            } else {
                                out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                            }
                        }
                    }

                    releaseVectorAndCharge(prev, prev_charge);
                    releaseVectorAndCharge(head, head_charge);
                    if (overflowed) {
                        writeStoredBlocks();
                    }
                }

                const uint32_t adler = computeAdler32(data, len);
                appendU32Be(out, adler);
                return true;
            } catch (...) {
                // LFS-CENSUS-OK(empty-catch): rollback memory charge and return false in zero-dep encoder
                releaseVectorAndCharge(out, out_charge);
                return false;
            }
        }

        void filterRgbaRow(const uint8_t* row, const uint8_t* prev_row,
                           const size_t row_bytes, const uint8_t filter_type,
                           uint8_t* dst) noexcept {
            constexpr size_t kBpp = 4u;
            switch (filter_type) {
            case 0:
                std::memcpy(dst, row, row_bytes);
                return;
            case 1:
                for (size_t i = 0; i < kBpp; ++i) {
                    dst[i] = row[i];
                }
                for (size_t i = kBpp; i < row_bytes; ++i) {
                    dst[i] = static_cast<uint8_t>(row[i] - row[i - kBpp]);
                }
                return;
            case 2:
                if (prev_row == nullptr) {
                    std::memcpy(dst, row, row_bytes);
                } else {
                    for (size_t i = 0; i < row_bytes; ++i) {
                        dst[i] = static_cast<uint8_t>(row[i] - prev_row[i]);
                    }
                }
                return;
            case 3:
                for (size_t i = 0; i < row_bytes; ++i) {
                    const int a = (i >= kBpp) ? row[i - kBpp] : 0;
                    const int b = (prev_row != nullptr) ? prev_row[i] : 0;
                    dst[i] = static_cast<uint8_t>(row[i] - ((a + b) >> 1));
                }
                return;
            case 4:
                for (size_t i = 0; i < row_bytes; ++i) {
                    const int a = (i >= kBpp) ? row[i - kBpp] : 0;
                    const int b = (prev_row != nullptr) ? prev_row[i] : 0;
                    const int c = (prev_row != nullptr && i >= kBpp) ? prev_row[i - kBpp] : 0;
                    dst[i] = static_cast<uint8_t>(row[i] - paethPredictor(a, b, c));
                }
                return;
            default:
                return;
            }
        }

        void appendPngChunk(std::vector<uint8_t>& out, const char tag[4],
                            const uint8_t* body, const size_t body_len) {
            appendU32Be(out, static_cast<uint32_t>(body_len));
            const size_t crc_start = out.size();
            out.insert(out.end(), tag, tag + 4);
            if (body_len > 0u) {
                out.insert(out.end(), body, body + body_len);
            }
            const uint32_t crc = crc32_ieee(out.data() + crc_start, 4u + body_len);
            appendU32Be(out, crc);
        }

    } // namespace

    bool decodePngToRgba(const uint8_t* data, const size_t len,
                         RgbaImage& out_image,
                         std::string* out_error,
                         const PngAllocLimits limits) {
        std::vector<uint8_t>().swap(out_image.rgba);
        out_image.width = 0u;
        out_image.height = 0u;
        if (out_error != nullptr) {
            out_error->clear();
        }

        if (data == nullptr || len < kPngSignature.size() + 12u ||
            static_cast<uint64_t>(len) > kMaxLichtPreviewBytes) {
            setError(out_error, "is not a valid PNG image");
            return false;
        }

        ScopedAllocContext alloc_scope(limits.max_live_bytes, limits.max_single_alloc_bytes);
        AllocContext* ctx = &alloc_scope.context();

        // Charge stripped capacity (at most len bytes; validateAndStripPng reserves len once)
        // BEFORE allocating the stripped buffer.
        ScopedBudgetCharge stripped_charge;
        if (!stripped_charge.acquire(ctx, len)) {
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        PngInfo info{};
        std::vector<uint8_t> stripped;
        try {
            if (!validateAndStripPng(data, len, info, &stripped)) {
                releaseVectorAndCharge(stripped, stripped_charge);
                setError(out_error, "is not a valid PNG image");
                return false;
            }
        } catch (const std::bad_alloc&) {
            releaseVectorAndCharge(stripped, stripped_charge);
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        uint64_t pixels = 0;
        uint64_t rgba_bytes = 0;
        if (!checkedMul(info.width, info.height, pixels) ||
            !checkedMul(pixels, 4ull, rgba_bytes) ||
            rgba_bytes > limits.max_single_alloc_bytes ||
            rgba_bytes > limits.max_live_bytes) {
            releaseVectorAndCharge(stripped, stripped_charge);
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        ScopedBudgetCharge plte_charge;
        ScopedBudgetCharge trns_charge;
        ScopedBudgetCharge idat_charge;
        DecodedChunks chunks{};
        try {
            if (!extractStrippedChunks(stripped, ctx, plte_charge, trns_charge, idat_charge, chunks)) {
                releaseVectorAndCharge(stripped, stripped_charge);
                setError(out_error, ctx->limit_exceeded ? "exceeds thumbnail memory budget"
                                                        : "is not a valid PNG image");
                return false;
            }
        } catch (const std::bad_alloc&) {
            releaseVectorAndCharge(stripped, stripped_charge);
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        // Genuinely deallocate stripped buffer before releasing its charge and inflating.
        releaseVectorAndCharge(stripped, stripped_charge);

        uint64_t expected_filtered = 0;
        if (!computeExpectedFilteredBytes(info.width, info.height, info.bit_depth,
                                          info.color_type, chunks.interlace, expected_filtered) ||
            expected_filtered > static_cast<uint64_t>(INT_MAX)) {
            setError(out_error, "has overflowing dimensions");
            return false;
        }

        ScopedBudgetCharge expanded_charge;
        if (!expanded_charge.acquire(ctx, static_cast<size_t>(expected_filtered))) {
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        std::vector<uint8_t> expanded;
        try {
            expanded.resize(static_cast<size_t>(expected_filtered));
        } catch (const std::bad_alloc&) {
            releaseVectorAndCharge(expanded, expanded_charge);
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        if (!inflateZlibStrict(chunks.idat, expanded.data(), expanded.size())) {
            releaseVectorAndCharge(expanded, expanded_charge);
            setError(out_error, ctx->limit_exceeded ? "exceeds thumbnail memory budget"
                                                    : "failed PNG decompression");
            return false;
        }

        // Genuinely deallocate compressed IDAT stream BEFORE allocating the destination RGBA buffer.
        releaseVectorAndCharge(chunks.idat, idat_charge);

        // Charge the destination RGBA buffer inside the live budget alongside expanded, plte, and trns.
        ScopedBudgetCharge output_charge;
        if (!output_charge.acquire(ctx, static_cast<size_t>(rgba_bytes))) {
            releaseVectorAndCharge(expanded, expanded_charge);
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        try {
            out_image.width = info.width;
            out_image.height = info.height;
            out_image.rgba.resize(static_cast<size_t>(rgba_bytes));
        } catch (const std::bad_alloc&) {
            std::vector<uint8_t>().swap(out_image.rgba);
            out_image.width = 0u;
            out_image.height = 0u;
            releaseVectorAndCharge(expanded, expanded_charge);
            setError(out_error, "exceeds thumbnail memory budget");
            return false;
        }

        bool ok = false;
        if (chunks.interlace == 0u) {
            ok = unfilterAndDecodePass(expanded.data(), info.width, info.height,
                                       0u, 1u, 0u, 1u, info, chunks.plte, chunks.trns, out_image);
        } else {
            ok = true;
            const uint32_t channels = channelsForColorType(info.color_type);
            const size_t bpp_bits = static_cast<size_t>(channels) * static_cast<size_t>(info.bit_depth);
            size_t pass_offset = 0;
            for (int pass = 0; pass < 7; ++pass) {
                const uint32_t pw = (info.width > kAdam7StartX[pass])
                                        ? ((info.width - 1u - kAdam7StartX[pass]) / kAdam7StepX[pass] + 1u)
                                        : 0u;
                const uint32_t ph = (info.height > kAdam7StartY[pass])
                                        ? ((info.height - 1u - kAdam7StartY[pass]) / kAdam7StepY[pass] + 1u)
                                        : 0u;
                if (pw == 0u || ph == 0u) {
                    continue;
                }
                const size_t row_bytes = (static_cast<size_t>(pw) * bpp_bits + 7u) / 8u;
                const size_t pass_bytes = static_cast<size_t>(ph) * (row_bytes + 1u);
                if (pass_offset > expanded.size() || pass_bytes > expanded.size() - pass_offset) {
                    ok = false;
                    break;
                }
                if (!unfilterAndDecodePass(expanded.data() + pass_offset, pw, ph,
                                           kAdam7StartX[pass], kAdam7StepX[pass],
                                           kAdam7StartY[pass], kAdam7StepY[pass],
                                           info, chunks.plte, chunks.trns, out_image)) {
                    ok = false;
                    break;
                }
                pass_offset += pass_bytes;
            }
            if (ok && pass_offset != expanded.size()) {
                ok = false;
            }
        }

        releaseVectorAndCharge(expanded, expanded_charge);
        releaseVectorAndCharge(chunks.trns, trns_charge);
        releaseVectorAndCharge(chunks.plte, plte_charge);

        if (!ok) {
            std::vector<uint8_t>().swap(out_image.rgba);
            out_image.width = 0u;
            out_image.height = 0u;
            setError(out_error, "failed PNG decoding");
            return false;
        }
        return true;
    }

    bool encodeRgbaToPng(const RgbaImage& image,
                         std::vector<uint8_t>& out_png,
                         std::string* out_error,
                         const PngAllocLimits limits) {
        std::vector<uint8_t>().swap(out_png);
        if (out_error != nullptr) {
            out_error->clear();
        }

        if (image.width == 0u || image.height == 0u ||
            image.width > kMaxOutputSide || image.height > kMaxOutputSide) {
            setError(out_error, "has invalid output dimensions");
            return false;
        }

        uint64_t pixels = 0;
        uint64_t rgba_bytes = 0;
        if (!checkedMul(image.width, image.height, pixels) ||
            !checkedMul(pixels, 4ull, rgba_bytes) ||
            rgba_bytes != static_cast<uint64_t>(image.rgba.size())) {
            setError(out_error, "has inconsistent pixel buffer size");
            return false;
        }

        ScopedAllocContext alloc_scope(limits.max_live_bytes, limits.max_single_alloc_bytes);
        AllocContext* ctx = &alloc_scope.context();

        ScopedBudgetCharge input_charge;
        if (!input_charge.acquire(ctx, static_cast<size_t>(rgba_bytes))) {
            setError(out_error, "exceeds encoder memory budget");
            return false;
        }

        const size_t row_bytes = static_cast<size_t>(image.width) * 4u;
        const size_t filtered_bytes = static_cast<size_t>(image.height) * (row_bytes + 1u);

        ScopedBudgetCharge filt_charge;
        ScopedBudgetCharge cand_charge;
        ScopedBudgetCharge best_charge;
        if (!filt_charge.acquire(ctx, filtered_bytes) ||
            !cand_charge.acquire(ctx, row_bytes) ||
            !best_charge.acquire(ctx, row_bytes)) {
            setError(out_error, "exceeds encoder memory budget");
            return false;
        }

        std::vector<uint8_t> filtered;
        std::vector<uint8_t> cand_row;
        std::vector<uint8_t> best_row;
        try {
            filtered.resize(filtered_bytes);
            cand_row.resize(row_bytes);
            best_row.resize(row_bytes);
        } catch (const std::bad_alloc&) {
            setError(out_error, "exceeds encoder memory budget");
            return false;
        }

        for (uint32_t y = 0; y < image.height; ++y) {
            const uint8_t* row = image.rgba.data() + static_cast<size_t>(y) * row_bytes;
            const uint8_t* prev = (y > 0u) ? (row - row_bytes) : nullptr;
            uint8_t best_filter = 0;
            uint64_t best_score = std::numeric_limits<uint64_t>::max();
            for (uint8_t f = 0; f < 5u; ++f) {
                filterRgbaRow(row, prev, row_bytes, f, cand_row.data());
                uint64_t score = 0;
                for (size_t i = 0; i < row_bytes; ++i) {
                    const int s = static_cast<int8_t>(cand_row[i]);
                    score += static_cast<uint64_t>(s < 0 ? -s : s);
                }
                if (score < best_score) {
                    best_score = score;
                    best_filter = f;
                    std::swap(best_row, cand_row);
                }
            }
            uint8_t* dst = filtered.data() + static_cast<size_t>(y) * (row_bytes + 1u);
            dst[0] = best_filter;
            std::memcpy(dst + 1u, best_row.data(), row_bytes);
        }
        releaseVectorAndCharge(cand_row, cand_charge);
        releaseVectorAndCharge(best_row, best_charge);

        ScopedBudgetCharge zlib_charge;
        std::vector<uint8_t> compressed;
        if (!compressZlibBounded(filtered.data(), filtered.size(), ctx, zlib_charge, compressed)) {
            releaseVectorAndCharge(filtered, filt_charge);
            setError(out_error, ctx->limit_exceeded ? "exceeds encoder memory budget"
                                                    : "failed PNG encoding");
            return false;
        }

        // Genuinely deallocate filtered scanlines before allocating final PNG container.
        releaseVectorAndCharge(filtered, filt_charge);

        constexpr size_t kPngFramingOverhead = 57u; // 8 sig + 25 IHDR + 12 IDAT + 12 IEND
        const size_t total_png_bytes = kPngFramingOverhead + compressed.size();
        ScopedBudgetCharge out_png_charge;
        if (!out_png_charge.acquire(ctx, total_png_bytes)) {
            releaseVectorAndCharge(compressed, zlib_charge);
            setError(out_error, "exceeds encoder memory budget");
            return false;
        }

        try {
            out_png.reserve(total_png_bytes);
            out_png.insert(out_png.end(), kPngSignature.begin(), kPngSignature.end());

            std::array<uint8_t, 13> ihdr{};
            writeU32Be(ihdr.data() + 0, image.width);
            writeU32Be(ihdr.data() + 4, image.height);
            ihdr[8] = 8u;  // bit depth
            ihdr[9] = 6u;  // RGBA
            ihdr[10] = 0u; // compression
            ihdr[11] = 0u; // filter
            ihdr[12] = 0u; // interlace
            appendPngChunk(out_png, "IHDR", ihdr.data(), ihdr.size());
            appendPngChunk(out_png, "IDAT", compressed.data(), compressed.size());
            appendPngChunk(out_png, "IEND", nullptr, 0u);
        } catch (const std::bad_alloc&) {
            std::vector<uint8_t>().swap(out_png);
            releaseVectorAndCharge(compressed, zlib_charge);
            setError(out_error, "exceeds encoder memory budget");
            return false;
        }

        releaseVectorAndCharge(compressed, zlib_charge);
        return true;
    }

    bool normalizePngThumbnail(const uint8_t* data, const size_t len,
                               const uint32_t max_side,
                               std::vector<uint8_t>& out_png,
                               std::string* out_error,
                               const PngAllocLimits limits) {
        std::vector<uint8_t>().swap(out_png);
        if (out_error != nullptr) {
            out_error->clear();
        }

        RgbaImage decoded{};
        if (!decodePngToRgba(data, len, decoded, out_error, limits)) {
            return false;
        }

        const auto [dst_w, dst_h] = computeFitSize(decoded.width, decoded.height, max_side);
        if (dst_w == 0u || dst_h == 0u) {
            std::vector<uint8_t>().swap(decoded.rgba);
            setError(out_error, "failed thumbnail downscaling");
            return false;
        }

        RgbaImage scaled{};
        if (dst_w == decoded.width && dst_h == decoded.height) {
            // Avoid copying the full RGBA buffer when no resize is needed.
            scaled = std::move(decoded);
        } else {
            uint64_t scaled_pixels = 0;
            uint64_t scaled_bytes = 0;
            uint64_t combined_live = 0;
            if (!checkedMul(dst_w, dst_h, scaled_pixels) ||
                !checkedMul(scaled_pixels, 4ull, scaled_bytes) ||
                scaled_bytes > limits.max_single_alloc_bytes ||
                !checkedAdd(static_cast<uint64_t>(decoded.rgba.size()), scaled_bytes, combined_live) ||
                combined_live > limits.max_live_bytes) {
                std::vector<uint8_t>().swap(decoded.rgba);
                setError(out_error, "exceeds thumbnail memory budget");
                return false;
            }
            try {
                scaled = downscalePremultBox(decoded, max_side);
            } catch (const std::bad_alloc&) {
                std::vector<uint8_t>().swap(decoded.rgba);
                setError(out_error, "exceeds thumbnail memory budget");
                return false;
            }
            std::vector<uint8_t>().swap(decoded.rgba);
        }

        if (scaled.width == 0u || scaled.height == 0u) {
            setError(out_error, "failed thumbnail downscaling");
            return false;
        }

        return encodeRgbaToPng(scaled, out_png, out_error, limits);
    }

} // namespace lfs::thumbnail
