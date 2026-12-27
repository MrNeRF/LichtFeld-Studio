/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/crc.hpp"
#include "core/image.hpp"
#include "core/licht_preview.hpp"
#include "core/limits.hpp"
#include "core/png_validator.hpp"
#include "core/stream.hpp"

#ifdef __linux__
#include "linux/png_codec.hpp"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

    using namespace lfs::thumbnail;

    void writeU16Le(uint8_t* dst, const uint16_t v) {
        dst[0] = static_cast<uint8_t>(v & 0xFFu);
        dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    }

    void writeU32Le(uint8_t* dst, const uint32_t v) {
        dst[0] = static_cast<uint8_t>(v & 0xFFu);
        dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    void writeU64Le(uint8_t* dst, const uint64_t v) {
        writeU32Le(dst, static_cast<uint32_t>(v & 0xFFFFFFFFull));
        writeU32Le(dst + 4, static_cast<uint32_t>(v >> 32));
    }

    void appendU32Be(std::vector<uint8_t>& out, const uint32_t v) {
        out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
    }

    uint32_t adler32(const std::vector<uint8_t>& data) {
        uint32_t s1 = 1u;
        uint32_t s2 = 0u;
        for (const uint8_t b : data) {
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        return (s2 << 16) | s1;
    }

    // Builds an RFC 1950 + RFC 1951 uncompressed stored zlib stream without external deps.
    std::vector<uint8_t> zlibStored(const std::vector<uint8_t>& raw) {
        std::vector<uint8_t> out;
        out.push_back(0x78u);
        out.push_back(0x01u);
        if (raw.empty()) {
            out.push_back(0x01u);
            out.push_back(0x00u);
            out.push_back(0x00u);
            out.push_back(0xFFu);
            out.push_back(0xFFu);
        } else {
            size_t pos = 0;
            while (pos < raw.size()) {
                const size_t blk = std::min<size_t>(65535u, raw.size() - pos);
                const uint8_t bfinal = (pos + blk == raw.size()) ? 1u : 0u;
                const uint16_t nlen = static_cast<uint16_t>(~static_cast<uint16_t>(blk));
                out.push_back(bfinal);
                out.push_back(static_cast<uint8_t>(blk & 0xFFu));
                out.push_back(static_cast<uint8_t>((blk >> 8) & 0xFFu));
                out.push_back(static_cast<uint8_t>(nlen & 0xFFu));
                out.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
                out.insert(out.end(), raw.begin() + static_cast<ptrdiff_t>(pos),
                           raw.begin() + static_cast<ptrdiff_t>(pos + blk));
                pos += blk;
            }
        }
        appendU32Be(out, adler32(raw));
        return out;
    }

    std::vector<uint8_t> makePngChunk(const char type[4], const std::vector<uint8_t>& body) {
        std::vector<uint8_t> chunk;
        chunk.reserve(12u + body.size());
        appendU32Be(chunk, static_cast<uint32_t>(body.size()));
        chunk.insert(chunk.end(), type, type + 4);
        chunk.insert(chunk.end(), body.begin(), body.end());
        const uint32_t crc = crc32_ieee(chunk.data() + 4, 4u + body.size());
        appendU32Be(chunk, crc);
        return chunk;
    }

    std::vector<uint8_t> makeIhdrBody(const uint32_t w, const uint32_t h,
                                      const uint8_t bit_depth, const uint8_t color_type,
                                      const uint8_t compression = 0, const uint8_t filter = 0,
                                      const uint8_t interlace = 0) {
        std::vector<uint8_t> body;
        appendU32Be(body, w);
        appendU32Be(body, h);
        body.push_back(bit_depth);
        body.push_back(color_type);
        body.push_back(compression);
        body.push_back(filter);
        body.push_back(interlace);
        return body;
    }

    std::vector<uint8_t> pngSignature() {
        return {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
    }

    void appendBytes(std::vector<uint8_t>& dst, const std::vector<uint8_t>& src) {
        dst.insert(dst.end(), src.begin(), src.end());
    }

    std::vector<uint8_t> makeSolidRgbaPng(const uint32_t w, const uint32_t h,
                                          const uint8_t r, const uint8_t g,
                                          const uint8_t b, const uint8_t a) {
        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 4u));
        for (uint32_t y = 0; y < h; ++y) {
            raw.push_back(0u);
            for (uint32_t x = 0; x < w; ++x) {
                raw.push_back(r);
                raw.push_back(g);
                raw.push_back(b);
                raw.push_back(a);
            }
        }
        std::vector<uint8_t> png = pngSignature();
        appendBytes(png, makePngChunk("IHDR", makeIhdrBody(w, h, 8, 6)));
        appendBytes(png, makePngChunk("IDAT", zlibStored(raw)));
        appendBytes(png, makePngChunk("IEND", {}));
        return png;
    }

    std::vector<uint8_t> makeMinimalGrayPng(const uint32_t w, const uint32_t h, const uint8_t gray) {
        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(h) * (1u + w));
        for (uint32_t y = 0; y < h; ++y) {
            raw.push_back(0u);
            raw.insert(raw.end(), w, gray);
        }
        std::vector<uint8_t> png = pngSignature();
        appendBytes(png, makePngChunk("IHDR", makeIhdrBody(w, h, 8, 0)));
        appendBytes(png, makePngChunk("IDAT", zlibStored(raw)));
        appendBytes(png, makePngChunk("IEND", {}));
        return png;
    }

    struct HeadConfig {
        uint32_t slot = 0;
        uint64_t sequence = 1;
        uint64_t generation = 1;
        uint8_t commit_uuid_tag = 0x11;
        uint64_t commit_offset = 65536;
        uint64_t commit_bytes = 256;
        uint64_t committed_end = 65536 + 256;
        uint32_t commit_crc_echo = 0xAABBCCDDu;
        uint32_t flags = 0;
        uint64_t preview_offset = 0;
        uint32_t preview_bytes = 0;
        uint32_t preview_format = 0;
    };

    struct SyntheticLicht {
        std::vector<uint8_t> bytes;
        std::array<uint8_t, 32> ids{};

        explicit SyntheticLicht(const size_t total_size = 131072)
            : bytes(total_size, 0u) {
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = static_cast<uint8_t>(0x30u + i);
            }
            writeSuperblock(1u);
        }

        void writeSuperblock(const uint16_t major_ver) {
            static constexpr uint8_t kMagic[8] = {0x89u, 'L', 'F', 'S', '\r', '\n', 0x1Au, '\n'};
            std::memcpy(bytes.data(), kMagic, 8);
            writeU16Le(bytes.data() + 8, major_ver);
            writeU16Le(bytes.data() + 10, 1u);
            writeU32Le(bytes.data() + 12, 0x01020304u);
            writeU32Le(bytes.data() + 16, 256u);
            writeU32Le(bytes.data() + 20, 0u);
            std::memcpy(bytes.data() + 24, ids.data(), 32);
            writeU64Le(bytes.data() + 56, 4096ull);
            writeU64Le(bytes.data() + 64, 8192ull);
            writeU32Le(bytes.data() + 72, 4096u);
            writeU32Le(bytes.data() + 76, 2u);
            writeU64Le(bytes.data() + 80, 65536ull);
            writeU32Le(bytes.data() + 252, crc32c(bytes.data(), 252));
        }

        void writeHead(const HeadConfig& cfg, const bool corrupt_crc = false) {
            const size_t base = (cfg.slot == 0) ? 4096u : 8192u;
            uint8_t* h = bytes.data() + base;
            std::memset(h, 0, 4096u);
            std::memcpy(h, "LFSHEAD\0", 8);
            writeU32Le(h + 8, cfg.slot);
            writeU32Le(h + 12, 4096u);
            writeU64Le(h + 16, cfg.sequence);
            writeU64Le(h + 24, cfg.generation);
            std::memcpy(h + 32, ids.data(), 32);
            std::memset(h + 64, cfg.commit_uuid_tag, 16);
            writeU64Le(h + 80, cfg.commit_offset);
            writeU64Le(h + 88, cfg.commit_bytes);
            writeU64Le(h + 96, cfg.committed_end);
            writeU32Le(h + 104, cfg.commit_crc_echo);
            writeU32Le(h + 108, cfg.flags);
            writeU64Le(h + 112, cfg.preview_offset);
            writeU32Le(h + 120, cfg.preview_bytes);
            writeU32Le(h + 124, cfg.preview_format);
            uint32_t crc = crc32c(h, 4092u);
            if (corrupt_crc) {
                crc ^= 0x1u;
            }
            writeU32Le(h + 4092, crc);
        }

        void putPayload(const uint64_t offset, const std::vector<uint8_t>& payload) {
            ASSERT_LE(offset + payload.size(), bytes.size());
            std::memcpy(bytes.data() + static_cast<size_t>(offset), payload.data(), payload.size());
        }
    };

    class FailingByteReader final : public ByteReader {
    public:
        bool fail_size = false;
        uint64_t reported_size = 131072;
        uint64_t fail_read_at = 0;

        bool size(uint64_t& out) override {
            if (fail_size) {
                return false;
            }
            out = reported_size;
            return true;
        }

        bool readAt(const uint64_t offset, void* dst, const size_t len) override {
            if (offset == fail_read_at) {
                return false;
            }
            std::memset(dst, 0, len);
            return true;
        }
    };

    // -------------------------------------------------------------------------
    // CRC Tests
    // -------------------------------------------------------------------------

    TEST(ThumbnailCrcTest, StandardCheckVectors) {
        static constexpr char kCheck[] = "123456789";
        EXPECT_EQ(crc32c(kCheck, 9), 0xE3069283u);
        EXPECT_EQ(crc32_ieee(kCheck, 9), 0xCBF43926u);
        EXPECT_EQ(crc32_ieee("IEND", 4), 0xAE426082u);
    }

    TEST(ThumbnailCrcTest, EmptyAndStreaming) {
        EXPECT_EQ(crc32c(nullptr, 0), 0u);
        EXPECT_EQ(crc32_ieee(nullptr, 0), 0u);
        EXPECT_EQ(crc32c("", 0, 0x12345678u), 0x12345678u);

        static constexpr char kCheck[] = "123456789";
        const uint32_t c_part = crc32c(kCheck, 4);
        EXPECT_EQ(crc32c(kCheck + 4, 5, c_part), 0xE3069283u);

        const uint32_t i_part = crc32_ieee(kCheck, 4);
        EXPECT_EQ(crc32_ieee(kCheck + 4, 5, i_part), 0xCBF43926u);
    }

    // -------------------------------------------------------------------------
    // Stream / Checked Arithmetic Tests
    // -------------------------------------------------------------------------

    TEST(ThumbnailStreamTest, CheckedArithmeticAndMemoryBounds) {
        uint64_t out = 0;
        EXPECT_FALSE(checkedAdd(std::numeric_limits<uint64_t>::max(), 1ull, out));
        EXPECT_FALSE(checkedMul(std::numeric_limits<uint64_t>::max(), 2ull, out));
        EXPECT_TRUE(checkedAdd(100ull, 200ull, out));
        EXPECT_EQ(out, 300ull);
        EXPECT_TRUE(checkedMul(32768ull, 1024ull, out));
        EXPECT_EQ(out, kMaxPngSourcePixels);

        const std::vector<uint8_t> data = {1, 2, 3, 4};
        MemoryByteReader reader(data);
        uint64_t sz = 0;
        ASSERT_TRUE(reader.size(sz));
        EXPECT_EQ(sz, 4u);

        uint8_t buf[4] = {};
        EXPECT_TRUE(reader.readAt(0, buf, 4));
        EXPECT_TRUE(reader.readAt(4, buf, 0));
        EXPECT_FALSE(reader.readAt(5, buf, 0));
        EXPECT_FALSE(reader.readAt(std::numeric_limits<uint64_t>::max(), buf, 1));
        EXPECT_FALSE(reader.readAt(2, buf, 3));

        // FileByteReader::openPath roundtrip on a temporary file.
        const std::string tmp_path = testing::TempDir() + "lfs_thumbnail_stream_test.tmp";
        {
            std::FILE* out_fp = nullptr;
#ifdef _WIN32
            ASSERT_EQ(::fopen_s(&out_fp, tmp_path.c_str(), "wb"), 0);
#else
            out_fp = std::fopen(tmp_path.c_str(), "wb");
#endif
            ASSERT_NE(out_fp, nullptr);
            ASSERT_EQ(std::fwrite(data.data(), 1, data.size(), out_fp), data.size());
            std::fclose(out_fp);
        }
        FileByteReader file_reader;
        ASSERT_TRUE(FileByteReader::openPath(tmp_path.c_str(), file_reader));
        uint64_t file_sz = 0;
        ASSERT_TRUE(file_reader.size(file_sz));
        EXPECT_EQ(file_sz, 4u);
        uint8_t file_buf[4] = {};
        EXPECT_TRUE(file_reader.readAt(1, file_buf, 2));
        EXPECT_EQ(file_buf[0], 2u);
        EXPECT_EQ(file_buf[1], 3u);
        EXPECT_FALSE(file_reader.readAt(3, file_buf, 2));
        file_reader.close();
        std::remove(tmp_path.c_str());
    }

    // -------------------------------------------------------------------------
    // .licht Preview Locator Tests
    // -------------------------------------------------------------------------

    TEST(LichtPreviewTest, NewestHeadWinsAndTornFallsBack) {
        SyntheticLicht licht;
        const auto old_png = makeMinimalGrayPng(2, 2, 10);
        const auto new_png = makeMinimalGrayPng(2, 2, 240);
        const uint64_t old_off = 65600;
        const uint64_t new_off = 66560;
        licht.putPayload(old_off, old_png);
        licht.putPayload(new_off, new_png);

        HeadConfig h0{};
        h0.slot = 0;
        h0.sequence = 5;
        h0.generation = 5;
        h0.commit_offset = 70016;
        h0.committed_end = 70016 + 256;
        h0.preview_offset = old_off;
        h0.preview_bytes = static_cast<uint32_t>(old_png.size());
        h0.preview_format = 1;
        licht.writeHead(h0);

        HeadConfig h1 = h0;
        h1.slot = 1;
        h1.sequence = 6;
        h1.generation = 6;
        h1.commit_uuid_tag = 0x22;
        h1.preview_offset = new_off;
        h1.preview_bytes = static_cast<uint32_t>(new_png.size());
        licht.writeHead(h1);

        {
            MemoryByteReader reader(licht.bytes);
            std::vector<uint8_t> extracted;
            EXPECT_EQ(readLichtPreviewBytes(reader, extracted), LichtPreviewStatus::Ok);
            EXPECT_EQ(extracted, new_png);
        }

        // Torn CRC on slot 1 falls back to valid slot 0.
        licht.writeHead(h1, /*corrupt_crc=*/true);
        {
            MemoryByteReader reader(licht.bytes);
            std::vector<uint8_t> extracted;
            EXPECT_EQ(readLichtPreviewBytes(reader, extracted), LichtPreviewStatus::Ok);
            EXPECT_EQ(extracted, old_png);
        }
    }

    TEST(LichtPreviewTest, ValidNewestHeadWithoutPreviewDoesNotFallBack) {
        SyntheticLicht licht;
        const auto old_png = makeMinimalGrayPng(2, 2, 42);
        licht.putPayload(65600, old_png);

        HeadConfig h0{};
        h0.slot = 0;
        h0.sequence = 3;
        h0.generation = 3;
        h0.commit_offset = 70016;
        h0.committed_end = 70016 + 256;
        h0.preview_offset = 65600;
        h0.preview_bytes = static_cast<uint32_t>(old_png.size());
        h0.preview_format = 1;
        licht.writeHead(h0);

        HeadConfig h1 = h0;
        h1.slot = 1;
        h1.sequence = 4;
        h1.generation = 4;
        h1.commit_uuid_tag = 0x44;
        h1.preview_offset = 0;
        h1.preview_bytes = 0;
        h1.preview_format = 0;
        licht.writeHead(h1);

        MemoryByteReader reader(licht.bytes);
        LichtPreviewSpan span{};
        EXPECT_EQ(locateLichtPreview(reader, span), LichtPreviewStatus::NoPreview);
        EXPECT_EQ(span.offset, 0u);
        EXPECT_EQ(span.size, 0u);
    }

    TEST(LichtPreviewTest, EqualSequenceConflictRejectedAndDuplicateAccepted) {
        SyntheticLicht licht;
        const auto png = makeMinimalGrayPng(2, 2, 128);
        licht.putPayload(65600, png);

        HeadConfig h0{};
        h0.slot = 0;
        h0.sequence = 10;
        h0.generation = 10;
        h0.commit_uuid_tag = 0x55;
        h0.commit_offset = 70016;
        h0.committed_end = 70016 + 256;
        h0.commit_crc_echo = 0x11223344u;
        h0.preview_offset = 65600;
        h0.preview_bytes = static_cast<uint32_t>(png.size());
        h0.preview_format = 1;
        licht.writeHead(h0);

        // Identical duplicate-slot write with same authority is accepted.
        HeadConfig h1 = h0;
        h1.slot = 1;
        licht.writeHead(h1);
        {
            MemoryByteReader reader(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(reader, span), LichtPreviewStatus::Ok);
            EXPECT_EQ(span.offset, 65600u);
        }

        // Different commit UUID with equal sequence -> conflict -> InvalidFormat.
        h1.commit_uuid_tag = 0x66;
        licht.writeHead(h1);
        {
            MemoryByteReader reader(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(reader, span), LichtPreviewStatus::InvalidFormat);
        }

        // Same commit UUID, different commit CRC echo -> conflict -> InvalidFormat.
        h1.commit_uuid_tag = 0x55;
        h1.commit_crc_echo = 0x99887766u;
        licht.writeHead(h1);
        {
            MemoryByteReader reader(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(reader, span), LichtPreviewStatus::InvalidFormat);
        }

        // Same commit UUID + CRC, different generation -> conflict -> InvalidFormat.
        h1.commit_crc_echo = 0x11223344u;
        h1.generation = 11;
        licht.writeHead(h1);
        {
            MemoryByteReader reader(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(reader, span), LichtPreviewStatus::InvalidFormat);
        }
    }

    TEST(LichtPreviewTest, InvalidHeadInvariantsAndOverflowChecks) {
        SyntheticLicht licht;
        const auto png = makeMinimalGrayPng(2, 2, 77);
        licht.putPayload(65600, png);

        auto baseHead = [&]() {
            HeadConfig h{};
            h.slot = 0;
            h.sequence = 1;
            h.generation = 1;
            h.commit_offset = 70016;
            h.committed_end = 70016 + 256;
            h.preview_offset = 65600;
            h.preview_bytes = static_cast<uint32_t>(png.size());
            h.preview_format = 1;
            return h;
        };

        // Sequence 0 rejected.
        {
            auto h = baseHead();
            h.sequence = 0;
            licht.writeHead(h);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Generation 0 rejected.
        {
            auto h = baseHead();
            h.generation = 0;
            licht.writeHead(h);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Nil commit UUID rejected.
        {
            auto h = baseHead();
            h.commit_uuid_tag = 0;
            licht.writeHead(h);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Overflowing commit_offset + 256 rejected cleanly.
        {
            auto h = baseHead();
            h.commit_offset = std::numeric_limits<uint64_t>::max() - 63ull;
            h.committed_end = 192ull;
            licht.writeHead(h);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Overflowing preview_offset + preview_bytes rejected cleanly.
        {
            auto h = baseHead();
            h.preview_offset = std::numeric_limits<uint64_t>::max() - 63ull;
            h.preview_bytes = 128u;
            licht.writeHead(h);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Non-zero flags rejected.
        {
            auto h = baseHead();
            h.flags = 1;
            licht.writeHead(h);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Non-zero reserved byte rejected.
        {
            auto h = baseHead();
            licht.writeHead(h);
            licht.bytes[4096 + 128] = 1;
            writeU32Le(licht.bytes.data() + 4096 + 4092, crc32c(licht.bytes.data() + 4096, 4092));
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // Unsupported superblock version rejected.
        {
            auto h = baseHead();
            licht.writeHead(h);
            licht.writeSuperblock(2u);
            MemoryByteReader r(licht.bytes);
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::InvalidFormat);
        }

        // I/O errors propagate as IoError.
        {
            FailingByteReader r;
            r.fail_size = true;
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::IoError);
        }
        {
            FailingByteReader r;
            r.fail_read_at = 0;
            LichtPreviewSpan span{};
            EXPECT_EQ(locateLichtPreview(r, span), LichtPreviewStatus::IoError);
        }
    }

    // -------------------------------------------------------------------------
    // PNG Validator & Stripper Tests
    // -------------------------------------------------------------------------

    TEST(PngValidatorTest, ValidatesAndStripsAncillaryPreservingTrns) {
        std::vector<uint8_t> raw = {0u, 0u, 1u, 0u, 1u, 0u};
        std::vector<uint8_t> png = pngSignature();
        appendBytes(png, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 3)));
        appendBytes(png, makePngChunk("iCCP", {'p', 'r', 'o', 'f', 0, 0, 1, 2, 3}));
        appendBytes(png, makePngChunk("PLTE", {255, 0, 0, 0, 255, 0}));
        appendBytes(png, makePngChunk("tRNS", {128, 255}));
        appendBytes(png, makePngChunk("zTXt", {'k', 0, 0, 1, 2}));
        appendBytes(png, makePngChunk("iTXt", {'k', 0, 0, 0, 0, 0, 'v'}));
        appendBytes(png, makePngChunk("IDAT", zlibStored(raw)));
        appendBytes(png, makePngChunk("tEXt", {'A', 0, 'B'}));
        appendBytes(png, makePngChunk("IEND", {}));

        PngInfo info{};
        std::vector<uint8_t> stripped;
        ASSERT_TRUE(validateAndStripPng(png.data(), png.size(), info, &stripped));
        EXPECT_EQ(info.width, 2u);
        EXPECT_EQ(info.height, 2u);
        EXPECT_EQ(info.bit_depth, 8u);
        EXPECT_EQ(info.color_type, 3u);
        EXPECT_TRUE(info.has_transparency);

        // Stripped output must be smaller, re-validate cleanly, and omit ancillary chunks while keeping tRNS.
        EXPECT_LT(stripped.size(), png.size());
        const std::string as_str(reinterpret_cast<const char*>(stripped.data()), stripped.size());
        EXPECT_EQ(as_str.find("iCCP"), std::string::npos);
        EXPECT_EQ(as_str.find("zTXt"), std::string::npos);
        EXPECT_EQ(as_str.find("iTXt"), std::string::npos);
        EXPECT_EQ(as_str.find("tEXt"), std::string::npos);
        EXPECT_NE(as_str.find("PLTE"), std::string::npos);
        EXPECT_NE(as_str.find("tRNS"), std::string::npos);

        PngInfo info2{};
        EXPECT_TRUE(validateAndStripPng(stripped.data(), stripped.size(), info2));
        EXPECT_EQ(info2.width, 2u);
        EXPECT_TRUE(info2.has_transparency);
    }

    TEST(PngValidatorTest, RejectsBadCrcsBombsAndStructuralViolations) {
        const auto valid = makeMinimalGrayPng(2, 2, 128);
        PngInfo info{};
        ASSERT_TRUE(validateAndStripPng(valid.data(), valid.size(), info));

        // Corrupt IDAT CRC.
        {
            auto bad = valid;
            bad[bad.size() - 13] ^= 0x01u; // last byte of IDAT CRC
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }

        // Corrupt ancillary chunk CRC (must still fail!).
        {
            auto bad = pngSignature();
            appendBytes(bad, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            auto text = makePngChunk("tEXt", {'k', 0, 'v'});
            text.back() ^= 0xFFu;
            appendBytes(bad, text);
            appendBytes(bad, makePngChunk("IDAT", zlibStored({0, 1, 2, 0, 3, 4})));
            appendBytes(bad, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }

        // Trailing bytes after IEND.
        {
            auto bad = valid;
            bad.push_back(0x00u);
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }

        // Non-consecutive IDAT chunks.
        {
            auto bad = pngSignature();
            appendBytes(bad, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(bad, makePngChunk("IDAT", {0x78u, 0x01u}));
            appendBytes(bad, makePngChunk("tEXt", {'a', 0, 'b'}));
            appendBytes(bad, makePngChunk("IDAT", {0x01u, 0x00u}));
            appendBytes(bad, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }

        // Indexed color without PLTE.
        {
            auto bad = pngSignature();
            appendBytes(bad, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 3)));
            appendBytes(bad, makePngChunk("IDAT", zlibStored({0, 0, 0, 0, 0, 0})));
            appendBytes(bad, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }

        // Unknown critical chunk & APNG chunk rejected.
        {
            auto bad = pngSignature();
            appendBytes(bad, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(bad, makePngChunk("CgBI", {0, 0, 0, 0}));
            appendBytes(bad, makePngChunk("IDAT", zlibStored({0, 0, 0, 0, 0, 0})));
            appendBytes(bad, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }
        {
            auto bad = pngSignature();
            appendBytes(bad, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(bad, makePngChunk("acTL", {0, 0, 0, 2, 0, 0, 0, 0}));
            appendBytes(bad, makePngChunk("IDAT", zlibStored({0, 0, 0, 0, 0, 0})));
            appendBytes(bad, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad.data(), bad.size(), info));
        }

        // Dimension & pixel limits: 32768x1024 admitted, 32768x1025 and 32769x1 rejected.
        {
            auto at_limit = pngSignature();
            appendBytes(at_limit, makePngChunk("IHDR", makeIhdrBody(32768, 1024, 8, 6, 0, 0, 1)));
            appendBytes(at_limit, makePngChunk("IDAT", {0x78u, 0x01u}));
            appendBytes(at_limit, makePngChunk("IEND", {}));
            EXPECT_TRUE(validateAndStripPng(at_limit.data(), at_limit.size(), info));

            auto over_pixels = pngSignature();
            appendBytes(over_pixels, makePngChunk("IHDR", makeIhdrBody(32768, 1025, 8, 0)));
            appendBytes(over_pixels, makePngChunk("IDAT", {0x78u, 0x01u}));
            appendBytes(over_pixels, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(over_pixels.data(), over_pixels.size(), info));

            auto over_side = pngSignature();
            appendBytes(over_side, makePngChunk("IHDR", makeIhdrBody(32769, 1, 8, 0)));
            appendBytes(over_side, makePngChunk("IDAT", {0x78u, 0x01u}));
            appendBytes(over_side, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(over_side.data(), over_side.size(), info));
        }

        // Chunk count bomb (> 4096 chunks).
        {
            auto bomb = pngSignature();
            appendBytes(bomb, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 0)));
            const auto tiny_text = makePngChunk("tEXt", {'k', 0, 'v'});
            for (uint32_t i = 0; i < kMaxPngChunks; ++i) {
                appendBytes(bomb, tiny_text);
            }
            appendBytes(bomb, makePngChunk("IDAT", zlibStored({0, 0})));
            appendBytes(bomb, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bomb.data(), bomb.size(), info));
        }

        // Empty IDAT chunk within an IDAT sequence is rejected.
        {
            auto empty_idat = pngSignature();
            appendBytes(empty_idat, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 0)));
            appendBytes(empty_idat, makePngChunk("IDAT", {}));
            appendBytes(empty_idat, makePngChunk("IDAT", zlibStored({0, 0})));
            appendBytes(empty_idat, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(empty_idat.data(), empty_idat.size(), info));
        }
        {
            auto trailing_empty_idat = pngSignature();
            appendBytes(trailing_empty_idat, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 0)));
            appendBytes(trailing_empty_idat, makePngChunk("IDAT", zlibStored({0, 0})));
            appendBytes(trailing_empty_idat, makePngChunk("IDAT", {}));
            appendBytes(trailing_empty_idat, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(trailing_empty_idat.data(), trailing_empty_idat.size(), info));
        }

        // Grayscale & RGB tRNS sample values exceeding bit depth are rejected.
        {
            auto bad_gray_trns = pngSignature();
            appendBytes(bad_gray_trns, makePngChunk("IHDR", makeIhdrBody(1, 1, 4, 0)));
            appendBytes(bad_gray_trns, makePngChunk("tRNS", {0x00u, 0x10u})); // 16 > 15
            appendBytes(bad_gray_trns, makePngChunk("IDAT", zlibStored({0, 0})));
            appendBytes(bad_gray_trns, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad_gray_trns.data(), bad_gray_trns.size(), info));

            auto ok_gray_trns = pngSignature();
            appendBytes(ok_gray_trns, makePngChunk("IHDR", makeIhdrBody(1, 1, 4, 0)));
            appendBytes(ok_gray_trns, makePngChunk("tRNS", {0x00u, 0x0Fu})); // 15 == max for 4-bit
            appendBytes(ok_gray_trns, makePngChunk("IDAT", zlibStored({0, 0})));
            appendBytes(ok_gray_trns, makePngChunk("IEND", {}));
            EXPECT_TRUE(validateAndStripPng(ok_gray_trns.data(), ok_gray_trns.size(), info));
        }
        {
            auto bad_rgb_trns = pngSignature();
            appendBytes(bad_rgb_trns, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 2)));
            appendBytes(bad_rgb_trns, makePngChunk("tRNS", {0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u})); // G=256 > 255
            appendBytes(bad_rgb_trns, makePngChunk("IDAT", zlibStored({0, 1, 2, 3})));
            appendBytes(bad_rgb_trns, makePngChunk("IEND", {}));
            EXPECT_FALSE(validateAndStripPng(bad_rgb_trns.data(), bad_rgb_trns.size(), info));

            auto ok_rgb_trns = pngSignature();
            appendBytes(ok_rgb_trns, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 2)));
            appendBytes(ok_rgb_trns, makePngChunk("tRNS", {0x00u, 0x01u, 0x00u, 0x02u, 0x00u, 0x03u}));
            appendBytes(ok_rgb_trns, makePngChunk("IDAT", zlibStored({0, 1, 2, 3})));
            appendBytes(ok_rgb_trns, makePngChunk("IEND", {}));
            EXPECT_TRUE(validateAndStripPng(ok_rgb_trns.data(), ok_rgb_trns.size(), info));
        }
    }

    TEST(PngValidatorTest, VerifiesIdatZlibDeflateStreamsAndRejectsCorrupt) {
        // 1. Valid stored-block PNG passes, including split across multiple IDAT chunks.
        {
            const auto valid = makeMinimalGrayPng(2, 2, 128);
            EXPECT_TRUE(verifyPngIdatStream(valid.data(), valid.size()));

            const auto z = zlibStored({0, 10, 20, 0, 30, 40});
            const size_t split = z.size() / 2;
            auto multi_idat = pngSignature();
            appendBytes(multi_idat, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(multi_idat, makePngChunk("IDAT", std::vector<uint8_t>(z.begin(), z.begin() + static_cast<std::ptrdiff_t>(split))));
            appendBytes(multi_idat, makePngChunk("IDAT", std::vector<uint8_t>(z.begin() + static_cast<std::ptrdiff_t>(split), z.end())));
            appendBytes(multi_idat, makePngChunk("IEND", {}));
            EXPECT_TRUE(verifyPngIdatStream(multi_idat.data(), multi_idat.size()));
        }

        // 2. Valid Adam7 interlaced 3x3 8-bit grayscale PNG passes exact filtered-size check.
        // Passes for 3x3: P1(1x1->2B), P2(0), P3(0), P4(1x1->2B), P5(2x1->3B), P6(1x2->4B), P7(3x1->4B) => 15B.
        {
            auto adam7 = pngSignature();
            appendBytes(adam7, makePngChunk("IHDR", makeIhdrBody(3, 3, 8, 0, 0, 0, 1)));
            appendBytes(adam7, makePngChunk("IDAT", zlibStored(std::vector<uint8_t>(15u, 0u))));
            appendBytes(adam7, makePngChunk("IEND", {}));
            EXPECT_TRUE(verifyPngIdatStream(adam7.data(), adam7.size()));
        }

        // 3. Valid compressed fixed-Huffman PNG (2x2 RGBA8: 18 zero bytes) passes.
        // Exact zlib stream for 18 zero bytes: 78 9c 63 60 40 07 00 00 12 00 01.
        {
            auto fixed_huff = pngSignature();
            appendBytes(fixed_huff, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 6)));
            appendBytes(fixed_huff,
                        makePngChunk("IDAT", {0x78u, 0x9Cu, 0x63u, 0x60u, 0x40u, 0x07u, 0x00u,
                                              0x00u, 0x12u, 0x00u, 0x01u}));
            appendBytes(fixed_huff, makePngChunk("IEND", {}));
            EXPECT_TRUE(verifyPngIdatStream(fixed_huff.data(), fixed_huff.size()));
        }

        // 4. Valid chunk CRCs with reserved DEFLATE block type (BTYPE=3) is rejected.
        {
            auto bad_btype = pngSignature();
            appendBytes(bad_btype, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 6)));
            appendBytes(bad_btype, makePngChunk("IDAT", {0x78u, 0x9Cu, 0xFFu, 0xFFu, 0xFFu, 0xFFu}));
            appendBytes(bad_btype, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(bad_btype.data(), bad_btype.size()));
        }

        // 5. Invalid zlib header (bad FCHECK, invalid CM, CINFO > 7, FDICT=1) rejected.
        for (const std::vector<uint8_t>& bad_hdr : {
                 std::vector<uint8_t>{0x78u, 0x00u, 0x01u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x01u},
                 std::vector<uint8_t>{0x79u, 0x17u, 0x01u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x01u},
                 std::vector<uint8_t>{0x88u, 0x1Fu, 0x01u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x01u},
                 std::vector<uint8_t>{0x78u, 0xBBu, 0x00u, 0x00u, 0x00u, 0x01u},
             }) {
            auto bad = pngSignature();
            appendBytes(bad, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 0)));
            appendBytes(bad, makePngChunk("IDAT", bad_hdr));
            appendBytes(bad, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(bad.data(), bad.size()));
        }

        // 6. Truncated output (fewer bytes than IHDR requires) and excess output (bomb) rejected.
        {
            auto short_out = pngSignature();
            appendBytes(short_out, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0))); // needs 6 bytes
            appendBytes(short_out, makePngChunk("IDAT", zlibStored({0, 1, 2, 3})));
            appendBytes(short_out, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(short_out.data(), short_out.size()));

            auto excess_out = pngSignature();
            appendBytes(excess_out, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0))); // needs 6 bytes
            appendBytes(excess_out, makePngChunk("IDAT", zlibStored({0, 1, 2, 3, 4, 5, 6})));
            appendBytes(excess_out, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(excess_out.data(), excess_out.size()));
        }

        // 7. Wrong Adler-32 checksum and truncated Adler-32 rejected.
        {
            auto z = zlibStored({0, 10, 20, 0, 30, 40});
            z.back() ^= 0x01u;
            auto bad_adler = pngSignature();
            appendBytes(bad_adler, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(bad_adler, makePngChunk("IDAT", z));
            appendBytes(bad_adler, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(bad_adler.data(), bad_adler.size()));

            auto z_trunc = zlibStored({0, 10, 20, 0, 30, 40});
            z_trunc.pop_back();
            auto trunc_adler = pngSignature();
            appendBytes(trunc_adler, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(trunc_adler, makePngChunk("IDAT", z_trunc));
            appendBytes(trunc_adler, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(trunc_adler.data(), trunc_adler.size()));
        }

        // 8. Stored block LEN != ~NLEN rejected.
        {
            auto z = zlibStored({0, 0});
            z[5] ^= 0x01u; // corrupt NLEN
            auto bad_nlen = pngSignature();
            appendBytes(bad_nlen, makePngChunk("IHDR", makeIhdrBody(1, 1, 8, 0)));
            appendBytes(bad_nlen, makePngChunk("IDAT", z));
            appendBytes(bad_nlen, makePngChunk("IEND", {}));
            EXPECT_FALSE(verifyPngIdatStream(bad_nlen.data(), bad_nlen.size()));
        }

#ifdef __linux__
        // 9. Real compressed PNG encoded by encodeRgbaToPng (exercises dynamic/fixed Huffman + LZ77).
        {
            RgbaImage img;
            img.width = 96;
            img.height = 64;
            img.rgba.resize(static_cast<size_t>(img.width) * img.height * 4u);
            for (uint32_t y = 0; y < img.height; ++y) {
                for (uint32_t x = 0; x < img.width; ++x) {
                    const size_t idx = (static_cast<size_t>(y) * img.width + x) * 4u;
                    img.rgba[idx + 0] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
                    img.rgba[idx + 1] = static_cast<uint8_t>((x * 5u ^ y * 11u) & 0xFFu);
                    img.rgba[idx + 2] = static_cast<uint8_t>((x + y * 13u) & 0xFFu);
                    img.rgba[idx + 3] = 255u;
                }
            }
            std::vector<uint8_t> encoded;
            std::string err;
            ASSERT_TRUE(encodeRgbaToPng(img, encoded, &err)) << err;
            EXPECT_TRUE(verifyPngIdatStream(encoded.data(), encoded.size()));
        }
#endif
    }

    // -------------------------------------------------------------------------
    // Image Sizing & Premultiplied Box Downscale Tests
    // -------------------------------------------------------------------------

    TEST(ThumbnailImageTest, ComputeFitSizeNeverEnlargesAndClamps) {
        EXPECT_EQ(computeFitSize(0, 10, 512), (std::pair<uint32_t, uint32_t>{0u, 0u}));
        EXPECT_EQ(computeFitSize(100, 50, 512), (std::pair<uint32_t, uint32_t>{100u, 50u}));
        EXPECT_EQ(computeFitSize(8, 8, 16), (std::pair<uint32_t, uint32_t>{8u, 8u}));
        EXPECT_EQ(computeFitSize(1000, 500, 512), (std::pair<uint32_t, uint32_t>{512u, 256u}));
        EXPECT_EQ(computeFitSize(500, 1000, 256), (std::pair<uint32_t, uint32_t>{128u, 256u}));
        EXPECT_EQ(computeFitSize(32768, 1, 512), (std::pair<uint32_t, uint32_t>{512u, 1u}));
        EXPECT_EQ(computeFitSize(1, 32768, 512), (std::pair<uint32_t, uint32_t>{1u, 512u}));
        EXPECT_EQ(computeFitSize(2000, 2000, 4096), (std::pair<uint32_t, uint32_t>{1024u, 1024u}));
        EXPECT_EQ(computeFitSize(2000, 2000, 4), (std::pair<uint32_t, uint32_t>{16u, 16u}));
    }

    TEST(ThumbnailImageTest, DownscalePremultBoxAvoidsAlphaHalos) {
        // 32x32 image: even columns opaque red (255,0,0,255), odd columns fully transparent
        // bright green (0,255,0,0). Premultiplied downscale to 16x16 must keep green == 0.
        RgbaImage src{};
        src.width = 32;
        src.height = 32;
        src.rgba.resize(32u * 32u * 4u);
        for (uint32_t y = 0; y < 32; ++y) {
            for (uint32_t x = 0; x < 32; ++x) {
                uint8_t* px = src.rgba.data() + (y * 32u + x) * 4u;
                if ((x % 2u) == 0u) {
                    px[0] = 255;
                    px[1] = 0;
                    px[2] = 0;
                    px[3] = 255;
                } else {
                    px[0] = 0;
                    px[1] = 255;
                    px[2] = 0;
                    px[3] = 0;
                }
            }
        }

        const RgbaImage dst = downscalePremultBox(src, 16);
        ASSERT_EQ(dst.width, 16u);
        ASSERT_EQ(dst.height, 16u);
        ASSERT_EQ(dst.rgba.size(), 16u * 16u * 4u);
        for (size_t i = 0; i < dst.rgba.size(); i += 4u) {
            EXPECT_EQ(dst.rgba[i + 0], 255u);
            EXPECT_EQ(dst.rgba[i + 1], 0u);
            EXPECT_EQ(dst.rgba[i + 2], 0u);
            EXPECT_NEAR(dst.rgba[i + 3], 128u, 1u);
        }
    }

    // -------------------------------------------------------------------------
    // Linux PNG Codec Tests
    // -------------------------------------------------------------------------

#ifdef __linux__
    TEST(LinuxPngCodecTest, EncodeDecodeRoundtripAndDownscale) {
        RgbaImage img{};
        img.width = 64;
        img.height = 32;
        img.rgba.resize(64u * 32u * 4u);
        for (uint32_t y = 0; y < img.height; ++y) {
            for (uint32_t x = 0; x < img.width; ++x) {
                uint8_t* px = img.rgba.data() + (y * img.width + x) * 4u;
                px[0] = static_cast<uint8_t>(x * 4u);
                px[1] = static_cast<uint8_t>(y * 8u);
                px[2] = static_cast<uint8_t>((x + y) * 2u);
                px[3] = static_cast<uint8_t>(128u + (y * 4u) % 128u);
            }
        }

        std::vector<uint8_t> encoded;
        std::string err;
        ASSERT_TRUE(encodeRgbaToPng(img, encoded, &err)) << err;

        PngInfo info{};
        ASSERT_TRUE(validateAndStripPng(encoded.data(), encoded.size(), info));
        EXPECT_EQ(info.width, 64u);
        EXPECT_EQ(info.height, 32u);
        EXPECT_EQ(info.bit_depth, 8u);
        EXPECT_EQ(info.color_type, 6u);

        RgbaImage decoded{};
        ASSERT_TRUE(decodePngToRgba(encoded.data(), encoded.size(), decoded, &err)) << err;
        EXPECT_EQ(decoded.width, img.width);
        EXPECT_EQ(decoded.height, img.height);
        EXPECT_EQ(decoded.rgba, img.rgba);

        // Normalize with downscale to max_side = 16 -> 16x8.
        std::vector<uint8_t> scaled_png;
        ASSERT_TRUE(normalizePngThumbnail(encoded.data(), encoded.size(), 16u, scaled_png, &err)) << err;
        RgbaImage scaled_decoded{};
        ASSERT_TRUE(decodePngToRgba(scaled_png.data(), scaled_png.size(), scaled_decoded, &err)) << err;
        EXPECT_EQ(scaled_decoded.width, 16u);
        EXPECT_EQ(scaled_decoded.height, 8u);
    }

    TEST(LinuxPngCodecTest, IndexedTrnsAnd16BitAndCorruptDeflate) {
        // Indexed PNG with tRNS + ancillary chunk.
        std::vector<uint8_t> idx_raw = {0, 0, 1, 0, 1, 0};
        std::vector<uint8_t> idx_png = pngSignature();
        appendBytes(idx_png, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 3)));
        appendBytes(idx_png, makePngChunk("PLTE", {200, 10, 20, 30, 40, 210}));
        appendBytes(idx_png, makePngChunk("tRNS", {100, 255}));
        appendBytes(idx_png, makePngChunk("tEXt", {'k', 0, 'v'}));
        appendBytes(idx_png, makePngChunk("IDAT", zlibStored(idx_raw)));
        appendBytes(idx_png, makePngChunk("IEND", {}));

        std::vector<uint8_t> normalized;
        std::string err;
        ASSERT_TRUE(normalizePngThumbnail(idx_png.data(), idx_png.size(), 512, normalized, &err)) << err;

        // Verify normalized PNG has no tEXt and exact expected pixels.
        const std::string norm_str(reinterpret_cast<const char*>(normalized.data()), normalized.size());
        EXPECT_EQ(norm_str.find("tEXt"), std::string::npos);

        RgbaImage out{};
        ASSERT_TRUE(decodePngToRgba(normalized.data(), normalized.size(), out, &err)) << err;
        ASSERT_EQ(out.rgba.size(), 16u);
        EXPECT_EQ(out.rgba[0], 200u);
        EXPECT_EQ(out.rgba[1], 10u);
        EXPECT_EQ(out.rgba[2], 20u);
        EXPECT_EQ(out.rgba[3], 100u);
        EXPECT_EQ(out.rgba[4], 30u);
        EXPECT_EQ(out.rgba[5], 40u);
        EXPECT_EQ(out.rgba[6], 210u);
        EXPECT_EQ(out.rgba[7], 255u);

        // 16-bit grayscale PNG decodes cleanly.
        std::vector<uint8_t> raw16 = {0, 0x80, 0x00, 0xFF, 0xFF};
        std::vector<uint8_t> png16 = pngSignature();
        appendBytes(png16, makePngChunk("IHDR", makeIhdrBody(2, 1, 16, 0)));
        appendBytes(png16, makePngChunk("IDAT", zlibStored(raw16)));
        appendBytes(png16, makePngChunk("IEND", {}));
        RgbaImage out16{};
        ASSERT_TRUE(decodePngToRgba(png16.data(), png16.size(), out16, &err)) << err;
        EXPECT_EQ(out16.width, 2u);
        EXPECT_EQ(out16.height, 1u);
        EXPECT_EQ(out16.rgba[0], 0x80u);
        EXPECT_EQ(out16.rgba[4], 0xFFu);

        // Valid chunk CRCs with corrupted DEFLATE stream MUST fail decoding (no passthrough!).
        std::vector<uint8_t> bad_deflate = pngSignature();
        appendBytes(bad_deflate, makePngChunk("IHDR", makeIhdrBody(4, 4, 8, 6)));
        appendBytes(bad_deflate, makePngChunk("IDAT", {0x78u, 0x9Cu, 0xFFu, 0xFFu, 0xFFu}));
        appendBytes(bad_deflate, makePngChunk("IEND", {}));
        std::vector<uint8_t> bad_out;
        EXPECT_FALSE(normalizePngThumbnail(bad_deflate.data(), bad_deflate.size(), 512, bad_out, &err));
        EXPECT_TRUE(bad_out.empty());

        // Adam7 interlaced 2x2 grayscale PNG decodes accurately across passes.
        // For 2x2: pass 0 (1x1 -> (0,0)), pass 5 (1x1 -> (1,0)), pass 6 (2x1 -> (0,1),(1,1)).
        std::vector<uint8_t> adam7_raw = {
            0u, 10u,      // pass 0: (0,0) = 10
            0u, 20u,      // pass 5: (1,0) = 20
            0u, 30u, 40u, // pass 6: (0,1) = 30, (1,1) = 40
        };
        std::vector<uint8_t> adam7_png = pngSignature();
        appendBytes(adam7_png, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0, 0, 0, 1)));
        appendBytes(adam7_png, makePngChunk("IDAT", zlibStored(adam7_raw)));
        appendBytes(adam7_png, makePngChunk("IEND", {}));
        RgbaImage adam7_out{};
        ASSERT_TRUE(decodePngToRgba(adam7_png.data(), adam7_png.size(), adam7_out, &err)) << err;
        ASSERT_EQ(adam7_out.rgba.size(), 16u);
        EXPECT_EQ(adam7_out.rgba[0], 10u);
        EXPECT_EQ(adam7_out.rgba[4], 20u);
        EXPECT_EQ(adam7_out.rgba[8], 30u);
        EXPECT_EQ(adam7_out.rgba[12], 40u);

        // 1-bit grayscale PNG (2x1: black then white) decodes cleanly.
        std::vector<uint8_t> gray1_raw = {0u, 0x40u}; // bits: 0 (black), 1 (white)
        std::vector<uint8_t> gray1_png = pngSignature();
        appendBytes(gray1_png, makePngChunk("IHDR", makeIhdrBody(2, 1, 1, 0)));
        appendBytes(gray1_png, makePngChunk("IDAT", zlibStored(gray1_raw)));
        appendBytes(gray1_png, makePngChunk("IEND", {}));
        RgbaImage gray1_out{};
        ASSERT_TRUE(decodePngToRgba(gray1_png.data(), gray1_png.size(), gray1_out, &err)) << err;
        ASSERT_EQ(gray1_out.rgba.size(), 8u);
        EXPECT_EQ(gray1_out.rgba[0], 0u);
        EXPECT_EQ(gray1_out.rgba[4], 255u);

        // RGB + tRNS makes matching pixel transparent and non-matching pixel opaque.
        std::vector<uint8_t> rgb_trns_raw = {0u, 10u, 20u, 30u, 40u, 50u, 60u};
        std::vector<uint8_t> rgb_trns_png = pngSignature();
        appendBytes(rgb_trns_png, makePngChunk("IHDR", makeIhdrBody(2, 1, 8, 2)));
        appendBytes(rgb_trns_png, makePngChunk("tRNS", {0u, 10u, 0u, 20u, 0u, 30u}));
        appendBytes(rgb_trns_png, makePngChunk("IDAT", zlibStored(rgb_trns_raw)));
        appendBytes(rgb_trns_png, makePngChunk("IEND", {}));
        RgbaImage rgb_trns_out{};
        ASSERT_TRUE(decodePngToRgba(rgb_trns_png.data(), rgb_trns_png.size(), rgb_trns_out, &err)) << err;
        ASSERT_EQ(rgb_trns_out.rgba.size(), 8u);
        EXPECT_EQ(rgb_trns_out.rgba[3], 0u);
        EXPECT_EQ(rgb_trns_out.rgba[7], 255u);
    }

    TEST(LinuxPngCodecTest, RejectsOutOfRangePaletteIndicesAndStrictZlibErrors) {
        std::string err;

        // 8-bit indexed PNG with 2-entry PLTE but pixel referencing index 2 -> MUST FAIL.
        {
            std::vector<uint8_t> bad_idx_png = pngSignature();
            appendBytes(bad_idx_png, makePngChunk("IHDR", makeIhdrBody(2, 1, 8, 3)));
            appendBytes(bad_idx_png, makePngChunk("PLTE", {255, 0, 0, 0, 255, 0}));
            appendBytes(bad_idx_png, makePngChunk("IDAT", zlibStored({0u, 1u, 2u})));
            appendBytes(bad_idx_png, makePngChunk("IEND", {}));
            RgbaImage out{};
            EXPECT_FALSE(decodePngToRgba(bad_idx_png.data(), bad_idx_png.size(), out, &err));
            EXPECT_TRUE(out.rgba.empty());
        }

        // 4-bit indexed PNG with 3-entry PLTE: index 2 ok, index 3 -> MUST FAIL.
        {
            std::vector<uint8_t> ok_idx4 = pngSignature();
            appendBytes(ok_idx4, makePngChunk("IHDR", makeIhdrBody(2, 1, 4, 3)));
            appendBytes(ok_idx4, makePngChunk("PLTE", {10, 20, 30, 40, 50, 60, 70, 80, 90}));
            appendBytes(ok_idx4, makePngChunk("IDAT", zlibStored({0u, 0x02u}))); // indices 0, 2
            appendBytes(ok_idx4, makePngChunk("IEND", {}));
            RgbaImage out{};
            ASSERT_TRUE(decodePngToRgba(ok_idx4.data(), ok_idx4.size(), out, &err)) << err;
            EXPECT_EQ(out.rgba[4], 70u);

            std::vector<uint8_t> bad_idx4 = pngSignature();
            appendBytes(bad_idx4, makePngChunk("IHDR", makeIhdrBody(2, 1, 4, 3)));
            appendBytes(bad_idx4, makePngChunk("PLTE", {10, 20, 30, 40, 50, 60, 70, 80, 90}));
            appendBytes(bad_idx4, makePngChunk("IDAT", zlibStored({0u, 0x03u}))); // index 3 >= 3
            appendBytes(bad_idx4, makePngChunk("IEND", {}));
            EXPECT_FALSE(decodePngToRgba(bad_idx4.data(), bad_idx4.size(), out, &err));
        }

        // Bad Adler-32 checksum in zlib stream (with valid PNG chunk CRC) -> MUST FAIL.
        {
            auto z = zlibStored({0u, 1u, 2u, 0u, 3u, 4u});
            z.back() ^= 0x01u;
            std::vector<uint8_t> bad_adler = pngSignature();
            appendBytes(bad_adler, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(bad_adler, makePngChunk("IDAT", z));
            appendBytes(bad_adler, makePngChunk("IEND", {}));
            RgbaImage out{};
            EXPECT_FALSE(decodePngToRgba(bad_adler.data(), bad_adler.size(), out, &err));
        }

        // Trailing garbage byte after valid zlib + Adler-32 -> MUST FAIL.
        {
            auto z = zlibStored({0u, 1u, 2u, 0u, 3u, 4u});
            z.push_back(0x00u);
            std::vector<uint8_t> trailing_z = pngSignature();
            appendBytes(trailing_z, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(trailing_z, makePngChunk("IDAT", z));
            appendBytes(trailing_z, makePngChunk("IEND", {}));
            RgbaImage out{};
            EXPECT_FALSE(decodePngToRgba(trailing_z.data(), trailing_z.size(), out, &err));
        }

        // Excess decompressed scanline data (7 bytes instead of 6 for 2x2 gray) -> MUST FAIL.
        {
            std::vector<uint8_t> excess_png = pngSignature();
            appendBytes(excess_png, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(excess_png, makePngChunk("IDAT", zlibStored({0u, 1u, 2u, 0u, 3u, 4u, 99u})));
            appendBytes(excess_png, makePngChunk("IEND", {}));
            RgbaImage out{};
            EXPECT_FALSE(decodePngToRgba(excess_png.data(), excess_png.size(), out, &err));
        }

        // Truncated decompressed scanline data (5 bytes instead of 6) -> MUST FAIL.
        {
            std::vector<uint8_t> short_png = pngSignature();
            appendBytes(short_png, makePngChunk("IHDR", makeIhdrBody(2, 2, 8, 0)));
            appendBytes(short_png, makePngChunk("IDAT", zlibStored({0u, 1u, 2u, 0u, 3u})));
            appendBytes(short_png, makePngChunk("IEND", {}));
            RgbaImage out{};
            EXPECT_FALSE(decodePngToRgba(short_png.data(), short_png.size(), out, &err));
        }
    }

    TEST(LinuxPngCodecTest, BoundedAllocatorFailsCleanlyAndRecovers) {
        const auto png = makeSolidRgbaPng(64, 64, 12, 34, 56, 255);
        const PngAllocLimits tiny_limits{4096u, 2048u};

        RgbaImage decoded{};
        std::string err;
        EXPECT_FALSE(decodePngToRgba(png.data(), png.size(), decoded, &err, tiny_limits));
        EXPECT_TRUE(decoded.rgba.empty());

        // Destination RGBA buffer (16384 B) + expanded scanlines (16448 B) = 32832 B must be
        // accounted simultaneously in max_live_bytes (P2-04).
        const PngAllocLimits under_combined{32000u, 20000u};
        EXPECT_FALSE(decodePngToRgba(png.data(), png.size(), decoded, &err, under_combined));
        EXPECT_TRUE(decoded.rgba.empty());

        // Subsequent decode with default limits succeeds cleanly (allocator context restored).
        ASSERT_TRUE(decodePngToRgba(png.data(), png.size(), decoded, &err)) << err;
        EXPECT_EQ(decoded.width, 64u);

        // Tight encode limits at every phase fail cleanly without crash or leaks (P2-05).
        std::vector<uint8_t> encoded;
        for (const size_t cap : {4096u, 18000u, 33000u}) {
            EXPECT_FALSE(encodeRgbaToPng(decoded, encoded, &err, PngAllocLimits{cap, cap}));
            EXPECT_TRUE(encoded.empty());
        }

        // Subsequent encode with default limits succeeds cleanly.
        EXPECT_TRUE(encodeRgbaToPng(decoded, encoded, &err)) << err;
        EXPECT_FALSE(encoded.empty());

        // Maximum-size (1024x1024) incompressible pseudo-random RGBA roundtrips cleanly
        // (exercises multi-block stored DEFLATE fallback + strict multi-block Adler-32 inflate).
        RgbaImage noisy{};
        noisy.width = kMaxOutputSide;
        noisy.height = kMaxOutputSide;
        noisy.rgba.resize(static_cast<size_t>(noisy.width) * noisy.height * 4u);
        uint32_t rng = 0x12345678u;
        for (uint8_t& byte : noisy.rgba) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            byte = static_cast<uint8_t>(rng & 0xFFu);
        }
        std::vector<uint8_t> noisy_png;
        ASSERT_TRUE(encodeRgbaToPng(noisy, noisy_png, &err)) << err;
        RgbaImage noisy_decoded{};
        ASSERT_TRUE(decodePngToRgba(noisy_png.data(), noisy_png.size(), noisy_decoded, &err)) << err;
        EXPECT_EQ(noisy_decoded.width, noisy.width);
        EXPECT_EQ(noisy_decoded.height, noisy.height);
        EXPECT_EQ(noisy_decoded.rgba, noisy.rgba);
    }

    TEST(LinuxPngCodecTest, Strict96MiBPlteAndDownscaleLiveBudgetAccounting) {
        // Compress N zero bytes as a tiny valid RFC 1950 + RFC 1951 fixed-Huffman RLE stream.
        auto zlibZeros = [](const size_t count) {
            std::vector<uint8_t> out;
            out.push_back(0x78u);
            out.push_back(0x01u);

            uint64_t bitbuf = 0;
            int bitcount = 0;
            auto pushBits = [&](const uint32_t bits, const int n) {
                bitbuf |= (static_cast<uint64_t>(bits) << bitcount);
                bitcount += n;
                while (bitcount >= 8) {
                    out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                    bitbuf >>= 8;
                    bitcount -= 8;
                }
            };
            auto bitrev = [](uint32_t code, int bits) {
                uint32_t r = 0;
                while (bits-- > 0) {
                    r = (r << 1) | (code & 1u);
                    code >>= 1;
                }
                return r;
            };
            auto pushHuff = [&](const uint32_t sym) {
                if (sym <= 143u) {
                    pushBits(bitrev(0x30u + sym, 8), 8);
                } else if (sym <= 255u) {
                    pushBits(bitrev(0x190u + (sym - 144u), 9), 9);
                } else if (sym <= 279u) {
                    pushBits(bitrev(sym - 256u, 7), 7);
                } else {
                    pushBits(bitrev(0xC0u + (sym - 280u), 8), 8);
                }
            };

            static constexpr std::array<uint16_t, 29> kLenBase = {
                3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
            static constexpr std::array<uint8_t, 29> kLenExtra = {
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};

            pushBits(1u, 1); // BFINAL=1
            pushBits(1u, 2); // BTYPE=01 (fixed Huffman)

            if (count > 0u) {
                pushHuff(0u);
                size_t rem = count - 1u;
                while (rem >= 3u) {
                    const size_t run = std::min<size_t>(258u, rem);
                    size_t idx = 0;
                    while (idx + 1u < kLenBase.size() && kLenBase[idx + 1u] <= run) {
                        ++idx;
                    }
                    pushHuff(257u + static_cast<uint32_t>(idx));
                    if (kLenExtra[idx] > 0u) {
                        pushBits(static_cast<uint32_t>(run - kLenBase[idx]), kLenExtra[idx]);
                    }
                    pushBits(0u, 5); // distance 1 (code 0, 0 extra bits)
                    rem -= run;
                }
                while (rem-- > 0u) {
                    pushHuff(0u);
                }
            }
            pushHuff(256u); // EOB
            if (bitcount > 0) {
                out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            }

            // Adler-32 of `count` zero bytes: s1 = 1, s2 = count % 65521.
            const uint32_t s1 = 1u;
            const uint32_t s2 = static_cast<uint32_t>(count % 65521u);
            appendU32Be(out, (s2 << 16) | s1);
            return out;
        };

        // Regression test for P2-04: 5709x2204 RGBA8 has expanded=50,332,748 B and
        // RGBA=50,330,544 B (sum = 100,663,292 B, 4 bytes under 96 MiB = 100,663,296 B).
        // Adding a 256-entry PLTE (768 B) pushes simultaneous live memory to 100,664,060 B
        // (> 96 MiB), which MUST be rejected cleanly under default limits.
        constexpr uint32_t kW = 5709u;
        constexpr uint32_t kH = 2204u;
        const size_t expected_expanded = static_cast<size_t>(kH) * (static_cast<size_t>(kW) * 4u + 1u);
        const auto compressed = zlibZeros(expected_expanded);

        std::vector<uint8_t> plte_body(256u * 3u, 0x42u);
        std::vector<uint8_t> with_plte = pngSignature();
        appendBytes(with_plte, makePngChunk("IHDR", makeIhdrBody(kW, kH, 8, 6)));
        appendBytes(with_plte, makePngChunk("PLTE", plte_body));
        appendBytes(with_plte, makePngChunk("IDAT", compressed));
        appendBytes(with_plte, makePngChunk("IEND", {}));

        RgbaImage decoded{};
        std::string err;
        EXPECT_FALSE(decodePngToRgba(with_plte.data(), with_plte.size(), decoded, &err));
        EXPECT_TRUE(decoded.rgba.empty());

        // Without the 768-byte PLTE, simultaneous live memory is 100,663,292 B <= 96 MiB -> succeeds.
        std::vector<uint8_t> without_plte = pngSignature();
        appendBytes(without_plte, makePngChunk("IHDR", makeIhdrBody(kW, kH, 8, 6)));
        appendBytes(without_plte, makePngChunk("IDAT", compressed));
        appendBytes(without_plte, makePngChunk("IEND", {}));
        EXPECT_TRUE(decodePngToRgba(without_plte.data(), without_plte.size(), decoded, &err)) << err;
        EXPECT_EQ(decoded.width, kW);
        EXPECT_EQ(decoded.height, kH);
        std::vector<uint8_t>().swap(decoded.rgba);

        // Downscale intermediate budget: 64x64 RGBA decoded (16384 B) + 32x32 scaled (4096 B)
        // exceeds max_live_bytes=34000? Check specifically when decoded+scaled > limit while
        // decode alone fits (e.g. 64x64 grayscale expanded=4160 B + decoded=16384 B = 20544 B,
        // scaled 64x64->48x48 = 9216 B -> decoded+scaled = 25600 B > 22000 B!).
        const auto gray64 = makeMinimalGrayPng(64, 64, 128);
        const PngAllocLimits tight_downscale{22000u, 22000u};
        ASSERT_TRUE(decodePngToRgba(gray64.data(), gray64.size(), decoded, &err, tight_downscale)) << err;
        std::vector<uint8_t>().swap(decoded.rgba);

        std::vector<uint8_t> norm_out;
        EXPECT_FALSE(normalizePngThumbnail(gray64.data(), gray64.size(), 48u, norm_out, &err, tight_downscale));
        EXPECT_TRUE(norm_out.empty());
    }

    TEST(LinuxPngCodecTest, ConcurrentThreadsUseIndependentContexts) {
        const auto png = makeSolidRgbaPng(48, 32, 90, 140, 210, 255);
        std::vector<std::thread> threads;
        std::array<bool, 4> results{};
        for (size_t t = 0; t < results.size(); ++t) {
            threads.emplace_back([&, t]() {
                bool ok = true;
                for (int i = 0; i < 8; ++i) {
                    std::vector<uint8_t> out;
                    if (!normalizePngThumbnail(png.data(), png.size(), 24u, out)) {
                        ok = false;
                        break;
                    }
                    RgbaImage check{};
                    if (!decodePngToRgba(out.data(), out.size(), check) ||
                        check.width != 24u || check.height != 16u ||
                        check.rgba[0] != 90u || check.rgba[1] != 140u || check.rgba[2] != 210u) {
                        ok = false;
                        break;
                    }
                }
                results[t] = ok;
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        for (const bool ok : results) {
            EXPECT_TRUE(ok);
        }
    }
#endif

} // namespace
