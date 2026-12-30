/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/color_profile.hpp"
#include "core/image_codecs.hpp"

#include <gtest/gtest.h>
#include <png.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

    using lfs::core::color_profile::ColorTransform;
    using lfs::core::color_profile::extractWebpIccChunk;

    void writeBe16(std::vector<uint8_t>& buf, size_t off, uint16_t v) {
        buf[off + 0] = static_cast<uint8_t>((v >> 8) & 0xFF);
        buf[off + 1] = static_cast<uint8_t>(v & 0xFF);
    }

    void writeBe32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0] = static_cast<uint8_t>((v >> 24) & 0xFF);
        buf[off + 1] = static_cast<uint8_t>((v >> 16) & 0xFF);
        buf[off + 2] = static_cast<uint8_t>((v >> 8) & 0xFF);
        buf[off + 3] = static_cast<uint8_t>(v & 0xFF);
    }

    void writeS15Fixed16(std::vector<uint8_t>& buf, size_t off, double v) {
        const auto q = static_cast<int32_t>(std::lround(v * 65536.0));
        writeBe32(buf, off, static_cast<uint32_t>(q));
    }

    std::vector<uint8_t> makeXyzTag(double x, double y, double z) {
        std::vector<uint8_t> tag(20, 0);
        std::memcpy(tag.data(), "XYZ ", 4);
        writeS15Fixed16(tag, 8, x);
        writeS15Fixed16(tag, 12, y);
        writeS15Fixed16(tag, 16, z);
        return tag;
    }

    std::vector<uint8_t> makeParaType3Tag(double g, double a, double b, double c, double d) {
        std::vector<uint8_t> tag(32, 0);
        std::memcpy(tag.data(), "para", 4);
        writeBe16(tag, 8, 3); // function type 3
        writeS15Fixed16(tag, 12, g);
        writeS15Fixed16(tag, 16, a);
        writeS15Fixed16(tag, 20, b);
        writeS15Fixed16(tag, 24, c);
        writeS15Fixed16(tag, 28, d);
        return tag;
    }

    // Build a minimal valid ICC v2 matrix+TRC RGB profile.
    std::vector<uint8_t> buildMinimalIccProfile(
        const std::array<double, 3>& r_xyz,
        const std::array<double, 3>& g_xyz,
        const std::array<double, 3>& b_xyz,
        const std::vector<uint8_t>& trc_tag) {
        struct TagEntry {
            const char* sig;
            std::vector<uint8_t> data;
        };
        const std::vector<TagEntry> tags = {
            {"rXYZ", makeXyzTag(r_xyz[0], r_xyz[1], r_xyz[2])},
            {"gXYZ", makeXyzTag(g_xyz[0], g_xyz[1], g_xyz[2])},
            {"bXYZ", makeXyzTag(b_xyz[0], b_xyz[1], b_xyz[2])},
            {"rTRC", trc_tag},
            {"gTRC", trc_tag},
            {"bTRC", trc_tag},
        };
        const size_t header_end = 128 + 4 + tags.size() * 12;
        size_t total_size = header_end;
        for (const auto& t : tags)
            total_size += (t.data.size() + 3) & ~size_t(3);

        std::vector<uint8_t> icc(total_size, 0);
        writeBe32(icc, 0, static_cast<uint32_t>(total_size));
        writeBe32(icc, 8, 0x02400000u); // ICC v2.4
        std::memcpy(icc.data() + 12, "mntr", 4);
        std::memcpy(icc.data() + 16, "RGB ", 4);
        std::memcpy(icc.data() + 20, "XYZ ", 4);
        std::memcpy(icc.data() + 36, "acsp", 4);
        writeBe32(icc, 128, static_cast<uint32_t>(tags.size()));

        size_t offset = header_end;
        for (size_t i = 0; i < tags.size(); ++i) {
            const size_t rec = 132 + i * 12;
            std::memcpy(icc.data() + rec, tags[i].sig, 4);
            writeBe32(icc, rec + 4, static_cast<uint32_t>(offset));
            writeBe32(icc, rec + 8, static_cast<uint32_t>(tags[i].data.size()));
            std::memcpy(icc.data() + offset, tags[i].data.data(), tags[i].data.size());
            offset += (tags[i].data.size() + 3) & ~size_t(3);
        }
        return icc;
    }

    std::vector<uint8_t> buildProPhotoIcc() {
        // ISO 22028-2 / ICC D50 PCS ProPhoto RGB matrix columns + ROMM RGB TRC.
        return buildMinimalIccProfile(
            {0.7976749, 0.2880402, 0.0000000},
            {0.1351917, 0.7118741, 0.0000000},
            {0.0313534, 0.0000857, 0.8252100},
            makeParaType3Tag(1.8, 1.0, 0.0, 1.0 / 16.0, 16.0 / 512.0));
    }

    std::vector<uint8_t> buildSrgbIcc() {
        // Standard ICC D50-adapted sRGB matrix columns + sRGB TRC.
        return buildMinimalIccProfile(
            {0.4360657, 0.2224884, 0.0139160},
            {0.3851471, 0.7168732, 0.0970764},
            {0.1430664, 0.0606079, 0.7140961},
            makeParaType3Tag(2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045));
    }

    bool writePngWithIcc(const std::filesystem::path& path,
                         const std::vector<uint8_t>& rgb_pixels,
                         int width,
                         int height,
                         const std::vector<uint8_t>& icc) {
        FILE* fp = std::fopen(path.string().c_str(), "wb");
        if (!fp)
            return false;
        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        if (!png) {
            std::fclose(fp);
            return false;
        }
        png_infop info = png_create_info_struct(png);
        if (!info || setjmp(png_jmpbuf(png))) {
            png_destroy_write_struct(&png, &info);
            std::fclose(fp);
            return false;
        }
        png_init_io(png, fp);
        png_set_IHDR(png, info, static_cast<png_uint_32>(width), static_cast<png_uint_32>(height),
                     8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_BASE, PNG_FILTER_TYPE_BASE);
        if (!icc.empty()) {
            png_set_iCCP(png, info, "ProPhoto RGB", PNG_COMPRESSION_TYPE_BASE,
                         icc.data(), static_cast<png_uint_32>(icc.size()));
        }
        png_write_info(png, info);
        std::vector<png_bytep> rows(static_cast<size_t>(height));
        for (int y = 0; y < height; ++y)
            rows[static_cast<size_t>(y)] = const_cast<png_bytep>(rgb_pixels.data() + static_cast<size_t>(y) * width * 3);
        png_write_image(png, rows.data());
        png_write_end(png, nullptr);
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return true;
    }

} // namespace

TEST(ColorProfileTest, ProPhotoToSrgbPreservesNeutralsAndWidensGamutCorrectly) {
    const auto xform = ColorTransform::proPhotoToSrgb();

    // Neutral gray must stay neutral and brighten because ROMM gamma (1.8) -> sRGB (~2.2) OETF.
    std::array<uint8_t, 3> gray{128, 128, 128};
    xform.convertU8(gray.data(), 1, 3);
    EXPECT_NEAR(gray[0], gray[1], 1);
    EXPECT_NEAR(gray[1], gray[2], 1);
    EXPECT_GT(gray[0], 140);
    EXPECT_LT(gray[0], 165);

    // Pure white and black remain exact.
    std::array<uint8_t, 8> bw_rgba{0, 0, 0, 77, 255, 255, 255, 199};
    xform.convertU8(bw_rgba.data(), 2, 4);
    EXPECT_EQ(bw_rgba[0], 0);
    EXPECT_EQ(bw_rgba[1], 0);
    EXPECT_EQ(bw_rgba[2], 0);
    EXPECT_EQ(bw_rgba[3], 77);
    EXPECT_EQ(bw_rgba[4], 255);
    EXPECT_EQ(bw_rgba[5], 255);
    EXPECT_EQ(bw_rgba[6], 255);
    EXPECT_EQ(bw_rgba[7], 199);

    // Saturated ProPhoto red has much higher chromaticity than sRGB red, so converting a mid-red
    // shifts red strongly upward relative to sRGB identity.
    std::array<uint8_t, 3> pro_red{180, 60, 60};
    xform.convertU8(pro_red.data(), 1, 3);
    EXPECT_GT(pro_red[0], 215);
    EXPECT_LT(pro_red[1], 60);
}

TEST(ColorProfileTest, SyntheticProPhotoIccMatchesExactAndSrgbIccIsNoOp) {
    const auto pro_icc = buildProPhotoIcc();
    const auto parsed = ColorTransform::fromIccProfile(pro_icc);
    ASSERT_TRUE(parsed.has_value());

    const auto exact = ColorTransform::proPhotoToSrgb();
    for (size_t i = 0; i < 9; ++i) {
        EXPECT_NEAR(parsed->matrixToLinearSrgb()[i], exact.matrixToLinearSrgb()[i], 2e-3f) << "idx=" << i;
    }

    // sRGB profile should be detected as identity / no-op.
    const auto srgb_icc = buildSrgbIcc();
    EXPECT_FALSE(ColorTransform::fromIccProfile(srgb_icc).has_value());

    // Malformed / truncated buffers must cleanly return nullopt.
    const std::array<uint8_t, 16> junk{};
    EXPECT_FALSE(ColorTransform::fromIccProfile(junk).has_value());
    EXPECT_FALSE(ColorTransform::fromIccProfile({}).has_value());
}

TEST(ColorProfileTest, Aces2065PrimariesWithNegativeBlueYConvertToSrgb) {
    const auto xform = ColorTransform::fromChromaticities(
        0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767, 1.0, true);
    ASSERT_TRUE(xform.has_value());
    // Columns of the OpenColorIO AP0 to linear sRGB matrix, then white.
    std::array<float, 12> pixels{1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1};
    xform->convertFloat(pixels.data(), 4, 3);
    constexpr std::array<float, 12> expected{2.52169f, -0.27648f, -0.01538f, -1.13413f, 1.37272f, -0.15298f,
                                             -0.38756f, -0.09624f, 1.16835f, 1.0f, 1.0f, 1.0f};
    for (std::size_t i = 0; i < pixels.size(); ++i)
        EXPECT_NEAR(pixels[i], expected[i], 0.001f) << i;
}

TEST(ColorProfileTest, ChromaticitiesLinearExrPreservesHdrValues) {
    // ProPhoto RGB primaries (D50) in linear float (EXR-style).
    const auto xform = ColorTransform::fromChromaticities(
        0.7347, 0.2653,
        0.1596, 0.8404,
        0.0366, 0.0001,
        0.3457, 0.3585,
        1.0, /*source_is_linear=*/true);
    ASSERT_TRUE(xform.has_value());

    std::array<float, 3> hdr_white{4.0f, 4.0f, 4.0f};
    xform->convertFloat(hdr_white.data(), 1, 3);
    EXPECT_NEAR(hdr_white[0], 4.0f, 2e-2f);
    EXPECT_NEAR(hdr_white[1], 4.0f, 2e-2f);
    EXPECT_NEAR(hdr_white[2], 4.0f, 2e-2f);

    // Rec.709 / sRGB primaries -> no-op nullopt.
    EXPECT_FALSE(ColorTransform::fromChromaticities(
                     0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290, 2.2, true)
                     .has_value());
}

TEST(ColorProfileTest, PngWithProPhotoIccConvertsOnDecode) {
    const auto dir = std::filesystem::temp_directory_path() / "lfs_color_profile_test";
    std::filesystem::create_directories(dir);
    const auto pro_path = dir / "prophoto.png";
    const auto plain_path = dir / "plain.png";

    const std::vector<uint8_t> pixels = {128, 128, 128, 180, 60, 60, 40, 180, 40, 255, 255, 255};
    ASSERT_TRUE(writePngWithIcc(pro_path, pixels, 2, 2, buildProPhotoIcc()));
    ASSERT_TRUE(writePngWithIcc(plain_path, pixels, 2, 2, {}));

    lfs::core::image_codecs::Image pro_img;
    lfs::core::image_codecs::Image plain_img;
    std::string err;
    ASSERT_TRUE(lfs::core::image_codecs::decode(pro_path, pro_img, err)) << err;
    ASSERT_TRUE(lfs::core::image_codecs::decode(plain_path, plain_img, err)) << err;
    ASSERT_EQ(pro_img.width, 2);
    ASSERT_EQ(pro_img.height, 2);
    ASSERT_EQ(pro_img.channels, 3);

    // Plain PNG remains unchanged at pixel 0 (128,128,128); ProPhoto PNG converts to brighter sRGB gray (~150).
    EXPECT_EQ(plain_img.data[0], 128);
    EXPECT_GT(pro_img.data[0], 140);
    EXPECT_LT(pro_img.data[0], 165);
    EXPECT_NEAR(pro_img.data[0], pro_img.data[1], 1);
    EXPECT_NEAR(pro_img.data[1], pro_img.data[2], 1);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST(ColorProfileTest, WebpIccChunkScannerIsBoundedAndAccurate) {
    const std::vector<uint8_t> fake_icc = {'I', 'C', 'C', '_', 'P', 'R', 'O'};
    // RIFF <size> WEBP VP8X(10 bytes) ICCP(<len>, payload + pad)
    std::vector<uint8_t> webp;
    const auto push4 = [&](const char* s) { webp.insert(webp.end(), s, s + 4); };
    const auto push32 = [&](uint32_t v) {
        webp.push_back(static_cast<uint8_t>(v & 0xFF));
        webp.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        webp.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        webp.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    };
    push4("RIFF");
    push32(0);
    push4("WEBP");
    push4("VP8X");
    push32(10);
    webp.resize(webp.size() + 10, 0);
    push4("ICCP");
    push32(static_cast<uint32_t>(fake_icc.size()));
    webp.insert(webp.end(), fake_icc.begin(), fake_icc.end());
    webp.push_back(0); // RIFF even-byte padding
    const uint32_t riff_size = static_cast<uint32_t>(webp.size() - 8);
    std::memcpy(webp.data() + 4, &riff_size, 4);

    const auto extracted = extractWebpIccChunk(webp);
    ASSERT_EQ(extracted.size(), fake_icc.size());
    EXPECT_EQ(std::memcmp(extracted.data(), fake_icc.data(), fake_icc.size()), 0);

    // Truncated buffer returns empty span without OOB access.
    EXPECT_TRUE(extractWebpIccChunk(std::span<const uint8_t>(webp.data(), webp.size() - 4)).empty());
}

TEST(ColorProfileTest, RejectsOversizedImageDimensionsBeforeAllocation) {
    // Craft a PNG header claiming 100000 x 100000 (exceeds 65536 dimension cap and 1 GiB cap).
    std::vector<uint8_t> bad_png = {
        0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n',
        0x00, 0x00, 0x00, 0x0D, 'I', 'H', 'D', 'R',
        0x00, 0x01, 0x86, 0xA0, // width = 100000
        0x00, 0x01, 0x86, 0xA0, // height = 100000
        8, 2, 0, 0, 0,
        0, 0, 0, 0};
    lfs::core::image_codecs::Image img;
    std::string err;
    EXPECT_FALSE(lfs::core::image_codecs::decode_memory(bad_png.data(), bad_png.size(), img, err));
}

TEST(ColorProfileTest, ConvertFloatSanitizesNonFiniteSamplesWithSampledTrc) {
    // Build a sampled 'curv' TRC ICC profile so CurveTable LUT indexing is exercised directly.
    std::vector<uint8_t> curv(12 + 4 * 2, 0);
    std::memcpy(curv.data(), "curv", 4);
    writeBe32(curv, 8, 4);
    writeBe16(curv, 12, 0);
    writeBe16(curv, 14, 16384);
    writeBe16(curv, 16, 40000);
    writeBe16(curv, 18, 65535);
    const auto icc = buildMinimalIccProfile(
        {0.7976749, 0.2880402, 0.0000000},
        {0.1351917, 0.7118741, 0.0000000},
        {0.0313534, 0.0000857, 0.8252100},
        curv);
    const auto xform = ColorTransform::fromIccProfile(icc);
    ASSERT_TRUE(xform.has_value());

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    std::array<float, 12> pixels = {
        nan_v, inf_v, -inf_v, 0.5f,
        -10.0f, 10.0f, nan_v, 0.25f,
        0.5f, 0.5f, 0.5f, 1.0f};
    xform->convertFloat(pixels.data(), 3, 4);
    for (size_t i = 0; i < pixels.size(); ++i) {
        EXPECT_TRUE(std::isfinite(pixels[i])) << "pixel idx=" << i;
    }
    EXPECT_FLOAT_EQ(pixels[3], 0.5f);
    EXPECT_FLOAT_EQ(pixels[7], 0.25f);
    EXPECT_FLOAT_EQ(pixels[11], 1.0f);
}

TEST(ColorProfileTest, JpegDuplicateAndExcessiveApp2MarkersAreBounded) {
    // Encode a valid 2x2 JPEG in memory and inject duplicate ICC_PROFILE APP2 segments before SOF.
    const std::vector<uint8_t> pixels(12, 128);
    std::vector<uint8_t> jpg;
    std::string err;
    const auto enc = lfs::core::image_codecs::encode_jpeg_memory(
        pixels, 2, 2, 3, 2 * 3, jpg, {.quality = 90});
    ASSERT_TRUE(enc) << enc.error().user_message();
    ASSERT_GE(jpg.size(), 4u);
    ASSERT_EQ(jpg[0], 0xFF);
    ASSERT_EQ(jpg[1], 0xD8);

    const auto icc = buildProPhotoIcc();
    std::vector<uint8_t> app2;
    const uint16_t payload_len = static_cast<uint16_t>(2 + 14 + icc.size());
    app2.push_back(0xFF);
    app2.push_back(0xE2);
    app2.push_back(static_cast<uint8_t>((payload_len >> 8) & 0xFF));
    app2.push_back(static_cast<uint8_t>(payload_len & 0xFF));
    const char sig[12] = {'I', 'C', 'C', '_', 'P', 'R', 'O', 'F', 'I', 'L', 'E', '\0'};
    app2.insert(app2.end(), sig, sig + 12);
    app2.push_back(1); // seq = 1
    app2.push_back(1); // total = 1
    app2.insert(app2.end(), icc.begin(), icc.end());

    // Inject two identical seq=1 APP2 markers -> ICC must be discarded cleanly, image still decodes without profile.
    std::vector<uint8_t> dup_jpg;
    dup_jpg.insert(dup_jpg.end(), jpg.begin(), jpg.begin() + 2);
    dup_jpg.insert(dup_jpg.end(), app2.begin(), app2.end());
    dup_jpg.insert(dup_jpg.end(), app2.begin(), app2.end());
    dup_jpg.insert(dup_jpg.end(), jpg.begin() + 2, jpg.end());

    lfs::core::image_codecs::Image decoded;
    ASSERT_TRUE(lfs::core::image_codecs::decode_memory(dup_jpg.data(), dup_jpg.size(), decoded, err)) << err;
    // Duplicate ICC chunks are rejected rather than applied, so neutral gray stays ~128 (not ProPhoto-brightened >140).
    EXPECT_LT(decoded.data[0], 135);

    // Malformed truncated JPEG carrying an APP2 ICC marker triggers libjpeg longjmp and must
    // return false cleanly without bypassing non-trivial destructors or crashing.
    std::vector<uint8_t> malformed_jpg(dup_jpg.begin(), dup_jpg.begin() + std::min<size_t>(dup_jpg.size(), app2.size() + 16));
    lfs::core::image_codecs::Image malformed_img;
    std::string malformed_err;
    EXPECT_FALSE(lfs::core::image_codecs::decode_memory(
        malformed_jpg.data(), malformed_jpg.size(), malformed_img, malformed_err));
}
