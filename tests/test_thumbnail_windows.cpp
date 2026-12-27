/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/crc.hpp"
#include "core/limits.hpp"
#include "core/ply_thumbnail.hpp"
#include "core/png_validator.hpp"
#include "core/stream.hpp"
#include "windows/clsid.hpp"
#include "windows/dib_convert.hpp"
#include "windows/wic_decoder.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "windows/istream_reader.hpp"

#include <objbase.h>
#include <propsys.h>
#include <thumbcache.h>
#include <windows.h>

#include <atomic>
#endif

namespace {

    using namespace lfs::thumbnail;

    TEST(ThumbnailWindowsPortable, ClsidConstantsAndFormatting) {
        EXPECT_EQ(formatGuidBraced(kLichtThumbnailClsidParts),
                  "{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}");
        EXPECT_EQ(formatGuidBraced(kLichtThumbnailClsidParts),
                  std::string(kLichtThumbnailClsidAscii));
        EXPECT_EQ(formatGuidBracedWide(kLichtThumbnailClsidParts),
                  std::wstring(kLichtThumbnailClsidStr));

        EXPECT_EQ(formatGuidBraced(kPlyThumbnailClsidParts),
                  "{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}");
        EXPECT_EQ(formatGuidBraced(kPlyThumbnailClsidParts),
                  std::string(kPlyThumbnailClsidAscii));
        EXPECT_EQ(formatGuidBracedWide(kPlyThumbnailClsidParts),
                  std::wstring(kPlyThumbnailClsidStr));
        EXPECT_NE(kPlyThumbnailClsidParts, kLichtThumbnailClsidParts);

        EXPECT_EQ(formatGuidBraced(kThumbnailProviderShellExIidParts),
                  "{E357FCCD-A995-4576-B01F-234630154E96}");
        EXPECT_EQ(formatGuidBraced(kThumbnailProviderShellExIidParts),
                  std::string(kThumbnailProviderShellExIidAscii));
        EXPECT_EQ(formatGuidBracedWide(kThumbnailProviderShellExIidParts),
                  std::wstring(kThumbnailProviderShellExIidStr));

        EXPECT_EQ(std::wstring(kThumbnailProviderDllName), L"LichtFeldThumbnail.dll");
        EXPECT_EQ(std::wstring(kThumbnailProviderThreadingModel), L"Apartment");
    }

    TEST(ThumbnailWindowsPortable, GuidParsingValidAndInvalid) {
        GuidParts parsed{};
        ASSERT_TRUE(parseGuidBraced("{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}", parsed));
        EXPECT_EQ(parsed, kLichtThumbnailClsidParts);

        GuidParts lower{};
        ASSERT_TRUE(parseGuidBraced("{a7b4f2e1-6c89-4d3a-9b12-4e8f5a1c3d70}", lower));
        EXPECT_EQ(lower, kLichtThumbnailClsidParts);

        GuidParts shell_iid{};
        ASSERT_TRUE(parseGuidBraced("{E357FCCD-A995-4576-B01F-234630154E96}", shell_iid));
        EXPECT_EQ(shell_iid, kThumbnailProviderShellExIidParts);

        GuidParts ply_clsid{};
        ASSERT_TRUE(parseGuidBraced("{B8C5E3F2-7D9A-4E4B-8C23-5F9A6B2D4E81}", ply_clsid));
        EXPECT_EQ(ply_clsid, kPlyThumbnailClsidParts);

        GuidParts ply_lower{};
        ASSERT_TRUE(parseGuidBraced("{b8c5e3f2-7d9a-4e4b-8c23-5f9a6b2d4e81}", ply_lower));
        EXPECT_EQ(ply_lower, kPlyThumbnailClsidParts);

        GuidParts bad{};
        EXPECT_FALSE(parseGuidBraced("", bad));
        EXPECT_FALSE(parseGuidBraced("A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70", bad));
        EXPECT_FALSE(parseGuidBraced("{A7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D7}", bad));
        EXPECT_FALSE(parseGuidBraced("{A7B4F2E1_6C89-4D3A-9B12-4E8F5A1C3D70}", bad));
        EXPECT_FALSE(parseGuidBraced("{G7B4F2E1-6C89-4D3A-9B12-4E8F5A1C3D70}", bad));
    }

    TEST(ThumbnailWindowsPortable, DibLayoutCheckedArithmetic) {
        DibLayout layout{};
        ASSERT_TRUE(computeDib32Layout(1, 1, layout));
        EXPECT_EQ(layout.width, 1u);
        EXPECT_EQ(layout.height, 1u);
        EXPECT_EQ(layout.stride_bytes, 4u);
        EXPECT_EQ(layout.total_bytes, 4u);

        ASSERT_TRUE(computeDib32Layout(256, 128, layout));
        EXPECT_EQ(layout.stride_bytes, 1024u);
        EXPECT_EQ(layout.total_bytes, 131072u);

        ASSERT_TRUE(computeDib32Layout(kMaxOutputSide, kMaxOutputSide, layout));
        EXPECT_EQ(layout.stride_bytes, kMaxOutputSide * 4u);
        EXPECT_EQ(layout.total_bytes, kMaxOutputSide * kMaxOutputSide * 4u);

        EXPECT_FALSE(computeDib32Layout(0, 16, layout));
        EXPECT_FALSE(computeDib32Layout(16, 0, layout));
        EXPECT_FALSE(computeDib32Layout(0, 0, layout));
        EXPECT_FALSE(computeDib32Layout(kMaxOutputSide + 1, 16, layout));
        EXPECT_FALSE(computeDib32Layout(16, kMaxOutputSide + 1, layout));
        EXPECT_FALSE(computeDib32Layout(16, 16, layout, 0));

        // Checked arithmetic rejects signed LONG and 32-bit byte-count overflows.
        constexpr uint32_t kUnbounded = std::numeric_limits<uint32_t>::max();
        EXPECT_FALSE(computeDib32Layout(0x40000000u, 1, layout, kUnbounded));
        EXPECT_FALSE(computeDib32Layout(0x20000000u, 4, layout, kUnbounded));
        EXPECT_FALSE(computeDib32Layout(65536u, 65536u, layout, kUnbounded));
        EXPECT_FALSE(computeDib32Layout(1, 0x80000000u, layout, kUnbounded));
    }

    TEST(ThumbnailWindowsPortable, PackRgbaToPbgraPreventsAlphaHalos) {
        // 2x2 straight RGBA:
        // (0,0) opaque red       (255,   0,   0, 255)
        // (1,0) opaque blue      (  0,   0, 255, 255)
        // (0,1) transparent cyan (  0, 255, 255,   0) -> must zero RGB (no alpha halo)
        // (1,1) half-alpha warm  (255, 128,  64, 128)
        const std::array<uint8_t, 16> src_rgba = {
            255,
            0,
            0,
            255,
            0,
            0,
            255,
            255,
            0,
            255,
            255,
            0,
            255,
            128,
            64,
            128,
        };
        std::array<uint8_t, 16> dst_pbgra{};

        ASSERT_TRUE(packRgbaToPbgra(src_rgba.data(), src_rgba.size(), 2, 2,
                                    dst_pbgra.data(), dst_pbgra.size()));
        EXPECT_TRUE(validatePbgraPremultiplied(dst_pbgra.data(), dst_pbgra.size()));

        // Pixel (0,0): BGRA = (0, 0, 255, 255)
        EXPECT_EQ(dst_pbgra[0], 0u);
        EXPECT_EQ(dst_pbgra[1], 0u);
        EXPECT_EQ(dst_pbgra[2], 255u);
        EXPECT_EQ(dst_pbgra[3], 255u);

        // Pixel (1,0): BGRA = (255, 0, 0, 255)
        EXPECT_EQ(dst_pbgra[4], 255u);
        EXPECT_EQ(dst_pbgra[5], 0u);
        EXPECT_EQ(dst_pbgra[6], 0u);
        EXPECT_EQ(dst_pbgra[7], 255u);

        // Pixel (0,1): BGRA = (0, 0, 0, 0)
        EXPECT_EQ(dst_pbgra[8], 0u);
        EXPECT_EQ(dst_pbgra[9], 0u);
        EXPECT_EQ(dst_pbgra[10], 0u);
        EXPECT_EQ(dst_pbgra[11], 0u);

        // Pixel (1,1): B=32, G=64, R=128, A=128
        EXPECT_EQ(dst_pbgra[12], premultiplyChannel(64, 128));
        EXPECT_EQ(dst_pbgra[13], premultiplyChannel(128, 128));
        EXPECT_EQ(dst_pbgra[14], premultiplyChannel(255, 128));
        EXPECT_EQ(dst_pbgra[15], 128u);
        EXPECT_EQ(dst_pbgra[12], 32u);
        EXPECT_EQ(dst_pbgra[13], 64u);
        EXPECT_EQ(dst_pbgra[14], 128u);

        // Non-premultiplied pixel (channel > alpha) is caught.
        const std::array<uint8_t, 4> invalid_pbgra = {0, 0, 200, 100};
        EXPECT_FALSE(validatePbgraPremultiplied(invalid_pbgra.data(), invalid_pbgra.size()));
        EXPECT_FALSE(validatePbgraPremultiplied(invalid_pbgra.data(), 3));
        EXPECT_FALSE(validatePbgraPremultiplied(nullptr, 4));

        // Reject undersized buffers and null pointers.
        EXPECT_FALSE(packRgbaToPbgra(nullptr, 16, 2, 2, dst_pbgra.data(), dst_pbgra.size()));
        EXPECT_FALSE(packRgbaToPbgra(src_rgba.data(), 16, 2, 2, nullptr, 16));
        EXPECT_FALSE(packRgbaToPbgra(src_rgba.data(), 12, 2, 2, dst_pbgra.data(), 16));
        EXPECT_FALSE(packRgbaToPbgra(src_rgba.data(), 16, 2, 2, dst_pbgra.data(), 12));
    }

    TEST(ThumbnailWindowsPortable, CopyPbgraRowsWithStridesAndValidation) {
        // 2x2 image, src_stride = 12 (4 bytes padding per row), dst_stride = 16.
        std::vector<uint8_t> src(24, 0xCC);
        std::vector<uint8_t> dst(32, 0xEE);

        // Row 0 pixels (8 bytes)
        const std::array<uint8_t, 8> row0 = {1, 2, 3, 255, 4, 5, 6, 255};
        // Row 1 pixels (8 bytes)
        const std::array<uint8_t, 8> row1 = {10, 20, 30, 255, 40, 50, 60, 255};
        std::memcpy(src.data(), row0.data(), row0.size());
        std::memcpy(src.data() + 12, row1.data(), row1.size());

        ASSERT_TRUE(copyPbgraRows(src.data(), 12, 2, 2, dst.data(), 16));
        EXPECT_EQ(std::memcmp(dst.data(), row0.data(), row0.size()), 0);
        EXPECT_EQ(std::memcmp(dst.data() + 16, row1.data(), row1.size()), 0);
        // Padding bytes in dst remain untouched.
        EXPECT_EQ(dst[8], 0xEEu);
        EXPECT_EQ(dst[24], 0xEEu);

        EXPECT_FALSE(copyPbgraRows(src.data(), 4, 2, 2, dst.data(), 16));
        EXPECT_FALSE(copyPbgraRows(src.data(), 12, 2, 2, dst.data(), 4));
        EXPECT_FALSE(copyPbgraRows(nullptr, 12, 2, 2, dst.data(), 16));
        EXPECT_FALSE(copyPbgraRows(src.data(), 12, 2, 2, nullptr, 16));
    }

    TEST(ThumbnailWindowsPortable, WicWorkingSetBudgetChecks) {
        PngInfo ok_info{};
        ok_info.width = 3840;
        ok_info.height = 2160;
        ok_info.bit_depth = 8;
        ok_info.color_type = 6;
        EXPECT_TRUE(checkWicWorkingSetBudget(ok_info, 1024 * 1024, 512, 288));

        // 32M pixels at 16-bit RGBA (8 B/px = 256 MiB) exceeds the 160 MiB WIC budget.
        PngInfo huge_16bit{};
        huge_16bit.width = 8000;
        huge_16bit.height = 4000;
        huge_16bit.bit_depth = 16;
        huge_16bit.color_type = 6;
        EXPECT_FALSE(checkWicWorkingSetBudget(huge_16bit, 1024, 512, 256));

        // Exceeds kMaxPngSourcePixels.
        PngInfo too_many_pixels{};
        too_many_pixels.width = 6000;
        too_many_pixels.height = 6000;
        too_many_pixels.bit_depth = 8;
        too_many_pixels.color_type = 6;
        EXPECT_FALSE(checkWicWorkingSetBudget(too_many_pixels, 1024, 512, 512));

        // Invalid dimensions / color type / output size.
        PngInfo bad_color = ok_info;
        bad_color.color_type = 5;
        EXPECT_FALSE(checkWicWorkingSetBudget(bad_color, 1024, 512, 288));
        EXPECT_FALSE(checkWicWorkingSetBudget(ok_info, 0, 512, 288));
        EXPECT_FALSE(checkWicWorkingSetBudget(ok_info, kMaxLichtPreviewBytes + 1, 512, 288));
        EXPECT_FALSE(checkWicWorkingSetBudget(ok_info, 1024, kMaxOutputSide + 1, 288));
    }

    TEST(ThumbnailWindowsPortable, WindowsThumbnailFitSizeHonorsSmallCxAndCaps) {
        // Windows cx is a strict upper bound: cx < 16 must NOT clamp upward to 16.
        EXPECT_EQ(computeWindowsThumbnailFitSize(128, 64, 8), (std::pair<uint32_t, uint32_t>{8u, 4u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(64, 128, 8), (std::pair<uint32_t, uint32_t>{4u, 8u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(128, 64, 1), (std::pair<uint32_t, uint32_t>{1u, 1u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(1000, 2, 8), (std::pair<uint32_t, uint32_t>{8u, 1u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(2, 1000, 8), (std::pair<uint32_t, uint32_t>{1u, 8u}));

        // Never enlarges smaller images.
        EXPECT_EQ(computeWindowsThumbnailFitSize(4, 4, 256), (std::pair<uint32_t, uint32_t>{4u, 4u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(8, 4, 8), (std::pair<uint32_t, uint32_t>{8u, 4u}));

        // Caps oversized requests to kMaxOutputSide.
        EXPECT_EQ(computeWindowsThumbnailFitSize(4000, 2000, 4096),
                  (std::pair<uint32_t, uint32_t>{kMaxOutputSide, kMaxOutputSide / 2u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(2000, 4000, 4096),
                  (std::pair<uint32_t, uint32_t>{kMaxOutputSide / 2u, kMaxOutputSide}));

        // Zero inputs rejected.
        EXPECT_EQ(computeWindowsThumbnailFitSize(0, 64, 32), (std::pair<uint32_t, uint32_t>{0u, 0u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(64, 0, 32), (std::pair<uint32_t, uint32_t>{0u, 0u}));
        EXPECT_EQ(computeWindowsThumbnailFitSize(64, 64, 0), (std::pair<uint32_t, uint32_t>{0u, 0u}));
    }

    void appendLeFloat(std::vector<uint8_t>& out, const float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        out.push_back(static_cast<uint8_t>(bits & 0xFFu));
        out.push_back(static_cast<uint8_t>((bits >> 8u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((bits >> 16u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((bits >> 24u) & 0xFFu));
    }

    void appendLeU32(std::vector<uint8_t>& out, const uint32_t bits) {
        out.push_back(static_cast<uint8_t>(bits & 0xFFu));
        out.push_back(static_cast<uint8_t>((bits >> 8u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((bits >> 16u) & 0xFFu));
        out.push_back(static_cast<uint8_t>((bits >> 24u) & 0xFFu));
    }

    std::vector<uint8_t> makeStandard3DgsPly() {
        const std::string header =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex 27\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float f_dc_0\n"
            "property float f_dc_1\n"
            "property float f_dc_2\n"
            "property float opacity\n"
            "property float scale_0\n"
            "property float scale_1\n"
            "property float scale_2\n"
            "property float rot_0\n"
            "property float rot_1\n"
            "property float rot_2\n"
            "property float rot_3\n"
            "end_header\n";

        std::vector<uint8_t> out(header.begin(), header.end());
        const float log_scale = std::log(0.18f);
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = -1; iz <= 1; ++iz) {
                    appendLeFloat(out, static_cast<float>(ix) * 0.45f);
                    appendLeFloat(out, static_cast<float>(iy) * 0.45f);
                    appendLeFloat(out, static_cast<float>(iz) * 0.45f);
                    appendLeFloat(out, 1.5f); // bright red-orange SH DC
                    appendLeFloat(out, 0.25f);
                    appendLeFloat(out, -1.1f);
                    appendLeFloat(out, 4.0f); // logit opacity (~0.98)
                    appendLeFloat(out, log_scale);
                    appendLeFloat(out, log_scale);
                    appendLeFloat(out, log_scale);
                    appendLeFloat(out, 1.0f); // WXYZ identity
                    appendLeFloat(out, 0.0f);
                    appendLeFloat(out, 0.0f);
                    appendLeFloat(out, 0.0f);
                }
            }
        }
        return out;
    }

    std::vector<uint8_t> makeCompressed3DgsPly() {
        const std::string header =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element chunk 1\n"
            "property float min_x\n"
            "property float min_y\n"
            "property float min_z\n"
            "property float max_x\n"
            "property float max_y\n"
            "property float max_z\n"
            "property float min_scale_x\n"
            "property float min_scale_y\n"
            "property float min_scale_z\n"
            "property float max_scale_x\n"
            "property float max_scale_y\n"
            "property float max_scale_z\n"
            "property float min_r\n"
            "property float min_g\n"
            "property float min_b\n"
            "property float max_r\n"
            "property float max_g\n"
            "property float max_b\n"
            "element vertex 27\n"
            "property uint packed_position\n"
            "property uint packed_rotation\n"
            "property uint packed_scale\n"
            "property uint packed_color\n"
            "end_header\n";

        std::vector<uint8_t> out(header.begin(), header.end());
        const float min_scale = std::log(0.14f);
        const float max_scale = std::log(0.22f);
        const std::array<float, 18> chunk = {
            -0.5f,
            -0.5f,
            -0.5f,
            0.5f,
            0.5f,
            0.5f,
            min_scale,
            min_scale,
            min_scale,
            max_scale,
            max_scale,
            max_scale,
            0.05f,
            0.10f,
            0.15f,
            0.95f,
            0.90f,
            0.85f,
        };
        for (const float v : chunk) {
            appendLeFloat(out, v);
        }

        const uint32_t rot_identity = (0u << 30u) | (512u << 20u) | (512u << 10u) | 512u;
        const uint32_t scale_mid = (1024u << 21u) | (512u << 11u) | 1024u;
        const uint32_t color_teal = (40u << 24u) | (230u << 16u) | (210u << 8u) | 250u;
        const std::array<uint32_t, 3> px11 = {0u, 1024u, 2047u};
        const std::array<uint32_t, 3> py10 = {0u, 512u, 1023u};

        for (size_t ix = 0; ix < 3; ++ix) {
            for (size_t iy = 0; iy < 3; ++iy) {
                for (size_t iz = 0; iz < 3; ++iz) {
                    const uint32_t pos = (px11[ix] << 21u) | (py10[iy] << 11u) | px11[iz];
                    appendLeU32(out, pos);
                    appendLeU32(out, rot_identity);
                    appendLeU32(out, scale_mid);
                    appendLeU32(out, color_teal);
                }
            }
        }
        return out;
    }

    // Verify rendered PBGRA output contains actual splat foreground pixels far
    // outside the dark vertical studio gradient backdrop (#1d222b -> #11141a)
    // plus horizontal within-row variation (a background-only image fails both).
    bool hasRenderedPlyForegroundPbgra(const uint8_t* pbgra, const uint32_t width,
                                       const uint32_t height, const bool expect_red_splats) {
        if (pbgra == nullptr || width == 0 || height == 0) {
            return false;
        }
        bool has_foreground_color = false;
        bool has_horizontal_variation = false;
        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* row = pbgra + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
            for (uint32_t x = 0; x < width; ++x) {
                const uint8_t b = row[x * 4u + 0u];
                const uint8_t g = row[x * 4u + 1u];
                const uint8_t r = row[x * 4u + 2u];
                if (x > 0 && (b != row[0] || g != row[1] || r != row[2])) {
                    has_horizontal_variation = true;
                }
                if (expect_red_splats) {
                    if (r >= 100u && r > static_cast<uint32_t>(b) + 40u) {
                        has_foreground_color = true;
                    }
                } else {
                    if (g >= 90u && b >= 80u && g > static_cast<uint32_t>(r) + 30u) {
                        has_foreground_color = true;
                    }
                }
            }
        }
        return has_foreground_color && (width == 1u || has_horizontal_variation);
    }

    TEST(ThumbnailWindowsPortable, PlyRenderToPbgraDibPackingPipeline) {
        PlyRenderOptions opts{};
        opts.min_side = 1u;

        auto verify_ply_pack = [&](const std::vector<uint8_t>& ply_bytes, const uint32_t side,
                                   const bool expect_red_splats) {
            MemoryByteReader reader(ply_bytes);
            RgbaImage rendered;
            ASSERT_EQ(renderPlyThumbnail(reader, side, rendered, opts), PlyRenderStatus::Ok);
            ASSERT_EQ(rendered.width, side);
            ASSERT_EQ(rendered.height, side);

            DibLayout layout{};
            ASSERT_TRUE(computeDib32Layout(rendered.width, rendered.height, layout));
            std::vector<uint8_t> pbgra(layout.total_bytes, 0);
            ASSERT_TRUE(packRgbaToPbgra(rendered.rgba.data(), rendered.rgba.size(), rendered.width,
                                        rendered.height, pbgra.data(), pbgra.size()));
            EXPECT_TRUE(validatePbgraPremultiplied(pbgra.data(), pbgra.size()));
            EXPECT_TRUE(hasRenderedPlyForegroundPbgra(pbgra.data(), side, side, expect_red_splats));
        };

        const std::vector<uint8_t> standard_ply = makeStandard3DgsPly();
        verify_ply_pack(standard_ply, 32u, true);
        // Verify Windows small-cx (< 16) upper bound is respected without upscaling to 16.
        verify_ply_pack(standard_ply, 8u, true);

        const std::vector<uint8_t> compressed_ply = makeCompressed3DgsPly();
        verify_ply_pack(compressed_ply, 32u, false);

        // Background-only studio vertical gradient must fail the foreground check.
        std::vector<uint8_t> bg_only(32u * 32u * 4u, 0);
        for (uint32_t y = 0; y < 32u; ++y) {
            const uint8_t r = static_cast<uint8_t>(29u - (12u * y) / 31u);
            const uint8_t g = static_cast<uint8_t>(34u - (14u * y) / 31u);
            const uint8_t b = static_cast<uint8_t>(43u - (17u * y) / 31u);
            for (uint32_t x = 0; x < 32u; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 32u + x) * 4u;
                bg_only[idx + 0u] = b;
                bg_only[idx + 1u] = g;
                bg_only[idx + 2u] = r;
                bg_only[idx + 3u] = 255u;
            }
        }
        EXPECT_FALSE(hasRenderedPlyForegroundPbgra(bg_only.data(), 32u, 32u, true));
        EXPECT_FALSE(hasRenderedPlyForegroundPbgra(bg_only.data(), 32u, 32u, false));
    }

#ifdef _WIN32

    namespace {

        void appendBe32(std::vector<uint8_t>& out, const uint32_t v) {
            out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
        }

        void appendLe16(std::vector<uint8_t>& out, const uint16_t v) {
            out.push_back(static_cast<uint8_t>(v & 0xFFu));
            out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        }

        void writeLe16(uint8_t* dst, const uint16_t v) {
            dst[0] = static_cast<uint8_t>(v & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        }

        void writeLe32(uint8_t* dst, const uint32_t v) {
            dst[0] = static_cast<uint8_t>(v & 0xFFu);
            dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        }

        void writeLe64(uint8_t* dst, const uint64_t v) {
            for (unsigned i = 0; i < 8; ++i) {
                dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
            }
        }

        uint32_t adler32(const uint8_t* data, const size_t len) {
            constexpr uint32_t kMod = 65521u;
            uint32_t s1 = 1u;
            uint32_t s2 = 0u;
            for (size_t i = 0; i < len; ++i) {
                s1 = (s1 + data[i]) % kMod;
                s2 = (s2 + s1) % kMod;
            }
            return (s2 << 16u) | s1;
        }

        void appendPngChunk(std::vector<uint8_t>& png, const char type[4],
                            const std::vector<uint8_t>& body) {
            appendBe32(png, static_cast<uint32_t>(body.size()));
            const size_t type_offset = png.size();
            png.insert(png.end(), type, type + 4);
            png.insert(png.end(), body.begin(), body.end());
            const uint32_t crc = crc32_ieee(png.data() + type_offset, 4 + body.size());
            appendBe32(png, crc);
        }

        // Build a valid RFC-1950/1951 stored-block RGBA8 PNG without external zlib.
        std::vector<uint8_t> makeStoredRgbaPng(const uint32_t width, const uint32_t height,
                                               const std::vector<uint8_t>& rgba,
                                               const bool add_ancillary_text = false) {
            std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};

            std::vector<uint8_t> ihdr;
            appendBe32(ihdr, width);
            appendBe32(ihdr, height);
            ihdr.push_back(8); // bit depth
            ihdr.push_back(6); // RGBA
            ihdr.push_back(0); // compression
            ihdr.push_back(0); // filter
            ihdr.push_back(0); // interlace
            appendPngChunk(png, "IHDR", ihdr);

            if (add_ancillary_text) {
                const char tag[] = "Comment\0test-ancillary-metadata";
                std::vector<uint8_t> text_body(tag, tag + sizeof(tag) - 1);
                appendPngChunk(png, "tEXt", text_body);
            }

            const size_t row_bytes = static_cast<size_t>(width) * 4u;
            std::vector<uint8_t> raw;
            raw.reserve(static_cast<size_t>(height) * (row_bytes + 1u));
            for (uint32_t y = 0; y < height; ++y) {
                raw.push_back(0); // filter None
                const size_t row_off = static_cast<size_t>(y) * row_bytes;
                raw.insert(raw.end(), rgba.begin() + static_cast<std::ptrdiff_t>(row_off),
                           rgba.begin() + static_cast<std::ptrdiff_t>(row_off + row_bytes));
            }

            // Zlib header (CMF=0x78, FLG=0x01) + stored DEFLATE blocks (max 65535 B each).
            std::vector<uint8_t> zlib_data = {0x78, 0x01};
            size_t pos = 0;
            while (pos < raw.size()) {
                const size_t remaining = raw.size() - pos;
                const uint16_t block_len =
                    static_cast<uint16_t>(std::min<size_t>(remaining, 65535u));
                const bool is_final = (pos + block_len == raw.size());
                zlib_data.push_back(is_final ? 0x01u : 0x00u);
                appendLe16(zlib_data, block_len);
                appendLe16(zlib_data, static_cast<uint16_t>(~block_len));
                zlib_data.insert(zlib_data.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
                                 raw.begin() + static_cast<std::ptrdiff_t>(pos + block_len));
                pos += block_len;
            }
            appendBe32(zlib_data, adler32(raw.data(), raw.size()));
            appendPngChunk(png, "IDAT", zlib_data);
            appendPngChunk(png, "IEND", {});
            return png;
        }

        uint64_t align64(const uint64_t value) {
            return (value + 63ull) & ~63ull;
        }

        std::vector<uint8_t> makeLichtContainer(const std::vector<uint8_t>* head0_preview,
                                                const uint64_t head0_seq,
                                                const std::vector<uint8_t>* head1_preview = nullptr,
                                                const uint64_t head1_seq = 0) {
            constexpr size_t kSuperblockBytes = 256;
            constexpr size_t kHeadSlot0 = 4096;
            constexpr size_t kHeadSlot1 = 8192;
            constexpr size_t kHeadBytes = 4096;
            constexpr uint64_t kAppendRegionOffset = 65536;
            constexpr uint64_t kMinPreviewOffset = kAppendRegionOffset + 64;
            constexpr uint64_t kCommitRecordBytes = 256;

            std::vector<uint8_t> file(static_cast<size_t>(kMinPreviewOffset), 0);

            // Superblock: magic + major version 1 + project/file IDs + CRC32C.
            const std::array<uint8_t, 8> sb_magic = {0x89, 'L', 'F', 'S', '\r', '\n', 0x1A, '\n'};
            std::memcpy(file.data(), sb_magic.data(), sb_magic.size());
            writeLe16(file.data() + 8, 1);
            std::array<uint8_t, 32> file_ids{};
            for (size_t i = 0; i < file_ids.size(); ++i) {
                file_ids[i] = static_cast<uint8_t>(0x10u + i);
            }
            std::memcpy(file.data() + 24, file_ids.data(), file_ids.size());
            writeLe32(file.data() + kSuperblockBytes - 4,
                      crc32c(file.data(), kSuperblockBytes - 4));

            auto write_head = [&](const uint32_t slot, const uint64_t seq,
                                  const std::vector<uint8_t>* preview) {
                uint64_t preview_offset = 0;
                uint32_t preview_size = 0;
                uint32_t preview_format = 0;
                if (preview != nullptr && !preview->empty()) {
                    const uint64_t aligned_off =
                        std::max<uint64_t>(kMinPreviewOffset, align64(file.size()));
                    file.resize(static_cast<size_t>(aligned_off), 0);
                    preview_offset = aligned_off;
                    preview_size = static_cast<uint32_t>(preview->size());
                    preview_format = 1;
                    file.insert(file.end(), preview->begin(), preview->end());
                }

                const uint64_t commit_offset =
                    std::max<uint64_t>(kAppendRegionOffset, align64(file.size()));
                const uint64_t committed_end = commit_offset + kCommitRecordBytes;
                file.resize(static_cast<size_t>(committed_end), 0);

                std::array<uint8_t, kHeadBytes> head{};
                const char head_magic[8] = {'L', 'F', 'S', 'H', 'E', 'A', 'D', '\0'};
                std::memcpy(head.data(), head_magic, 8);
                writeLe32(head.data() + 8, slot);
                writeLe32(head.data() + 12, static_cast<uint32_t>(kHeadBytes));
                writeLe64(head.data() + 16, seq);
                writeLe64(head.data() + 24, seq); // generation >= 1
                std::memcpy(head.data() + 32, file_ids.data(), file_ids.size());
                head[64] = static_cast<uint8_t>(slot + 1); // non-zero commit UUID
                head[65] = static_cast<uint8_t>(seq & 0xFFu);
                writeLe64(head.data() + 80, commit_offset);
                writeLe64(head.data() + 88, kCommitRecordBytes);
                writeLe64(head.data() + 96, committed_end);
                writeLe32(head.data() + 108, 0); // flags == 0
                writeLe64(head.data() + 112, preview_offset);
                writeLe32(head.data() + 120, preview_size);
                writeLe32(head.data() + 124, preview_format);
                writeLe32(head.data() + kHeadBytes - 4, crc32c(head.data(), kHeadBytes - 4));

                const size_t slot_off = (slot == 0) ? kHeadSlot0 : kHeadSlot1;
                std::memcpy(file.data() + slot_off, head.data(), head.size());
            };

            if (head0_seq > 0) {
                write_head(0, head0_seq, head0_preview);
            }
            if (head1_seq > 0) {
                write_head(1, head1_seq, head1_preview);
            }
            return file;
        }

        ComPtr<IStream> createMemoryIStream(const std::vector<uint8_t>& bytes) {
            ComPtr<IStream> stream;
            HGLOBAL const hmem = ::GlobalAlloc(GMEM_MOVEABLE, bytes.empty() ? 1 : bytes.size());
            if (hmem == nullptr) {
                return stream;
            }
            if (!bytes.empty()) {
                void* const locked = ::GlobalLock(hmem);
                if (locked == nullptr) {
                    ::GlobalFree(hmem);
                    return stream;
                }
                std::memcpy(locked, bytes.data(), bytes.size());
                ::GlobalUnlock(hmem);
            }
            if (FAILED(::CreateStreamOnHGlobal(hmem, TRUE, stream.put()))) {
                ::GlobalFree(hmem);
                return stream;
            }
            if (bytes.empty()) {
                ULARGE_INTEGER zero{};
                stream->SetSize(zero);
            }
            return stream;
        }

        class MockIStream final : public IStream {
        public:
            struct Config {
                size_t max_read_chunk = 0; // 0 = unlimited
                bool fail_stat = false;
                bool fail_seek = false;
                bool return_s_false_on_partial = false;
                bool report_bogus_oversized_read = false;
            };

            MockIStream(std::vector<uint8_t> data, const Config cfg)
                : data_(std::move(data)), cfg_(cfg) {}

            IFACEMETHODIMP QueryInterface(REFIID riid, void** ppv) noexcept override {
                if (ppv == nullptr) {
                    return E_POINTER;
                }
                *ppv = nullptr;
                if (::IsEqualIID(riid, IID_IUnknown) ||
                    ::IsEqualIID(riid, IID_ISequentialStream) ||
                    ::IsEqualIID(riid, IID_IStream)) {
                    *ppv = static_cast<IStream*>(this);
                    AddRef();
                    return S_OK;
                }
                return E_NOINTERFACE;
            }

            IFACEMETHODIMP_(ULONG)
            AddRef() noexcept override {
                return ref_count_.fetch_add(1, std::memory_order_relaxed) + 1;
            }

            IFACEMETHODIMP_(ULONG)
            Release() noexcept override {
                const ULONG remaining = ref_count_.fetch_sub(1, std::memory_order_acq_rel) - 1;
                if (remaining == 0) {
                    delete this;
                }
                return remaining;
            }

            IFACEMETHODIMP Read(void* pv, ULONG cb, ULONG* pcbRead) noexcept override {
                if (pv == nullptr) {
                    return STG_E_INVALIDPOINTER;
                }
                if (pcbRead != nullptr) {
                    *pcbRead = 0;
                }
                if (cfg_.report_bogus_oversized_read) {
                    if (pcbRead != nullptr) {
                        *pcbRead = cb + 1;
                    }
                    return S_OK;
                }
                if (pos_ >= data_.size()) {
                    return S_FALSE;
                }
                size_t to_copy = std::min<size_t>(cb, data_.size() - pos_);
                if (cfg_.max_read_chunk > 0) {
                    to_copy = std::min<size_t>(to_copy, cfg_.max_read_chunk);
                }
                std::memcpy(pv, data_.data() + pos_, to_copy);
                pos_ += to_copy;
                if (pcbRead != nullptr) {
                    *pcbRead = static_cast<ULONG>(to_copy);
                }
                if (to_copy < cb && cfg_.return_s_false_on_partial) {
                    return S_FALSE;
                }
                return S_OK;
            }

            IFACEMETHODIMP Write(const void*, ULONG, ULONG*) noexcept override {
                return STG_E_ACCESSDENIED;
            }

            IFACEMETHODIMP Seek(LARGE_INTEGER dlibMove, DWORD dwOrigin,
                                ULARGE_INTEGER* plibNewPosition) noexcept override {
                if (cfg_.fail_seek) {
                    return E_NOTIMPL;
                }
                int64_t base = 0;
                if (dwOrigin == STREAM_SEEK_SET) {
                    base = 0;
                } else if (dwOrigin == STREAM_SEEK_CUR) {
                    base = static_cast<int64_t>(pos_);
                } else if (dwOrigin == STREAM_SEEK_END) {
                    base = static_cast<int64_t>(data_.size());
                } else {
                    return STG_E_INVALIDFUNCTION;
                }
                const int64_t next = base + dlibMove.QuadPart;
                if (next < 0) {
                    return STG_E_INVALIDFUNCTION;
                }
                pos_ = static_cast<size_t>(next);
                if (plibNewPosition != nullptr) {
                    plibNewPosition->QuadPart = static_cast<ULONGLONG>(pos_);
                }
                return S_OK;
            }

            IFACEMETHODIMP SetSize(ULARGE_INTEGER) noexcept override { return E_NOTIMPL; }
            IFACEMETHODIMP CopyTo(IStream*, ULARGE_INTEGER, ULARGE_INTEGER*,
                                  ULARGE_INTEGER*) noexcept override {
                return E_NOTIMPL;
            }
            IFACEMETHODIMP Commit(DWORD) noexcept override { return E_NOTIMPL; }
            IFACEMETHODIMP Revert() noexcept override { return E_NOTIMPL; }
            IFACEMETHODIMP LockRegion(ULARGE_INTEGER, ULARGE_INTEGER, DWORD) noexcept override {
                return E_NOTIMPL;
            }
            IFACEMETHODIMP UnlockRegion(ULARGE_INTEGER, ULARGE_INTEGER, DWORD) noexcept override {
                return E_NOTIMPL;
            }

            IFACEMETHODIMP Stat(STATSTG* pstatstg, DWORD /*grfStatFlag*/) noexcept override {
                if (cfg_.fail_stat) {
                    return E_NOTIMPL;
                }
                if (pstatstg == nullptr) {
                    return STG_E_INVALIDPOINTER;
                }
                std::memset(pstatstg, 0, sizeof(STATSTG));
                pstatstg->type = STGTY_STREAM;
                pstatstg->cbSize.QuadPart = static_cast<ULONGLONG>(data_.size());
                return S_OK;
            }

            IFACEMETHODIMP Clone(IStream**) noexcept override { return E_NOTIMPL; }

        private:
            ~MockIStream() noexcept = default;

            std::atomic<ULONG> ref_count_{1};
            std::vector<uint8_t> data_;
            Config cfg_{};
            size_t pos_ = 0;
        };

        bool winFileExists(const std::wstring& path) {
            const DWORD attrs = ::GetFileAttributesW(path.c_str());
            return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
        }

        std::wstring parentDir(const std::wstring& path) {
            const size_t sep = path.find_last_of(L"\\/");
            return (sep == std::wstring::npos) ? std::wstring() : path.substr(0, sep);
        }

        std::wstring findThumbnailProviderDll(bool& explicitly_configured) {
            explicitly_configured = false;

            wchar_t env_buf[32768]{};
            const DWORD env_len =
                ::GetEnvironmentVariableW(L"LFS_THUMBNAIL_DLL_PATH", env_buf, 32768);
            if (env_len > 0 && env_len < 32768) {
                explicitly_configured = true;
                return std::wstring(env_buf, env_len);
            }

#ifdef LFS_THUMBNAIL_DLL_PATH
            explicitly_configured = true;
            const std::string macro_utf8(LFS_THUMBNAIL_DLL_PATH);
            if (!macro_utf8.empty()) {
                const int wlen = ::MultiByteToWideChar(
                    CP_UTF8, 0, macro_utf8.c_str(), static_cast<int>(macro_utf8.size()), nullptr,
                    0);
                if (wlen > 0) {
                    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
                    ::MultiByteToWideChar(CP_UTF8, 0, macro_utf8.c_str(),
                                          static_cast<int>(macro_utf8.size()), wpath.data(), wlen);
                    return wpath;
                }
            }
#endif

            wchar_t exe_buf[32768]{};
            const DWORD exe_len = ::GetModuleFileNameW(nullptr, exe_buf, 32768);
            if (exe_len == 0 || exe_len >= 32768) {
                return {};
            }

            const std::wstring exe_dir = parentDir(std::wstring(exe_buf, exe_len));
            const std::wstring up1 = parentDir(exe_dir);
            const std::wstring up2 = parentDir(up1);
            const std::wstring leaf_name =
                (up1.empty() || exe_dir.size() <= up1.size() + 1) ? std::wstring()
                                                                  : exe_dir.substr(up1.size() + 1);

            const std::vector<std::wstring> candidates = {
                exe_dir + L"\\LichtFeldThumbnail.dll",
                up1 + L"\\LichtFeldThumbnail.dll",
                up1 + L"\\src\\thumbnail\\LichtFeldThumbnail.dll",
                up2 + L"\\LichtFeldThumbnail.dll",
                up2 + L"\\" + leaf_name + L"\\LichtFeldThumbnail.dll",
                up2 + L"\\src\\thumbnail\\" + leaf_name + L"\\LichtFeldThumbnail.dll",
                up2 + L"\\src\\thumbnail\\LichtFeldThumbnail.dll",
            };
            for (const auto& candidate : candidates) {
                if (winFileExists(candidate)) {
                    return candidate;
                }
            }
            return {};
        }

        enum class DllLoadStatus {
            Loaded,
            NotBuiltSkip,
            Failed,
        };

        struct ScopedProviderDll {
            using DllGetClassObjectFn = HRESULT(STDAPICALLTYPE*)(REFCLSID, REFIID, void**);
            using DllCanUnloadNowFn = HRESULT(STDAPICALLTYPE*)(void);

            HMODULE module = nullptr;
            DllGetClassObjectFn get_class_object = nullptr;
            DllCanUnloadNowFn can_unload_now = nullptr;

            ~ScopedProviderDll() {
                if (module != nullptr) {
                    ::FreeLibrary(module);
                }
            }

            DllLoadStatus load(std::string& detail) {
                detail.clear();
                bool explicit_path = false;
                const std::wstring dll_path = findThumbnailProviderDll(explicit_path);
                if (dll_path.empty() || !winFileExists(dll_path)) {
                    const bool is_ci = ::GetEnvironmentVariableW(L"CI", nullptr, 0) > 0;
                    if (explicit_path || is_ci) {
                        detail = "LichtFeldThumbnail.dll was not found";
                        return DllLoadStatus::Failed;
                    }
                    detail = "LichtFeldThumbnail.dll not built alongside test binary";
                    return DllLoadStatus::NotBuiltSkip;
                }
                module = ::LoadLibraryW(dll_path.c_str());
                if (module == nullptr) {
                    detail = "LoadLibraryW failed with error " + std::to_string(::GetLastError());
                    return DllLoadStatus::Failed;
                }
                get_class_object = reinterpret_cast<DllGetClassObjectFn>(
                    ::GetProcAddress(module, "DllGetClassObject"));
                can_unload_now = reinterpret_cast<DllCanUnloadNowFn>(
                    ::GetProcAddress(module, "DllCanUnloadNow"));
                if (get_class_object == nullptr || can_unload_now == nullptr) {
                    detail = "LichtFeldThumbnail.dll is missing required COM exports";
                    return DllLoadStatus::Failed;
                }
                return DllLoadStatus::Loaded;
            }

            ComPtr<IThumbnailProvider> createProvider(
                REFCLSID clsid = CLSID_LichtThumbnailProvider) const {
                ComPtr<IClassFactory> factory;
                ComPtr<IThumbnailProvider> provider;
                if (get_class_object == nullptr) {
                    return provider;
                }
                if (FAILED(get_class_object(clsid, IID_PPV_ARGS(factory.put())))) {
                    return provider;
                }
                factory->CreateInstance(nullptr, IID_PPV_ARGS(provider.put()));
                return provider;
            }

            ComPtr<IThumbnailProvider> createPlyProvider() const {
                return createProvider(CLSID_PlyThumbnailProvider);
            }
        };

#define LOAD_PROVIDER_DLL_OR_SKIP(dll_var)                               \
    do {                                                                 \
        std::string load_detail_;                                        \
        const DllLoadStatus load_status_ = (dll_var).load(load_detail_); \
        if (load_status_ == DllLoadStatus::NotBuiltSkip) {               \
            GTEST_SKIP() << load_detail_;                                \
        }                                                                \
        ASSERT_EQ(load_status_, DllLoadStatus::Loaded) << load_detail_;  \
    } while (false)

    } // namespace

    TEST(ThumbnailWindowsWin32, ClsidAndIidMatchPortableParts) {
        EXPECT_EQ(guidToParts(CLSID_LichtThumbnailProvider), kLichtThumbnailClsidParts);
        EXPECT_EQ(guidToParts(CLSID_PlyThumbnailProvider), kPlyThumbnailClsidParts);
        EXPECT_FALSE(::IsEqualCLSID(CLSID_LichtThumbnailProvider, CLSID_PlyThumbnailProvider));
        EXPECT_EQ(guidToParts(__uuidof(IThumbnailProvider)), kThumbnailProviderShellExIidParts);
    }

    TEST(ThumbnailWindowsWin32, IStreamByteReaderHandlesNormalShortReadAndErrors) {
        std::vector<uint8_t> payload(256);
        for (size_t i = 0; i < payload.size(); ++i) {
            payload[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        }

        // Standard CreateStreamOnHGlobal
        {
            ComPtr<IStream> stream = createMemoryIStream(payload);
            ASSERT_TRUE(stream);
            IStreamByteReader reader(stream.get());

            uint64_t sz = 0;
            ASSERT_TRUE(reader.size(sz));
            EXPECT_EQ(sz, payload.size());

            std::array<uint8_t, 32> buf{};
            ASSERT_TRUE(reader.readAt(100, buf.data(), buf.size()));
            EXPECT_EQ(std::memcmp(buf.data(), payload.data() + 100, buf.size()), 0);

            EXPECT_TRUE(reader.readAt(payload.size(), nullptr, 0));
            EXPECT_FALSE(reader.readAt(payload.size() + 1, nullptr, 0));
            EXPECT_FALSE(reader.readAt(240, buf.data(), 32));
            EXPECT_FALSE(reader.readAt(0, nullptr, 1));
            EXPECT_FALSE(reader.readAt(std::numeric_limits<uint64_t>::max(), buf.data(), 1));
            EXPECT_FALSE(reader.readAt(
                static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max()) + 1ull, buf.data(), 1));
            EXPECT_FALSE(reader.readAt(
                static_cast<uint64_t>(std::numeric_limits<LONGLONG>::max()) - 4ull, buf.data(), 8));
        }

        // Short reads + S_FALSE on partial + Stat fallback to Seek(END)
        {
            ComPtr<IStream> mock;
            mock.attach(new MockIStream(payload, MockIStream::Config{
                                                     .max_read_chunk = 5,
                                                     .fail_stat = true,
                                                     .fail_seek = false,
                                                     .return_s_false_on_partial = true,
                                                 }));
            IStreamByteReader reader(mock.get());

            uint64_t sz = 0;
            ASSERT_TRUE(reader.size(sz));
            EXPECT_EQ(sz, payload.size());

            std::vector<uint8_t> out(64);
            ASSERT_TRUE(reader.readAt(33, out.data(), out.size()));
            EXPECT_EQ(std::memcmp(out.data(), payload.data() + 33, out.size()), 0);
            EXPECT_FALSE(reader.readAt(230, out.data(), 64));
        }

        // Unseekable stream
        {
            ComPtr<IStream> unseekable;
            unseekable.attach(new MockIStream(payload, MockIStream::Config{
                                                           .fail_stat = true,
                                                           .fail_seek = true,
                                                       }));
            IStreamByteReader reader(unseekable.get());
            uint64_t sz = 0;
            EXPECT_FALSE(reader.size(sz));
            std::array<uint8_t, 8> out{};
            EXPECT_FALSE(reader.readAt(0, out.data(), out.size()));
        }

        // Bogus bytes_read > requested
        {
            ComPtr<IStream> bogus;
            bogus.attach(new MockIStream(payload, MockIStream::Config{
                                                      .report_bogus_oversized_read = true,
                                                  }));
            IStreamByteReader reader(bogus.get());
            std::array<uint8_t, 8> out{};
            EXPECT_FALSE(reader.readAt(0, out.data(), out.size()));
        }

        // Null stream
        {
            IStreamByteReader null_reader(nullptr);
            uint64_t sz = 123;
            EXPECT_FALSE(null_reader.size(sz));
            EXPECT_EQ(sz, 0u);
            std::array<uint8_t, 4> out{};
            EXPECT_FALSE(null_reader.readAt(0, out.data(), out.size()));
        }

        // Cooperative deadline checked before and inside chunked partial-read loops
        {
            ComPtr<IStream> stream = createMemoryIStream(payload);
            ASSERT_TRUE(stream);
            const Deadline expired(0u);
            IStreamByteReader reader(stream.get(), &expired);
            uint64_t sz = 0;
            EXPECT_FALSE(reader.size(sz));
            EXPECT_TRUE(reader.timedOut());

            IStreamByteReader reader2(stream.get(), &expired);
            std::array<uint8_t, 16> out{};
            EXPECT_FALSE(reader2.readAt(0, out.data(), out.size()));
            EXPECT_TRUE(reader2.timedOut());
        }
    }

    TEST(ThumbnailWindowsWin32, ComProviderExportsAndLifetime) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        // Self-registration entry points must NOT be exported.
        EXPECT_NE(::GetProcAddress(dll.module, "DllGetClassObject"), nullptr);
        EXPECT_NE(::GetProcAddress(dll.module, "DllCanUnloadNow"), nullptr);
        EXPECT_EQ(::GetProcAddress(dll.module, "DllRegisterServer"), nullptr);
        EXPECT_EQ(::GetProcAddress(dll.module, "DllUnregisterServer"), nullptr);

        EXPECT_EQ(dll.can_unload_now(), S_OK);

        // Unknown CLSID and null ppv
        void* bogus = nullptr;
        EXPECT_EQ(dll.get_class_object(CLSID_LichtThumbnailProvider, IID_IClassFactory, nullptr),
                  E_POINTER);
        EXPECT_EQ(dll.get_class_object(GUID_NULL, IID_IClassFactory, &bogus),
                  CLASS_E_CLASSNOTAVAILABLE);
        EXPECT_EQ(bogus, nullptr);

        {
            ComPtr<IClassFactory> factory;
            ASSERT_HRESULT_SUCCEEDED(
                dll.get_class_object(CLSID_LichtThumbnailProvider, IID_PPV_ARGS(factory.put())));
            EXPECT_EQ(dll.can_unload_now(), S_FALSE);

            // Aggregation must be rejected.
            ComPtr<IUnknown> agg_result;
            EXPECT_EQ(factory->CreateInstance(factory.get(), IID_PPV_ARGS(agg_result.put())),
                      CLASS_E_NOAGGREGATION);

            // LockServer increments/decrements lock count cleanly.
            ASSERT_HRESULT_SUCCEEDED(factory->LockServer(TRUE));
            {
                ComPtr<IThumbnailProvider> provider;
                ASSERT_HRESULT_SUCCEEDED(
                    factory->CreateInstance(nullptr, IID_PPV_ARGS(provider.put())));

                ComPtr<IInitializeWithStream> init_iface;
                ASSERT_HRESULT_SUCCEEDED(
                    provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));

                // COM identity rule: QI(IID_IUnknown) from both interfaces yields same pointer.
                ComPtr<IUnknown> unk1;
                ComPtr<IUnknown> unk2;
                ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(unk1.put())));
                ASSERT_HRESULT_SUCCEEDED(init_iface->QueryInterface(IID_PPV_ARGS(unk2.put())));
                EXPECT_EQ(unk1.get(), unk2.get());
            }

            // Still locked even after releasing provider.
            EXPECT_EQ(dll.can_unload_now(), S_FALSE);
            ASSERT_HRESULT_SUCCEEDED(factory->LockServer(FALSE));
        }

        EXPECT_EQ(dll.can_unload_now(), S_OK);

        // Verify PLY CLSID class factory lifetime and COM identity in the same DLL.
        {
            ComPtr<IClassFactory> ply_factory;
            ASSERT_HRESULT_SUCCEEDED(
                dll.get_class_object(CLSID_PlyThumbnailProvider, IID_PPV_ARGS(ply_factory.put())));
            EXPECT_EQ(dll.can_unload_now(), S_FALSE);

            ComPtr<IUnknown> agg_result;
            EXPECT_EQ(
                ply_factory->CreateInstance(ply_factory.get(), IID_PPV_ARGS(agg_result.put())),
                CLASS_E_NOAGGREGATION);

            ComPtr<IThumbnailProvider> ply_provider;
            ASSERT_HRESULT_SUCCEEDED(
                ply_factory->CreateInstance(nullptr, IID_PPV_ARGS(ply_provider.put())));
            ComPtr<IInitializeWithStream> ply_init;
            ASSERT_HRESULT_SUCCEEDED(ply_provider->QueryInterface(IID_PPV_ARGS(ply_init.put())));
            ComPtr<IUnknown> unk1;
            ComPtr<IUnknown> unk2;
            ASSERT_HRESULT_SUCCEEDED(ply_provider->QueryInterface(IID_PPV_ARGS(unk1.put())));
            ASSERT_HRESULT_SUCCEEDED(ply_init->QueryInterface(IID_PPV_ARGS(unk2.put())));
            EXPECT_EQ(unk1.get(), unk2.get());
        }

        EXPECT_EQ(dll.can_unload_now(), S_OK);
    }

    TEST(ThumbnailWindowsWin32, ComProviderDoubleInitRejectedAndParamValidation) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        ComPtr<IThumbnailProvider> provider = dll.createProvider();
        ASSERT_TRUE(provider);
        ComPtr<IInitializeWithStream> init_iface;
        ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));

        // GetThumbnail before Initialize fails.
        HBITMAP hbmp = reinterpret_cast<HBITMAP>(static_cast<uintptr_t>(1));
        WTS_ALPHATYPE alpha = WTSAT_RGB;
        EXPECT_EQ(provider->GetThumbnail(256, &hbmp, &alpha), E_UNEXPECTED);
        EXPECT_EQ(hbmp, nullptr);
        EXPECT_EQ(alpha, WTSAT_UNKNOWN);

        // Null output pointers rejected.
        EXPECT_EQ(provider->GetThumbnail(256, nullptr, &alpha), E_POINTER);
        EXPECT_EQ(provider->GetThumbnail(256, &hbmp, nullptr), E_POINTER);
        EXPECT_EQ(provider->GetThumbnail(0, &hbmp, &alpha), E_INVALIDARG);

        // Null stream rejected without marking initialized.
        EXPECT_EQ(init_iface->Initialize(nullptr, STGM_READ), E_INVALIDARG);

        const std::vector<uint8_t> dummy = {1, 2, 3, 4};
        ComPtr<IStream> stream1 = createMemoryIStream(dummy);
        ComPtr<IStream> stream2 = createMemoryIStream(dummy);
        ASSERT_TRUE(stream1);
        ASSERT_TRUE(stream2);

        ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream1.get(), STGM_READ));
        EXPECT_EQ(init_iface->Initialize(stream2.get(), STGM_READ),
                  HRESULT_FROM_WIN32(ERROR_ALREADY_INITIALIZED));
        EXPECT_EQ(init_iface->Initialize(nullptr, STGM_READ),
                  HRESULT_FROM_WIN32(ERROR_ALREADY_INITIALIZED));
    }

    TEST(ThumbnailWindowsWin32, ComProviderValidLichtAndFantDownscale) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        // Part 1: 4x4 image with distinguishable top, middle, and bottom rows:
        // y=0 opaque red, y=1 semi-transparent green, y=3 fully transparent cyan.
        std::vector<uint8_t> small_rgba(4 * 4 * 4, 0);
        for (uint32_t x = 0; x < 4; ++x) {
            // Top row (y=0): opaque red
            small_rgba[x * 4 + 0] = 255;
            small_rgba[x * 4 + 1] = 0;
            small_rgba[x * 4 + 2] = 0;
            small_rgba[x * 4 + 3] = 255;
            // Row y=1: semi-transparent green (0, 200, 0, 128)
            const size_t r1 = (1 * 4 + x) * 4;
            small_rgba[r1 + 0] = 0;
            small_rgba[r1 + 1] = 200;
            small_rgba[r1 + 2] = 0;
            small_rgba[r1 + 3] = 128;
            // Bottom row (y=3): fully transparent colored pixels (0, 255, 255, 0)
            const size_t r3 = (3 * 4 + x) * 4;
            small_rgba[r3 + 0] = 0;
            small_rgba[r3 + 1] = 255;
            small_rgba[r3 + 2] = 255;
            small_rgba[r3 + 3] = 0;
        }
        const std::vector<uint8_t> small_png = makeStoredRgbaPng(4, 4, small_rgba, true);
        const std::vector<uint8_t> small_licht = makeLichtContainer(&small_png, 1);

        {
            ComPtr<IThumbnailProvider> provider = dll.createProvider();
            ASSERT_TRUE(provider);
            ComPtr<IInitializeWithStream> init_iface;
            ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));
            ComPtr<IStream> stream = createMemoryIStream(small_licht);
            ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream.get(), STGM_READ));

            // Request cx=256: must NOT enlarge 4x4 preview.
            HBITMAP hbmp = nullptr;
            WTS_ALPHATYPE alpha = WTSAT_UNKNOWN;
            ASSERT_HRESULT_SUCCEEDED(provider->GetThumbnail(256, &hbmp, &alpha));
            ASSERT_NE(hbmp, nullptr);
            EXPECT_EQ(alpha, WTSAT_ARGB);

            DIBSECTION ds{};
            ASSERT_EQ(::GetObjectW(hbmp, sizeof(DIBSECTION), &ds),
                      static_cast<int>(sizeof(DIBSECTION)));
            EXPECT_EQ(ds.dsBm.bmWidth, 4);
            EXPECT_EQ(ds.dsBm.bmHeight, 4);
            EXPECT_EQ(ds.dsBmih.biWidth, 4);
            EXPECT_EQ(ds.dsBmih.biBitCount, 32);
            EXPECT_EQ(ds.dsBmih.biCompression, static_cast<DWORD>(BI_RGB));
            ASSERT_NE(ds.dsBm.bmBits, nullptr);

            const auto* bits = static_cast<const uint8_t*>(ds.dsBm.bmBits);
            EXPECT_TRUE(validatePbgraPremultiplied(bits, 4 * 4 * 4));
            // Verify top-down orientation directly from distinguishable rows:
            // Row 0 (top): opaque red -> BGRA = (0, 0, 255, 255)
            EXPECT_EQ(bits[0], 0u);
            EXPECT_EQ(bits[1], 0u);
            EXPECT_EQ(bits[2], 255u);
            EXPECT_EQ(bits[3], 255u);
            // Row 1: semi-transparent premultiplied green -> B=0, G~100, R=0, A=128
            const size_t row1_off = 1 * 4 * 4;
            EXPECT_EQ(bits[row1_off + 0], 0u);
            EXPECT_GE(bits[row1_off + 1], 99u);
            EXPECT_LE(bits[row1_off + 1], 101u);
            EXPECT_EQ(bits[row1_off + 2], 0u);
            EXPECT_EQ(bits[row1_off + 3], 128u);
            // Row 3 (bottom): fully transparent must be zeroed (0, 0, 0, 0)
            const size_t row3_off = 3 * 4 * 4;
            EXPECT_EQ(bits[row3_off + 0], 0u);
            EXPECT_EQ(bits[row3_off + 1], 0u);
            EXPECT_EQ(bits[row3_off + 2], 0u);
            EXPECT_EQ(bits[row3_off + 3], 0u);

            ::DeleteObject(hbmp);
        }

        // Part 2: 128x64 image (top half opaque red, bottom half opaque blue)
        // downscaled via WIC Fant scaler to cx=32 -> 32x16 and cx=8 -> 8x4.
        std::vector<uint8_t> large_rgba(128 * 64 * 4, 255);
        for (uint32_t y = 0; y < 64; ++y) {
            const bool top_half = (y < 32);
            for (uint32_t x = 0; x < 128; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 128u + x) * 4u;
                large_rgba[idx + 0] = top_half ? 255u : 0u;
                large_rgba[idx + 1] = 0u;
                large_rgba[idx + 2] = top_half ? 0u : 255u;
                large_rgba[idx + 3] = 255u;
            }
        }
        const std::vector<uint8_t> large_png = makeStoredRgbaPng(128, 64, large_rgba, false);
        const std::vector<uint8_t> large_licht = makeLichtContainer(&large_png, 2);

        {
            ComPtr<IThumbnailProvider> provider = dll.createProvider();
            ASSERT_TRUE(provider);
            ComPtr<IInitializeWithStream> init_iface;
            ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));
            ComPtr<IStream> stream = createMemoryIStream(large_licht);
            ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream.get(), STGM_READ));

            HBITMAP hbmp = nullptr;
            WTS_ALPHATYPE alpha = WTSAT_UNKNOWN;
            ASSERT_HRESULT_SUCCEEDED(provider->GetThumbnail(32, &hbmp, &alpha));
            ASSERT_NE(hbmp, nullptr);
            EXPECT_EQ(alpha, WTSAT_ARGB);

            DIBSECTION ds{};
            ASSERT_EQ(::GetObjectW(hbmp, sizeof(DIBSECTION), &ds),
                      static_cast<int>(sizeof(DIBSECTION)));
            EXPECT_EQ(ds.dsBm.bmWidth, 32);
            EXPECT_EQ(ds.dsBm.bmHeight, 16);
            EXPECT_EQ(ds.dsBmih.biBitCount, 32);
            ASSERT_NE(ds.dsBm.bmBits, nullptr);

            // Verify top-down orientation after Fant downscale: top row red, bottom row blue.
            const auto* bits = static_cast<const uint8_t*>(ds.dsBm.bmBits);
            EXPECT_LT(bits[0], 30u);  // B
            EXPECT_GT(bits[2], 220u); // R
            EXPECT_EQ(bits[3], 255u); // A
            const size_t last_row_off = 15u * 32u * 4u;
            EXPECT_GT(bits[last_row_off + 0], 220u); // B
            EXPECT_LT(bits[last_row_off + 2], 30u);  // R
            EXPECT_EQ(bits[last_row_off + 3], 255u); // A

            ::DeleteObject(hbmp);

            // Request cx=8 (< 16): must respect cx upper bound and return 8x4.
            HBITMAP tiny_hbmp = nullptr;
            WTS_ALPHATYPE tiny_alpha = WTSAT_UNKNOWN;
            ASSERT_HRESULT_SUCCEEDED(provider->GetThumbnail(8, &tiny_hbmp, &tiny_alpha));
            ASSERT_NE(tiny_hbmp, nullptr);
            EXPECT_EQ(tiny_alpha, WTSAT_ARGB);

            DIBSECTION tiny_ds{};
            ASSERT_EQ(::GetObjectW(tiny_hbmp, sizeof(DIBSECTION), &tiny_ds),
                      static_cast<int>(sizeof(DIBSECTION)));
            EXPECT_EQ(tiny_ds.dsBm.bmWidth, 8);
            EXPECT_EQ(tiny_ds.dsBm.bmHeight, 4);

            ::DeleteObject(tiny_hbmp);
        }
    }

    TEST(ThumbnailWindowsWin32, ComProviderRejectsCorruptTruncatedNoPreviewAndNonPng) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        auto expect_failure = [&](const char* case_name, const std::vector<uint8_t>& bytes) {
            SCOPED_TRACE(case_name);
            ComPtr<IThumbnailProvider> provider = dll.createProvider();
            ASSERT_TRUE(provider);
            ComPtr<IInitializeWithStream> init_iface;
            ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));
            ComPtr<IStream> stream = createMemoryIStream(bytes);
            ASSERT_TRUE(stream);
            ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream.get(), STGM_READ));

            const auto sentinel = reinterpret_cast<HBITMAP>(static_cast<uintptr_t>(1));
            HBITMAP hbmp = sentinel;
            WTS_ALPHATYPE alpha = WTSAT_RGB;
            const HRESULT hr = provider->GetThumbnail(256, &hbmp, &alpha);
            EXPECT_TRUE(FAILED(hr));
            EXPECT_EQ(hbmp, nullptr);
            EXPECT_EQ(alpha, WTSAT_UNKNOWN);
            if (hbmp != nullptr && hbmp != sentinel) {
                ::DeleteObject(hbmp);
            }
        };

        const std::vector<uint8_t> valid_rgba(4 * 4 * 4, 255);
        const std::vector<uint8_t> valid_png = makeStoredRgbaPng(4, 4, valid_rgba);

        // 1. Truncated / empty stream
        expect_failure("empty", {});
        expect_failure("magic_only", {0x89, 'L', 'F', 'S', '\r', '\n', 0x1A, '\n'});

        // 2. Corrupted superblock CRC
        {
            std::vector<uint8_t> bad_sb = makeLichtContainer(&valid_png, 1);
            bad_sb[100] ^= 0xFFu;
            expect_failure("corrupt_superblock_crc", bad_sb);
        }

        // 3. Valid newest head with NO preview (must not fall back to older head 0)
        {
            const std::vector<uint8_t> no_preview = makeLichtContainer(&valid_png, 1, nullptr, 2);
            expect_failure("newest_head_no_preview", no_preview);
        }

        // 4. Corrupted PNG IDAT CRC in selected newest head (must fail, not fall back)
        {
            std::vector<uint8_t> bad_crc_png = valid_png;
            // Flip a byte inside IDAT payload (just before IEND + IDAT CRC).
            bad_crc_png[bad_crc_png.size() - 20] ^= 0xFFu;
            const std::vector<uint8_t> licht = makeLichtContainer(&valid_png, 1, &bad_crc_png, 2);
            expect_failure("corrupt_idat_crc", licht);
        }

        // 5. Non-PNG payload (BMP header) in preview slot — proves no WIC codec sniffing
        {
            const std::vector<uint8_t> fake_bmp = {'B', 'M', 0x36, 0x00, 0x00, 0x00, 0x00, 0x00};
            const std::vector<uint8_t> licht = makeLichtContainer(&fake_bmp, 1);
            expect_failure("non_png_bmp", licht);
        }

        // 6. Valid PNG chunk CRCs but corrupt DEFLATE stream — proves no zero-decode passthrough
        {
            std::vector<uint8_t> bad_deflate = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
            std::vector<uint8_t> ihdr;
            appendBe32(ihdr, 2);
            appendBe32(ihdr, 2);
            ihdr.push_back(8);
            ihdr.push_back(6);
            ihdr.push_back(0);
            ihdr.push_back(0);
            ihdr.push_back(0);
            appendPngChunk(bad_deflate, "IHDR", ihdr);
            appendPngChunk(bad_deflate, "IDAT", {0x78, 0x9C, 0xFF, 0xFF, 0xFF, 0xFF});
            appendPngChunk(bad_deflate, "IEND", {});
            const std::vector<uint8_t> licht = makeLichtContainer(&bad_deflate, 1);
            expect_failure("corrupt_deflate_stream", licht);
        }
    }

    TEST(ThumbnailWindowsWin32, ComPlyProviderDoubleInitAndParamValidation) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        ComPtr<IThumbnailProvider> provider = dll.createPlyProvider();
        ASSERT_TRUE(provider);
        ComPtr<IInitializeWithStream> init_iface;
        ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));

        HBITMAP hbmp = reinterpret_cast<HBITMAP>(static_cast<uintptr_t>(1));
        WTS_ALPHATYPE alpha = WTSAT_RGB;
        EXPECT_EQ(provider->GetThumbnail(128, &hbmp, &alpha), E_UNEXPECTED);
        EXPECT_EQ(hbmp, nullptr);
        EXPECT_EQ(alpha, WTSAT_UNKNOWN);

        EXPECT_EQ(provider->GetThumbnail(128, nullptr, &alpha), E_POINTER);
        EXPECT_EQ(provider->GetThumbnail(128, &hbmp, nullptr), E_POINTER);
        EXPECT_EQ(provider->GetThumbnail(0, &hbmp, &alpha), E_INVALIDARG);
        EXPECT_EQ(init_iface->Initialize(nullptr, STGM_READ), E_INVALIDARG);

        const std::vector<uint8_t> ply = makeStandard3DgsPly();
        ComPtr<IStream> s1 = createMemoryIStream(ply);
        ComPtr<IStream> s2 = createMemoryIStream(ply);
        ASSERT_TRUE(s1);
        ASSERT_TRUE(s2);
        ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(s1.get(), STGM_READ));
        EXPECT_EQ(init_iface->Initialize(s2.get(), STGM_READ),
                  HRESULT_FROM_WIN32(ERROR_ALREADY_INITIALIZED));
    }

    TEST(ThumbnailWindowsWin32, ComPlyProviderRendersStandardAndCompressedPlyToDib) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        auto verify_ply_dib = [&](const std::vector<uint8_t>& ply_bytes, const UINT cx,
                                  const bool use_short_read_stream, const bool expect_red_splats) {
            ComPtr<IThumbnailProvider> provider = dll.createPlyProvider();
            ASSERT_TRUE(provider);
            ComPtr<IInitializeWithStream> init_iface;
            ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));

            ComPtr<IStream> stream;
            if (use_short_read_stream) {
                stream.attach(new MockIStream(ply_bytes, MockIStream::Config{
                                                             .max_read_chunk = 29,
                                                             .fail_stat = true,
                                                             .return_s_false_on_partial = true,
                                                         }));
            } else {
                stream = createMemoryIStream(ply_bytes);
            }
            ASSERT_TRUE(stream);
            ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream.get(), STGM_READ));

            HBITMAP hbmp = nullptr;
            WTS_ALPHATYPE alpha = WTSAT_UNKNOWN;
            ASSERT_HRESULT_SUCCEEDED(provider->GetThumbnail(cx, &hbmp, &alpha));
            ASSERT_NE(hbmp, nullptr);
            EXPECT_EQ(alpha, WTSAT_ARGB);

            DIBSECTION ds{};
            ASSERT_EQ(::GetObjectW(hbmp, sizeof(DIBSECTION), &ds),
                      static_cast<int>(sizeof(DIBSECTION)));
            EXPECT_EQ(ds.dsBm.bmWidth, static_cast<LONG>(cx));
            EXPECT_EQ(ds.dsBm.bmHeight, static_cast<LONG>(cx));
            EXPECT_EQ(ds.dsBmih.biBitCount, 32);
            EXPECT_EQ(ds.dsBmih.biCompression, static_cast<DWORD>(BI_RGB));
            ASSERT_NE(ds.dsBm.bmBits, nullptr);

            const auto* bits = static_cast<const uint8_t*>(ds.dsBm.bmBits);
            const size_t total_bytes = static_cast<size_t>(cx) * static_cast<size_t>(cx) * 4u;
            EXPECT_TRUE(validatePbgraPremultiplied(bits, total_bytes));
            EXPECT_TRUE(hasRenderedPlyForegroundPbgra(bits, cx, cx, expect_red_splats));

            ::DeleteObject(hbmp);
        };

        const std::vector<uint8_t> standard_ply = makeStandard3DgsPly();
        verify_ply_dib(standard_ply, 64u, true, true);
        verify_ply_dib(standard_ply, 8u, false, true);

        const std::vector<uint8_t> compressed_ply = makeCompressed3DgsPly();
        verify_ply_dib(compressed_ply, 32u, false, false);
    }

    TEST(ThumbnailWindowsWin32, ComPlyProviderRejectsNonGaussianAsciiMeshAndCrossFormat) {
        ScopedProviderDll dll;
        LOAD_PROVIDER_DLL_OR_SKIP(dll);

        auto expect_ply_failure = [&](const std::vector<uint8_t>& bytes) {
            ComPtr<IThumbnailProvider> provider = dll.createPlyProvider();
            ASSERT_TRUE(provider);
            ComPtr<IInitializeWithStream> init_iface;
            ASSERT_HRESULT_SUCCEEDED(provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));
            ComPtr<IStream> stream = createMemoryIStream(bytes);
            ASSERT_TRUE(stream);
            ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream.get(), STGM_READ));

            HBITMAP hbmp = reinterpret_cast<HBITMAP>(static_cast<uintptr_t>(1));
            WTS_ALPHATYPE alpha = WTSAT_RGB;
            const HRESULT hr = provider->GetThumbnail(64, &hbmp, &alpha);
            EXPECT_TRUE(FAILED(hr));
            EXPECT_EQ(hbmp, nullptr);
            EXPECT_EQ(alpha, WTSAT_UNKNOWN);
        };

        // Empty / garbage
        expect_ply_failure({});
        expect_ply_failure({'n', 'o', 't', '-', 'p', 'l', 'y'});

        // ASCII PLY rejected
        {
            const std::string ascii =
                "ply\nformat ascii 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\n"
                "end_header\n0 0 0\n";
            expect_ply_failure(std::vector<uint8_t>(ascii.begin(), ascii.end()));
        }

        // Ordinary binary mesh PLY (no Gaussian splat properties) rejected
        {
            const std::string mesh_hdr =
                "ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
                "property float x\nproperty float y\nproperty float z\n"
                "element face 1\nproperty list uchar int vertex_indices\n"
                "end_header\n";
            std::vector<uint8_t> mesh(mesh_hdr.begin(), mesh_hdr.end());
            mesh.resize(mesh.size() + 3 * 12 + 13, 0);
            expect_ply_failure(mesh);
        }

        // Truncated binary 3DGS PLY rejected
        {
            std::vector<uint8_t> truncated = makeStandard3DgsPly();
            truncated.resize(truncated.size() - 20);
            expect_ply_failure(truncated);
        }

        // Cross-format isolation: .licht fails on PLY CLSID and .ply fails on Licht CLSID.
        {
            const std::vector<uint8_t> rgba(4 * 4 * 4, 255);
            const std::vector<uint8_t> png = makeStoredRgbaPng(4, 4, rgba);
            const std::vector<uint8_t> licht = makeLichtContainer(&png, 1);
            expect_ply_failure(licht);
        }
        {
            ComPtr<IThumbnailProvider> licht_provider = dll.createProvider();
            ASSERT_TRUE(licht_provider);
            ComPtr<IInitializeWithStream> init_iface;
            ASSERT_HRESULT_SUCCEEDED(
                licht_provider->QueryInterface(IID_PPV_ARGS(init_iface.put())));
            const std::vector<uint8_t> ply = makeStandard3DgsPly();
            ComPtr<IStream> stream = createMemoryIStream(ply);
            ASSERT_TRUE(stream);
            ASSERT_HRESULT_SUCCEEDED(init_iface->Initialize(stream.get(), STGM_READ));

            HBITMAP hbmp = reinterpret_cast<HBITMAP>(static_cast<uintptr_t>(1));
            WTS_ALPHATYPE alpha = WTSAT_RGB;
            EXPECT_TRUE(FAILED(licht_provider->GetThumbnail(64, &hbmp, &alpha)));
            EXPECT_EQ(hbmp, nullptr);
            EXPECT_EQ(alpha, WTSAT_UNKNOWN);
        }
    }

#undef LOAD_PROVIDER_DLL_OR_SKIP

#endif // _WIN32

} // namespace
