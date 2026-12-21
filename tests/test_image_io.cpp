/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_codecs.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "environment_image.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stb_image_write.h>
#include <string>
#include <string_view>
#include <vector>

namespace {

    std::filesystem::path unique_temp_path(const std::string_view stem,
                                           const std::string_view extension) {
        static std::atomic_uint64_t sequence{0};
        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
        return std::filesystem::temp_directory_path() /
               ("lfs_image_io_" + std::string(stem) + "_" + std::to_string(timestamp) + "_" +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) +
                std::string(extension));
    }

    void append_u16(std::vector<std::uint8_t>& data, const std::uint16_t value) {
        data.push_back(static_cast<std::uint8_t>(value));
        data.push_back(static_cast<std::uint8_t>(value >> 8));
    }

    void append_u32(std::vector<std::uint8_t>& data, const std::uint32_t value) {
        data.push_back(static_cast<std::uint8_t>(value));
        data.push_back(static_cast<std::uint8_t>(value >> 8));
        data.push_back(static_cast<std::uint8_t>(value >> 16));
        data.push_back(static_cast<std::uint8_t>(value >> 24));
    }

    void append_tiff_tag(std::vector<std::uint8_t>& data,
                         const std::uint16_t tag,
                         const std::uint16_t type,
                         const std::uint32_t count,
                         const std::uint32_t value) {
        append_u16(data, tag);
        append_u16(data, type);
        append_u32(data, count);
        append_u32(data, value);
    }

    void write_float_tiff(const std::filesystem::path& path) {
        std::vector<std::uint8_t> data = {'I', 'I', 42, 0, 8, 0, 0, 0};
        append_u16(data, 10);
        append_tiff_tag(data, 256, 3, 1, 2);
        append_tiff_tag(data, 257, 3, 1, 1);
        append_tiff_tag(data, 258, 3, 1, 32);
        append_tiff_tag(data, 259, 3, 1, 1);
        append_tiff_tag(data, 262, 3, 1, 1);
        append_tiff_tag(data, 273, 4, 1, 134);
        append_tiff_tag(data, 277, 3, 1, 1);
        append_tiff_tag(data, 278, 4, 1, 1);
        append_tiff_tag(data, 279, 4, 1, 8);
        append_tiff_tag(data, 339, 3, 1, 3);
        append_u32(data, 0);
        append_u32(data, 0x43000000);
        append_u32(data, 0x42800000);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        ASSERT_TRUE(file.good());
    }

    // Minimal uncompressed RGB EXR, independent of the decoder library. Its
    // negative and HDR samples detect accidental clipping or colour transforms.
    void write_float_exr(const std::filesystem::path& path) {
        std::vector<std::uint8_t> data;
        append_u32(data, 20000630);
        append_u32(data, 2);
        const auto text = [](std::vector<std::uint8_t>& out, const char* value) {
            out.insert(out.end(), value, value + std::strlen(value) + 1);
        };
        const auto attribute = [&](const char* name, const char* type, const std::vector<std::uint8_t>& value) {
            text(data, name);
            text(data, type);
            append_u32(data, static_cast<std::uint32_t>(value.size()));
            data.insert(data.end(), value.begin(), value.end());
        };
        std::vector<std::uint8_t> channels;
        for (const char* name : {"B", "G", "R"}) {
            text(channels, name);
            append_u32(channels, 2); // FLOAT
            append_u32(channels, 0); // pLinear and reserved bytes
            append_u32(channels, 1);
            append_u32(channels, 1);
        }
        channels.push_back(0);
        attribute("channels", "chlist", channels);
        attribute("compression", "compression", {0});
        std::vector<std::uint8_t> window;
        for (const auto value : {0u, 0u, 1u, 0u})
            append_u32(window, value);
        attribute("dataWindow", "box2i", window);
        attribute("displayWindow", "box2i", window);
        attribute("lineOrder", "lineOrder", {0});
        attribute("pixelAspectRatio", "float", {0, 0, 128, 63});
        attribute("screenWindowCenter", "v2f", std::vector<std::uint8_t>(8));
        attribute("screenWindowWidth", "float", {0, 0, 128, 63});
        data.push_back(0);
        const auto chunk_offset = static_cast<std::uint32_t>(data.size() + 8);
        append_u32(data, chunk_offset);
        append_u32(data, 0);
        append_u32(data, 0); // scanline y
        append_u32(data, 24);
        for (const auto value : {0x3f000000u, 0x40000000u, 0x3f800000u, 0x3e800000u, 0xbe800000u, 0x41200000u})
            append_u32(data, value);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        ASSERT_TRUE(file.good());
    }

    std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        EXPECT_TRUE(file);
        const auto size = static_cast<std::size_t>(file.tellg());
        file.seekg(0);
        std::vector<std::uint8_t> data(size);
        file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
        EXPECT_TRUE(file.good() || file.eof());
        return data;
    }

    void write_variant_tiff(const std::filesystem::path& path, const std::uint16_t photometric,
                            const std::uint16_t samples, const bool extra_sample) {
        std::vector<std::uint8_t> data = {'I', 'I', 42, 0, 8, 0, 0, 0};
        const std::uint16_t entries = extra_sample ? 12 : 11;
        const std::uint32_t strip_offset = 8 + 2 + 12 * entries + 4;
        append_u16(data, entries);
        append_tiff_tag(data, 256, 3, 1, 2);
        append_tiff_tag(data, 257, 3, 1, 1);
        append_tiff_tag(data, 258, 3, 1, 16);
        append_tiff_tag(data, 259, 3, 1, 1);
        append_tiff_tag(data, 262, 3, 1, photometric);
        append_tiff_tag(data, 273, 4, 1, strip_offset);
        append_tiff_tag(data, 277, 3, 1, samples);
        append_tiff_tag(data, 278, 4, 1, 1);
        append_tiff_tag(data, 279, 4, 1, 4 * samples);
        append_tiff_tag(data, 284, 3, 1, 1);
        if (extra_sample)
            append_tiff_tag(data, 338, 3, 1, 0);
        append_tiff_tag(data, 339, 3, 1, 1);
        append_u32(data, 0);
        const std::uint16_t pixels[] = {0x1234, 0xFEDC, 0x2345, 0xABCD, 0x3456, 0x9876, 0x4567, 0x7654};
        for (std::size_t i = 0; i < 2 * samples; ++i)
            append_u16(data, pixels[i]);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        ASSERT_TRUE(file.good());
    }

    std::vector<std::uint8_t> add_exif_thumbnail(std::vector<std::uint8_t> primary,
                                                 const std::vector<std::uint8_t>& thumbnail) {
        std::vector<std::uint8_t> tiff = {'I', 'I', 42, 0, 8, 0, 0, 0};
        append_u16(tiff, 0);
        append_u32(tiff, 8 + 2 + 4);

        const auto thumbnail_offset = static_cast<std::uint32_t>(tiff.size() + 2 + 12 * 2 + 4);
        append_u16(tiff, 2);
        append_tiff_tag(tiff, 0x0201, 4, 1, thumbnail_offset);
        append_tiff_tag(tiff, 0x0202, 4, 1, static_cast<std::uint32_t>(thumbnail.size()));
        append_u32(tiff, 0);
        tiff.insert(tiff.end(), thumbnail.begin(), thumbnail.end());

        std::vector<std::uint8_t> app1 = {'E', 'x', 'i', 'f', 0, 0};
        app1.insert(app1.end(), tiff.begin(), tiff.end());
        EXPECT_LE(app1.size() + 2, 65535u);
        std::vector<std::uint8_t> result = {0xff, 0xd8, 0xff, 0xe1};
        result.push_back(static_cast<std::uint8_t>((app1.size() + 2) >> 8));
        result.push_back(static_cast<std::uint8_t>(app1.size() + 2));
        result.insert(result.end(), app1.begin(), app1.end());
        result.insert(result.end(), primary.begin() + 2, primary.end());
        return result;
    }

    std::filesystem::path write_jpeg_for_test(const std::string_view name,
                                              const int width,
                                              const int height,
                                              std::vector<std::uint8_t>& pixels) {
        const auto path = std::filesystem::temp_directory_path() / name;
        EXPECT_TRUE(lfs::core::save_img_data(
            path, std::make_tuple(pixels.data(), width, height, 3)));
        return path;
    }

    std::vector<std::uint8_t> decode_jpeg_pixels(const std::vector<std::uint8_t>& encoded,
                                                 int& width,
                                                 int& height) {
        auto [decoded, decoded_width, decoded_height, channels] =
            lfs::core::load_image_from_memory(encoded.data(), encoded.size());
        EXPECT_NE(decoded, nullptr);
        EXPECT_EQ(channels, 3);
        width = decoded_width;
        height = decoded_height;
        std::vector<std::uint8_t> pixels(
            decoded, decoded + static_cast<std::size_t>(width) * height * channels);
        lfs::core::free_image(decoded);
        return pixels;
    }

} // namespace

TEST(ImageIoTest, ConvertsSixteenBitPngMemoryToUint8) {
    const auto path = std::filesystem::temp_directory_path() / "lfs_image_io_memory16.png";
    const std::vector<std::uint16_t> samples = {0, 257, 32768, 65535};
    ASSERT_TRUE(lfs::core::save_png(path, samples.data(), 2, 2, 1, 16, 0));
    const auto encoded = read_file(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    auto [decoded, width, height, channels] =
        lfs::core::load_image_from_memory(encoded.data(), encoded.size());
    ASSERT_NE(decoded, nullptr);
    ASSERT_EQ(width, 2);
    ASSERT_EQ(height, 2);
    ASSERT_EQ(channels, 3);
    EXPECT_EQ(decoded[0], 0);
    EXPECT_EQ(decoded[3], 1);
    EXPECT_EQ(decoded[6], 128);
    EXPECT_EQ(decoded[9], 255);
    lfs::core::free_image(decoded);
}

TEST(ImageIoTest, ThumbnailJpegUsesScaledDecode) {
    const auto path = unique_temp_path("thumbnail", ".jpg");
    constexpr int width = 1024;
    constexpr int height = 768;
    std::vector<std::uint8_t> source(static_cast<std::size_t>(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto offset = (static_cast<std::size_t>(y) * width + x) * 3;
            source[offset + 0] = static_cast<std::uint8_t>(x * 255 / (width - 1));
            source[offset + 1] = static_cast<std::uint8_t>(y * 255 / (height - 1));
            source[offset + 2] = static_cast<std::uint8_t>((x + y) * 255 / (width + height - 2));
        }
    }
    ASSERT_NE(stbi_write_jpg(path.string().c_str(), width, height, 3, source.data(), 95), 0);

    auto [full, full_width, full_height, full_channels] = lfs::core::load_image(path);
    auto [thumb, thumb_width, thumb_height, thumb_channels] =
        lfs::core::load_image_thumbnail(path, 256);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_NE(full, nullptr);
    ASSERT_NE(thumb, nullptr);
    EXPECT_EQ(full_width, width);
    EXPECT_EQ(full_height, height);
    EXPECT_EQ(full_channels, 3);
    EXPECT_LE(std::max(thumb_width, thumb_height), 256);
    EXPECT_EQ(thumb_channels, 3);
    double mean_absolute_error = 0.0;
    for (int y = 0; y < thumb_height; ++y) {
        const double source_y = (y + 0.5) * full_height / thumb_height - 0.5;
        const double sy = std::clamp(source_y, 0.0, static_cast<double>(full_height - 1));
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(full_height - 1, y0 + 1);
        const double fy = sy - y0;
        for (int x = 0; x < thumb_width; ++x) {
            const double source_x = (x + 0.5) * full_width / thumb_width - 0.5;
            const double sx = std::clamp(source_x, 0.0, static_cast<double>(full_width - 1));
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(full_width - 1, x0 + 1);
            const double fx = sx - x0;
            for (int channel = 0; channel < 3; ++channel) {
                const auto at = [&](const int px, const int py) {
                    return static_cast<double>(full[(static_cast<std::size_t>(py) * full_width + px) * 3 + channel]);
                };
                const double top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                const double bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                const auto expected = static_cast<unsigned char>(std::lround(top * (1.0 - fy) + bottom * fy));
                const auto actual = thumb[(static_cast<std::size_t>(y) * thumb_width + x) * 3 + channel];
                mean_absolute_error += std::abs(static_cast<double>(actual) - expected) / 255.0;
            }
        }
    }
    mean_absolute_error /= static_cast<double>(thumb_width) * thumb_height * 3;
    EXPECT_LE(mean_absolute_error, 2.0 / 255.0);
    lfs::core::free_image(full);
    lfs::core::free_image(thumb);
}

TEST(ImageIoTest, LoadsJpegThumbnailWithDctScaling) {
    const auto path = std::filesystem::temp_directory_path() / "lfs_image_io_thumbnail.jpg";
    constexpr int width = 1024;
    constexpr int height = 512;
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 3, 127);
    ASSERT_NE(stbi_write_jpg(path.string().c_str(), width, height, 3, pixels.data(), 90), 0);

    auto [decoded, decoded_width, decoded_height, channels] =
        lfs::core::load_image_thumbnail(path, 128);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_NE(decoded, nullptr);
    EXPECT_EQ(decoded_width, 128);
    EXPECT_EQ(decoded_height, 64);
    EXPECT_EQ(channels, 3);
    lfs::core::free_image(decoded);
}

// Fails if a thumbnail decode reduces below the requested size or skips a reduction that still covers it.
TEST(ImageIoTest, JpegScaleDenominatorKeepsThumbnailResolution) {
    using lfs::core::image_codecs::jpeg_scale_denominator;
    EXPECT_EQ(jpeg_scale_denominator(5187, 512), 8u);
    EXPECT_EQ(jpeg_scale_denominator(2000, 512), 2u);
    EXPECT_EQ(jpeg_scale_denominator(1023, 512), 2u);
    EXPECT_EQ(jpeg_scale_denominator(1022, 512), 1u);
    EXPECT_EQ(jpeg_scale_denominator(300, 512), 1u);
}

// Catches a preview footprint that misses source pixels a preview pixel reads. A 160 -> 128 resample blends two
// source columns into each preview column, and a 1/2-scaled JPEG decode reads its whole 16-pixel 4:2:0 MCU, not
// the 4-pixel box its two decoded taps cover.
TEST(ImageIoTest, DctPreviewFootprintHoldsEverySourcePixelThePreviewReads) {
    std::error_code ec;
    lfs::core::PreviewFootprint footprint;
    {
        const auto path = unique_temp_path("footprint", ".png");
        const std::vector<std::uint8_t> gray(static_cast<std::size_t>(160) * 160 * 3, 127);
        ASSERT_TRUE(lfs::core::save_png(path, gray.data(), 160, 160, 3, 8, 0));
        auto [preview, width, height, channels] = lfs::core::load_image_dct_preview(path, 128, &footprint);
        std::filesystem::remove(path, ec);
        ASSERT_NE(preview, nullptr);
        lfs::core::free_image(preview);
        ASSERT_EQ(width, 128);
        ASSERT_EQ(height, 128);
    }
    EXPECT_EQ(footprint.source_width, 160);
    EXPECT_EQ(footprint.source_height, 160);
    ASSERT_EQ(footprint.columns.size(), 128u);
    EXPECT_EQ(footprint.columns[64], (std::array<int, 2>{80, 81}));
    EXPECT_EQ(footprint.columns[65], (std::array<int, 2>{81, 82}));
    EXPECT_EQ(footprint.columns[66], (std::array<int, 2>{82, 83}));
    EXPECT_EQ(footprint.rows, footprint.columns);

    constexpr int kWidth = 512;
    constexpr int kHeight = 384;
    constexpr int kPreviewWidth = 128;
    constexpr int kPreviewHeight = 96;
    const auto preview_of = [&](const std::vector<std::uint8_t>& pixels) {
        const auto path = unique_temp_path("footprint", ".jpg");
        EXPECT_NE(stbi_write_jpg(path.string().c_str(), kWidth, kHeight, 3, pixels.data(), 90), 0);
        auto [preview, width, height, channels] = lfs::core::load_image_dct_preview(path, kPreviewWidth, &footprint);
        std::filesystem::remove(path, ec);
        EXPECT_EQ(width, kPreviewWidth);
        EXPECT_EQ(height, kPreviewHeight);
        std::vector<std::uint8_t> result;
        if (preview && width == kPreviewWidth && height == kPreviewHeight)
            result.assign(preview, preview + static_cast<std::size_t>(width) * height * 3);
        lfs::core::free_image(preview);
        return result;
    };
    const auto column = [](const std::vector<std::uint8_t>& preview, const int x) {
        std::vector<std::uint8_t> values;
        for (int y = 0; y < kPreviewHeight; ++y)
            for (int c = 0; c < 3; ++c)
                values.push_back(preview[(static_cast<std::size_t>(y) * kPreviewWidth + x) * 3 + c]);
        return values;
    };

    std::vector<std::uint8_t> source(static_cast<std::size_t>(kWidth) * kHeight * 3);
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x) {
            const auto offset = (static_cast<std::size_t>(y) * kWidth + x) * 3;
            source[offset + 0] = static_cast<std::uint8_t>(x * 37 + y * 11);
            source[offset + 1] = static_cast<std::uint8_t>((x * 13) ^ (y * 7));
            source[offset + 2] = static_cast<std::uint8_t>((x + y) * 3);
        }
    const auto original = preview_of(source);
    ASSERT_FALSE(original.empty());
    // Decoded at 1/2, preview column 37 resamples decoded columns 74 and 75: source columns 148..151 of MCU 144..159.
    constexpr int kColumn = 37;
    EXPECT_EQ(footprint.source_width, kWidth);
    EXPECT_EQ(footprint.source_height, kHeight);
    ASSERT_EQ(footprint.columns.size(), static_cast<std::size_t>(kPreviewWidth));
    const auto [first, last] = footprint.columns[kColumn];
    EXPECT_EQ(first, 144);
    EXPECT_EQ(last, 159);

    auto outside = source;
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
            if (x < first || x > last)
                for (int c = 0; c < 3; ++c) {
                    auto& value = outside[(static_cast<std::size_t>(y) * kWidth + x) * 3 + c];
                    value = static_cast<std::uint8_t>(255 - value);
                }
    const auto rewritten = preview_of(outside);
    ASSERT_FALSE(rewritten.empty());
    EXPECT_EQ(column(rewritten, kColumn), column(original, kColumn)) << "the preview read a pixel outside its footprint";
    EXPECT_NE(column(rewritten, kColumn + 8), column(original, kColumn + 8));
}

TEST(ImageIoTest, LoadsEmbeddedExifThumbnailAndReportsFastPath) {
    constexpr int thumbnail_width = 16;
    constexpr int thumbnail_height = 12;
    constexpr int primary_width = 32;
    constexpr int primary_height = 24;
    std::vector<std::uint8_t> thumbnail_pixels(
        static_cast<std::size_t>(thumbnail_width) * thumbnail_height * 3, 37);
    std::vector<std::uint8_t> primary_pixels(
        static_cast<std::size_t>(primary_width) * primary_height * 3, 211);
    const auto thumbnail_path = write_jpeg_for_test("lfs_image_io_embedded_thumb.jpg",
                                                    thumbnail_width,
                                                    thumbnail_height,
                                                    thumbnail_pixels);
    const auto primary_path = write_jpeg_for_test("lfs_image_io_embedded_primary.jpg",
                                                  primary_width,
                                                  primary_height,
                                                  primary_pixels);
    const auto encoded_thumbnail = read_file(thumbnail_path);
    const auto encoded_primary = add_exif_thumbnail(read_file(primary_path), encoded_thumbnail);
    {
        std::ofstream file(primary_path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(encoded_primary.data()),
                   static_cast<std::streamsize>(encoded_primary.size()));
    }

    bool used_exif = false;
    auto [decoded, width, height, channels] =
        lfs::core::load_image_thumbnail(primary_path, thumbnail_width, &used_exif);
    int reference_width = 0;
    int reference_height = 0;
    const auto expected = decode_jpeg_pixels(encoded_thumbnail, reference_width, reference_height);
    std::error_code ec;
    std::filesystem::remove(thumbnail_path, ec);
    std::filesystem::remove(primary_path, ec);

    ASSERT_TRUE(used_exif);
    ASSERT_NE(decoded, nullptr);
    ASSERT_EQ(width, thumbnail_width);
    ASSERT_EQ(height, thumbnail_height);
    ASSERT_EQ(reference_width, thumbnail_width);
    ASSERT_EQ(reference_height, thumbnail_height);
    ASSERT_EQ(channels, 3);
    EXPECT_TRUE(std::equal(decoded, decoded + expected.size(), expected.begin()));
    lfs::core::free_image(decoded);
}

TEST(ImageIoTest, ExifThumbnailWithoutExifUsesDecodeFallback) {
    constexpr int width = 32;
    constexpr int height = 16;
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 3, 91);
    const auto path = write_jpeg_for_test("lfs_image_io_no_exif.jpg", width, height, pixels);
    bool used_exif = true;
    auto [decoded, decoded_width, decoded_height, channels] =
        lfs::core::load_image_thumbnail(path, 8, &used_exif);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_FALSE(used_exif);
    ASSERT_NE(decoded, nullptr);
    EXPECT_EQ(decoded_width, 8);
    EXPECT_EQ(decoded_height, 4);
    EXPECT_EQ(channels, 3);
    lfs::core::free_image(decoded);
}

TEST(ImageIoTest, ExpandsEightBitPngToUint16) {
    const auto source_path = std::filesystem::path(PROJECT_ROOT_PATH) / "data/bicycle/images_4/_DSC8679.JPG";
    auto [source, source_width, source_height, source_channels] = lfs::core::load_image(source_path);
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(source_channels, 3);

    const auto path = std::filesystem::temp_directory_path() / "lfs_image_io_expand8.png";
    ASSERT_TRUE(lfs::core::save_png(path, source, source_width, source_height, source_channels, 8, 0));
    const auto pixel_count = static_cast<std::size_t>(source_width) * source_height * source_channels;

    auto [decoded, width, height, channels] = lfs::core::load_image_u16(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_NE(decoded, nullptr);
    ASSERT_EQ(width, source_width);
    ASSERT_EQ(height, source_height);
    ASSERT_EQ(channels, 3);
    for (std::size_t i = 0; i < pixel_count; ++i)
        ASSERT_EQ(decoded[i], static_cast<std::uint16_t>(static_cast<unsigned int>(source[i]) * 257u)) << "sample " << i;
    lfs::core::free_image(decoded);
    lfs::core::free_image(source);
}

TEST(ImageIoTest, GrayAlphaPathAndMemoryExpansionMatch) {
    const auto source_path = std::filesystem::path(PROJECT_ROOT_PATH) / "data/bicycle/images_4/_DSC8679.JPG";
    auto [source, source_width, source_height, source_channels] = lfs::core::load_image(source_path);
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(source_channels, 3);

    const auto path = std::filesystem::temp_directory_path() / "lfs_image_io_gray_alpha.png";
    const auto pixel_count = static_cast<std::size_t>(source_width) * source_height;
    std::vector<std::uint8_t> gray_alpha(pixel_count * 2);
    for (std::size_t i = 0; i < pixel_count; ++i) {
        const auto red = source[i * 3 + 0];
        const auto green = source[i * 3 + 1];
        const auto blue = source[i * 3 + 2];
        gray_alpha[i * 2 + 0] = static_cast<std::uint8_t>((299u * red + 587u * green + 114u * blue + 500u) / 1000u);
        gray_alpha[i * 2 + 1] = 200;
    }
    lfs::core::free_image(source);
    ASSERT_TRUE(lfs::core::save_png(path, gray_alpha.data(), source_width, source_height, 2, 8, 0));

    auto [from_path, path_width, path_height, path_channels] = lfs::core::load_image(path);
    ASSERT_NE(from_path, nullptr);
    ASSERT_EQ(path_channels, 3);
    const auto encoded = read_file(path);
    auto [from_memory, memory_width, memory_height, memory_channels] =
        lfs::core::load_image_from_memory(encoded.data(), encoded.size());
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_NE(from_memory, nullptr);
    EXPECT_EQ(path_width, source_width);
    EXPECT_EQ(path_height, source_height);
    EXPECT_EQ(memory_width, source_width);
    EXPECT_EQ(memory_height, source_height);
    EXPECT_EQ(memory_channels, 3);
    ASSERT_TRUE(std::equal(from_path, from_path + pixel_count * 3, from_memory));
    for (std::size_t i = 0; i < pixel_count; ++i)
        EXPECT_EQ(from_path[i * 3 + 2], (static_cast<unsigned int>(from_path[i * 3 + 0]) + from_path[i * 3 + 1]) / 2);

    lfs::core::free_image(from_path);
    lfs::core::free_image(from_memory);
}

TEST(ImageIoTest, DecodesTgaFromPathAndMemory) {
    const auto source_path = std::filesystem::path(PROJECT_ROOT_PATH) / "data/bicycle/images_4/_DSC8679.JPG";
    auto [source, source_width, source_height, source_channels] = lfs::core::load_image(source_path);
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(source_channels, 3);

    const auto path = std::filesystem::temp_directory_path() / "lfs_image_io.tga";
    ASSERT_NE(stbi_write_tga(path.string().c_str(), source_width, source_height, source_channels, source), 0);
    lfs::core::free_image(source);

    auto [from_path, path_width, path_height, path_channels] = lfs::core::load_image(path);
    ASSERT_NE(from_path, nullptr);
    const auto encoded = read_file(path);
    auto [from_memory, memory_width, memory_height, memory_channels] =
        lfs::core::load_image_from_memory(encoded.data(), encoded.size());
    const auto [probe_width, probe_height, probe_channels] = lfs::core::get_image_info(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_NE(from_memory, nullptr);
    EXPECT_EQ(path_width, source_width);
    EXPECT_EQ(path_height, source_height);
    EXPECT_EQ(path_channels, 3);
    EXPECT_EQ(memory_width, source_width);
    EXPECT_EQ(memory_height, source_height);
    EXPECT_EQ(memory_channels, 3);
    EXPECT_EQ(probe_width, source_width);
    EXPECT_EQ(probe_height, source_height);
    EXPECT_EQ(probe_channels, 3);
    EXPECT_TRUE(std::equal(from_path, from_path + static_cast<std::size_t>(source_width) * source_height * 3, from_memory));

    lfs::core::free_image(from_path);
    lfs::core::free_image(from_memory);
}

TEST(ImageIoTest, FloatTiffInferenceRangeNormalization) {
    const auto path = std::filesystem::temp_directory_path() / "lfs_image_io_float_range.tiff";
    write_float_tiff(path);
    auto [decoded, width, height, channels] = lfs::core::load_image_float(path);
    std::error_code ec;
    std::filesystem::remove(path, ec);

    ASSERT_NE(decoded, nullptr);
    ASSERT_EQ(width, 2);
    ASSERT_EQ(height, 1);
    ASSERT_EQ(channels, 1);
    const float max_channel = std::max(decoded[0], decoded[1]);
    const float scale = max_channel > 255.5f ? 1.0f / 65535.0f
                        : max_channel > 1.5f ? 1.0f / 255.0f
                                             : 1.0f;
    decoded[0] = std::clamp(decoded[0] * scale, 0.0f, 1.0f);
    decoded[1] = std::clamp(decoded[1] * scale, 0.0f, 1.0f);
    EXPECT_FLOAT_EQ(decoded[0], 128.0f / 255.0f);
    EXPECT_FLOAT_EQ(decoded[1], 64.0f / 255.0f);
    lfs::core::free_image_float(decoded);
}

TEST(ImageIoTest, TiffPhotometricAndUnspecifiedExtraSamplesVariants) {
    struct Case {
        std::uint16_t photometric;
        std::uint16_t samples;
        bool extra_sample;
        std::vector<std::uint16_t> expected;
    };
    const std::vector<Case> cases = {
        {1, 1, false, {0x1234, 0xFEDC}},
        {0, 1, false, {static_cast<std::uint16_t>(0xFFFF - 0x1234), static_cast<std::uint16_t>(0xFFFF - 0xFEDC)}},
        {2, 3, false, {0x1234, 0xFEDC, 0x2345, 0xABCD, 0x3456, 0x9876}},
        {2, 4, true, {0x1234, 0xFEDC, 0x2345, 0xABCD, 0x3456, 0x9876, 0x4567, 0x7654}},
        {2, 4, false, {0x1234, 0xFEDC, 0x2345, 0xABCD, 0x3456, 0x9876, 0x4567, 0x7654}},
        {0, 3, false, {0x1234, 0xFEDC, 0x2345, 0xABCD, 0x3456, 0x9876}},
    };
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto path = unique_temp_path("tiff_variant", ".tif");
        write_variant_tiff(path, cases[i].photometric, cases[i].samples, cases[i].extra_sample);
        auto [pixels, width, height, channels] = lfs::core::load_image_float(path);
        ASSERT_NE(pixels, nullptr) << "case " << i;
        ASSERT_EQ(width, 2);
        ASSERT_EQ(height, 1);
        ASSERT_EQ(channels, cases[i].samples);
        for (std::size_t j = 0; j < cases[i].expected.size(); ++j)
            EXPECT_FLOAT_EQ(pixels[j], cases[i].expected[j] / 65535.0f) << "case " << i;
        lfs::core::free_image_float(pixels);
        std::filesystem::remove(path);
    }
}

TEST(ImageIoTest, ExrPreservesLinearHdrAndHighBitdepthPaths) {
    const auto path = unique_temp_path("hdr", ".exr");
    write_float_exr(path);
    const auto [probe_width, probe_height, probe_channels] = lfs::core::get_image_info(path);
    EXPECT_EQ(probe_width, 2);
    EXPECT_EQ(probe_height, 1);
    EXPECT_EQ(probe_channels, 3);
    auto [rgba, width, height, channels] = lfs::core::load_image_float(path);
    ASSERT_NE(rgba, nullptr);
    EXPECT_EQ(width, 2);
    EXPECT_EQ(height, 1);
    EXPECT_EQ(channels, 4);
    const float expected[] = {-0.25f, 1.0f, 0.5f, 1.0f, 10.0f, 0.25f, 2.0f, 1.0f};
    for (size_t i = 0; i < std::size(expected); ++i)
        EXPECT_FLOAT_EQ(rgba[i], expected[i]);
    lfs::core::free_image_float(rgba);
    auto [rgb, rgb_width, rgb_height] = lfs::core::load_image_rgb_high_bitdepth(path);
    ASSERT_NE(rgb, nullptr);
    EXPECT_EQ(rgb_width, 2);
    EXPECT_EQ(rgb_height, 1);
    for (size_t p = 0; p < 2; ++p)
        for (size_t c = 0; c < 3; ++c)
            EXPECT_FLOAT_EQ(rgb[p * 3 + c], expected[p * 4 + c]);
    lfs::core::free_image_float(rgb);
    auto [gray, gray_width, gray_height] = lfs::core::load_image_gray_high_bitdepth(path);
    ASSERT_NE(gray, nullptr);
    EXPECT_EQ(gray_width, 2);
    EXPECT_EQ(gray_height, 1);
    EXPECT_FLOAT_EQ(gray[0], -0.25f);
    EXPECT_FLOAT_EQ(gray[1], 10.0f);
    lfs::core::free_image_float(gray);
    std::filesystem::remove(path);
}

std::vector<std::uint8_t> radiance_header(const std::string_view y_axis, const int height, const int width) {
    const std::string text = std::string("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n") + std::string(y_axis) +
                             " " + std::to_string(height) + " +X " + std::to_string(width) + "\n";
    return {text.begin(), text.end()};
}

void expect_radiance_loads(const std::filesystem::path& path, const int width, const int height,
                           const std::vector<float>& expected) {
    EXPECT_NO_THROW(lfs::rendering::probeEnvironmentImage(path));
    auto [pixels, decoded_width, decoded_height, channels] = lfs::core::load_image_float(path);
    ASSERT_NE(pixels, nullptr);
    EXPECT_EQ(decoded_width, width);
    EXPECT_EQ(decoded_height, height);
    EXPECT_EQ(channels, 3);
    ASSERT_EQ(expected.size(), static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(pixels[i], expected[i]) << i;
        EXPECT_TRUE(std::isfinite(pixels[i]));
    }
    lfs::core::free_image_float(pixels);
    lfs::rendering::releaseEnvironmentImageCache();
}

TEST(ImageIoTest, TruncatedRadianceHdrIsRejectedWithoutRejectingValidHdr) {
    const auto truncated_path = unique_temp_path("truncated", ".hdr");
    std::vector<std::uint8_t> truncated{
        '#', '?', 'R', 'A', 'D', 'I', 'A', 'N', 'C', 'E', '\n',
        'F', 'O', 'R', 'M', 'A', 'T', '=', '3', '2', '-', 'b', 'i', 't', '_', 'r', 'l', 'e', '_', 'r', 'g', 'b', 'e', '\n',
        '\n', '-', 'Y', ' ', '8', ' ', '+', 'X', ' ', '1', '6', '\n'};
    truncated.resize(308, 0);
    {
        std::ofstream file(truncated_path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(truncated.data()), static_cast<std::streamsize>(truncated.size()));
    }
    EXPECT_THROW(lfs::rendering::probeEnvironmentImage(truncated_path), std::runtime_error);
    auto [bad, bad_width, bad_height, bad_channels] = lfs::core::load_image_float(truncated_path);
    EXPECT_EQ(bad, nullptr);
    EXPECT_EQ(bad_width, 0);
    EXPECT_EQ(bad_height, 0);
    EXPECT_EQ(bad_channels, 0);
    lfs::core::free_image_float(bad);
    std::filesystem::remove(truncated_path);

    const auto write_hdr = [](const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(file.good());
    };
    const std::vector<float> flat_expected = [] {
        std::vector<float> values;
        const float row0[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1};
        const float row1[] = {1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0};
        values.insert(values.end(), std::begin(row0), std::end(row0));
        values.insert(values.end(), std::begin(row1), std::end(row1));
        return values;
    }();
    const auto flat_bytes = [] {
        auto bytes = radiance_header("-Y", 2, 4);
        const std::uint8_t rgbe[] = {
            128, 0, 0, 129, 0, 128, 0, 129, 0, 0, 128, 129, 128, 128, 128, 129,
            128, 128, 128, 129, 0, 0, 128, 129, 0, 128, 0, 129, 128, 0, 0, 129};
        bytes.insert(bytes.end(), std::begin(rgbe), std::end(rgbe));
        return bytes;
    }();
    const auto flat_path = unique_temp_path("flat", ".hdr");
    write_hdr(flat_path, flat_bytes);
    expect_radiance_loads(flat_path, 4, 2, flat_expected);
    std::filesystem::remove(flat_path);

    auto positive_y = radiance_header("+Y", 2, 4);
    positive_y.insert(positive_y.end(), flat_bytes.begin() + radiance_header("-Y", 2, 4).size(), flat_bytes.end());
    const auto positive_y_path = unique_temp_path("positive-y", ".hdr");
    write_hdr(positive_y_path, positive_y);
    expect_radiance_loads(positive_y_path, 4, 2, flat_expected);
    std::filesystem::remove(positive_y_path);

    auto trailing = flat_bytes;
    trailing.insert(trailing.end(), {'t', 'r', 'a', 'i', 'l', 'i', 'n', 'g'});
    const auto trailing_path = unique_temp_path("trailing", ".hdr");
    write_hdr(trailing_path, trailing);
    expect_radiance_loads(trailing_path, 4, 2, flat_expected);
    std::filesystem::remove(trailing_path);

    auto rle = radiance_header("-Y", 2, 8);
    const auto append_scanline = [](std::vector<std::uint8_t>& bytes, const std::uint8_t r,
                                    const std::uint8_t g, const std::uint8_t b) {
        bytes.insert(bytes.end(), {2, 2, 0, 8});
        bytes.insert(bytes.end(), {3, r, r, r, 133, r});
        bytes.insert(bytes.end(), {8, g, g, g, g, g, g, g, g});
        bytes.insert(bytes.end(), {136, b});
        bytes.insert(bytes.end(), {136, 129});
    };
    append_scanline(rle, 128, 0, 0);
    append_scanline(rle, 0, 128, 0);
    std::vector<float> rle_expected;
    for (int i = 0; i < 8; ++i)
        rle_expected.insert(rle_expected.end(), {1.0f, 0.0f, 0.0f});
    for (int i = 0; i < 8; ++i)
        rle_expected.insert(rle_expected.end(), {0.0f, 1.0f, 0.0f});
    const auto rle_path = unique_temp_path("rle", ".hdr");
    write_hdr(rle_path, rle);
    expect_radiance_loads(rle_path, 8, 2, rle_expected);
    auto rle_trailing = rle;
    rle_trailing.insert(rle_trailing.end(), 32, std::uint8_t{0xab});
    const auto rle_trailing_path = unique_temp_path("rle-trailing", ".hdr");
    write_hdr(rle_trailing_path, rle_trailing);
    expect_radiance_loads(rle_trailing_path, 8, 2, rle_expected);
    auto rle_positive_y = radiance_header("+Y", 2, 8);
    rle_positive_y.insert(rle_positive_y.end(), rle.begin() + radiance_header("-Y", 2, 8).size(), rle.end());
    const auto rle_positive_y_path = unique_temp_path("rle-positive-y", ".hdr");
    write_hdr(rle_positive_y_path, rle_positive_y);
    expect_radiance_loads(rle_positive_y_path, 8, 2, rle_expected);
    std::filesystem::remove(rle_path);
    std::filesystem::remove(rle_trailing_path);
    std::filesystem::remove(rle_positive_y_path);

    const auto valid_path = unique_temp_path("valid", ".hdr");
    const float pixels[] = {0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f};
    ASSERT_TRUE(stbi_write_hdr(valid_path.string().c_str(), 2, 1, 3, pixels));
    auto [valid, width, height, channels] = lfs::core::load_image_float(valid_path);
    ASSERT_NE(valid, nullptr);
    EXPECT_EQ(width, 2);
    EXPECT_EQ(height, 1);
    EXPECT_EQ(channels, 3);
    EXPECT_NEAR(valid[0], pixels[0], 0.02f);
    EXPECT_NEAR(valid[1], pixels[1], 0.02f);
    EXPECT_NEAR(valid[2], pixels[2], 0.02f);
    EXPECT_NEAR(valid[3], pixels[3], 0.02f);
    EXPECT_NEAR(valid[4], pixels[4], 0.02f);
    EXPECT_NEAR(valid[5], pixels[5], 0.02f);
    EXPECT_TRUE(std::isfinite(valid[0]) && std::isfinite(valid[5]));
    lfs::core::free_image_float(valid);
    std::filesystem::remove(valid_path);
}

TEST(ImageIoTest, GalleryEnvironmentValidatesBeforeAllocationAndPreservesFloats) {
    const auto path = unique_temp_path("gallery", ".lfsenv");
    std::vector<std::uint8_t> bytes{'L', 'F', 'S', 'E', 'N', 'V', '1', 0};
    append_u32(bytes, 1);
    append_u32(bytes, 1);
    append_u32(bytes, 0xbe800000); // -0.25
    append_u32(bytes, 0x3f800000); // 1
    append_u32(bytes, 0x41200000); // 10
    const auto write = [&](const std::vector<std::uint8_t>& value) {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(value.data()), value.size());
    };
    write(bytes);
    auto [pixels, width, height, channels] = lfs::core::load_image_float(path);
    ASSERT_NE(pixels, nullptr);
    EXPECT_EQ(width, 1);
    EXPECT_EQ(height, 1);
    EXPECT_EQ(channels, 3);
    EXPECT_FLOAT_EQ(pixels[0], -0.25f);
    EXPECT_FLOAT_EQ(pixels[1], 1.0f);
    EXPECT_FLOAT_EQ(pixels[2], 10.0f);
    lfs::core::free_image_float(pixels);
    for (int fault = 0; fault < 5; ++fault) {
        auto invalid = bytes;
        if (fault == 0)
            invalid.pop_back();
        if (fault == 1)
            invalid.push_back(0);
        if (fault == 2)
            invalid[0] = '?';
        if (fault == 3) {
            invalid[8] = 0xff;
            invalid[9] = 0xff;
        }
        if (fault == 4) {
            invalid[18] = 0xc0;
            invalid[19] = 0x7f;
        } // NaN
        write(invalid);
        auto [bad, w, h, c] = lfs::core::load_image_float(path);
        EXPECT_EQ(bad, nullptr) << fault;
        lfs::core::free_image_float(bad);
    }
    std::filesystem::remove(path);
}

// Catches the CUDA save path quantizing differently from the host path: a real image stretched past
// [0, 1] must write the same bytes whether it is saved from the GPU or from the CPU.
TEST(ImageIoTest, CudaImageSavesTheSameBytesAsTheHostImage) {
    const auto source_path = std::filesystem::path(PROJECT_ROOT_PATH) / "tests/data/nn/lpips_crop_a.png";
    auto [source, width, height, channels] = lfs::core::load_image(source_path);
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(channels, 3);
    const auto plane = static_cast<std::size_t>(width) * height;
    std::vector<float> planes(plane * 3);
    for (std::size_t pixel = 0; pixel < plane; ++pixel)
        for (std::size_t c = 0; c < 3; ++c)
            planes[c * plane + pixel] = static_cast<float>(source[pixel * 3 + c]) / 212.0f - 0.1f;
    lfs::core::free_image(source);
    const lfs::core::TensorShape shape{3, static_cast<std::size_t>(height), static_cast<std::size_t>(width)};
    const auto host = lfs::core::Tensor::from_vector(planes, shape, lfs::core::Device::CPU);
    const auto device = lfs::core::Tensor::from_vector(planes, shape, lfs::core::Device::CUDA);

    const auto host_path = std::filesystem::temp_directory_path() / "lfs_image_io_host_save.png";
    const auto device_path = std::filesystem::temp_directory_path() / "lfs_image_io_device_save.png";
    lfs::core::save_image(host_path, host);
    lfs::core::save_image(device_path, device);
    auto host_loaded = lfs::core::load_image(host_path);
    auto device_loaded = lfs::core::load_image(device_path);
    std::error_code ec;
    std::filesystem::remove(host_path, ec);
    std::filesystem::remove(device_path, ec);

    auto* const host_bytes = std::get<0>(host_loaded);
    auto* const device_bytes = std::get<0>(device_loaded);
    ASSERT_NE(host_bytes, nullptr);
    ASSERT_NE(device_bytes, nullptr);
    EXPECT_EQ(std::get<1>(device_loaded), width);
    EXPECT_EQ(std::get<2>(device_loaded), height);
    std::size_t clipped = 0;
    for (std::size_t i = 0; i < plane * 3; ++i) {
        clipped += host_bytes[i] == 0 || host_bytes[i] == 255;
        ASSERT_EQ(device_bytes[i], host_bytes[i]) << "sample " << i;
    }
    EXPECT_GT(clipped, 0u);
    lfs::core::free_image(host_bytes);
    lfs::core::free_image(device_bytes);
}
