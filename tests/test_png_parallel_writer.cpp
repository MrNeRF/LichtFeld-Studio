/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_codecs.hpp"
#include "core/image_io.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace {
    std::filesystem::path real_photo() {
        return std::filesystem::path(PROJECT_ROOT_PATH) / "data" / "bicycle" / "images_2" / "_DSC8679.JPG";
    }

    std::vector<std::uint8_t> decoded_pixels(const std::filesystem::path& path, const bool alpha, int& channels) {
        auto [pixels, width, height, decoded_channels] =
            alpha ? lfs::core::load_image_with_alpha(path) : lfs::core::load_image(path);
        channels = decoded_channels;
        std::vector<std::uint8_t> out(pixels, pixels + static_cast<std::size_t>(width) * height * decoded_channels);
        lfs::core::free_image(pixels);
        return out;
    }
} // namespace

// Catches a striped PNG stream that does not decode to the written pixels: broken stripe joins,
// wrong row filters or a bad combined checksum. Gray covers the single-stripe case.
TEST(ParallelPngWriter, RoundTripsARealPhotoExactly) {
    if (!std::filesystem::exists(real_photo())) {
        GTEST_SKIP() << "missing " << real_photo();
    }
    auto [rgb_pixels, width, height, rgb_channels] = lfs::core::load_image(real_photo());
    ASSERT_EQ(rgb_channels, 3);
    const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
    ASSERT_GE(pixel_count, std::size_t{1} << 20) << "the photo must take the parallel path";
    const std::vector<std::uint8_t> rgb(rgb_pixels, rgb_pixels + pixel_count * 3);
    lfs::core::free_image(rgb_pixels);

    std::vector<std::uint8_t> gray(pixel_count);
    std::vector<std::uint8_t> rgba(pixel_count * 4);
    for (std::size_t i = 0; i < pixel_count; ++i) {
        gray[i] = rgb[i * 3];
        rgba[i * 4 + 0] = rgb[i * 3 + 0];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
        rgba[i * 4 + 3] = rgb[i * 3 + 1];
    }

    const auto dir = std::filesystem::temp_directory_path() / "png_parallel_writer";
    std::filesystem::create_directories(dir);
    for (const int channels : {1, 3, 4}) {
        SCOPED_TRACE(channels);
        const auto& source = channels == 1 ? gray : channels == 3 ? rgb
                                                                  : rgba;
        const auto path = dir / ("photo_" + std::to_string(channels) + ".png");
        std::string error;
        ASSERT_TRUE(lfs::core::image_codecs::write_png(path, source.data(), width, height, channels, 8, 6,
                                                       std::string("parallel writer test"), error))
            << error;

        int decoded_channels = 0;
        const auto decoded = decoded_pixels(path, channels == 4, decoded_channels);
        ASSERT_EQ(decoded.size(), pixel_count * static_cast<std::size_t>(decoded_channels));
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < pixel_count; ++i) {
            for (int c = 0; c < decoded_channels; ++c) {
                const std::uint8_t expected = channels == 1 ? gray[i] : source[i * channels + c];
                mismatches += decoded[i * decoded_channels + c] != expected;
            }
        }
        EXPECT_EQ(mismatches, 0u);
    }
    std::filesystem::remove_all(dir);
}

TEST(ParallelPngWriter, RoundTrips16BitDepthAndNormalMaps) {
    constexpr int width = 1024;
    constexpr int height = 1024;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    std::vector<std::uint16_t> gray16(pixels);
    std::vector<std::uint16_t> rgb16(pixels * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * width + x;
            gray16[i] = static_cast<std::uint16_t>((x * 61 + y * 131) & 0xFFFF);
            rgb16[i * 3 + 0] = static_cast<std::uint16_t>((x * 64 + y) & 0xFFFF);
            rgb16[i * 3 + 1] = static_cast<std::uint16_t>((y * 64 + x * 3) & 0xFFFF);
            rgb16[i * 3 + 2] = static_cast<std::uint16_t>((65535 - ((x + y) * 17)) & 0xFFFF);
        }
    }

    const auto dir = std::filesystem::temp_directory_path() / "png_parallel_writer_16bit";
    std::filesystem::create_directories(dir);
    for (const int level : {0, 1, 6}) {
        for (const int channels : {1, 3}) {
            SCOPED_TRACE(std::to_string(channels) + "ch_lvl" + std::to_string(level));
            const auto& source = channels == 1 ? gray16 : rgb16;
            const auto path = dir / ("img16_" + std::to_string(channels) + "_" + std::to_string(level) + ".png");
            std::string error;
            ASSERT_TRUE(lfs::core::image_codecs::write_png(path, source.data(), width, height, channels, 16, level,
                                                           std::string("16-bit parallel test"), error))
                << error;
            auto [decoded_ptr, dw, dh, dc] = lfs::core::load_image_u16(path);
            ASSERT_NE(decoded_ptr, nullptr);
            EXPECT_EQ(dw, width);
            EXPECT_EQ(dh, height);
            std::size_t mismatches = 0;
            for (std::size_t i = 0; i < pixels; ++i) {
                for (int c = 0; c < dc; ++c) {
                    const std::uint16_t expected = channels == 1 ? gray16[i] : rgb16[i * 3 + c];
                    mismatches += decoded_ptr[i * static_cast<std::size_t>(dc) + c] != expected;
                }
            }
            lfs::core::free_image(decoded_ptr);
            EXPECT_EQ(mismatches, 0u);
        }
    }
    std::filesystem::remove_all(dir);
}
