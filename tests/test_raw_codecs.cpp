/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/camera_raw.hpp"
#include "core/image_codecs.hpp"
#include "core/image_raw.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace codecs = lfs::core::image_codecs;
namespace {
    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;
    constexpr int WHITE = 16383; // 14-bit sensor

    // Uncompressed little-endian Bayer DNG whose camera space equals linear sRGB.
    std::vector<std::uint8_t> make_dng(const std::function<int(int, int)>& sample, const bool as_shot_neutral = true,
                                       const int WIDTH = ::WIDTH, const int HEIGHT = ::HEIGHT) {
        struct Entry {
            std::uint16_t tag, type;
            std::uint32_t count;
            std::vector<std::uint8_t> bytes;
        };
        const auto put = [](std::vector<std::uint8_t>& out, const std::uint32_t value, const int bytes) {
            for (int i = 0; i < bytes; ++i)
                out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
        };
        const auto shorts = [&](const std::uint16_t tag, const std::vector<int>& values) {
            Entry entry{tag, 3, static_cast<std::uint32_t>(values.size()), {}};
            for (const int value : values)
                put(entry.bytes, static_cast<std::uint32_t>(value), 2);
            return entry;
        };
        const auto longs = [&](const std::uint16_t tag, const std::uint32_t value) {
            Entry entry{tag, 4, 1, {}};
            put(entry.bytes, value, 4);
            return entry;
        };
        const auto rationals = [&](const std::uint16_t tag, const std::uint16_t type, const std::vector<int>& numerators) {
            Entry entry{tag, type, static_cast<std::uint32_t>(numerators.size()), {}};
            for (const int value : numerators) {
                put(entry.bytes, static_cast<std::uint32_t>(value), 4);
                put(entry.bytes, 10000, 4);
            }
            return entry;
        };
        const auto text = [](const std::uint16_t tag, const std::string& value) {
            Entry entry{tag, 2, static_cast<std::uint32_t>(value.size() + 1), {value.begin(), value.end()}};
            entry.bytes.push_back(0);
            return entry;
        };
        constexpr std::uint32_t PIXELS_AT = 1024;
        std::vector<Entry> entries{
            longs(254, 0), longs(256, static_cast<std::uint32_t>(WIDTH)), longs(257, static_cast<std::uint32_t>(HEIGHT)), shorts(258, {16}), shorts(259, {1}),
            shorts(262, {32803}), text(271, "Test"), text(272, "Synthetic"), longs(273, PIXELS_AT), shorts(277, {1}),
            longs(278, static_cast<std::uint32_t>(HEIGHT)), longs(279, static_cast<std::uint32_t>(WIDTH * HEIGHT * 2)), shorts(284, {1}), shorts(33421, {2, 2}),
            Entry{33422, 1, 4, {0, 1, 1, 2}}, Entry{50706, 1, 4, {1, 4, 0, 0}}, text(50708, "Test Synthetic"),
            shorts(50717, {WHITE}),
            rationals(50721, 10, {32405, -15371, -4985, -9693, 18760, 416, 556, -2040, 10572}),
            rationals(50728, 5, {10000, 10000, 10000}), shorts(50778, {21})};
        if (!as_shot_neutral)
            std::erase_if(entries, [](const Entry& entry) { return entry.tag == 50728; });
        std::vector<std::uint8_t> file{'I', 'I', 42, 0, 8, 0, 0, 0};
        put(file, static_cast<std::uint32_t>(entries.size()), 2);
        std::vector<std::uint8_t> heap;
        const auto heap_at = static_cast<std::uint32_t>(8 + 2 + entries.size() * 12 + 4);
        for (const auto& entry : entries) {
            put(file, entry.tag, 2);
            put(file, entry.type, 2);
            put(file, entry.count, 4);
            if (entry.bytes.size() <= 4) {
                auto value = entry.bytes;
                value.resize(4);
                file.insert(file.end(), value.begin(), value.end());
            } else {
                put(file, heap_at + static_cast<std::uint32_t>(heap.size()), 4);
                heap.insert(heap.end(), entry.bytes.begin(), entry.bytes.end());
                if (heap.size() % 2)
                    heap.push_back(0);
            }
        }
        put(file, 0, 4);
        file.insert(file.end(), heap.begin(), heap.end());
        EXPECT_LE(file.size(), PIXELS_AT);
        file.resize(PIXELS_AT);
        for (int y = 0; y < HEIGHT; ++y)
            for (int x = 0; x < WIDTH; ++x)
                put(file, static_cast<std::uint32_t>(sample(x, y)), 2);
        return file;
    }

    class RawCodec : public ::testing::Test {
    protected:
        fs::path path_ = fs::temp_directory_path() /
                         ("lfs-raw-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".DNG");
        void TearDown() override {
            std::error_code error;
            fs::remove(path_, error);
        }
        void write(const std::vector<std::uint8_t>& bytes) {
            std::ofstream(path_, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        std::array<int, 3> center_of_flat(const int level) {
            write(make_dng([=](int, int) { return level; }));
            codecs::Image image;
            std::string error;
            EXPECT_TRUE(codecs::decode(path_, image, error)) << error;
            if (image.data.empty())
                return {-1, -1, -1};
            const auto* pixel = reinterpret_cast<const std::uint16_t*>(image.data.data()) +
                                (std::size_t(image.height / 2) * image.width + image.width / 2) * 3;
            return {pixel[0], pixel[1], pixel[2]};
        }
    };
    double srgb(const double linear) {
        return linear <= 0.0031308 ? linear * 12.92 : 1.055 * std::pow(linear, 1 / 2.4) - 0.055;
    }

    TEST_F(RawCodec, ProbeAndDecodeAgreeOnSixteenBitRgb) {
        write(make_dng([](const int x, int) { return x * 200; }));
        codecs::Probe probe;
        codecs::Image image;
        std::string error;
        ASSERT_TRUE(codecs::probe(path_, probe, error)) << error;
        ASSERT_TRUE(codecs::decode(path_, image, error)) << error;
        EXPECT_EQ(probe.sample_type, codecs::SampleType::UInt16);
        EXPECT_EQ(image.sample_type, codecs::SampleType::UInt16);
        EXPECT_EQ(probe.width, WIDTH);
        EXPECT_EQ(probe.height, HEIGHT);
        EXPECT_EQ(image.width, probe.width);
        EXPECT_EQ(image.height, probe.height);
        EXPECT_EQ(image.channels, 3);
    }

    // Exposure must depend on the sensor value only, never on the photo's own maximum.
    TEST_F(RawCodec, FlatFramesFollowTheSrgbCurveWithoutPerImageScaling) {
        for (const int level : {164, 2949, 8192, 13000, 16000}) {
            const auto pixel = center_of_flat(level);
            for (const int channel : pixel)
                EXPECT_NEAR(channel / 65535.0, srgb(level / double(WHITE)), 0.002) << level;
        }
    }

    TEST_F(RawCodec, NeighboringFourteenBitLevelsStayDistinct) {
        for (const int level : {40, 1000, 8000, 16000})
            EXPECT_LT(center_of_flat(level)[1], center_of_flat(level + 1)[1]) << level;
    }

    TEST_F(RawCodec, BufferTargetsMatchTheOwningDecode) {
        write(make_dng([](const int x, const int y) { return 500 + x * 150 + y * 100; }));
        codecs::Image image;
        std::string error;
        ASSERT_TRUE(codecs::decode(path_, image, error)) << error;
        const auto* expected = reinterpret_cast<const std::uint16_t*>(image.data.data());
        const std::size_t samples = std::size_t{WIDTH} * HEIGHT * 3;
        std::vector<std::uint16_t> wide(samples);
        std::vector<std::uint8_t> narrow(samples);
        codecs::DecodeTarget wide_target{3, codecs::SampleType::UInt16, wide.data()};
        codecs::DecodeTarget narrow_target{3, codecs::SampleType::UInt8, narrow.data()};
        codecs::Probe info;
        ASSERT_TRUE(codecs::decode_to_buffer(path_, wide_target, info, error)) << error;
        ASSERT_TRUE(codecs::decode_to_buffer(path_, narrow_target, info, error)) << error;
        for (std::size_t i = 0; i < samples; ++i) {
            ASSERT_EQ(wide[i], expected[i]);
            ASSERT_EQ(narrow[i], std::lround(expected[i] / 257.0));
        }
    }

    // Without a recorded white balance, a gray patch must not depend on its surroundings.
    TEST_F(RawCodec, MissingWhiteBalanceDoesNotFollowThePhotoContent) {
        const auto gray_patch = [&](const int red_surroundings) {
            const auto sample = [=](const int x, const int y) {
                const bool patch = x >= 24 && x < 40 && y >= 16 && y < 32;
                return !patch && x % 2 == 0 && y % 2 == 0 ? red_surroundings : 3000;
            };
            write(make_dng(sample, false));
            codecs::Image image;
            std::string error;
            EXPECT_TRUE(codecs::decode(path_, image, error)) << error;
            if (image.data.empty())
                return std::array<int, 3>{-1, -1, red_surroundings};
            const auto* pixel = reinterpret_cast<const std::uint16_t*>(image.data.data()) + (24 * WIDTH + 32) * 3;
            return std::array<int, 3>{pixel[0], pixel[1], pixel[2]};
        };
        EXPECT_EQ(gray_patch(3000), gray_patch(12000));
    }

    TEST_F(RawCodec, PreviewDecodeUsesHalfSizeAndReportsIt) {
        write(make_dng([](const int x, int) { return x * 200; }));
        codecs::DecodeFootprint x, y;
        std::vector<std::uint8_t> pixels(std::size_t{WIDTH} * HEIGHT * 3);
        codecs::DecodeTarget target{3, codecs::SampleType::UInt8, pixels.data(), nullptr, nullptr, WIDTH / 2, &x, &y};
        codecs::Probe info;
        std::string error;
        ASSERT_TRUE(codecs::decode_to_buffer(path_, target, info, error)) << error;
        EXPECT_EQ(info.width, WIDTH / 2);
        EXPECT_EQ(info.height, HEIGHT / 2);
        EXPECT_EQ(x.source, WIDTH);
        EXPECT_EQ(y.source, HEIGHT);
        EXPECT_EQ(x.scale, 2);
    }

    TEST_F(RawCodec, BrokenFilesFailWithoutTouchingTheResult) {
        auto bytes = make_dng([](int, int) { return 1000; });
        bytes.resize(600);
        write(bytes);
        codecs::Image image{7, 7, 7, codecs::SampleType::UInt8, {}};
        std::string error;
        std::vector<std::uint8_t> preview;
        EXPECT_FALSE(codecs::read_raw_preview_jpeg(path_, preview, error));
        // Headers intact, most of the sensor data missing.
        constexpr int LARGE = 1024;
        bytes = make_dng([](int, int) { return 1000; }, true, LARGE, LARGE);
        write(bytes);
        EXPECT_TRUE(codecs::decode(path_, image, error)) << error;
        bytes.resize(bytes.size() / 4);
        write(bytes);
        image = {7, 7, 7, codecs::SampleType::UInt8, {}};
        EXPECT_FALSE(codecs::decode(path_, image, error));
        EXPECT_NE(error.find("Camera RAW"), std::string::npos);
        EXPECT_EQ(image.width, 7);
        write({1, 2, 3});
        EXPECT_FALSE(codecs::decode(path_, image, error));
        EXPECT_FALSE(error.empty());
        EXPECT_EQ(image.width, 7);
    }

    TEST(CameraRawExtension, IgnoresCaseAndOtherFormats) {
        for (const auto* name : {"a.CR2", "a.cr3", "b.Arw", "c.NEF", "d.dng", "e.3FR", "f.IIQ"})
            EXPECT_TRUE(lfs::core::is_camera_raw_file(name)) << name;
        for (const auto* name : {"a.jpg", "a.tiff", "cr2", "a.cr2.jpg", "a"})
            EXPECT_FALSE(lfs::core::is_camera_raw_file(name)) << name;
    }
} // namespace
