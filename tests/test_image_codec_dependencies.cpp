/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/image_codecs.hpp"
#include "core/native_fs.hpp"
#include "long_path_test_support.hpp"
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <iterator>
#include <jpeglib.h>
#include <png.h>
#include <stdexcept>
#include <vector>
#include <zlib.h>

namespace {
    namespace codec = lfs::core::image_codecs;

    struct PngMetadataReader {
        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png ? png_create_info_struct(png) : nullptr;
        ~PngMetadataReader() {
            if (png)
                png_destroy_read_struct(&png, &info, nullptr);
        }
    };
    struct PngMetadataInput {
        const std::vector<std::uint8_t>& bytes;
        std::size_t offset = 0;
    };
    void read_metadata_bytes(png_structp png, png_bytep output, png_size_t size) {
        auto* input = static_cast<PngMetadataInput*>(png_get_io_ptr(png));
        if (size > input->bytes.size() - input->offset)
            png_error(png, "Truncated PNG metadata");
        std::memcpy(output, input->bytes.data() + input->offset, size);
        input->offset += size;
    }
    bool read_metadata_info(png_structp png, png_infop info) {
        if (setjmp(png_jmpbuf(png)))
            return false;
        png_read_info(png, info);
        return true;
    }
    std::string read_png_comment(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file), {}};
        PngMetadataReader reader;
        if (!reader.png || !reader.info)
            throw std::runtime_error("Could not allocate PNG metadata reader");
        PngMetadataInput input{bytes};
        png_set_read_fn(reader.png, &input, read_metadata_bytes);
        if (!read_metadata_info(reader.png, reader.info))
            throw std::runtime_error("Could not read PNG metadata");
        png_textp text = nullptr;
        const int count = png_get_text(reader.png, reader.info, &text, nullptr);
        for (int i = 0; i < count; ++i) {
            if (std::strcmp(text[i].key, "Comment") == 0)
                return text[i].text;
        }
        return {};
    }
    TEST(ProductionDependencies, HeadersMatchRuntimeBackend) {
        EXPECT_STREQ(zlibVersion(), ZLIB_VERSION);
    }
    TEST(ProductionDependencies, StockZlibStreamsAndChecksumsRemainCompatible) {
        // Independently generated with Python's stock zlib.compress(b"hello", 6).
        std::vector<std::uint8_t> encoded{0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15};
        std::vector<std::uint8_t> decoded(5);
        uLongf size = static_cast<uLongf>(decoded.size());
        ASSERT_EQ(uncompress(decoded.data(), &size, encoded.data(), static_cast<uLong>(encoded.size())), Z_OK);
        EXPECT_EQ(decoded, (std::vector<std::uint8_t>{'h', 'e', 'l', 'l', 'o'}));
        encoded.back() ^= 1;
        size = static_cast<uLongf>(decoded.size());
        EXPECT_EQ(uncompress(decoded.data(), &size, encoded.data(), static_cast<uLong>(encoded.size())), Z_DATA_ERROR);
        EXPECT_EQ(crc32(0, reinterpret_cast<const Bytef*>("123456789"), 9), 0xcbf43926u);
        EXPECT_EQ(adler32(1, reinterpret_cast<const Bytef*>("Wikipedia"), 9), 0x11e60398u);
    }
    struct TemporaryDirectory {
        std::filesystem::path path = std::filesystem::temp_directory_path() /
                                     ("lfs-codec-evaluation-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        TemporaryDirectory() {
            if (!std::filesystem::create_directory(path))
                throw std::runtime_error("temporary directory already exists");
        }
        ~TemporaryDirectory() {
            std::error_code error;
            lfs::core::native_fs::remove_all(path, error);
        }
    };
    TEST(ProductionImagePaths, PngJpegAndTiffRoundTripLongUnicodePaths) {
        namespace fs = lfs::core::native_fs;
#ifdef LFS_REQUIRE_LONG_PATHS_DISABLED
        ASSERT_EQ(fs::process_long_paths_enabled(), std::optional<bool>(false));
#endif
        TemporaryDirectory temporary;
        auto directory = temporary.path;
        for (int i = 0; i < 12; ++i)
            directory /= fs::path(u8"directory_\u6e2c\u8a66_01234567890123456789");
        fs::create_directories(directory);
        constexpr int width = 19, height = 17, channels = 3;
        std::vector<std::uint8_t> pixels(width * height * channels);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = static_cast<std::uint8_t>(i * 17);
        for (const auto* extension : {".png", ".jpg", ".tif"}) {
            SCOPED_TRACE(extension);
            auto path = directory / fs::path(u8"image_\u6e2c\u8a66");
            path += extension;
            std::string error;
            if (std::string(extension) == ".png")
                ASSERT_TRUE(codec::write_png(path, pixels.data(), width, height, channels, 8, 6, std::nullopt, error)) << error;
            else if (std::string(extension) == ".jpg")
                ASSERT_TRUE(codec::write_jpeg(path, pixels.data(), width, height, channels, 95, std::nullopt, error)) << error;
            else
                ASSERT_TRUE(codec::write_tiff(path, pixels.data(), width, height, channels, error)) << error;
            codec::Image image;
            ASSERT_TRUE(codec::decode(path, image, error)) << error;
            EXPECT_EQ(image.width, width);
            EXPECT_EQ(image.height, height);
            EXPECT_EQ(image.channels, channels);
            if (std::string(extension) != ".jpg")
                EXPECT_EQ(image.data, pixels);
        }
    }
    TEST(ProductionImagePaths, TiffErrorsNameTheCallersLongPath) {
        namespace fs = lfs::core::native_fs;
        TemporaryDirectory temporary;
        auto directory = temporary.path;
        for (int i = 0; i < 12; ++i)
            directory /= fs::path(u8"directory_\u6e2c\u8a66_01234567890123456789");
        fs::create_directories(directory);
        const auto path = directory / "corrupt.tif";
        {
            std::ofstream file(fs::native_path(path), std::ios::binary);
            file << "II*" << '\0' << "not a tiff directory";
        }
        codec::Image image;
        std::string error;
        ASSERT_FALSE(codec::decode(path, image, error));
        EXPECT_EQ(error.find(R"(\\?\)"), std::string::npos) << error;
    }

    TEST(ProductionPng, AllChannelsAndDepthsRoundTripWithCommentsAndUnicodePaths) {
        TemporaryDirectory temporary;
        for (int channels : {1, 2, 3, 4}) {
            for (int depth : {8, 16}) {
                for (int level : {0, 1, 6, 8, 9}) {
                    SCOPED_TRACE(::testing::Message() << channels << " channels depth=" << depth << " level=" << level);
                    constexpr int width = 19, height = 17;
                    const auto samples = std::size_t(width) * height * channels;
                    std::vector<std::uint8_t> bytes(samples * (depth / 8));
                    if (depth == 8) {
                        for (std::size_t i = 0; i < samples; ++i)
                            bytes[i] = static_cast<std::uint8_t>(i * 17);
                    } else {
                        for (std::size_t i = 0; i < samples; ++i) {
                            const auto value = static_cast<std::uint16_t>(i * 257 + 13);
                            std::memcpy(bytes.data() + i * 2, &value, 2);
                        }
                    }
                    const auto path = temporary.path / std::filesystem::path(u8"immagine-測試.png");
                    std::string error;
                    ASSERT_TRUE(codec::write_png(path, bytes.data(), width, height, channels, depth, level, "codec regression", error)) << error;
                    EXPECT_EQ(read_png_comment(path), "codec regression");
                    codec::Probe probe;
                    ASSERT_TRUE(codec::probe(path, probe, error)) << error;
                    EXPECT_EQ(probe.width, width);
                    EXPECT_EQ(probe.height, height);
                    EXPECT_EQ(probe.channels, channels);
                    codec::Image decoded;
                    ASSERT_TRUE(codec::decode(path, decoded, error)) << error;
                    EXPECT_EQ(decoded.channels, channels);
                    EXPECT_EQ(decoded.sample_type, depth == 8 ? codec::SampleType::UInt8 : codec::SampleType::UInt16);
                    EXPECT_EQ(decoded.data, bytes);
                }
            }
        }
    }
    TEST(ProductionPng, ConcurrentReadsAndCorruptedPayload) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "rgba.png";
        std::vector<std::uint8_t> bytes(std::size_t{257} * 129 * 4);
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = static_cast<std::uint8_t>(i * 17);
        std::string error;
        ASSERT_TRUE(codec::write_png(path, bytes.data(), 257, 129, 4, 8, 6, std::nullopt, error)) << error;
        std::vector<std::future<codec::Image>> jobs;
        jobs.reserve(8);
        for (int i = 0; i < 8; ++i) {
            jobs.emplace_back(std::async(std::launch::async, [&] {
                codec::Image image;
                std::string detail;
                if (!codec::decode(path, image, detail))
                    throw std::runtime_error(detail);
                return image;
            }));
        }
        for (auto& job : jobs)
            EXPECT_EQ(job.get().data, bytes);
        std::ifstream input(path, std::ios::binary);
        std::vector<std::uint8_t> encoded{std::istreambuf_iterator<char>(input), {}};
        encoded[encoded.size() / 2] ^= 0xff;
        codec::Image image;
        EXPECT_FALSE(codec::decode_memory(encoded.data(), encoded.size(), image, error));
        EXPECT_FALSE(error.empty());
        EXPECT_FALSE(codec::decode_memory(encoded.data(), 8, image, error));
    }
    TEST(ProductionJpeg, WriterReaderAndUnicodePaths) {
        TemporaryDirectory temporary;
        for (int channels : {1, 3}) {
            const int width = 19, height = 17;
            std::vector<std::uint8_t> bytes(std::size_t(width) * height * channels, 128);
            for (int quality : {1, 90, 95, 100}) {
                const auto path = temporary.path / std::filesystem::path(u8"frame-測試.jpg");
                std::string error;
                ASSERT_TRUE(codec::write_jpeg(path, bytes.data(), width, height, channels, quality, "evaluation", error)) << error;
                codec::Image decoded;
                ASSERT_TRUE(codec::decode(path, decoded, error)) << error;
                EXPECT_EQ(decoded.width, width);
                EXPECT_EQ(decoded.height, height);
                EXPECT_EQ(decoded.channels, channels);
                EXPECT_EQ(decoded.data, bytes);
            }
        }
    }
    TEST(ProductionPng, CorruptedDirectTargetsReportErrorsWithoutLeaking) {
        TemporaryDirectory temporary;
        const auto path = temporary.path / "rgb.png";
        std::vector<std::uint8_t> pixels(std::size_t{257} * 129 * 3, 128);
        std::string error;
        ASSERT_TRUE(codec::write_png(path, pixels.data(), 257, 129, 3, 8, 6, std::nullopt, error)) << error;
        std::ifstream input(path, std::ios::binary);
        std::vector<std::uint8_t> encoded{std::istreambuf_iterator<char>(input), {}};
        encoded[encoded.size() / 2] ^= 0xff;
        {
            std::ofstream output(path, std::ios::binary);
            output.write(reinterpret_cast<const char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
        }
        for (bool memory : {false, true}) {
            std::vector<std::uint8_t> buffer;
            codec::DecodeTarget target{3, codec::SampleType::UInt8};
            target.allocate = [](std::size_t size, void* user) -> void* {
                auto& bytes = *static_cast<std::vector<std::uint8_t>*>(user);
                bytes.resize(size);
                return bytes.data();
            };
            target.user = &buffer;
            codec::Probe probe;
            const bool success = memory ? codec::decode_memory_to_buffer(encoded.data(), encoded.size(), target, probe, error)
                                        : codec::decode_to_buffer(path, target, probe, error);
            EXPECT_FALSE(success);
            EXPECT_FALSE(error.empty());
        }
    }
    TEST(ProductionJpeg, InvalidInputAndUnwritablePathReportErrors) {
        TemporaryDirectory temporary;
        std::vector<std::uint8_t> rgb(std::size_t{19} * 17 * 3, 128);
        std::string error;
        EXPECT_FALSE(codec::write_jpeg(temporary.path / "invalid.jpg", nullptr, 19, 17, 3, 90, std::nullopt, error));
        EXPECT_FALSE(error.empty());
        EXPECT_FALSE(codec::write_jpeg(temporary.path / "invalid.jpg", rgb.data(), -1, 17, 3, 90, std::nullopt, error));
        EXPECT_FALSE(codec::write_jpeg(temporary.path / "invalid.jpg", rgb.data(), 19, 17, 4, 90, std::nullopt, error));
        EXPECT_FALSE(codec::write_jpeg(temporary.path / "invalid.jpg", rgb.data(), JPEG_MAX_DIMENSION + 1, 17, 3, 90, std::nullopt, error));
        EXPECT_FALSE(codec::write_jpeg(temporary.path / "missing" / "frame.jpg", rgb.data(), 19, 17, 3, 90, std::nullopt, error));
        EXPECT_FALSE(error.empty());
    }
    TEST(ProductionJpeg, ExplicitFullChromaPreservesSamplingAndOddDimensions) {
        TemporaryDirectory temporary;
        for (int quality : {1, 90, 91, 95, 100}) {
            for (bool full_chroma : {false, true}) {
                std::vector<std::uint8_t> rgb(std::size_t{19} * 17 * 3);
                for (std::size_t i = 0; i < rgb.size(); ++i)
                    rgb[i] = static_cast<std::uint8_t>(i * 17);
                const auto path = temporary.path / "sampling.jpg";
                std::string error;
                ASSERT_TRUE(codec::write_jpeg(path, rgb.data(), 19, 17, 3, quality, std::nullopt, error, full_chroma)) << error;
                std::ifstream file(path, std::ios::binary);
                std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(file), {}};
                jpeg_decompress_struct info{};
                jpeg_error_mgr jpeg_error{};
                info.err = jpeg_std_error(&jpeg_error);
                jpeg_create_decompress(&info);
                jpeg_mem_src(&info, bytes.data(), static_cast<unsigned long>(bytes.size()));
                EXPECT_EQ(jpeg_read_header(&info, TRUE), JPEG_HEADER_OK);
                EXPECT_EQ(info.image_width, 19u);
                EXPECT_EQ(info.image_height, 17u);
                EXPECT_EQ(info.comp_info[0].h_samp_factor, full_chroma ? 1 : 2);
                EXPECT_EQ(info.comp_info[0].v_samp_factor, full_chroma ? 1 : 2);
                jpeg_destroy_decompress(&info);
            }
        }
    }
    TEST(ProductionJpeg, ConcurrentEncodersHaveIndependentState) {
        TemporaryDirectory temporary;
        std::vector<std::uint8_t> rgb(std::size_t{19} * 17 * 3, 128);
        std::vector<std::future<bool>> jobs;
        jobs.reserve(8);
        for (int i = 0; i < 8; ++i) {
            jobs.emplace_back(std::async(std::launch::async, [&, i] {
                const auto path = temporary.path / (std::to_string(i) + ".jpg");
                std::string error;
                codec::Image decoded;
                return codec::write_jpeg(path, rgb.data(), 19, 17, 3, 95, std::nullopt, error, true) &&
                       codec::decode(path, decoded, error) && decoded.data == rgb;
            }));
        }
        for (auto& job : jobs)
            EXPECT_TRUE(job.get());
    }
#ifndef _WIN32
    TEST(ProductionPng, OutputFailuresReportErrorsWithoutLeaking) {
        if (!std::filesystem::exists("/dev/full"))
            GTEST_SKIP() << "/dev/full is unavailable";
        for (int dimension : {19, 257}) {
            std::vector<std::uint8_t> rgb(static_cast<std::size_t>(dimension) * dimension * 3);
            std::uint32_t state = 2710;
            for (auto& byte : rgb) {
                state = state * 1664525u + 1013904223u;
                byte = static_cast<std::uint8_t>(state >> 24);
            }
            std::string error;
            EXPECT_FALSE(codec::write_png("/dev/full", rgb.data(), dimension, dimension, 3, 8, 6, std::nullopt, error));
            EXPECT_FALSE(error.empty());
        }
    }
    TEST(ProductionJpeg, BufferedOutputFailuresReportErrors) {
        if (!std::filesystem::exists("/dev/full"))
            GTEST_SKIP() << "/dev/full is unavailable";
        std::vector<std::uint8_t> rgb(std::size_t{19} * 17 * 3, 128);
        std::string error;
        EXPECT_FALSE(codec::write_jpeg("/dev/full", rgb.data(), 19, 17, 3, 95, std::nullopt, error, true));
        EXPECT_FALSE(error.empty());
    }
#endif

    // Evaluation images and FLIP maps are written through these codecs. This executable has no long-path
    // manifest, so on Windows a writer or reader that hands the OS the plain path fails beyond 259 units.
    void round_trip_images_around_the_extended_path_switch(const std::filesystem::path& root) {
        using namespace lfs::test::long_paths;
        constexpr int width = 7, height = 5, channels = 3;
        std::vector<std::uint8_t> pixels(std::size_t(width) * height * channels);
        for (std::size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = static_cast<std::uint8_t>(i * 29);
        for (const auto length : kLengthsAroundExtendedPathSwitch) {
            for (const std::string extension : {".png", ".jpg", ".tif"}) {
                SCOPED_TRACE(::testing::Message() << length << extension);
                const auto path = with_native_length(root / unicode_folder() / std::to_string(length), length,
                                                     lfs::core::utf8_to_path("bild 🙂" + extension));
                ASSERT_EQ(path.native().size(), length);
                std::error_code created;
                lfs::core::native_fs::create_directories(path.parent_path(), created);
                ASSERT_FALSE(created) << created.message();
                std::string error;
                const bool written =
                    extension == ".png"   ? codec::write_png(path, pixels.data(), width, height, channels, 8, 6, std::nullopt, error)
                    : extension == ".jpg" ? codec::write_jpeg(path, pixels.data(), width, height, channels, 95, std::nullopt, error)
                                          : codec::write_tiff(path, pixels.data(), width, height, channels, error);
                ASSERT_TRUE(written) << error;
                codec::Probe probe;
                ASSERT_TRUE(codec::probe(path, probe, error)) << error;
                EXPECT_EQ(probe.width, width);
                EXPECT_EQ(probe.height, height);
                codec::Image decoded;
                ASSERT_TRUE(codec::decode(path, decoded, error)) << error;
                EXPECT_EQ(decoded.width, width);
                if (extension != ".jpg")
                    EXPECT_EQ(decoded.data, pixels);
            }
        }
    }

    TEST(ProductionCodecs, WritersAndReadersWorkOnBothSidesOfTheExtendedPathSwitch) {
        lfs::test::long_paths::LongPathDirectory temporary;
        round_trip_images_around_the_extended_path_switch(temporary.path);
    }

#ifdef _WIN32
    TEST(ProductionCodecs, WritersAndReadersWorkThroughANetworkShare) {
        const auto share = lfs::test::long_paths::network_share();
        if (!share) {
            if (lfs::test::long_paths::network_share_required()) {
                FAIL() << "LFS_TEST_UNC_ROOT and LFS_TEST_UNC_LOCAL must name a reachable network share";
            }
            GTEST_SKIP() << "No network share provisioned (LFS_TEST_UNC_ROOT, LFS_TEST_UNC_LOCAL)";
        }
        lfs::test::long_paths::LongPathDirectory run(share->local);
        round_trip_images_around_the_extended_path_switch(share->network / run.path.filename());
    }
#endif
    TEST(ProductionCodecs, MemoryEncodingPreservesBinaryMaskAndRejectsInvalidLayout) {
        const std::vector<std::uint8_t> pixels{0, 255, 255, 0, 0, 255};
        const auto encoded = codec::encode_png(pixels, 3, 2, 1);
        ASSERT_FALSE(encoded.empty());
        codec::Image image;
        std::string error;
        ASSERT_TRUE(codec::decode_memory(reinterpret_cast<const std::uint8_t*>(encoded.data()), encoded.size(), image, error)) << error;
        EXPECT_EQ(image.width, 3);
        EXPECT_EQ(image.height, 2);
        EXPECT_EQ(image.channels, 1);
        EXPECT_EQ(image.sample_type, codec::SampleType::UInt8);
        EXPECT_EQ(image.data, pixels);
        EXPECT_TRUE(codec::encode_png(pixels, 2, 2, 1).empty());
        EXPECT_TRUE(codec::encode_png(pixels, -3, 2, 1).empty());
        EXPECT_TRUE(codec::encode_png(pixels, 3, 2, 5).empty());
    }

    TEST(ProductionCodecs, MemoryEncodingRoundTripsGrayscaleGrayAlphaRgbAndRgba) {
        constexpr int width = 17;
        constexpr int height = 11;
        for (const int channels : {1, 2, 3, 4}) {
            std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * channels);
            for (std::size_t i = 0; i < pixels.size(); ++i)
                pixels[i] = static_cast<std::uint8_t>((i * 73u + static_cast<std::size_t>(channels) * 19u) & 0xffu);
            const auto encoded = codec::encode_png(pixels, width, height, channels);
            ASSERT_FALSE(encoded.empty()) << "channels=" << channels;
            codec::Image decoded;
            std::string error;
            ASSERT_TRUE(codec::decode_memory(reinterpret_cast<const std::uint8_t*>(encoded.data()),
                                             encoded.size(), decoded, error))
                << "channels=" << channels << " error=" << error;
            EXPECT_EQ(decoded.width, width);
            EXPECT_EQ(decoded.height, height);
            EXPECT_EQ(decoded.channels, channels);
            EXPECT_EQ(decoded.sample_type, codec::SampleType::UInt8);
            EXPECT_EQ(decoded.data, pixels);
        }
    }
} // namespace
