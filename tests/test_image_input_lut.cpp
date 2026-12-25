/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/undistort/undistort.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "cuda_backend_test.hpp"
#include "io/cache_image_loader.hpp"
#include "io/cuda/masked_image_fill.hpp"
#include "io/pipelined_image_loader.hpp"
#include "io/video/cube_lut.cuh"
#include "io/video/video_color.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace lfs::core;
using namespace lfs::io;

namespace {

    // Expands the lower part of the range eightfold and mixes channels. Rounding to 8 bits ahead of
    // it would move the result by up to four levels.
    std::shared_ptr<const video::CubeLut> steep_lut(const float gain = 8.0f) {
        constexpr int size = 33;
        std::vector<float> rgb;
        for (int b = 0; b < size; ++b)
            for (int g = 0; g < size; ++g)
                for (int r = 0; r < size; ++r) {
                    const auto expand = [&](const int level, const int other) {
                        return std::min(1.0f, gain * static_cast<float>(level) / (size - 1)) * 0.9f +
                               0.1f * static_cast<float>(other) / (size - 1);
                    };
                    rgb.insert(rgb.end(), {expand(r, g), expand(g, b), expand(b, r)});
                }
        return video::CubeLut::create(size, rgb);
    }

    std::vector<float> values_of(const Tensor& image) {
        const auto cpu = image.cpu().contiguous();
        if (cpu.dtype() == DataType::Float32)
            return cpu.to_vector();
        const auto bytes = cpu.to_vector_uint8();
        std::vector<float> values(bytes.size());
        std::ranges::transform(bytes, values.begin(), [](const uint8_t level) { return level / 255.0f; });
        return values;
    }

    // The LUT applied on the CPU to [3,H,W] values.
    std::vector<float> converted(const std::vector<float>& planes, const video::CubeLut& lut) {
        const auto view = video::cubeLutView(lut);
        const size_t pixels = planes.size() / 3;
        std::vector<float> result(planes.size());
        for (size_t i = 0; i < pixels; ++i) {
            const auto rgb = video::sampleCubeLut(view, {planes[i], planes[pixels + i], planes[2 * pixels + i]});
            result[i] = std::clamp(rgb.r, 0.0f, 1.0f);
            result[pixels + i] = std::clamp(rgb.g, 0.0f, 1.0f);
            result[2 * pixels + i] = std::clamp(rgb.b, 0.0f, 1.0f);
        }
        return result;
    }

    void expect_near(const Tensor& image, const std::vector<float>& expected, const float tolerance) {
        ASSERT_TRUE(image.is_valid());
        const auto actual = values_of(image);
        ASSERT_EQ(actual.size(), expected.size());
        float difference = 0.0f;
        for (size_t i = 0; i < actual.size(); ++i)
            difference = std::max(difference, std::abs(actual[i] - expected[i]));
        EXPECT_LE(difference, tolerance);
    }

    // An uncompressed float32 EXR; `planes` holds R, G, B and, with four channels, A.
    void write_exr(const std::filesystem::path& path, const std::vector<float>& planes, const int width, const int height,
                   const int channels) {
        std::string data;
        const auto word = [](std::string& out, const uint32_t value) {
            for (int shift = 0; shift < 32; shift += 8)
                out += static_cast<char>(value >> shift);
        };
        const auto text = [](std::string& out, const std::string_view value) { out.append(value).push_back('\0'); };
        const auto attribute = [&](const std::string_view name, const std::string_view type, const std::string& value) {
            text(data, name);
            text(data, type);
            word(data, static_cast<uint32_t>(value.size()));
            data += value;
        };
        // Channels are stored in alphabetical order.
        const std::string_view names = channels == 4 ? "ABGR" : "BGR";
        std::string list, window, one;
        for (const char name : names) {
            text(list, std::string_view(&name, 1));
            for (const uint32_t value : {2u, 0u, 1u, 1u}) // FLOAT, linear, no subsampling
                word(list, value);
        }
        list.push_back('\0');
        for (const int value : {0, 0, width - 1, height - 1})
            word(window, static_cast<uint32_t>(value));
        word(one, std::bit_cast<uint32_t>(1.0f));
        word(data, 20000630);
        word(data, 2);
        attribute("channels", "chlist", list);
        attribute("compression", "compression", std::string(1, '\0'));
        attribute("dataWindow", "box2i", window);
        attribute("displayWindow", "box2i", window);
        attribute("lineOrder", "lineOrder", std::string(1, '\0'));
        attribute("pixelAspectRatio", "float", one);
        attribute("screenWindowCenter", "v2f", std::string(8, '\0'));
        attribute("screenWindowWidth", "float", one);
        data.push_back('\0');
        const size_t row_bytes = static_cast<size_t>(width) * channels * sizeof(float);
        const size_t chunks = data.size() + static_cast<size_t>(height) * 8;
        for (int y = 0; y < height; ++y) {
            word(data, static_cast<uint32_t>(chunks + y * (row_bytes + 8)));
            word(data, 0);
        }
        const size_t pixels = static_cast<size_t>(width) * height;
        for (int y = 0; y < height; ++y) {
            word(data, static_cast<uint32_t>(y));
            word(data, static_cast<uint32_t>(row_bytes));
            for (const char name : names)
                for (int x = 0; x < width; ++x)
                    word(data, std::bit_cast<uint32_t>(planes[std::string_view("RGBA").find(name) * pixels + static_cast<size_t>(y) * width + x]));
        }
        std::ofstream(path, std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size()));
    }

    class ImageInputLutTest : public ::testing::Test {
    protected:
        static constexpr int kWidth = 96, kHeight = 64;
        // Half an 8-bit level and rounding noise.
        static constexpr float kByteTolerance = 0.51f / 255.0f;
        static constexpr float kFloatTolerance = 2.0f / 65535.0f;

        static void SetUpTestSuite() {
            directory_ = std::filesystem::temp_directory_path() /
                         ("lfs_image_input_lut_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            std::filesystem::create_directories(directory_);
            const size_t pixels = static_cast<size_t>(kWidth) * kHeight;
            std::vector<uint8_t> bytes(pixels * 3);
            std::vector<uint16_t> words(pixels * 3), rgba(pixels * 4, 65535);
            planes_.resize(pixels * 3);
            byte_planes_.resize(pixels * 3);
            for (int y = 0; y < kHeight; ++y)
                for (int x = 0; x < kWidth; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const double value = 0.06 + 0.05 * std::sin(0.11 * x + c) * std::cos(0.07 * y);
                        const size_t pixel = static_cast<size_t>(y) * kWidth + x;
                        words[pixel * 3 + c] = rgba[pixel * 4 + c] = static_cast<uint16_t>(value * 65535.0);
                        bytes[pixel * 3 + c] = static_cast<uint8_t>(value * 255.0);
                        planes_[c * pixels + pixel] = words[pixel * 3 + c] / 65535.0f;
                        byte_planes_[c * pixels + pixel] = bytes[pixel * 3 + c] / 255.0f;
                    }
            ASSERT_TRUE(save_png(png8(), bytes.data(), kWidth, kHeight, 3, 8, 1));
            ASSERT_TRUE(save_png(png16(), words.data(), kWidth, kHeight, 3, 16, 1));
            ASSERT_TRUE(save_png(rgba16(), rgba.data(), kWidth, kHeight, 4, 16, 1));
            save_image_u8(jpeg(), Tensor::from_blob(bytes.data(), {static_cast<size_t>(kHeight), static_cast<size_t>(kWidth), 3}, Device::CPU, DataType::UInt8), 95);
            ASSERT_TRUE(std::filesystem::is_regular_file(jpeg()));
        }

        static void TearDownTestSuite() {
            std::error_code ec;
            std::filesystem::remove_all(directory_, ec);
        }

        static std::filesystem::path png8() { return directory_ / "pattern8.png"; }
        static std::filesystem::path png16() { return directory_ / "pattern16.png"; }
        static std::filesystem::path rgba16() { return directory_ / "pattern16_alpha.png"; }
        static std::filesystem::path jpeg() { return directory_ / "pattern.jpg"; }

        static PipelinedLoaderConfig config() {
            PipelinedLoaderConfig result;
            result.jpeg_batch_size = 2;
            result.prefetch_count = 4;
            result.output_queue_size = 4;
            result.decoder_pool_size = 2;
            result.io_threads = 1;
            result.cold_process_threads = 1;
            result.max_cache_bytes = 64 * 1024 * 1024;
            return result;
        }

        static ReadyImage load(PipelinedImageLoader& loader, const size_t sequence_id, const std::filesystem::path& path,
                               const LoadParams& params, const bool alpha_as_mask = false) {
            ImageRequest request;
            request.sequence_id = sequence_id;
            request.path = path;
            request.params = params;
            request.extract_alpha_as_mask = alpha_as_mask;
            loader.prefetch({request});
            auto ready = loader.get();
            EXPECT_TRUE(ready.error.empty()) << ready.error;
            return ready;
        }

        static ReadyImage load(PipelinedImageLoader& loader, const size_t sequence_id, const std::filesystem::path& path,
                               const LoadParams& params, const bool alpha_as_mask, const UndistortParams& undistort) {
            ImageRequest request;
            request.sequence_id = sequence_id;
            request.path = path;
            request.params = params;
            request.params.undistort = request.undistort = &undistort;
            request.extract_alpha_as_mask = alpha_as_mask;
            loader.prefetch({request});
            auto ready = loader.get();
            EXPECT_TRUE(ready.error.empty()) << ready.error;
            return ready;
        }

        static inline std::filesystem::path directory_;
        static inline std::vector<float> planes_;      // png16() as [3,H,W]
        static inline std::vector<float> byte_planes_; // png8() as [3,H,W]
    };

} // namespace

// Also covers alpha used as mask, whose images take their own path through the loader.
TEST_F(ImageInputLutTest, SixteenBitImagesAreConvertedBeforeRounding) {
    const auto lut = steep_lut();
    const auto expected = converted(planes_, *lut);
    for (const bool bytes : {true, false}) {
        SCOPED_TRACE(bytes ? "u8" : "f32");
        const float tolerance = bytes ? kByteTolerance : kFloatTolerance;
        LoadParams params{.output_uint8 = bytes, .input_lut = lut};
        PipelinedImageLoader loader(config());
        expect_near(load(loader, 0, png16(), params).tensor, expected, tolerance);
        expect_near(load(loader, 1, rgba16(), params, true).tensor, expected, tolerance);
        params.skip_blob_cache = true;
        expect_near(loader.load_image_immediate(png16(), params), expected, tolerance);
        expect_near(CacheLoader::getInstance(false).load_cached_image(png16(), params), expected, tolerance);
    }
}

TEST_F(ImageInputLutTest, EightBitImagesAreConvertedByEveryLoader) {
    const auto lut = steep_lut();
    PipelinedImageLoader loader(config());
    auto& cache = CacheLoader::getInstance(false);
    const LoadParams plain{.skip_blob_cache = true};
    const LoadParams with_lut{.output_uint8 = true, .skip_blob_cache = true, .input_lut = lut};
    for (const auto& path : {png8(), jpeg()}) {
        SCOPED_TRACE(path.filename().string());
        const auto expected = path == png8() ? converted(byte_planes_, *lut)
                                             : converted(values_of(loader.load_image_immediate(path, plain)), *lut);
        // The two loaders may use different JPEG decoders, whose small differences the steep curve would enlarge.
        const auto cache_expected = path == png8() ? expected
                                                   : converted(values_of(cache.load_cached_image(path, plain)), *lut);
        expect_near(load(loader, path == png8() ? 0 : 1, path, with_lut).tensor, expected, kByteTolerance);
        expect_near(loader.load_image_immediate(path, with_lut), expected, kByteTolerance);
        expect_near(cache.load_cached_image(path, with_lut), cache_expected, kByteTolerance);
    }
}

// The ignored part of a masked photo is filled ahead of the conversion, which changes nothing in the kept part.
TEST_F(ImageInputLutTest, MaskedFillAppliesAheadOfTheConversion) {
    const auto lut = steep_lut();
    std::vector<uint8_t> keep(static_cast<size_t>(kWidth) * kHeight, 255);
    for (int y = 0; y < kHeight; ++y)
        std::fill_n(keep.begin() + static_cast<ptrdiff_t>(y) * kWidth, kWidth / 2, uint8_t{0});
    const MaskedImageFill fill{.mask = Tensor::from_blob(keep.data(), {static_cast<size_t>(kHeight), static_cast<size_t>(kWidth)}, Device::CPU, DataType::UInt8).clone()};
    LoadParams params{.masked_fill = &fill};
    const auto filled = values_of(load_rgb_image_cpu_decoded(png16(), params, true));
    ASSERT_NE(filled, planes_);
    params.input_lut = lut;
    expect_near(load_rgb_image_cpu_decoded(png16(), params, true), converted(filled, *lut), 1e-3f);
}

TEST_F(ImageInputLutTest, EveryLutHasItsOwnCacheEntry) {
    PipelinedImageLoader loader(config());
    size_t sequence = 0;
    const auto expect_load = [&](const std::shared_ptr<const video::CubeLut>& lut, const size_t cold, const size_t hot) {
        load(loader, sequence++, jpeg(), {.output_uint8 = true, .input_lut = lut});
        const auto stats = loader.get_stats();
        EXPECT_EQ(stats.cold_path_misses, cold) << sequence;
        EXPECT_EQ(stats.hot_path_hits, hot) << sequence;
    };
    expect_load(nullptr, 0, 1);
    expect_load(steep_lut(8.0f), 1, 1);
    expect_load(steep_lut(8.0f), 1, 2); // the same colors from another object
    expect_load(steep_lut(4.0f), 2, 2);
    expect_load(nullptr, 2, 3);
}

TEST_F(ImageInputLutTest, CachedJpegKeepsTheConvertedColors) {
    const auto lut = steep_lut();
    auto& cache = CacheLoader::getInstance(false);
    const LoadParams params{.output_uint8 = true, .input_lut = lut};
    const auto first = values_of(cache.load_cached_image(jpeg(), params));
    expect_near(cache.load_cached_image(jpeg(), params), first, 1.01f / 255.0f);
    const LoadParams plain{.output_uint8 = true};
    const auto original = values_of(cache.load_cached_image(jpeg(), plain));
    EXPECT_NE(original, first);
    cache.clear_cpu_cache();
}

// Training must see the same pixels in every epoch, whether they come from the file or from the cache.
TEST_F(ImageInputLutTest, ColdCachedAndEvictedLoadsAreIdentical) {
    const auto lut = steep_lut();
    for (const bool bytes : {true, false}) {
        const LoadParams params{.output_uint8 = bytes, .decode_16bit = !bytes, .input_lut = lut};
        for (const auto& path : {png8(), jpeg(), png16()}) {
            SCOPED_TRACE(path.filename().string() + (bytes ? " u8" : " f32"));
            const auto& other = path == png8() ? png16() : png8();
            PipelinedImageLoader roomy(config());
            const auto cold = values_of(load(roomy, 0, path, params).tensor);
            const auto entry_bytes = roomy.get_stats().jpeg_cache_bytes;
            EXPECT_EQ(values_of(load(roomy, 1, path, params).tensor), cold);
            EXPECT_EQ(values_of(roomy.load_image_immediate(path, params)), cold);
            ASSERT_GT(roomy.get_stats().hot_path_hits, 0u);
            load(roomy, 2, other, params);
            const auto other_bytes = roomy.get_stats().jpeg_cache_bytes - entry_bytes;
            ASSERT_GT(entry_bytes, 0u);
            ASSERT_GT(other_bytes, 0u);

            // Holds either converted image alone, but not both together, and never spills to disk.
            auto small = config();
            small.max_cache_bytes = std::max(entry_bytes, other_bytes);
            small.max_spill_bytes = 1;
            PipelinedImageLoader tight(small);
            EXPECT_EQ(values_of(load(tight, 0, path, params).tensor), cold);
            load(tight, 1, other, params);
            const auto misses = tight.get_stats().cold_path_misses;
            EXPECT_EQ(values_of(load(tight, 2, path, params).tensor), cold);
            EXPECT_GT(tight.get_stats().cold_path_misses, misses);
        }
    }
}

TEST_F(ImageInputLutTest, FloatImagesReachTheWholeLutDomain) {
    LFS_CUDA_CASE_OR_SKIP();
    constexpr int size = 33;
    std::vector<float> colors;
    for (int b = 0; b < size; ++b)
        for (int g = 0; g < size; ++g)
            for (int r = 0; r < size; ++r)
                for (const int level : {r, g, b})
                    colors.push_back(std::sqrt(static_cast<float>(level) / (size - 1)));
    const auto lut = video::CubeLut::create(size, colors, {0.0f, 0.0f, 0.0f}, {2.0f, 2.0f, 2.0f});

    const size_t pixels = static_cast<size_t>(kWidth) * kHeight;
    std::vector<float> rgba(pixels * 4, 1.0f);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < kHeight; ++y)
            for (int x = 0; x < kWidth; ++x)
                rgba[c * pixels + static_cast<size_t>(y) * kWidth + x] = static_cast<float>(1.0 + 0.9 * std::sin(0.09 * x + c) * std::cos(0.06 * y));
    const auto rgb_path = directory_ / "wide.exr";
    const auto rgba_path = directory_ / "wide_alpha.exr";
    write_exr(rgb_path, rgba, kWidth, kHeight, 3);
    write_exr(rgba_path, rgba, kWidth, kHeight, 4);

    const auto lens = compute_undistort_params(84, 81, kWidth / 2, kHeight / 2, kWidth, kHeight,
                                               Tensor::from_vector({-0.18f, 0.04f}, {2}, Device::CPU), {},
                                               CameraModelType::PINHOLE);
    const auto source = Tensor::from_blob(rgba.data(), {3, static_cast<size_t>(kHeight), static_cast<size_t>(kWidth)},
                                          Device::CPU, DataType::Float32)
                            .to(Device::CUDA);
    const auto undistorted = values_of(undistort_image(source, prepare_undistort_params(lens, kWidth, kHeight, 1, 0), nullptr));
    ASSERT_GT(std::ranges::max(undistorted), 1.5f);
    const std::vector<float> plain(rgba.begin(), rgba.begin() + static_cast<ptrdiff_t>(pixels * 3));

    for (const bool bytes : {true, false}) {
        const LoadParams params{.output_uint8 = bytes, .decode_float = !bytes, .input_lut = lut};
        for (const bool alpha : {false, true}) {
            SCOPED_TRACE(std::string(bytes ? "u8" : "f32") + (alpha ? " alpha as mask" : ""));
            const auto& path = alpha ? rgba_path : rgb_path;
            const float tolerance = bytes ? kByteTolerance : 1e-4f;
            PipelinedImageLoader loader(config());
            const auto cold = load(loader, 0, path, params, alpha);
            expect_near(cold.tensor, converted(plain, *lut), tolerance);
            const auto warped = load(loader, 1, path, params, alpha, lens);
            expect_near(warped.tensor, converted(undistorted, *lut), tolerance);
            if (alpha) {
                ASSERT_TRUE(cold.mask.has_value());
                EXPECT_FLOAT_EQ(std::ranges::min(values_of(*cold.mask)), 1.0f);
            }
            EXPECT_EQ(values_of(load(loader, 2, path, params, alpha).tensor), values_of(cold.tensor));
            EXPECT_EQ(values_of(load(loader, 3, path, params, alpha, lens).tensor), values_of(warped.tensor));
        }
        auto immediate = params;
        immediate.undistort = &lens;
        immediate.skip_blob_cache = true;
        const float tolerance = bytes ? kByteTolerance : 1e-4f;
        PipelinedImageLoader loader(config());
        expect_near(loader.load_image_immediate(rgb_path, immediate), converted(undistorted, *lut), tolerance);
        expect_near(CacheLoader::getInstance(false).load_cached_image(rgb_path, immediate), converted(undistorted, *lut), tolerance);
    }
}

// The training, evaluation and GT loaders each hold the LUT resolved at the start of the run.
TEST_F(ImageInputLutTest, OverwritingTheCubeFileMidRunChangesNothing) {
    const auto path = directory_ / "look.cube";
    const auto write = [&](const float gain) {
        std::ofstream file(path);
        file << "LUT_3D_SIZE 2\n";
        for (int i = 0; i < 8; ++i)
            file << gain * static_cast<float>(i & 1) << ' ' << gain * static_cast<float>(i >> 1 & 1) << ' '
                 << gain * static_cast<float>(i >> 2) << '\n';
    };
    write(0.5f);
    const auto lut = video::loadInputLut(path.string());
    const LoadParams params{.output_uint8 = true, .input_lut = lut};
    PipelinedImageLoader training(config());
    const auto first = values_of(load(training, 0, png16(), params).tensor);
    write(0.9f);
    EXPECT_FALSE(video::inputLutProblem(path.string()).has_value());
    EXPECT_EQ(values_of(load(training, 1, png16(), params).tensor), first);
    PipelinedImageLoader evaluation(config());
    EXPECT_EQ(values_of(evaluation.load_image_immediate(png16(), params)), first);

    const LoadParams edited{.output_uint8 = true, .input_lut = video::loadInputLut(path.string())};
    EXPECT_NE(edited.input_lut->contentHash(), lut->contentHash());
    EXPECT_NE(values_of(load(training, 2, png16(), edited).tensor), first);
}

TEST_F(ImageInputLutTest, SixteenBitImagesLeaveTheEightBitWarningForLater) {
    std::atomic<int> warnings{0};
    const auto handler = Logger::get().add_log_handler([&](const LogLevel level, const SourceSite&, const std::string_view message) {
        if (level == LogLevel::Warn && message.contains("input LUT converts 8-bit images"))
            ++warnings;
    });
    const LoadParams params{.output_uint8 = true, .skip_blob_cache = true, .input_lut = steep_lut()};
    PipelinedImageLoader loader(config());
    load(loader, 0, png16(), params);
    EXPECT_EQ(warnings.load(), 0);
    load(loader, 1, png8(), params);
    EXPECT_EQ(warnings.load(), 1);
    load(loader, 2, jpeg(), params);
    EXPECT_EQ(warnings.load(), 1);
    Logger::get().remove_log_handler(handler);
}

TEST_F(ImageInputLutTest, MixedOutputPrecisionSharedCacheDoesNotQuantizeFloat) {
    const auto lut = steep_lut();
    const LoadParams u8_params{.output_uint8 = true, .decode_16bit = false, .input_lut = lut};
    const LoadParams f32_params{.output_uint8 = false, .decode_16bit = true, .input_lut = lut};
    const LoadParams f32_uncached{.output_uint8 = false, .skip_blob_cache = true, .decode_16bit = true, .input_lut = lut};

    // 1. PipelinedImageLoader: priming the shared cache with output_uint8=true must not round a later float load.
    // The PNG case mixes decode+output precision; the JPEG case uses identical decode_16bit=false on both requests.
    PipelinedImageLoader loader(config());
    const auto expected_f32 = values_of(loader.load_image_immediate(png16(), f32_uncached));
    (void)load(loader, 0, png16(), u8_params);
    const auto after_u8_f32 = values_of(load(loader, 1, png16(), f32_params).tensor);
    EXPECT_EQ(after_u8_f32, expected_f32);

    const LoadParams jpg_u8{.output_uint8 = true, .input_lut = lut};
    const LoadParams jpg_f32{.output_uint8 = false, .input_lut = lut};
    const LoadParams jpg_f32_uncached{.output_uint8 = false, .skip_blob_cache = true, .input_lut = lut};
    const auto expected_ppl_jpg_f32 = values_of(loader.load_image_immediate(jpeg(), jpg_f32_uncached));
    (void)load(loader, 2, jpeg(), jpg_u8);
    const auto after_u8_ppl_jpg_f32 = values_of(load(loader, 3, jpeg(), jpg_f32).tensor);
    ASSERT_EQ(after_u8_ppl_jpg_f32.size(), expected_ppl_jpg_f32.size());
    float ppl_max_diff = 0.0f;
    for (size_t i = 0; i < expected_ppl_jpg_f32.size(); ++i)
        ppl_max_diff = std::max(ppl_max_diff, std::abs(after_u8_ppl_jpg_f32[i] - expected_ppl_jpg_f32[i]));
    EXPECT_LT(ppl_max_diff, 1e-4f);

    // 2. CacheLoader: priming jpeg_blob_cache_ with output_uint8=true on JPEG must not round a later float load.
    auto& cache = CacheLoader::getInstance(false);
    cache.clear_cpu_cache();
    const auto expected_jpg_f32 = values_of(cache.load_cached_image(jpeg(), jpg_f32_uncached));
    (void)cache.load_cached_image(jpeg(), jpg_u8);
    const auto after_u8_jpg_f32 = values_of(cache.load_cached_image(jpeg(), jpg_f32));
    ASSERT_EQ(after_u8_jpg_f32.size(), expected_jpg_f32.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < expected_jpg_f32.size(); ++i)
        max_diff = std::max(max_diff, std::abs(after_u8_jpg_f32[i] - expected_jpg_f32[i]));
    // 16-bit lossless JPEG2K round-trip stays within 1/65535 (~1.5e-5), whereas 8-bit bleed would exceed 1/510 (~2e-3).
    EXPECT_LT(max_diff, 1e-4f);
    cache.clear_cpu_cache();
}

TEST(ImageInputLutParamsTest, SettingRoundTripsAndOlderSettingsLoadWithoutOne) {
    param::LoadingParams params;
    params.input_lut = "builtin:sony-slog3";
    auto stored = params.to_json();
    EXPECT_EQ(param::LoadingParams::from_json(stored).input_lut, "builtin:sony-slog3");
    stored.erase("input_lut");
    EXPECT_TRUE(param::LoadingParams::from_json(stored).input_lut.empty());
}
