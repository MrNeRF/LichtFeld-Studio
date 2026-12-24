/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/image_io.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "io/nvcodec_image_loader.hpp"
#include "io/pipelined_image_loader.hpp"
#include "licht_test_support.hpp"
#include "training/dataset.hpp"

#include <gtest/gtest.h>
#include <limits>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <sstream>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace lfs::core;
using namespace lfs::io;

namespace {

    TEST(ResidualSampler, BoundedDeterministicPartialPass) {
        using lfs::training::residual_draws;
        std::vector<float> loss(100, 0.f);
        EXPECT_TRUE(residual_draws(loss, 60, 42).empty());
        std::fill_n(loss.begin(), 20, 1.f);
        loss.back() = std::numeric_limits<float>::quiet_NaN();
        EXPECT_TRUE(residual_draws(loss, 0, 42).empty());
        EXPECT_TRUE(residual_draws(loss, 100, 42).empty());
        const auto draws = residual_draws(loss, 60, 42);
        ASSERT_EQ(draws.size(), 60u);
        EXPECT_EQ(draws, residual_draws(loss, 60, 42));
        std::array<size_t, 100> counts{};
        for (size_t id : draws) {
            ASSERT_LT(id, counts.size());
            ++counts[id];
        }
        EXPECT_LE(*std::max_element(counts.begin(), counts.end()), 2u);
        const size_t hard = std::accumulate(counts.begin(), counts.begin() + 20, size_t{0});
        EXPECT_GT(hard, 20u);
        EXPECT_LT(hard, 60u);
    }

    class PipelinedImageLoaderTest : public ::testing::Test {
    protected:
        static std::uint64_t process_id() {
#ifdef _WIN32
            return static_cast<std::uint64_t>(_getpid());
#else
            return static_cast<std::uint64_t>(getpid());
#endif
        }

        static void SetUpTestSuite() {
            image_path_ = std::filesystem::path(TEST_DATA_DIR) /
                          "bicycle/images_4/_DSC8744.JPG";
            ASSERT_TRUE(std::filesystem::is_regular_file(image_path_)) << image_path_;
            mask_path_ = std::filesystem::temp_directory_path() /
                         ("lfs_pipelined_loader_bicycle_mask_" +
                          std::to_string(process_id()) + ".png");
            if (!std::filesystem::is_regular_file(mask_path_)) {
                auto [pixels, width, height, channels] = lfs::core::load_image(image_path_);
                const bool valid = pixels != nullptr && width > 0 && height > 0 && channels > 0;
                lfs::core::Tensor mask;
                if (valid) {
                    mask = lfs::core::Tensor::empty(
                        {static_cast<size_t>(height), static_cast<size_t>(width), size_t{1}},
                        lfs::core::Device::CPU, lfs::core::DataType::UInt8);
                    auto* target = mask.ptr<uint8_t>();
                    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
                        const size_t x = i % static_cast<size_t>(width);
                        target[i] = width > 1
                                        ? static_cast<uint8_t>((255u * x) /
                                                               static_cast<size_t>(width - 1))
                                        : uint8_t{0};
                    }
                }
                if (pixels)
                    lfs::core::free_image(pixels);
                ASSERT_TRUE(valid) << image_path_;
                ASSERT_NO_THROW(lfs::core::save_image(mask_path_, std::move(mask)));
            }
            ASSERT_TRUE(std::filesystem::is_regular_file(mask_path_)) << mask_path_;
        }

        static void TearDownTestSuite() {
            std::error_code ec;
            std::filesystem::remove(mask_path_, ec);
        }

        void SetUp() override {
            ASSERT_TRUE(std::filesystem::is_regular_file(image_path_)) << image_path_;
            ASSERT_TRUE(std::filesystem::is_regular_file(mask_path_)) << mask_path_;
        }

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

        ImageRequest request(const size_t sequence_id,
                             const int max_width,
                             const bool with_mask = true) const {
            ImageRequest result;
            result.sequence_id = sequence_id;
            result.path = image_path_;
            result.params.resize_factor = 1;
            result.params.max_width = max_width;
            if (with_mask) {
                result.mask_path = mask_path_;
            }
            return result;
        }

        static std::filesystem::path image_path_;
        static std::filesystem::path mask_path_;
    };

    std::filesystem::path PipelinedImageLoaderTest::image_path_;
    std::filesystem::path PipelinedImageLoaderTest::mask_path_;

    std::vector<float> mask_values(const ReadyImage& ready) {
        EXPECT_TRUE(ready.mask.has_value());
        if (!ready.mask) {
            return {};
        }
        return ready.mask->cpu().to_vector();
    }

} // namespace

TEST_F(PipelinedImageLoaderTest, LoadsRealImageAndMaskWithExpectedContract) {
    PipelinedImageLoader loader(config());
    loader.prefetch({request(7, 128)});
    const auto ready = loader.get();

    EXPECT_TRUE(ready.error.empty()) << ready.error;
    EXPECT_EQ(ready.sequence_id, 7u);
    ASSERT_TRUE(ready.tensor.is_valid());
    EXPECT_EQ(ready.tensor.device(), Device::CUDA);
    EXPECT_EQ(ready.tensor.dtype(), DataType::Float32);
    ASSERT_EQ(ready.tensor.shape().rank(), 3u);
    EXPECT_EQ(ready.tensor.shape()[0], 3u);
    EXPECT_LE(std::max(ready.tensor.shape()[1], ready.tensor.shape()[2]), 128u);

    ASSERT_TRUE(ready.mask.has_value());
    EXPECT_EQ(ready.mask->device(), Device::CUDA);
    EXPECT_EQ(ready.mask->dtype(), DataType::Float32);
    EXPECT_EQ(ready.mask->shape(),
              TensorShape({ready.tensor.shape()[1], ready.tensor.shape()[2]}));
    EXPECT_GE(ready.mask->min().item<float>(), 0.0f);
    EXPECT_LE(ready.mask->max().item<float>(), 1.0f);
}

// Fails if the warm-up builds no decoders, if a loader builds its own instead of sharing them, if either
// owner frees them while the other still holds them, or if they outlive both.
TEST_F(PipelinedImageLoaderTest, DecoderWarmupSharesDecodersInEitherLifetimeOrder) {
    const size_t base = NvCodecImageLoader::live_count();
    const auto decode = [this](PipelinedImageLoader& loader, const size_t sequence_id) {
        loader.prefetch({request(sequence_id, 0, false)});
        EXPECT_TRUE(loader.get().tensor.is_valid());
    };
    {
        auto warmup = std::make_unique<ImageDecoderWarmup>(config().decoder_pool_size);
        EXPECT_EQ(NvCodecImageLoader::live_count(), base + 1);
        PipelinedImageLoader loader(config());
        decode(loader, 0);
        EXPECT_EQ(NvCodecImageLoader::live_count(), base + 1);
        warmup.reset();
        EXPECT_EQ(NvCodecImageLoader::live_count(), base + 1);
        decode(loader, 1);
    }
    EXPECT_EQ(NvCodecImageLoader::live_count(), base);
    {
        ImageDecoderWarmup warmup(config().decoder_pool_size);
        for (size_t run = 0; run < 2; ++run) {
            PipelinedImageLoader loader(config());
            decode(loader, 2 + run);
        }
        EXPECT_EQ(NvCodecImageLoader::live_count(), base + 1);
    }
    EXPECT_EQ(NvCodecImageLoader::live_count(), base);
}

TEST_F(PipelinedImageLoaderTest, OriginalJpegUsesDirectDecodeWithoutColdReencoding) {
    for (const auto [high_precision, bypass] : {std::pair{false, false}, {true, false}, {false, true}}) {
        SCOPED_TRACE(::testing::Message() << "16-bit=" << high_precision << ", bypass=" << bypass);
        auto settings = config();
        settings.use_16bit_color = high_precision;
        PipelinedImageLoader loader(settings);
        auto input = request(0, 0, false);
        input.params.resize_factor = 1;
        input.params.output_uint8 = !high_precision;
        input.params.skip_blob_cache = bypass;
        loader.prefetch({input});
        const auto ready = loader.get();
        ASSERT_TRUE(ready.tensor.is_valid());
        EXPECT_EQ(ready.tensor.dtype(), high_precision ? DataType::Float32 : DataType::UInt8);
        const auto stats = loader.get_stats();
        EXPECT_EQ(stats.cold_path_misses, 0u);
        EXPECT_EQ(stats.cpu_decode_calls, 0u);
        input.sequence_id = 1;
        loader.prefetch({input});
        const auto repeated = loader.get();
        EXPECT_GE(loader.get_stats().hot_path_hits, 1u);
        EXPECT_EQ(ready.tensor.to(DataType::Float32).cpu().to_vector(),
                  repeated.tensor.to(DataType::Float32).cpu().to_vector());
        EXPECT_EQ(loader.get_stats().jpeg_cache_entries, bypass ? 0u : 1u);
        EXPECT_EQ(loader.get_stats().spill_cache_entries, 0u);
    }
}

TEST_F(PipelinedImageLoaderTest, UndistortedTrainingImageHitIsByteExact) {
    const auto [width, height, channels] = lfs::core::get_image_info(image_path_);
    ASSERT_GT(width, 0);
    ASSERT_GT(height, 0);
    ASSERT_GE(channels, 3);
    const float focal = 0.9765625f * static_cast<float>(width);
    const auto undistort = lfs::core::compute_undistort_params(
        focal, focal, 0.5f * width, 0.5f * height, width, height,
        Tensor::from_vector({0.10f, -0.33f, 0.85f}, {3}, Device::CPU),
        Tensor::from_vector({0.001f, -0.001f}, {2}, Device::CPU),
        CameraModelType::PINHOLE, 0.0f);

    LoadParams params;
    params.resize_factor = 1;
    params.max_width = 128;
    params.output_uint8 = true;
    params.undistort = &undistort;

    PipelinedImageLoader loader(config());
    const auto immediate = loader.load_image_immediate(image_path_, params);
    ASSERT_TRUE(immediate.is_valid());

    ImageRequest request;
    request.sequence_id = 1;
    request.path = image_path_;
    request.params = params;
    request.undistort = &undistort;
    loader.prefetch({request});
    const auto cold = loader.get();
    ASSERT_TRUE(cold.error.empty()) << cold.error;

    request.sequence_id = 2;
    loader.prefetch({request});
    const auto hit = loader.get();
    ASSERT_TRUE(hit.error.empty()) << hit.error;

    const auto expect_identical = [](const Tensor& lhs, const Tensor& rhs) {
        ASSERT_EQ(lhs.shape(), rhs.shape());
        ASSERT_EQ(lhs.dtype(), rhs.dtype());
        const auto lhs_cpu = lhs.cpu().contiguous();
        const auto rhs_cpu = rhs.cpu().contiguous();
        ASSERT_EQ(lhs_cpu.bytes(), rhs_cpu.bytes());
        EXPECT_EQ(std::memcmp(lhs_cpu.data_ptr(), rhs_cpu.data_ptr(), lhs_cpu.bytes()), 0);
    };
    const auto expect_jpeg_close = [](const Tensor& lhs, const Tensor& rhs) {
        ASSERT_EQ(lhs.shape(), rhs.shape());
        ASSERT_EQ(lhs.dtype(), rhs.dtype());
        const auto lhs_cpu = lhs.cpu().contiguous();
        const auto rhs_cpu = rhs.cpu().contiguous();
        ASSERT_EQ(lhs_cpu.bytes(), rhs_cpu.bytes());
        const auto* a = lhs_cpu.ptr<uint8_t>();
        const auto* b = rhs_cpu.ptr<uint8_t>();
        double sum_abs = 0.0;
        for (size_t i = 0; i < lhs_cpu.bytes(); ++i)
            sum_abs += std::abs(int(a[i]) - int(b[i]));
        const double mae = sum_abs / static_cast<double>(lhs_cpu.bytes());
        EXPECT_LT(mae, 2.5);
    };
    expect_identical(immediate, cold.tensor);

    expect_jpeg_close(cold.tensor, hit.tensor);
    expect_identical(hit.tensor, loader.load_image_immediate(image_path_, params));
    EXPECT_GT(loader.get_stats().hot_path_hits, 0u);
    EXPECT_LT(loader.get_stats().jpeg_cache_bytes, cold.tensor.bytes() / 2);

    auto settings = config();
    settings.max_cache_bytes = 64ULL << 20;
    settings.max_spill_bytes = 512ULL << 20;
    settings.derived_working_set_bytes = settings.max_cache_bytes;
    PipelinedImageLoader bounded(settings);
    bounded.prefetch({request});
    const auto first = bounded.get();
    ASSERT_TRUE(first.error.empty()) << first.error;
    expect_identical(first.tensor, cold.tensor);
    const auto stats = bounded.get_stats();
    EXPECT_EQ(stats.jpeg_cache_entries, 1u);
    EXPECT_EQ(stats.jpeg_cache_bytes, std::filesystem::file_size(image_path_));
    ++request.sequence_id;
    bounded.prefetch({request});
    const auto repeated = bounded.get();
    ASSERT_TRUE(repeated.error.empty()) << repeated.error;
    expect_identical(repeated.tensor, cold.tensor);
    EXPECT_EQ(bounded.get_stats().total_bytes_read, stats.total_bytes_read);
    EXPECT_EQ(bounded.get_stats().spill_cache_entries, 0u);
}

TEST_F(PipelinedImageLoaderTest, SpillEntriesRePromoteToRamAfterHostCacheRelease) {
    const auto [width, height, channels] = lfs::core::get_image_info(image_path_);
    ASSERT_GT(width, 0);
    ASSERT_GT(height, 0);
    ASSERT_GE(channels, 3);
    const float focal = 0.9765625f * static_cast<float>(width);
    const auto undistort = lfs::core::compute_undistort_params(
        focal, focal, 0.5f * width, 0.5f * height, width, height,
        Tensor::from_vector({0.10f, -0.33f, 0.85f}, {3}, Device::CPU),
        Tensor::from_vector({0.001f, -0.001f}, {2}, Device::CPU),
        CameraModelType::PINHOLE, 0.0f);

    auto settings = config();
    settings.min_spill_free_bytes = 0;
    PipelinedImageLoader loader(settings);

    ImageRequest request;
    request.sequence_id = 1;
    request.path = image_path_;
    request.params.resize_factor = 1;
    request.params.max_width = 256;
    request.params.output_uint8 = true;
    request.params.undistort = &undistort;
    request.undistort = &undistort;

    loader.prefetch({request});
    const auto cold = loader.get();
    ASSERT_TRUE(cold.error.empty()) << cold.error;
    const auto cached_stats = loader.get_stats();
    ASSERT_EQ(cached_stats.jpeg_cache_entries, 1u);
    ASSERT_EQ(cached_stats.spill_cache_entries, 0u);
    EXPECT_LT(cached_stats.jpeg_cache_bytes, cold.tensor.bytes() / 2);

    // Simulate checkpoint staging evicting cached images from RAM to run spill.
    const size_t released = loader.release_host_cache(cached_stats.jpeg_cache_bytes);
    ASSERT_GT(released, 0u);
    const auto spilled_stats = loader.get_stats();
    EXPECT_EQ(spilled_stats.jpeg_cache_entries, 0u);
    EXPECT_EQ(spilled_stats.spill_cache_entries, 1u);

    // Next visit reads from spill and re-promotes back to RAM when host RAM headroom allows.
    request.sequence_id = 2;
    loader.prefetch({request});
    const auto promoted = loader.get();
    ASSERT_TRUE(promoted.error.empty()) << promoted.error;
    const auto after_promote = loader.get_stats();
    EXPECT_GT(after_promote.total_bytes_read, spilled_stats.total_bytes_read);
    if (after_promote.jpeg_cache_entries == 1u) {
        EXPECT_EQ(after_promote.spill_cache_entries, 0u);
        request.sequence_id = 3;
        loader.prefetch({request});
        const auto ram_hit = loader.get();
        ASSERT_TRUE(ram_hit.error.empty()) << ram_hit.error;
        EXPECT_EQ(loader.get_stats().total_bytes_read, after_promote.total_bytes_read);
    }
}

// Catches decode-ahead changing what a load returns: with the image decoded ahead on the host, every CPU decode
// branch (8-bit, 16-bit, float for undistortion) must return exactly the image a plain load returns.
TEST_F(PipelinedImageLoaderTest, DecodeAheadReturnsTheSameImageAsAPlainLoad) {
    const auto [width, height, channels] = lfs::core::get_image_info(mask_path_);
    ASSERT_GT(width, 0);
    ASSERT_GT(height, 0);
    const float focal = 0.9765625f * static_cast<float>(width);
    const auto undistort = lfs::core::compute_undistort_params(
        focal, focal, 0.5f * width, 0.5f * height, width, height,
        Tensor::from_vector({0.10f, -0.33f, 0.85f}, {3}, Device::CPU),
        Tensor::from_vector({0.001f, -0.001f}, {2}, Device::CPU),
        CameraModelType::PINHOLE, 0.0f);
    LoadParams resized;
    resized.max_width = 16;
    resized.output_uint8 = false;
    LoadParams undistorted;
    undistorted.output_uint8 = true;
    undistorted.undistort = &undistort;

    for (const bool sixteen_bit : {false, true}) {
        auto settings = config();
        settings.use_16bit_color = sixteen_bit;
        for (const auto* params : {&resized, &undistorted}) {
            PipelinedImageLoader plain(settings);
            const auto expected = plain.load_image_immediate(mask_path_, *params).cpu().contiguous();

            PipelinedImageLoader ahead(settings);
            ahead.decode_ahead(image_path_, *params);
            ahead.decode_ahead(mask_path_, *params);
            const auto actual = ahead.load_image_immediate(mask_path_, *params).cpu().contiguous();
            ASSERT_EQ(actual.shape(), expected.shape());
            ASSERT_EQ(actual.dtype(), expected.dtype());
            EXPECT_EQ(std::memcmp(actual.data_ptr(), expected.data_ptr(), expected.bytes()), 0)
                << "16-bit " << sixteen_bit << ", undistorted " << (params == &undistorted);
            EXPECT_EQ(ahead.get_stats().cpu_decode_calls, plain.get_stats().cpu_decode_calls);
        }
    }
}

// Fails if a release frees nothing, spills a newer image before the oldest, or
// loses pixels on the way through the spill.
TEST_F(PipelinedImageLoaderTest, ReleaseHostCacheSpillsLeastRecentImagesFirst) {
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(image_path_.parent_path())) {
        if (entry.path().extension() == ".JPG")
            paths.push_back(entry.path());
    }
    std::ranges::sort(paths);
    ASSERT_GE(paths.size(), 3u);
    paths.resize(3);

    auto settings = config();
    settings.min_spill_free_bytes = 0;
    PipelinedImageLoader loader(settings);
    const auto load = [&loader](const size_t sequence_id, const std::filesystem::path& path) {
        ImageRequest input;
        input.sequence_id = sequence_id;
        input.path = path;
        input.params.resize_factor = 1;
        input.params.max_width = 0;
        input.params.output_uint8 = true;
        loader.prefetch({input});
        const auto ready = loader.get();
        EXPECT_TRUE(ready.error.empty()) << ready.error;
        return ready.tensor.to(DataType::Float32).cpu().to_vector();
    };

    std::vector<std::vector<float>> first_pass;
    for (size_t i = 0; i < paths.size(); ++i)
        first_pass.push_back(load(i, paths[i]));

    const auto cached = loader.get_stats();
    ASSERT_EQ(cached.jpeg_cache_entries, paths.size());
    const auto oldest_bytes = static_cast<size_t>(std::filesystem::file_size(paths.front()));

    EXPECT_EQ(loader.release_host_cache(1), oldest_bytes);
    const auto after_one = loader.get_stats();
    EXPECT_EQ(after_one.jpeg_cache_entries, paths.size() - 1);
    EXPECT_EQ(after_one.jpeg_cache_bytes, cached.jpeg_cache_bytes - oldest_bytes);
    EXPECT_EQ(after_one.spill_cache_entries, cached.spill_cache_entries + 1);

    EXPECT_EQ(loader.release_host_cache(cached.jpeg_cache_bytes), after_one.jpeg_cache_bytes);
    const auto after_all = loader.get_stats();
    EXPECT_EQ(after_all.jpeg_cache_entries, 0u);
    EXPECT_EQ(after_all.jpeg_cache_bytes, 0u);
    EXPECT_EQ(after_all.spill_cache_entries, cached.spill_cache_entries + paths.size());
    EXPECT_EQ(loader.release_host_cache(1), 0u);

    for (size_t i = 0; i < paths.size(); ++i)
        EXPECT_EQ(load(paths.size() + i, paths[i]), first_pass[i]) << paths[i];
}

// Fails if the run spill writes below its volume's free-space floor, or if an image it could not spill is lost
// instead of being decoded again.
TEST_F(PipelinedImageLoaderTest, ReleaseHostCacheNeverSpillsBelowTheFreeSpaceFloor) {
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(image_path_.parent_path())) {
        if (entry.path().extension() == ".JPG")
            paths.push_back(entry.path());
    }
    std::ranges::sort(paths);
    ASSERT_GE(paths.size(), 3u);
    paths.resize(3);

    auto settings = config();
    settings.min_spill_free_bytes = std::numeric_limits<std::uintmax_t>::max();
    PipelinedImageLoader loader(settings);
    const auto load = [&loader](const size_t sequence_id, const std::filesystem::path& path) {
        ImageRequest input;
        input.sequence_id = sequence_id;
        input.path = path;
        input.params.resize_factor = 1;
        input.params.max_width = 0;
        input.params.output_uint8 = true;
        loader.prefetch({input});
        const auto ready = loader.get();
        EXPECT_TRUE(ready.error.empty()) << ready.error;
        return ready.tensor.to(DataType::Float32).cpu().to_vector();
    };

    std::vector<std::vector<float>> first_pass;
    for (size_t i = 0; i < paths.size(); ++i)
        first_pass.push_back(load(i, paths[i]));
    const auto cached = loader.get_stats();
    ASSERT_EQ(cached.jpeg_cache_entries, paths.size());

    EXPECT_EQ(loader.release_host_cache(cached.jpeg_cache_bytes), cached.jpeg_cache_bytes);
    const auto released = loader.get_stats();
    EXPECT_EQ(released.jpeg_cache_entries, 0u);
    EXPECT_EQ(released.spill_cache_entries, 0u);
    EXPECT_EQ(released.spill_cache_bytes, 0u);

    for (size_t i = 0; i < paths.size(); ++i)
        EXPECT_EQ(load(paths.size() + i, paths[i]), first_pass[i]) << paths[i];
}

// Verifies that max_spill_bytes enforces a hard ceiling on run-spill disk usage via LRU eviction
// and actually unlinks evicted blobs while evicted keys cleanly fall back to source decode.
TEST_F(PipelinedImageLoaderTest, MaxSpillBytesEvictsOldestBlobsFromDisk) {
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(image_path_.parent_path())) {
        if (entry.path().extension() == ".JPG")
            paths.push_back(entry.path());
    }
    std::ranges::sort(paths);
    ASSERT_GE(paths.size(), 3u);
    paths.resize(3);

    const size_t s0 = static_cast<size_t>(std::filesystem::file_size(paths[0]));
    const size_t s1 = static_cast<size_t>(std::filesystem::file_size(paths[1]));
    const size_t s2 = static_cast<size_t>(std::filesystem::file_size(paths[2]));
    const size_t max_two = std::max({s0 + s1, s1 + s2, s0 + s2});
    const size_t all_three = s0 + s1 + s2;
    ASSERT_LT(max_two, all_three);

    auto settings = config();
    settings.max_cache_bytes = 1;
    settings.min_spill_free_bytes = 0;
    settings.max_spill_bytes = max_two;
    PipelinedImageLoader loader(settings);

    const auto load = [&loader](const size_t sequence_id, const std::filesystem::path& path) {
        ImageRequest input;
        input.sequence_id = sequence_id;
        input.path = path;
        input.params.resize_factor = 1;
        input.params.max_width = 0;
        input.params.output_uint8 = true;
        loader.prefetch({input});
        const auto ready = loader.get();
        EXPECT_TRUE(ready.error.empty()) << ready.error;
        return ready.tensor.to(DataType::Float32).cpu().to_vector();
    };

    std::vector<std::vector<float>> first_pass;
    for (size_t i = 0; i < paths.size(); ++i)
        first_pass.push_back(load(i, paths[i]));

    const auto stats = loader.get_stats();
    EXPECT_LE(stats.spill_cache_bytes, settings.max_spill_bytes);
    EXPECT_LE(stats.spill_cache_entries, 2u);
    EXPECT_GT(stats.spill_cache_entries, 0u);

    size_t disk_files = 0;
    for (const auto& entry : std::filesystem::directory_iterator(loader.run_spill_directory())) {
        if (entry.is_regular_file())
            ++disk_files;
    }
    EXPECT_EQ(disk_files, stats.spill_cache_entries);

    // Re-loading the evicted oldest entry still produces identical pixels via fallback decode.
    EXPECT_EQ(load(10, paths[0]), first_pass[0]);
}

TEST_F(PipelinedImageLoaderTest, TrainingStartupOnlyPrefetchesBoundedBatch) {
    const auto empty = Tensor::zeros({0}, Device::CPU);
    const auto camera = std::make_shared<Camera>(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        1.f, 1.f, .5f, .5f, empty, empty, CameraModelType::PINHOLE,
        image_path_.filename().string(), image_path_, std::filesystem::path{}, 1, 1, 0);
    for (const size_t count : {128u, 5114u}) {
        SCOPED_TRACE(count);
        std::vector<std::shared_ptr<Camera>> cameras(count, camera);
        lfs::training::DatasetConfig dataset_config;
        dataset_config.resize_factor = 1;
        dataset_config.max_width = 32;
        auto dataset = std::make_shared<lfs::training::CameraDataset>(std::move(cameras), dataset_config);
        const auto started = std::chrono::steady_clock::now();
        lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
            dataset, lfs::training::InfiniteRandomSampler(count, 42), config());
        const auto stats = loader.get_stats();
        EXPECT_LE(stats.accepted_sequences, config().prefetch_count);
        EXPECT_GT(stats.accepted_sequences, 0u);
        auto first = loader.next();
        ASSERT_TRUE(first);
        EXPECT_TRUE(first->data.image.is_valid());
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::cout << "Startup for " << count << " cameras: " << elapsed << " s; accepted " << stats.accepted_sequences << " requests\n";
    }
}

TEST(PipelinedLoaderSampler, SynchronizedGroupsStayIntactWithBoundedPrefetch) {
    const lfs::test::licht::TemporaryDirectory directory("lfs-synchronized-camera-batch");
    const auto image_path = directory.path / "view.jpg";
    save_image(image_path, Tensor::full({3, 32, 32}, 0.5f, Device::CPU));
    PipelinedLoaderConfig loader_config;
    loader_config.prefetch_count = 2;
    const auto empty = Tensor::zeros({0}, Device::CPU);
    std::vector<std::shared_ptr<Camera>> cameras;
    for (int i = 0; i < 7; ++i) {
        cameras.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            1.f, 1.f, .5f, .5f, empty, empty, CameraModelType::PINHOLE,
            image_path.filename().string(), image_path, std::filesystem::path{}, 32, 32, i));
    }
    auto dataset = std::make_shared<lfs::training::CameraDataset>(
        cameras, lfs::training::DatasetConfig{});
    auto groups = std::make_shared<const std::vector<std::vector<size_t>>>(
        std::vector<std::vector<size_t>>{{0, 1, 2, 3, 4, 5}, {6}});
    constexpr uint64_t seed = 42;
    using Sampler = lfs::training::InfiniteRandomSampler;
    lfs::training::PipelinedDataLoader<Sampler> loader(
        dataset, Sampler(groups, seed, 0), loader_config);
    Sampler expected(groups->size(), seed, 0);
    for (int batch = 0; batch < 4; ++batch) {
        const auto sampled = expected.next(1);
        ASSERT_TRUE(sampled);
        const auto& group = (*groups)[sampled->front()];
        std::vector<Camera*> expected_cameras;
        for (const auto index : group)
            expected_cameras.push_back(cameras[index].get());
        std::vector<Camera*> observed;
        for (size_t view = 0; view < group.size(); ++view) {
            const auto example = loader.next();
            ASSERT_TRUE(example);
            EXPECT_EQ(example->camera_batch_size, group.size());
            observed.push_back(example->data.camera);
        }
        EXPECT_TRUE(std::is_permutation(observed.begin(), observed.end(), expected_cameras.begin()));
    }
}

// Catches a CPU-decoded PNG still being downscaled by the host bilinear resampler
// instead of the GPU Lanczos filter the JPEG path uses.
TEST_F(PipelinedImageLoaderTest, PngMaxWidthUsesOneDecodeAndGpuLanczos) {
    PipelinedImageLoader loader(config());
    const auto before = loader.get_stats().cpu_decode_calls;

    LoadParams params;
    params.max_width = 16;
    params.output_uint8 = false;
    const auto tensor = loader.load_image_immediate(mask_path_, params);

    const auto after = loader.get_stats().cpu_decode_calls;
    EXPECT_EQ(after - before, 1U);
    ASSERT_TRUE(tensor.is_valid());
    ASSERT_EQ(tensor.shape().rank(), 3U);
    EXPECT_LE(std::max(tensor.shape()[1], tensor.shape()[2]), 16U);

    auto [source, width, height, channels] = lfs::core::load_image(mask_path_);
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(channels, 3);
    const auto expected = lfs::core::lanczos_resize(
        Tensor::from_blob(source, TensorShape({static_cast<size_t>(height), static_cast<size_t>(width), 3}),
                          Device::CPU, DataType::UInt8)
            .to(Device::CUDA),
        static_cast<int>(tensor.shape()[1]), static_cast<int>(tensor.shape()[2]), 2, nullptr);
    lfs::core::free_image(source);
    ASSERT_EQ(expected.shape(), tensor.shape());
    EXPECT_EQ(expected.cpu().to_vector(), tensor.cpu().to_vector());
}

// Catches the 16-bit path truncating to 8 bits or resizing on the host before upload.
TEST_F(PipelinedImageLoaderTest, SixteenBitPngDownscalesWithGpuLanczosAtFullPrecision) {
    constexpr int WIDTH = 31;
    constexpr int HEIGHT = 23;
    const lfs::test::licht::TemporaryDirectory temp("lfs-u16-downscale");
    const auto png_path = temp.path / "image.png";
    std::vector<uint16_t> pixels(static_cast<size_t>(WIDTH) * HEIGHT * 3);
    for (size_t index = 0; index < pixels.size(); ++index)
        pixels[index] = static_cast<uint16_t>((index * 3253 + index / 5) % 65536);
    ASSERT_TRUE(save_png(png_path, pixels.data(), WIDTH, HEIGHT, 3, 16, 1));

    auto settings = config();
    settings.use_16bit_color = true;
    PipelinedImageLoader loader(settings);
    LoadParams params;
    params.max_width = 17;
    params.output_uint8 = false;
    const auto actual = loader.load_image_immediate(png_path, params);
    const auto [target_width, target_height] = lfs::core::resized_image_dimensions(WIDTH, HEIGHT, 1, params.max_width);
    ASSERT_EQ(actual.shape(), TensorShape({3, static_cast<size_t>(target_height), static_cast<size_t>(target_width)}));

    std::vector<float> source(pixels.size());
    std::ranges::transform(pixels, source.begin(), [](const uint16_t value) { return value * (1.0f / 65535.0f); });
    const auto expected = lfs::core::lanczos_resize(
        Tensor::from_blob(source.data(), TensorShape({HEIGHT, WIDTH, 3}), Device::CPU, DataType::Float32).to(Device::CUDA),
        target_height, target_width, 2, nullptr);
    EXPECT_EQ(expected.cpu().to_vector(), actual.cpu().to_vector());
}

// Catches an immediate load that returns the lossy JPEG copy training cached for the same image although
// the caller asked to bypass the cache, which evaluation references do.
TEST_F(PipelinedImageLoaderTest, SkipBlobCacheIgnoresTheTrainingJpegCopy) {
    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;
    const lfs::test::licht::TemporaryDirectory temp("lfs-skip-blob-cache");
    const auto png_path = temp.path / "image.png";
    std::vector<uint8_t> pixels(static_cast<size_t>(WIDTH) * HEIGHT * 3);
    for (size_t index = 0; index < pixels.size(); ++index)
        pixels[index] = static_cast<uint8_t>((index * 2654435761u) >> 24);
    ASSERT_TRUE(save_png(png_path, pixels.data(), WIDTH, HEIGHT, 3, 8, 1));

    LoadParams params;
    params.max_width = 40;
    params.output_uint8 = true;
    const auto lossless = PipelinedImageLoader(config()).load_image_immediate(png_path, params).cpu().to_vector_uint8();

    PipelinedImageLoader loader(config());
    ImageRequest request;
    request.sequence_id = 0;
    request.path = png_path;
    request.params = params;
    loader.prefetch({request});
    const auto trained = loader.get();
    ASSERT_TRUE(trained.error.empty()) << trained.error;
    ASSERT_NE(loader.load_image_immediate(png_path, params).cpu().to_vector_uint8(), lossless)
        << "training no longer caches a lossy copy, so this test checks nothing";

    params.skip_blob_cache = true;
    EXPECT_EQ(loader.load_image_immediate(png_path, params).cpu().to_vector_uint8(), lossless);

    request.sequence_id = 1;
    request.params = params;
    loader.prefetch({request});
    EXPECT_EQ(loader.get().tensor.cpu().to_vector_uint8(), lossless);

    PipelinedImageLoader uncached(config());
    uncached.prefetch({request});
    EXPECT_EQ(uncached.get().tensor.cpu().to_vector_uint8(), lossless);
    EXPECT_EQ(uncached.get_stats().jpeg_cache_entries, 0u);
    EXPECT_EQ(uncached.get_stats().jpeg_cache_bytes, 0u);
    EXPECT_EQ(uncached.get_stats().spill_cache_entries, 0u);
}

// Catches the alpha-as-mask path resizing RGBA on the host: its RGB would then differ
// from the Lanczos result every other training image gets.
TEST_F(PipelinedImageLoaderTest, AlphaAsMaskRgbUsesGpuLanczos) {
    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;
    const lfs::test::licht::TemporaryDirectory temp("lfs-rgba-downscale");
    const auto image_path = temp.path / "image.png";
    std::vector<uint8_t> rgba(static_cast<size_t>(WIDTH) * HEIGHT * 4);
    for (size_t index = 0; index < rgba.size(); ++index)
        rgba[index] = static_cast<uint8_t>((index * 73 + index / 11) % 256);
    ASSERT_TRUE(save_png(image_path, rgba.data(), WIDTH, HEIGHT, 4, 8, 1));

    PipelinedImageLoader loader(config());
    ImageRequest request{};
    request.sequence_id = 3;
    request.path = image_path;
    request.params.resize_factor = 2;
    request.extract_alpha_as_mask = true;
    loader.prefetch({request});
    const auto ready = loader.try_get_for(std::chrono::seconds(20));
    ASSERT_TRUE(ready.has_value());
    ASSERT_TRUE(ready->error.empty()) << ready->error;
    ASSERT_TRUE(ready->mask.has_value());
    ASSERT_EQ(ready->tensor.shape(), TensorShape({3, HEIGHT / 2, WIDTH / 2}));
    ASSERT_EQ(ready->mask->shape(), TensorShape({HEIGHT / 2, WIDTH / 2}));

    const auto expected = lfs::core::lanczos_resize(
        Tensor::from_blob(rgba.data(), TensorShape({HEIGHT, WIDTH, 4}), Device::CPU, DataType::UInt8).to(Device::CUDA),
        HEIGHT / 2, WIDTH / 2, 2, nullptr);
    EXPECT_EQ(expected.slice(0, 0, 3).contiguous().cpu().to_vector(), ready->tensor.cpu().to_vector());
}

namespace {
    // Loads one alpha-as-mask request twice; the second load is served from the derived caches.
    std::array<std::pair<std::vector<float>, std::vector<float>>, 2> load_rgba_twice(
        PipelinedImageLoader& loader, const std::filesystem::path& path, const LoadParams& params) {
        std::array<std::pair<std::vector<float>, std::vector<float>>, 2> loads;
        for (size_t pass = 0; pass < loads.size(); ++pass) {
            ImageRequest request{};
            request.sequence_id = pass;
            request.path = path;
            request.params = params;
            request.extract_alpha_as_mask = true;
            loader.prefetch({request});
            const auto ready = loader.try_get_for(std::chrono::seconds(20));
            EXPECT_TRUE(ready.has_value());
            if (!ready)
                return loads;
            EXPECT_TRUE(ready->error.empty()) << ready->error;
            EXPECT_TRUE(ready->mask.has_value());
            if (!ready->mask)
                return loads;
            loads[pass] = {ready->tensor.to(DataType::Float32).cpu().to_vector(), ready->mask->cpu().to_vector()};
        }
        EXPECT_EQ(loader.get_stats().hot_path_hits, 1U);
        return loads;
    }
} // namespace

// Catches the alpha-as-mask path decoding 16-bit RGBA through an 8-bit buffer, or caching its alpha at 8 bits
// so that later epochs see a different alpha than the first.
TEST_F(PipelinedImageLoaderTest, AlphaAsMaskKeepsSixteenBitColorAndAlpha) {
    constexpr int WIDTH = 19;
    constexpr int HEIGHT = 13;
    const lfs::test::licht::TemporaryDirectory temp("lfs-u16-rgba");
    const auto image_path = temp.path / "image.png";
    std::vector<uint16_t> rgba(static_cast<size_t>(WIDTH) * HEIGHT * 4);
    for (size_t index = 0; index < rgba.size(); ++index)
        rgba[index] = static_cast<uint16_t>((index * 3253 + index / 5) % 65536);
    ASSERT_TRUE(save_png(image_path, rgba.data(), WIDTH, HEIGHT, 4, 16, 1));

    auto settings = config();
    settings.use_16bit_color = true;
    PipelinedImageLoader loader(settings);
    LoadParams params;
    params.resize_factor = 1;
    params.output_uint8 = false;
    const auto loads = load_rgba_twice(loader, image_path, params);
    constexpr size_t PIXELS = static_cast<size_t>(WIDTH) * HEIGHT;
    for (size_t pass = 0; pass < loads.size(); ++pass) {
        const auto& [rgb, alpha] = loads[pass];
        ASSERT_EQ(rgb.size(), 3 * PIXELS) << "pass " << pass;
        ASSERT_EQ(alpha.size(), PIXELS) << "pass " << pass;
        for (size_t pixel = 0; pixel < PIXELS; ++pixel) {
            for (size_t c = 0; c < 3; ++c)
                EXPECT_NEAR(rgb[c * PIXELS + pixel], rgba[pixel * 4 + c] / 65535.0f, 1e-6f)
                    << "pass " << pass << " c=" << c << " pixel=" << pixel;
            EXPECT_NEAR(alpha[pixel], rgba[pixel * 4 + 3] / 65535.0f, 1e-6f) << "pass " << pass << " pixel=" << pixel;
        }
    }
}

// Catches an alpha that differs between the first load and later cache hits (an 8-bit cache, or a first load off
// the cache's 16-bit grid), which can flip a thresholded mask between epochs.
TEST_F(PipelinedImageLoaderTest, AlphaAsMaskCacheKeepsResizedAlpha) {
    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;
    const lfs::test::licht::TemporaryDirectory temp("lfs-u8-rgba-cache");
    const auto image_path = temp.path / "image.png";
    std::vector<uint8_t> rgba(static_cast<size_t>(WIDTH) * HEIGHT * 4);
    for (size_t index = 0; index < rgba.size(); ++index)
        rgba[index] = static_cast<uint8_t>((index * 73 + index / 11) % 256);
    ASSERT_TRUE(save_png(image_path, rgba.data(), WIDTH, HEIGHT, 4, 8, 1));

    PipelinedImageLoader loader(config());
    LoadParams params;
    params.resize_factor = 2;
    const auto loads = load_rgba_twice(loader, image_path, params);
    const auto& first = loads[0].second;
    const auto& cached = loads[1].second;
    ASSERT_EQ(first.size(), static_cast<size_t>(WIDTH / 2) * (HEIGHT / 2));
    ASSERT_EQ(cached.size(), first.size());
    for (size_t pixel = 0; pixel < first.size(); ++pixel)
        EXPECT_EQ(cached[pixel], first[pixel]) << "pixel=" << pixel;

    params.skip_blob_cache = true;
    PipelinedImageLoader uncached(config());
    ImageRequest input{};
    input.path = image_path;
    input.params = params;
    input.extract_alpha_as_mask = true;
    uncached.prefetch({input});
    const auto bypassed = uncached.get();
    ASSERT_TRUE(bypassed.mask);
    EXPECT_EQ(bypassed.mask->cpu().to_vector(), first);
    EXPECT_EQ(uncached.get_stats().jpeg_cache_entries, 0u);
    EXPECT_EQ(uncached.get_stats().spill_cache_entries, 0u);
}

TEST_F(PipelinedImageLoaderTest, ImmediateCacheHitDoesNotRepeatResize) {
    PipelinedImageLoader loader(config());
    auto input = request(0, 0, false);
    input.params.resize_factor = 2;
    input.params.output_uint8 = true;

    loader.prefetch({input});
    const auto cold = loader.get();
    ASSERT_TRUE(cold.error.empty()) << cold.error;
    ASSERT_TRUE(cold.tensor.is_valid());
    ASSERT_EQ(loader.get_stats().jpeg_cache_entries, 1U);

    input.sequence_id = 1;
    loader.prefetch({input});
    const auto hot = loader.get();
    ASSERT_TRUE(hot.error.empty()) << hot.error;

    const auto immediate = loader.load_image_immediate(input.path, input.params);
    ASSERT_TRUE(immediate.is_valid());
    EXPECT_EQ(hot.tensor.shape(), cold.tensor.shape());
    EXPECT_EQ(immediate.shape(), hot.tensor.shape());
    EXPECT_EQ(immediate.to(DataType::Float32).cpu().to_vector(),
              hot.tensor.to(DataType::Float32).cpu().to_vector());
}

TEST_F(PipelinedImageLoaderTest, ImmediateCacheHitDoesNotRepeatUndistortion) {
    const lfs::test::licht::TemporaryDirectory temp("lfs-immediate-undistort");
    constexpr int width = 128;
    constexpr int height = 96;
    std::vector<uint8_t> pixels(width * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t offset = static_cast<size_t>(y * width + x) * 3;
            pixels[offset] = static_cast<uint8_t>((x * 255) / (width - 1));
            pixels[offset + 1] = static_cast<uint8_t>((y * 255) / (height - 1));
            pixels[offset + 2] = static_cast<uint8_t>((x + y) & 0xff);
        }
    }
    const auto image_path = temp.path / "distorted.png";
    ASSERT_TRUE(save_png(image_path, pixels.data(), width, height, 3, 8, 1));

    UndistortParams undistort{};
    undistort.src_width = undistort.dst_width = width;
    undistort.src_height = undistort.dst_height = height;
    undistort.src_fx = undistort.dst_fx = 100.0f;
    undistort.src_fy = undistort.dst_fy = 100.0f;
    undistort.src_cx = undistort.dst_cx = width / 2.0f;
    undistort.src_cy = undistort.dst_cy = height / 2.0f;
    undistort.model_type = CameraModelType::PINHOLE;
    undistort.distortion[0] = 0.08f;
    undistort.distortion[1] = -0.02f;
    undistort.distortion[3] = 0.001f;
    undistort.distortion[4] = -0.0015f;
    undistort.num_distortion = 5;

    PipelinedImageLoader loader(config());
    ImageRequest request{};
    request.sequence_id = 0;
    request.path = image_path;
    request.params.resize_factor = 1;
    request.params.output_uint8 = true;
    request.params.undistort = &undistort;
    request.undistort = &undistort;

    loader.prefetch({request});
    const auto cold = loader.get();
    ASSERT_TRUE(cold.error.empty()) << cold.error;
    ASSERT_EQ(loader.get_stats().jpeg_cache_entries, 1U);

    request.sequence_id = 1;
    loader.prefetch({request});
    const auto hot = loader.get();
    ASSERT_TRUE(hot.error.empty()) << hot.error;

    const auto immediate = loader.load_image_immediate(image_path, request.params);
    ASSERT_TRUE(immediate.is_valid());
    EXPECT_EQ(hot.tensor.shape(), cold.tensor.shape());
    EXPECT_EQ(immediate.shape(), hot.tensor.shape());
    EXPECT_EQ(immediate.to(DataType::Float32).cpu().to_vector(),
              hot.tensor.to(DataType::Float32).cpu().to_vector());
}

// The single-path prefetch overload must carry the undistortion like a full request; otherwise the
// cold path caches distorted pixels under the undistorted key and every later hit returns them.
TEST_F(PipelinedImageLoaderTest, PathPrefetchUndistortsLikeFullRequest) {
    const lfs::test::licht::TemporaryDirectory temp("lfs-path-prefetch-undistort");
    constexpr int width = 128;
    constexpr int height = 96;
    std::vector<uint8_t> pixels(width * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t offset = static_cast<size_t>(y * width + x) * 3;
            pixels[offset] = static_cast<uint8_t>((x * 255) / (width - 1));
            pixels[offset + 1] = static_cast<uint8_t>((y * 255) / (height - 1));
            pixels[offset + 2] = static_cast<uint8_t>((x + y) & 0xff);
        }
    }
    const auto image_path = temp.path / "distorted.png";
    ASSERT_TRUE(save_png(image_path, pixels.data(), width, height, 3, 8, 1));

    UndistortParams undistort{};
    undistort.src_width = undistort.dst_width = width;
    undistort.src_height = undistort.dst_height = height;
    undistort.src_fx = undistort.dst_fx = 100.0f;
    undistort.src_fy = undistort.dst_fy = 100.0f;
    undistort.src_cx = undistort.dst_cx = width / 2.0f;
    undistort.src_cy = undistort.dst_cy = height / 2.0f;
    undistort.model_type = CameraModelType::PINHOLE;
    undistort.distortion[0] = 0.08f;
    undistort.num_distortion = 1;

    LoadParams params;
    params.resize_factor = 1;
    params.output_uint8 = true;
    params.undistort = &undistort;

    PipelinedImageLoader path_loader(config());
    path_loader.prefetch(0, image_path, params);
    const auto from_path = path_loader.get();
    ASSERT_TRUE(from_path.error.empty()) << from_path.error;

    PipelinedImageLoader request_loader(config());
    ImageRequest request{};
    request.path = image_path;
    request.params = params;
    request.undistort = &undistort;
    request_loader.prefetch({request});
    const auto from_request = request_loader.get();
    ASSERT_TRUE(from_request.error.empty()) << from_request.error;

    EXPECT_EQ(from_path.tensor.to(DataType::Float32).cpu().to_vector(),
              from_request.tensor.to(DataType::Float32).cpu().to_vector());
}

TEST_F(PipelinedImageLoaderTest, ResizeAndMaxWidthKeepImageAndMaskAligned) {
    PipelinedImageLoader loader(config());
    loader.prefetch({request(1, 256)});
    const auto large = loader.get();
    loader.prefetch({request(2, 96)});
    const auto small = loader.get();

    ASSERT_TRUE(large.mask.has_value());
    ASSERT_TRUE(small.mask.has_value());
    EXPECT_EQ(large.mask->shape(),
              TensorShape({large.tensor.shape()[1], large.tensor.shape()[2]}));
    EXPECT_EQ(small.mask->shape(),
              TensorShape({small.tensor.shape()[1], small.tensor.shape()[2]}));
    EXPECT_LE(std::max(small.tensor.shape()[1], small.tensor.shape()[2]), 96u);
    EXPECT_LT(small.tensor.shape()[1] * small.tensor.shape()[2],
              large.tensor.shape()[1] * large.tensor.shape()[2]);
}

TEST_F(PipelinedImageLoaderTest, MaskCacheHitPreservesInvertAndThresholdSemantics) {
    PipelinedImageLoader loader(config());

    constexpr float threshold = 0.25f;
    auto threshold_request = request(1, 0);
    threshold_request.mask_params.threshold = threshold;
    loader.prefetch({threshold_request});
    const auto thresholded_cold = loader.get();

    threshold_request.sequence_id = 2;
    loader.prefetch({threshold_request});
    const auto thresholded_hot = loader.get();

    auto normal_request = request(3, 0);
    loader.prefetch({normal_request});
    const auto normal = loader.get();

    auto inverted_request = request(4, 0);
    inverted_request.mask_params.invert = true;
    loader.prefetch({inverted_request});
    const auto inverted = loader.get();

    const auto normal_values = mask_values(normal);
    const auto inverted_values = mask_values(inverted);
    const auto thresholded_cold_values = mask_values(thresholded_cold);
    const auto thresholded_hot_values = mask_values(thresholded_hot);
    ASSERT_EQ(inverted_values.size(), normal_values.size());
    ASSERT_EQ(thresholded_cold_values.size(), normal_values.size());
    ASSERT_EQ(thresholded_hot_values.size(), normal_values.size());

    size_t zeros = 0;
    size_t ones = 0;
    for (size_t i = 0; i < normal_values.size(); ++i) {
        // UINT8 lossless J2K quantization is 1/255.
        EXPECT_NEAR(inverted_values[i], 1.0f - normal_values[i], 0.01f);
        const float expected = normal_values[i] >= threshold ? 1.0f : 0.0f;
        EXPECT_FLOAT_EQ(thresholded_cold_values[i], expected);
        EXPECT_FLOAT_EQ(thresholded_hot_values[i], expected);
        zeros += thresholded_hot_values[i] == 0.0f;
        ones += thresholded_hot_values[i] == 1.0f;
    }
    EXPECT_GT(zeros, 0u);
    EXPECT_GT(ones, 0u);

    PipelinedImageLoader uncached(config());
    normal_request.params.skip_blob_cache = true;
    uncached.prefetch({normal_request});
    EXPECT_EQ(mask_values(uncached.get()), normal_values);
    EXPECT_EQ(uncached.get_stats().jpeg_cache_entries, 0u);
    EXPECT_EQ(uncached.get_stats().spill_cache_entries, 0u);
}

TEST_F(PipelinedImageLoaderTest, RejectsThreeClassInversionAtRequestIntake) {
    PipelinedImageLoader loader(config());

    auto sidecar = request(1, 0, false);
    sidecar.mask_path = mask_path_;
    sidecar.mask_params.invert = true;
    sidecar.mask_params.sampling = MaskSampling::ThreeClass;
    EXPECT_THROW(loader.prefetch({sidecar}), std::invalid_argument);

    auto in_memory = request(2, 0, false);
    in_memory.rgb_mask = Tensor::zeros({2, 2}, Device::CPU);
    in_memory.mask_params.invert = true;
    in_memory.mask_params.sampling = MaskSampling::ThreeClass;
    EXPECT_THROW(loader.prefetch({in_memory}), std::invalid_argument);

    auto alpha = request(3, 0, false);
    alpha.extract_alpha_as_mask = true;
    alpha.alpha_mask_params.invert = true;
    alpha.alpha_mask_params.sampling = MaskSampling::ThreeClass;
    EXPECT_THROW(loader.prefetch({alpha}), std::invalid_argument);
    EXPECT_EQ(loader.in_flight_count(), 0u);
}

TEST_F(PipelinedImageLoaderTest, MultipleRequestsPreserveIdsAndOptionalMask) {
    PipelinedImageLoader loader(config());
    loader.prefetch({request(11, 96, false), request(12, 96, true)});

    std::map<size_t, bool> mask_by_sequence;
    for (int i = 0; i < 2; ++i) {
        const auto ready = loader.get();
        EXPECT_TRUE(ready.error.empty()) << ready.error;
        ASSERT_TRUE(ready.tensor.is_valid());
        mask_by_sequence.emplace(ready.sequence_id, ready.mask.has_value());
    }

    EXPECT_EQ(mask_by_sequence,
              (std::map<size_t, bool>{{11u, false}, {12u, true}}));
}

class PipelinedMaskUndistortTest : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(PipelinedMaskUndistortTest, ProcessesEntireOutputMaskOnColdAndRepeatedLoad) {
    const auto [alpha_mask, enlarge] = GetParam();
    const lfs::test::licht::TemporaryDirectory temp("lfs-mask-undistort");
    constexpr int src_w = 128;
    constexpr int src_h = 96;
    const int dst_w = enlarge ? src_w * 2 : src_w / 2;
    const int dst_h = enlarge ? src_h * 2 : src_h / 2;
    const auto image_path = temp.path / "image.png";
    const auto mask_path = temp.path / "mask.png";
    const std::vector<uint8_t> rgba(src_w * src_h * 4, 64);
    const std::vector<uint8_t> mask(src_w * src_h, 64);
    ASSERT_TRUE(save_png(image_path, rgba.data(), src_w, src_h, 4, 8, 1));
    ASSERT_TRUE(save_png(mask_path, mask.data(), src_w, src_h, 1, 8, 1));

    UndistortParams undistort{};
    undistort.src_width = src_w;
    undistort.src_height = src_h;
    undistort.dst_width = dst_w;
    undistort.dst_height = dst_h;
    undistort.src_fx = undistort.src_fy = src_w;
    undistort.src_cx = src_w / 2.0f;
    undistort.src_cy = src_h / 2.0f;
    undistort.dst_fx = undistort.dst_fy = static_cast<float>(dst_w);
    undistort.dst_cx = dst_w / 2.0f;
    undistort.dst_cy = dst_h / 2.0f;
    undistort.model_type = CameraModelType::PINHOLE;

    PipelinedLoaderConfig config;
    config.jpeg_batch_size = 1;
    config.prefetch_count = 1;
    config.output_queue_size = 1;
    config.decoder_pool_size = 1;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    PipelinedImageLoader loader(config);
    ImageRequest request{};
    request.path = image_path;
    request.params.resize_factor = 1;
    request.params.max_width = 0;
    request.params.undistort = &undistort;
    request.undistort = &undistort;
    request.extract_alpha_as_mask = alpha_mask;
    request.mask_params = {.invert = true, .threshold = 0.5f};
    request.alpha_mask_params = request.mask_params;
    if (!alpha_mask)
        request.mask_path = mask_path;

    for (size_t sequence = 0; sequence < 2; ++sequence) {
        SCOPED_TRACE(sequence);
        request.sequence_id = sequence;
        loader.prefetch({request});
        const auto ready = loader.try_get_for(std::chrono::seconds(20));
        ASSERT_TRUE(ready.has_value());
        ASSERT_TRUE(ready->error.empty()) << ready->error;
        ASSERT_TRUE(ready->mask.has_value());
        EXPECT_EQ(ready->tensor.shape(), TensorShape({3, static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)}));
        EXPECT_EQ(ready->mask->shape(), TensorShape({static_cast<size_t>(dst_h), static_cast<size_t>(dst_w)}));
        // All source values are below 0.5, including undistortion's zero border.
        // Invert then threshold must keep every output pixel, including the
        // tail beyond the source pixel count when undistortion enlarges it.
        const auto values = ready->mask->cpu().to_vector();
        ASSERT_FALSE(values.empty());
        EXPECT_TRUE(std::all_of(values.begin(), values.end(), [](const float value) { return value == 1.0f; }));
    }
}

INSTANTIATE_TEST_SUITE_P(AlphaAndSidecar, PipelinedMaskUndistortTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Bool()));

TEST(SidecarResumeSampler, DeterministicCameraStreamContinuesAtCheckpointOffset) {
    constexpr std::uint64_t seed = 0x4c46535f73616d70ULL;
    constexpr size_t dataset_size = 17;
    constexpr size_t checkpoint_iteration = 31;

    lfs::training::InfiniteRandomSampler uninterrupted(dataset_size, seed, 0);
    lfs::training::InfiniteRandomSampler resumed(dataset_size, seed, checkpoint_iteration);

    for (size_t i = 0; i < 40; ++i) {
        const auto expected = uninterrupted.next(1);
        ASSERT_TRUE(expected.has_value());
        if (i < checkpoint_iteration)
            continue;
        const auto actual = resumed.next(1);
        ASSERT_TRUE(actual.has_value());
        EXPECT_EQ(*actual, *expected) << "camera stream diverged at post-resume sample " << i;
    }
}

// Fails when the immediate CPU decode converts or caches the image on the legacy default stream:
// the caller's non-blocking stream then reads the image before it is written, or the call waits
// behind unrelated legacy-stream work (held here by a host callback until the watchdog fires).
TEST_F(PipelinedImageLoaderTest, ImmediateCpuDecodeStaysOnTheCallerStream) {
    constexpr int HEIGHT = 48, WIDTH = 64;
    constexpr size_t PIXELS = static_cast<size_t>(WIDTH) * HEIGHT;
    std::vector<uint8_t> pixels(PIXELS * 3);
    std::vector<float> expected(pixels.size());
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<uint8_t>((i * 7 + i / 192) % 256);
        expected[(i % 3) * PIXELS + i / 3] = pixels[i] * (1.0f / 255.0f);
    }
    const lfs::test::licht::TemporaryDirectory temp("lfs-immediate-stream");
    // The warm-up file primes the decoder, encoder and allocations so the gated call allocates nothing new; its
    // pixels differ so a reused buffer cannot pass for the checked image.
    const auto warm = temp.path / "warm.png";
    const auto png = temp.path / "image.png";
    std::vector<uint8_t> warm_pixels(pixels.size());
    std::ranges::transform(pixels, warm_pixels.begin(), [](const uint8_t value) { return static_cast<uint8_t>(~value); });
    ASSERT_TRUE(save_png(warm, warm_pixels.data(), WIDTH, HEIGHT, 3, 8, 1));
    ASSERT_TRUE(save_png(png, pixels.data(), WIDTH, HEIGHT, 3, 8, 1));

    cudaStream_t caller = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&caller, cudaStreamNonBlocking), cudaSuccess);
    std::optional<PipelinedImageLoader> loader;
    {
        const CUDAStreamGuard guard(caller);
        loader.emplace(config());
        ASSERT_TRUE(loader->load_image_immediate(warm, LoadParams{}).cpu().is_valid());
    }
    std::atomic<bool> released{false};
    ASSERT_EQ(cudaLaunchHostFunc(
                  cudaStreamLegacy,
                  [](void* flag) {
                      while (!static_cast<std::atomic<bool>*>(flag)->load())
                          std::this_thread::sleep_for(std::chrono::milliseconds(1));
                  },
                  &released),
              cudaSuccess);
    std::thread watchdog([&released] {
        std::this_thread::sleep_for(std::chrono::seconds(3));
        released = true;
    });

    std::vector<float> loaded;
    std::chrono::steady_clock::duration elapsed{};
    {
        const CUDAStreamGuard guard(caller);
        const auto start = std::chrono::steady_clock::now();
        const auto image = loader->load_image_immediate(png, LoadParams{});
        elapsed = std::chrono::steady_clock::now() - start;
        // Read back on the caller stream alone while the legacy stream is still held.
        EXPECT_EQ(image.dtype(), DataType::Float32);
        if (image.dtype() == DataType::Float32) {
            loaded.resize(image.numel());
            EXPECT_EQ(cudaMemcpyAsync(loaded.data(), image.ptr<float>(), loaded.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, caller),
                      cudaSuccess);
            EXPECT_EQ(cudaStreamSynchronize(caller), cudaSuccess);
        }
        EXPECT_FALSE(released.load()) << "the readback finished after the watchdog released the legacy stream";
    }
    released = true;
    watchdog.join();
    ASSERT_EQ(cudaStreamSynchronize(cudaStreamLegacy), cudaSuccess);
    loader.reset();
    lfs::core::CudaMemoryPool::instance().release_stream(caller);
    ASSERT_EQ(cudaStreamDestroy(caller), cudaSuccess);

    EXPECT_LT(elapsed, std::chrono::seconds(2));
    EXPECT_EQ(loaded, expected);
}

TEST(PipelinedLoaderSampler, DeliversExactSeededOrderUnderParallelDecode) {
    const lfs::test::licht::TemporaryDirectory directory("lfs-ordered-seeded-loader");
    const auto empty = Tensor::zeros({0}, Device::CPU);

    constexpr size_t kNumCameras = 16;
    std::vector<std::shared_ptr<Camera>> cameras;
    cameras.reserve(kNumCameras);
    for (size_t i = 0; i < kNumCameras; ++i) {
        // Mix small JPEGs and larger PNGs so parallel IO + cold workers finish
        // out of sequence_id order unless PipelinedDataLoader reorders them.
        const bool large_png = (i % 3 == 0);
        const auto name = std::format("Cam{:03}_000001.{}", i + 1, large_png ? "png" : "jpg");
        const auto path = directory.path / name;
        const int side = large_png ? 256 : 16;
        if (large_png) {
            std::vector<uint8_t> pixels(static_cast<size_t>(side) * side * 3, static_cast<uint8_t>(i * 15));
            ASSERT_TRUE(save_png(path, pixels.data(), side, side, 3, 8, 1));
        } else {
            save_image(path, Tensor::full({3, static_cast<size_t>(side), static_cast<size_t>(side)},
                                          static_cast<float>(i) / 16.0f, Device::CPU));
        }
        cameras.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            1.f, 1.f, .5f, .5f, empty, empty, CameraModelType::PINHOLE,
            name, path, std::filesystem::path{}, side, side, static_cast<int>(i)));
    }

    auto make_config = [] {
        PipelinedLoaderConfig cfg;
        cfg.io_threads = 4;
        cfg.cold_process_threads = 4;
        cfg.prefetch_count = 8;
        cfg.output_queue_size = 2; // Deliberately smaller than prefetch_count to test backpressure
        cfg.use_gpu_jpeg_decode = false;
        return cfg;
    };

    auto collect_names = [&](const uint64_t seed, const size_t steps, const size_t offset = 0) {
        auto dataset = std::make_shared<lfs::training::CameraDataset>(
            cameras, lfs::training::DatasetConfig{});
        auto loader = lfs::training::create_infinite_pipelined_dataloader(
            dataset, make_config(), {}, seed, offset);
        std::vector<std::string> names;
        names.reserve(steps);
        for (size_t step = 0; step < steps; ++step) {
            auto ex = loader->next();
            EXPECT_TRUE(ex.has_value()) << "step=" << step;
            if (!ex)
                break;
            names.push_back(ex->data.camera->image_name());
            loader->observe_training_iteration(1.0, 0.0, step + 1);
        }
        return names;
    };

    constexpr size_t kSteps = kNumCameras * 3;
    const auto run1 = collect_names(123, kSteps);
    const auto run2 = collect_names(123, kSteps);
    const auto run_diff_seed = collect_names(999, kSteps);

    ASSERT_EQ(run1.size(), kSteps);
    EXPECT_EQ(run1, run2);
    EXPECT_NE(run1, run_diff_seed);

    // Must match the exact InfiniteRandomSampler sequence step-for-step.
    lfs::training::InfiniteRandomSampler expected_sampler(kNumCameras, 123, 0);
    for (size_t step = 0; step < kSteps; ++step) {
        const auto idx = expected_sampler.next(1);
        ASSERT_TRUE(idx.has_value());
        EXPECT_EQ(run1[step], cameras[idx->front()]->image_name()) << "diverged at step " << step;
    }

    // Resume from mid-stream offset must match the uninterrupted tail exactly.
    constexpr size_t kResumeOffset = 19;
    const auto resumed = collect_names(123, kSteps - kResumeOffset, kResumeOffset);
    ASSERT_EQ(resumed.size(), kSteps - kResumeOffset);
    for (size_t i = 0; i < resumed.size(); ++i) {
        EXPECT_EQ(resumed[i], run1[kResumeOffset + i]) << "resume diverged at offset " << i;
    }

    // restart() must deliver the newly seeded sequence cleanly from step 0 of the new sampler.
    {
        auto dataset = std::make_shared<lfs::training::CameraDataset>(
            cameras, lfs::training::DatasetConfig{});
        auto loader = lfs::training::create_infinite_pipelined_dataloader(
            dataset, make_config(), {}, 123, 0);
        for (size_t step = 0; step < 5; ++step) {
            auto ex = loader->next();
            ASSERT_TRUE(ex.has_value());
            EXPECT_EQ(ex->data.camera->image_name(), run1[step]);
        }
        loader->restart(lfs::training::InfiniteRandomSampler(kNumCameras, 999, 0));
        for (size_t step = 0; step < kNumCameras; ++step) {
            auto ex = loader->next();
            ASSERT_TRUE(ex.has_value());
            EXPECT_EQ(ex->data.camera->image_name(), run_diff_seed[step]) << "restart diverged at step " << step;
        }
    }
}

TEST(PipelinedLoaderSampler, DifferentFramesWithDifferentInputOrdersYieldSameCameraOrder) {
    const lfs::test::licht::TemporaryDirectory frame_a_dir("lfs-frame-a-order");
    const lfs::test::licht::TemporaryDirectory frame_b_dir("lfs-frame-b-order");
    const auto empty = Tensor::zeros({0}, Device::CPU);

    constexpr size_t kNumCameras = 12;
    std::vector<std::shared_ptr<Camera>> frame_a_cameras;
    std::vector<std::shared_ptr<Camera>> frame_b_cameras;

    // Frame A lists cameras in ascending order with UIDs 0..11.
    for (size_t i = 0; i < kNumCameras; ++i) {
        const auto name = std::format("Cam{:03}_000001.jpg", i + 1);
        const auto path = frame_a_dir.path / name;
        save_image(path, Tensor::full({3, 16, 16}, 0.2f, Device::CPU));
        frame_a_cameras.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            1.f, 1.f, .5f, .5f, empty, empty, CameraModelType::PINHOLE,
            name, path, std::filesystem::path{}, 16, 16, static_cast<int>(i)));
    }

    // Frame B lists the same cameras in a scrambled order with completely different UIDs
    // and different image file contents/sizes.
    const std::array<size_t, kNumCameras> scrambled{7, 2, 11, 0, 5, 9, 1, 10, 3, 8, 4, 6};
    for (size_t pos = 0; pos < kNumCameras; ++pos) {
        const size_t cam_num = scrambled[pos];
        const auto name = std::format("Cam{:03}_000001.jpg", cam_num + 1);
        const auto path = frame_b_dir.path / name;
        const int side = (pos % 2 == 0) ? 32 : 16;
        save_image(path, Tensor::full({3, static_cast<size_t>(side), static_cast<size_t>(side)}, 0.8f, Device::CPU));
        frame_b_cameras.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            1.f, 1.f, .5f, .5f, empty, empty, CameraModelType::PINHOLE,
            name, path, std::filesystem::path{}, side, side, static_cast<int>(100 + pos)));
    }

    lfs::training::sort_cameras_for_deterministic_sampling(frame_a_cameras);
    lfs::training::sort_cameras_for_deterministic_sampling(frame_b_cameras);

    PipelinedLoaderConfig cfg;
    cfg.io_threads = 4;
    cfg.cold_process_threads = 4;
    cfg.prefetch_count = 6;
    cfg.output_queue_size = 2;
    cfg.use_gpu_jpeg_decode = false;

    for (const uint64_t seed : {0ULL, 42ULL, 2026ULL}) {
        SCOPED_TRACE(seed);
        auto ds_a = std::make_shared<lfs::training::CameraDataset>(
            frame_a_cameras, lfs::training::DatasetConfig{});
        auto ds_b = std::make_shared<lfs::training::CameraDataset>(
            frame_b_cameras, lfs::training::DatasetConfig{});
        auto loader_a = lfs::training::create_infinite_pipelined_dataloader(ds_a, cfg, {}, seed, 0);
        auto loader_b = lfs::training::create_infinite_pipelined_dataloader(ds_b, cfg, {}, seed, 0);

        for (size_t step = 0; step < kNumCameras * 3; ++step) {
            const auto ex_a = loader_a->next();
            const auto ex_b = loader_b->next();
            ASSERT_TRUE(ex_a.has_value());
            ASSERT_TRUE(ex_b.has_value());
            EXPECT_EQ(ex_a->data.camera->image_name(), ex_b->data.camera->image_name())
                << "Frame A and Frame B diverged at step " << step;
        }
    }
}

TEST_F(PipelinedImageLoaderTest, DecodedU8HostCacheEpoch2HitIsBitExactAndSkipsRedecode) {
    for (const bool use_gpu_decode : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "use_gpu_jpeg_decode=" << use_gpu_decode);
        auto settings = config();
        settings.use_gpu_jpeg_decode = use_gpu_decode;
        settings.max_decoded_cache_bytes = 32ULL << 20;
        settings.enable_decoded_u8_cache = true;
        PipelinedImageLoader loader(settings);

        auto input = request(0, 0, false);
        input.params.resize_factor = 1;
        input.params.max_width = 0;
        input.params.output_uint8 = true;

        loader.prefetch({input});
        const auto epoch1 = loader.get();
        ASSERT_TRUE(epoch1.error.empty()) << epoch1.error;
        ASSERT_TRUE(epoch1.tensor.is_valid());
        ASSERT_EQ(epoch1.tensor.dtype(), DataType::UInt8);
        ASSERT_EQ(epoch1.tensor.shape().rank(), 3u);
        ASSERT_EQ(epoch1.tensor.shape()[0], 3u);

        const auto epoch1_bytes = epoch1.tensor.cpu().contiguous().to_vector_uint8();
        const auto after_epoch1 = loader.get_stats();
        ASSERT_GT(after_epoch1.decoded_u8_cache_cap_bytes, 0u);
        EXPECT_EQ(after_epoch1.decoded_u8_cache_entries, 1u);
        EXPECT_EQ(after_epoch1.decoded_u8_cache_bytes, epoch1_bytes.size());
        EXPECT_EQ(after_epoch1.decoded_u8_cache_hits, 0u);

        for (size_t repeat = 1; repeat <= 2; ++repeat) {
            input.sequence_id = repeat;
            loader.prefetch({input});
            const auto hit = loader.get();
            ASSERT_TRUE(hit.error.empty()) << hit.error;
            ASSERT_EQ(hit.tensor.shape(), epoch1.tensor.shape());
            ASSERT_EQ(hit.tensor.dtype(), DataType::UInt8);
            const auto hit_bytes = hit.tensor.cpu().contiguous().to_vector_uint8();
            EXPECT_EQ(hit_bytes, epoch1_bytes) << "repeat=" << repeat;
        }

        const auto after_repeats = loader.get_stats();
        EXPECT_EQ(after_repeats.decoded_u8_cache_hits, 2u);
        EXPECT_EQ(after_repeats.decoded_u8_cache_entries, 1u);
        EXPECT_EQ(after_repeats.decoded_u8_cache_bytes, epoch1_bytes.size());
        EXPECT_EQ(after_repeats.gpu_jpeg_batch_decodes, after_epoch1.gpu_jpeg_batch_decodes);
        EXPECT_EQ(after_repeats.cpu_decode_calls, after_epoch1.cpu_decode_calls);

        const auto immediate = loader.load_image_immediate(input.path, input.params);
        ASSERT_TRUE(immediate.is_valid());
        ASSERT_EQ(immediate.dtype(), DataType::UInt8);
        ASSERT_EQ(immediate.shape(), epoch1.tensor.shape());
        EXPECT_EQ(immediate.cpu().contiguous().to_vector_uint8(), epoch1_bytes);
        EXPECT_EQ(loader.get_stats().decoded_u8_cache_hits, 3u);

        loader.clear();
        const auto cleared = loader.get_stats();
        EXPECT_EQ(cleared.decoded_u8_cache_entries, 0u);
        EXPECT_EQ(cleared.decoded_u8_cache_bytes, 0u);
    }
}

TEST_F(PipelinedImageLoaderTest, DecodedU8HostCacheStrictlyObeysByteBudgetCapAndFallsBackGracefully) {
    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;
    constexpr size_t FRAME_BYTES = static_cast<size_t>(WIDTH) * HEIGHT * 3;
    const lfs::test::licht::TemporaryDirectory temp("lfs-decoded-u8-cap");

    std::array<std::filesystem::path, 3> paths;
    for (size_t idx = 0; idx < paths.size(); ++idx) {
        paths[idx] = temp.path / std::format("view_{}.jpg", idx);
        auto img = Tensor::empty({3, static_cast<size_t>(HEIGHT), static_cast<size_t>(WIDTH)},
                                 Device::CPU, DataType::Float32);
        auto* ptr = img.ptr<float>();
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < HEIGHT; ++y) {
                for (int x = 0; x < WIDTH; ++x) {
                    const size_t pos = static_cast<size_t>(c * HEIGHT + y) * WIDTH + x;
                    ptr[pos] = static_cast<float>(((x * (idx + 3) + y * (c + 2) + idx * 53) % 256)) / 255.0f;
                }
            }
        }
        save_image(paths[idx], img);
    }

    auto load_u8 = [](PipelinedImageLoader& loader, const size_t seq, const std::filesystem::path& path) {
        ImageRequest req{};
        req.sequence_id = seq;
        req.path = path;
        req.params.resize_factor = 1;
        req.params.max_width = 0;
        req.params.output_uint8 = true;
        loader.prefetch({req});
        auto ready = loader.get();
        EXPECT_TRUE(ready.error.empty()) << ready.error;
        EXPECT_EQ(ready.tensor.dtype(), DataType::UInt8);
        return ready.tensor.cpu().contiguous().to_vector_uint8();
    };

    // Subtest A: tight cap holding strictly 1 frame forces LRU eviction while keeping bytes exact.
    for (const bool use_gpu_decode : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "lru use_gpu_jpeg_decode=" << use_gpu_decode);
        auto settings = config();
        settings.use_gpu_jpeg_decode = use_gpu_decode;
        settings.max_decoded_cache_bytes = FRAME_BYTES + FRAME_BYTES / 2;
        PipelinedImageLoader loader(settings);
        const size_t cap = loader.get_stats().decoded_u8_cache_cap_bytes;
        ASSERT_LE(cap, settings.max_decoded_cache_bytes);
        ASSERT_GE(cap, FRAME_BYTES);

        const auto a1 = load_u8(loader, 0, paths[0]);
        ASSERT_EQ(a1.size(), FRAME_BYTES);
        auto st = loader.get_stats();
        EXPECT_EQ(st.decoded_u8_cache_entries, 1u);
        EXPECT_LE(st.decoded_u8_cache_bytes, cap);

        const auto b1 = load_u8(loader, 1, paths[1]);
        ASSERT_EQ(b1.size(), FRAME_BYTES);
        st = loader.get_stats();
        EXPECT_EQ(st.decoded_u8_cache_entries, 1u);
        EXPECT_LE(st.decoded_u8_cache_bytes, cap);
        EXPECT_GE(st.decoded_u8_cache_evictions, 1u);

        // B is resident -> cache hit with bit-exact bytes.
        const auto b2 = load_u8(loader, 2, paths[1]);
        EXPECT_EQ(b2, b1);
        st = loader.get_stats();
        EXPECT_EQ(st.decoded_u8_cache_hits, 1u);
        EXPECT_LE(st.decoded_u8_cache_bytes, cap);

        // C evicts B; then A was evicted earlier and must cleanly fall back to decode with bit-exact bytes.
        const auto c1 = load_u8(loader, 3, paths[2]);
        ASSERT_EQ(c1.size(), FRAME_BYTES);
        EXPECT_LE(loader.get_stats().decoded_u8_cache_bytes, cap);

        const auto a2 = load_u8(loader, 4, paths[0]);
        EXPECT_EQ(a2, a1);
        st = loader.get_stats();
        EXPECT_LE(st.decoded_u8_cache_bytes, cap);
        EXPECT_EQ(st.decoded_u8_cache_entries, 1u);
        EXPECT_GE(st.decoded_u8_cache_evictions, 3u);
    }

    // Subtest B: cap smaller than one frame gracefully bypasses caching and falls back to decode.
    {
        auto settings = config();
        settings.max_decoded_cache_bytes = FRAME_BYTES - 1;
        PipelinedImageLoader loader(settings);
        const auto first = load_u8(loader, 0, paths[0]);
        const auto second = load_u8(loader, 1, paths[0]);
        EXPECT_EQ(first, second);
        const auto st = loader.get_stats();
        EXPECT_EQ(st.decoded_u8_cache_entries, 0u);
        EXPECT_EQ(st.decoded_u8_cache_bytes, 0u);
        EXPECT_EQ(st.decoded_u8_cache_hits, 0u);
        EXPECT_GE(st.decoded_u8_cache_bypasses, 1u);
    }

    // Subtest C: explicit disable leaves decoded cache empty while preserving exact decodes.
    {
        auto settings = config();
        settings.enable_decoded_u8_cache = false;
        PipelinedImageLoader loader(settings);
        const auto first = load_u8(loader, 0, paths[0]);
        const auto second = load_u8(loader, 1, paths[0]);
        EXPECT_EQ(first, second);
        const auto st = loader.get_stats();
        EXPECT_EQ(st.decoded_u8_cache_cap_bytes, 0u);
        EXPECT_EQ(st.decoded_u8_cache_entries, 0u);
        EXPECT_EQ(st.decoded_u8_cache_bytes, 0u);
        EXPECT_EQ(st.decoded_u8_cache_hits, 0u);
    }
}

TEST_F(PipelinedImageLoaderTest, DecodedU8HostCacheIsolatesResizeMaxWidthUndistortAndSkipFlags) {
    constexpr int WIDTH = 64;
    constexpr int HEIGHT = 48;
    const lfs::test::licht::TemporaryDirectory temp("lfs-decoded-u8-keys");
    const auto jpg_path = temp.path / "pattern.jpg";
    {
        auto img = Tensor::empty({3, static_cast<size_t>(HEIGHT), static_cast<size_t>(WIDTH)},
                                 Device::CPU, DataType::Float32);
        auto* ptr = img.ptr<float>();
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < HEIGHT; ++y) {
                for (int x = 0; x < WIDTH; ++x) {
                    const size_t pos = static_cast<size_t>(c * HEIGHT + y) * WIDTH + x;
                    const float checker = ((x / 4 + y / 4) % 2 == 0) ? 0.85f : 0.15f;
                    ptr[pos] = std::clamp(0.5f * checker + 0.5f * static_cast<float>(x + c * 17) / WIDTH, 0.0f, 1.0f);
                }
            }
        }
        save_image(jpg_path, img);
    }

    UndistortParams undistort{};
    undistort.src_width = undistort.dst_width = WIDTH;
    undistort.src_height = undistort.dst_height = HEIGHT;
    undistort.src_fx = undistort.dst_fx = 55.0f;
    undistort.src_fy = undistort.dst_fy = 55.0f;
    undistort.src_cx = undistort.dst_cx = WIDTH / 2.0f;
    undistort.src_cy = undistort.dst_cy = HEIGHT / 2.0f;
    undistort.model_type = CameraModelType::PINHOLE;
    undistort.distortion[0] = 0.18f;
    undistort.num_distortion = 1;

    for (const bool use_gpu_decode : {true, false}) {
        SCOPED_TRACE(::testing::Message() << "keys use_gpu_jpeg_decode=" << use_gpu_decode);
        auto settings = config();
        settings.use_gpu_jpeg_decode = use_gpu_decode;
        settings.max_decoded_cache_bytes = 32ULL << 20;
        PipelinedImageLoader loader(settings);

        size_t seq = 0;
        auto load_req = [&](const LoadParams& params) {
            ImageRequest req{};
            req.sequence_id = seq++;
            req.path = jpg_path;
            req.params = params;
            req.undistort = params.undistort;
            loader.prefetch({req});
            auto ready = loader.get();
            EXPECT_TRUE(ready.error.empty()) << ready.error;
            return ready.tensor;
        };

        LoadParams p_orig{};
        p_orig.resize_factor = 1;
        p_orig.max_width = 0;
        p_orig.output_uint8 = true;

        LoadParams p_rf2 = p_orig;
        p_rf2.resize_factor = 2;

        LoadParams p_mw40 = p_orig;
        p_mw40.max_width = 40;

        LoadParams p_undist = p_orig;
        p_undist.undistort = &undistort;

        LoadParams p_float = p_orig;
        p_float.output_uint8 = false;

        // Prime and hit each distinct uint8 key across multiple passes (GPU derived paths populate on pass 2, hit on pass 3).
        const auto orig_1 = load_req(p_orig);
        const auto orig_2 = load_req(p_orig);
        ASSERT_EQ(orig_1.shape(), TensorShape({3, HEIGHT, WIDTH}));
        EXPECT_EQ(orig_2.cpu().contiguous().to_vector_uint8(),
                  orig_1.cpu().contiguous().to_vector_uint8());

        const auto rf2_1 = load_req(p_rf2);
        const auto rf2_2 = load_req(p_rf2);
        const auto rf2_3 = load_req(p_rf2);
        ASSERT_EQ(rf2_1.shape(), TensorShape({3, HEIGHT / 2, WIDTH / 2}));
        EXPECT_EQ(rf2_3.shape(), rf2_2.shape());
        EXPECT_EQ(rf2_3.cpu().contiguous().to_vector_uint8(),
                  rf2_2.cpu().contiguous().to_vector_uint8());

        const auto mw40_1 = load_req(p_mw40);
        const auto mw40_2 = load_req(p_mw40);
        const auto mw40_3 = load_req(p_mw40);
        EXPECT_LE(std::max(mw40_1.shape()[1], mw40_1.shape()[2]), 40u);
        EXPECT_NE(mw40_1.shape(), rf2_1.shape());
        EXPECT_EQ(mw40_3.cpu().contiguous().to_vector_uint8(),
                  mw40_2.cpu().contiguous().to_vector_uint8());

        const auto undist_1 = load_req(p_undist);
        const auto undist_2 = load_req(p_undist);
        const auto undist_3 = load_req(p_undist);
        ASSERT_EQ(undist_1.shape(), orig_1.shape());
        EXPECT_NE(undist_2.cpu().contiguous().to_vector_uint8(),
                  orig_1.cpu().contiguous().to_vector_uint8());
        EXPECT_EQ(undist_3.cpu().contiguous().to_vector_uint8(),
                  undist_2.cpu().contiguous().to_vector_uint8());

        // Float32 request sharing the original path/resize must stay Float32 and never collide with cached uint8.
        const auto f32_tensor = load_req(p_float);
        ASSERT_EQ(f32_tensor.dtype(), DataType::Float32);
        ASSERT_EQ(f32_tensor.shape(), orig_1.shape());

        // Distinct uint8 keys must coexist independently without cross-key contamination.
        const auto st = loader.get_stats();
        EXPECT_EQ(st.decoded_u8_cache_entries, 4u);
        EXPECT_GE(st.decoded_u8_cache_hits, 4u);

        // Re-fetching original after other keys still yields exact original bytes.
        const auto orig_again = load_req(p_orig);
        EXPECT_EQ(orig_again.cpu().contiguous().to_vector_uint8(),
                  orig_1.cpu().contiguous().to_vector_uint8());

        // skip_blob_cache bypasses the decoded uint8 cache without recording a hit.
        const size_t hits_before_skip = loader.get_stats().decoded_u8_cache_hits;
        LoadParams p_skip = p_orig;
        p_skip.skip_blob_cache = true;
        const auto skipped = load_req(p_skip);
        EXPECT_EQ(skipped.cpu().contiguous().to_vector_uint8(),
                  orig_1.cpu().contiguous().to_vector_uint8());
        EXPECT_EQ(loader.get_stats().decoded_u8_cache_hits, hits_before_skip);

        // clear() invalidates all decoded entries cleanly.
        loader.clear();
        EXPECT_EQ(loader.get_stats().decoded_u8_cache_entries, 0u);
        EXPECT_EQ(loader.get_stats().decoded_u8_cache_bytes, 0u);
    }
}
