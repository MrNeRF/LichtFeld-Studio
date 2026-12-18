/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/image_io.hpp"
#include "core/path_utils.hpp"
#include "io/nvcodec_image_loader.hpp"
#include "io/pipelined_image_loader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    std::string path_string(const fs::path& path) {
        return path.string();
    }

    fs::path bicycle_image_path() {
        return fs::path(PROJECT_ROOT_PATH) / "data/bicycle/images_4/_DSC8679.JPG";
    }

    struct TempFileGuard {
        fs::path path;
        ~TempFileGuard() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    };

    fs::path write_depth_png_from_bicycle_content(const std::string& filename, const uint16_t variant) {
        const fs::path source_path = bicycle_image_path();
        auto [source_data, source_width, source_height, source_channels] = lfs::core::load_image(source_path);
        if (!source_data || source_channels != 3)
            throw std::runtime_error("Failed to read bicycle source: " + path_string(source_path));
        std::vector<uint8_t> rgb(source_data, source_data + static_cast<size_t>(source_width) * source_height * 3);
        lfs::core::free_image(source_data);

        std::vector<uint16_t> depth(static_cast<size_t>(source_width) * source_height);
        for (int y = 0; y < source_height; ++y) {
            for (int x = 0; x < source_width; ++x) {
                const size_t rgb_idx = (static_cast<size_t>(y) * source_width + x) * 3;
                const uint32_t luma =
                    static_cast<uint32_t>(rgb[rgb_idx + 0]) * 77u +
                    static_cast<uint32_t>(rgb[rgb_idx + 1]) * 150u +
                    static_cast<uint32_t>(rgb[rgb_idx + 2]) * 29u;
                const uint16_t base = static_cast<uint16_t>((luma >> 8u) * 257u);
                depth[static_cast<size_t>(y) * source_width + x] =
                    static_cast<uint16_t>(base ^ variant ^
                                          static_cast<uint16_t>((x * 17 + y * 31) & 0xffu));
            }
        }
        depth.front() = 0u;
        depth.back() = 65535u;

        const fs::path output_path =
            fs::temp_directory_path() / filename;
        if (!lfs::core::save_png(output_path, depth.data(), source_width, source_height, 1, 16, 1))
            throw std::runtime_error("Failed to write depth PNG output");
        return output_path;
    }

    fs::path write_depth_png_from_bicycle_content() {
        return write_depth_png_from_bicycle_content("lfs_pipelined_sidecar_jpeg2k_depth16.png", 0u);
    }

    lfs::io::ReadyImage wait_for_ready(lfs::io::PipelinedImageLoader& loader) {
        auto ready = loader.try_get_for(std::chrono::seconds(20));
        if (!ready) {
            throw std::runtime_error("Timed out waiting for pipelined loader output");
        }
        if (ready->depth_ready_event) {
            const cudaError_t wait_status = cudaEventSynchronize(ready->depth_ready_event);
            if (wait_status != cudaSuccess) {
                throw std::runtime_error(std::string("depth event wait failed: ") +
                                         cudaGetErrorString(wait_status));
            }
            cudaEventDestroy(ready->depth_ready_event);
            ready->depth_ready_event = nullptr;
        }
        return std::move(*ready);
    }

} // namespace

TEST(PipelinedImageLoaderSidecarJpeg2k, DepthFirstTouchTranscodesThenHotDecodes) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    ASSERT_GT(device_count, 0);
    ASSERT_TRUE(lfs::io::NvCodecImageLoader::is_available());
    const TempFileGuard depth_file{write_depth_png_from_bicycle_content()};
    const fs::path& depth_path = depth_file.path;

    lfs::io::PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.jpeg_batch_size = 2;
    config.decoder_pool_size = 2;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    config.max_cache_bytes = 512ULL * 1024ULL * 1024ULL;

    lfs::io::PipelinedImageLoader loader(config);

    lfs::io::ImageRequest first;
    first.sequence_id = 1;
    first.path = bicycle_image_path();
    first.depth_path = depth_path;
    first.params.output_uint8 = false;

    loader.prefetch(std::vector<lfs::io::ImageRequest>{first});
    auto first_ready = wait_for_ready(loader);
    ASSERT_TRUE(first_ready.depth.has_value());
    const auto stats_after_first = loader.get_stats();
    EXPECT_GE(stats_after_first.jpeg_cache_entries, size_t{2});
    EXPECT_GT(stats_after_first.jpeg_cache_bytes, size_t{0});
    {
        lfs::io::PipelinedImageLoader uncached(config);
        auto input = first;
        input.params.skip_blob_cache = true;
        uncached.prefetch({input});
        const auto ready = wait_for_ready(uncached);
        ASSERT_TRUE(ready.error.empty()) << ready.error;
        ASSERT_TRUE(ready.tensor.is_valid());
        ASSERT_TRUE(ready.depth.has_value());
        EXPECT_EQ(uncached.get_stats().jpeg_cache_entries, 0u);
        EXPECT_EQ(uncached.get_stats().spill_cache_entries, 0u);
    }
    std::error_code remove_ec;
    fs::remove(depth_path, remove_ec);
    ASSERT_FALSE(fs::exists(depth_path));

    lfs::io::ImageRequest second = first;
    second.sequence_id = 2;
    loader.prefetch(std::vector<lfs::io::ImageRequest>{second});
    auto second_ready = wait_for_ready(loader);
    ASSERT_TRUE(second_ready.depth.has_value());

    const auto stats_after_second = loader.get_stats();
    EXPECT_GT(stats_after_second.hot_path_hits, stats_after_first.hot_path_hits);

    // With cache bypass, a missing source yields no depth prior.
    auto bypassed = second;
    bypassed.sequence_id = 3;
    bypassed.params.skip_blob_cache = true;
    loader.prefetch({bypassed});
    const auto bypassed_ready = wait_for_ready(loader);
    ASSERT_TRUE(bypassed_ready.error.empty()) << bypassed_ready.error;
    ASSERT_TRUE(bypassed_ready.tensor.is_valid());
    EXPECT_FALSE(bypassed_ready.depth.has_value());

    const std::vector<float> first_values = first_ready.depth->cpu().to_vector();
    const std::vector<float> second_values = second_ready.depth->cpu().to_vector();
    ASSERT_EQ(second_values.size(), first_values.size());

    constexpr float kTolerance = 1.0f / 65535.0f;
    for (size_t i = 0; i < first_values.size(); ++i) {
        ASSERT_LE(std::abs(second_values[i] - first_values[i]), kTolerance)
            << "depth mismatch at element " << i;
    }
}

TEST(PipelinedImageLoaderSidecarJpeg2k, SmallRamBudgetSpillsAndCleansOnExit) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    ASSERT_GT(device_count, 0);
    ASSERT_TRUE(lfs::io::NvCodecImageLoader::is_available());
    const TempFileGuard depth_file{
        write_depth_png_from_bicycle_content("lfs_pipelined_sidecar_jpeg2k_spill_depth16.png", 0u)};

    lfs::io::PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.jpeg_batch_size = 2;
    config.decoder_pool_size = 2;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    config.max_cache_bytes = 1;
    config.min_spill_free_bytes = 0; // the spill must not depend on free space in the temp dir

    fs::path spill_dir;
    std::vector<float> first_values;
    {
        lfs::io::PipelinedImageLoader loader(config);
        spill_dir = loader.run_spill_directory();
        ASSERT_FALSE(spill_dir.empty());

        lfs::io::ImageRequest first;
        first.sequence_id = 1;
        first.path = bicycle_image_path();
        first.depth_path = depth_file.path;
        first.params.output_uint8 = false;

        loader.prefetch(std::vector<lfs::io::ImageRequest>{first});
        auto first_ready = wait_for_ready(loader);
        ASSERT_TRUE(first_ready.depth.has_value());
        first_values = first_ready.depth->cpu().to_vector();
        const auto stats = loader.get_stats();
        EXPECT_GT(stats.spill_cache_entries, size_t{0});
        EXPECT_GT(stats.spill_cache_bytes, size_t{0});
        EXPECT_TRUE(fs::is_directory(spill_dir));

        std::error_code remove_ec;
        fs::remove(depth_file.path, remove_ec);
        ASSERT_FALSE(fs::exists(depth_file.path));

        first.sequence_id = 2;
        loader.prefetch(std::vector<lfs::io::ImageRequest>{first});
        auto streamed = wait_for_ready(loader);
        ASSERT_TRUE(streamed.depth.has_value());
        const auto streamed_values = streamed.depth->cpu().to_vector();
        ASSERT_EQ(streamed_values.size(), first_values.size());
        constexpr float kTolerance = 1.0f / 65535.0f;
        for (size_t i = 0; i < first_values.size(); ++i) {
            ASSERT_LE(std::abs(streamed_values[i] - first_values[i]), kTolerance)
                << "spilled depth mismatch at element " << i;
        }
    }
    EXPECT_FALSE(fs::exists(spill_dir));
}

TEST(PipelinedImageLoaderSidecarJpeg2k, ParameterChangesCanonicalizeFreshPerRun) {
    const auto path = bicycle_image_path();
    if (!fs::is_regular_file(path))
        GTEST_SKIP() << "bicycle dataset is absent: " << path;

    lfs::core::UndistortParams undistort{};
    undistort.src_fx = 1800.0f;
    undistort.src_fy = 1800.0f;
    undistort.src_cx = 1920.0f;
    undistort.src_cy = 1080.0f;
    undistort.dst_fx = 1750.0f;
    undistort.dst_fy = 1750.0f;
    undistort.dst_cx = 960.0f;
    undistort.dst_cy = 540.0f;
    undistort.src_width = 3840;
    undistort.src_height = 2160;
    undistort.dst_width = 1920;
    undistort.dst_height = 1080;
    undistort.model_type = lfs::core::CameraModelType::PINHOLE;
    undistort.distortion[0] = -0.08f;
    undistort.num_distortion = 1;

    const auto run = [&](const int resize_factor, const int max_width,
                         const lfs::core::UndistortParams* params) {
        lfs::io::PipelinedLoaderConfig config;
        config.jpeg_batch_size = 1;
        config.prefetch_count = 1;
        config.output_queue_size = 1;
        lfs::io::PipelinedImageLoader loader(config);
        lfs::io::ImageRequest request;
        request.sequence_id = 1;
        request.path = path;
        request.params.resize_factor = resize_factor;
        request.params.max_width = max_width;
        request.undistort = params;
        request.params.undistort = params;
        loader.prefetch({request});
        const auto ready = loader.get();
        EXPECT_TRUE(ready.error.empty()) << ready.error;
        EXPECT_TRUE(ready.tensor.is_valid());
        return ready.tensor.shape();
    };

    const auto run_a = run(2, 900, &undistort);
    const auto run_b = run(1, 0, nullptr);
    const auto run_c = run(4, 0, nullptr);

    EXPECT_NE(run_a, run_b) << "undistort/resize-off run reused run A output";
    EXPECT_NE(run_b, run_c) << "resize change reused run B output";
    EXPECT_NE(run_a, run_c) << "all parameter variants must remain distinct";
}

namespace {
    enum class DepthEncoding { Png8,
                               Png16,
                               Tiff8,
                               Tiff16,
                               TiffFloat };

    class PipelinedDepthDecode : public ::testing::TestWithParam<std::tuple<DepthEncoding, bool, bool>> {
    protected:
        void SetUp() override {
            directory_ = fs::temp_directory_path() /
                         ("lfs_depth_decode_" + std::to_string(
                                                    std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::create_directories(directory_);
        }
        void TearDown() override {
            std::error_code ec;
            fs::remove_all(directory_, ec);
        }

        // Independent little-endian, single-strip TIFF fixture; includes values
        // that would be lost by an accidental conversion through eight bits.
        void write_tiff(const fs::path& path, const int bits, const std::vector<uint32_t>& samples, int width = 8, int height = 4) {
            std::ofstream file(path, std::ios::binary);
            const auto put = [&](uint32_t value, const int bytes) {
                for (int i = 0; i < bytes; ++i) {
                    file.put(static_cast<char>(value & 255));
                    value >>= 8;
                }
            };
            file.write("II", 2);
            put(42, 2);
            put(8, 4);
            put(10, 2);
            const auto tag = [&](const uint16_t id, const uint16_t type, const uint32_t value) {
                put(id, 2);
                put(type, 2);
                put(1, 4);
                put(value, 4);
            };
            tag(256, 4, width);  // width
            tag(257, 4, height); // height
            tag(258, 3, bits);
            tag(259, 3, 1);      // uncompressed
            tag(262, 3, 1);      // grayscale
            tag(273, 4, 134);    // strip offset
            tag(277, 3, 1);      // channels
            tag(278, 4, height); // rows per strip
            tag(279, 4, samples.size() * (bits / 8));
            tag(339, 3, bits == 32 ? 3 : 1); // IEEE float or unsigned integer
            put(0, 4);
            for (const auto value : samples)
                put(value, bits / 8);
            ASSERT_TRUE(file.good());
        }

        fs::path directory_;
    };
} // namespace

TEST_P(PipelinedDepthDecode, PreservesSamplesOnColdAndCachedReads) {
    const auto [encoding, resize, spill] = GetParam();
    const bool png = encoding == DepthEncoding::Png8 || encoding == DepthEncoding::Png16;
    const int bits = encoding == DepthEncoding::TiffFloat ? 32 : encoding == DepthEncoding::Tiff16 || encoding == DepthEncoding::Png16 ? 16
                                                                                                                                       : 8;
    const int width = bits == 32 ? 1024 : 8;
    const int height = bits == 32 ? 768 : 4;
    const auto rgb_path = directory_ / "image.png";
    const auto depth_path = directory_ / (png ? "depth.PNG" : bits == 16 ? "depth.tif"
                                                                         : "depth.TIFF");
    const std::vector<uint8_t> rgb(width * height * 3, 128);
    ASSERT_TRUE(lfs::core::save_png(rgb_path, rgb.data(), width, height, 3, 8, 1));
    const std::array<uint16_t, 8> pattern{0, 1, 257, 12345, 32768, 48001, 65534, 65535};
    const std::array<float, 8> float_pattern{0.0f, 0.000001f, 0.1234567f, 0.5f, 1.0001f, 2.0f, 3.75f, 1000.25f};
    std::vector<uint8_t> u8;
    std::vector<uint16_t> u16;
    std::vector<uint32_t> samples;
    std::vector<float> expected;
    for (size_t i = 0; i < static_cast<size_t>(width * height); ++i) {
        const uint16_t value = pattern[i % pattern.size()];
        u8.push_back(static_cast<uint8_t>(value >> 8));
        u16.push_back(value);
        const float decoded = bits == 32 ? float_pattern[i % float_pattern.size()] : bits == 16 ? static_cast<float>(value) / 65535.0f
                                                                                                : static_cast<float>(u8.back()) / 255.0f;
        expected.push_back(decoded);
        samples.push_back(bits == 32 ? std::bit_cast<uint32_t>(decoded) : bits == 16 ? value
                                                                                     : u8.back());
    }
    if (png) {
        ASSERT_TRUE(lfs::core::save_png(depth_path, bits == 16 ? static_cast<void*>(u16.data()) : static_cast<void*>(u8.data()),
                                        width, height, 1, bits, 1));
    } else {
        write_tiff(depth_path, bits, samples, width, height);
    }

    lfs::io::PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.decoder_pool_size = 1;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    if (spill) {
        config.max_cache_bytes = 1;
        config.min_spill_free_bytes = 0;
    }
    lfs::io::PipelinedImageLoader loader(config);
    lfs::io::ImageRequest request;
    request.path = rgb_path;
    request.depth_path = depth_path;
    request.sequence_id = 1;
    request.aux_target_width = resize ? width / 2 : width;
    request.aux_target_height = resize ? height / 2 : height;
    // A prior larger than its target is resized to it by the loader, which caches the result;
    // one no larger travels at its own size and the loss enlarges it.
    const bool own_size = !resize;
    request.depth_own_size = own_size;
    request.normal_own_size = own_size;
    // What the loader delivers for a larger prior, and the loss's fit for one at its own size.
    const auto reference = lfs::core::resize_depth_prior(
                               lfs::core::Tensor::from_vector(expected, {size_t(height), size_t(width)}, lfs::core::Device::CUDA),
                               request.aux_target_height, request.aux_target_width)
                               .cpu()
                               .to_vector();
    const auto fitted = [&](const lfs::io::ReadyImage& ready) {
        if (!own_size) {
            EXPECT_FALSE(ready.depth_own_size);
            EXPECT_EQ(ready.depth->shape(),
                      (lfs::core::TensorShape({size_t(request.aux_target_height), size_t(request.aux_target_width)})));
            return ready.depth->cpu().to_vector();
        }
        EXPECT_EQ(ready.depth->shape(), (lfs::core::TensorShape({size_t(height), size_t(width)})));
        EXPECT_TRUE(ready.depth_own_size);
        EXPECT_EQ(ready.prior_target_width, request.aux_target_width);
        EXPECT_EQ(ready.prior_target_height, request.aux_target_height);
        return lfs::core::fit_depth_prior(*ready.depth, ready.prior_target_height, ready.prior_target_width,
                                          request.aux_target_height, request.aux_target_width)
            .cpu()
            .to_vector();
    };
    std::vector<float> first_visit;
    for (int pass = 0; pass < 2; ++pass) {
        SCOPED_TRACE(pass);
        const auto start = std::chrono::steady_clock::now();
        loader.prefetch({request});
        const auto ready = wait_for_ready(loader);
        ASSERT_TRUE(ready.depth.has_value());
        const auto delivered = ready.depth->cpu().to_vector();
        RecordProperty(pass == 0 ? "cold_ms" : "cached_ms",
                       std::to_string(std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - start)
                                          .count()));
        const auto cache = loader.get_stats();
        RecordProperty("total_cache_bytes", std::to_string(cache.jpeg_cache_bytes + cache.spill_cache_bytes));
        RecordProperty("depth_bytes", std::to_string(delivered.size() * sizeof(float)));
        const auto values = fitted(ready);
        ASSERT_EQ(values.size(), reference.size());
        // A resized prior is cached as 16-bit J2K of [0,1] depth, one rounding step from the first visit.
        const float tolerance = own_size || pass == 0 ? 1e-6f : 1.0f / 65535.0f;
        for (size_t i = 0; i < values.size(); ++i) {
            if (bits == 32)
                ASSERT_EQ(values[i], reference[i]) << "sample " << i;
            else
                ASSERT_NEAR(values[i], reference[i], tolerance) << "sample " << i;
        }
        if (pass == 0) {
            first_visit = delivered;
            ASSERT_TRUE(fs::remove(depth_path));
            ASSERT_FALSE(fs::exists(depth_path));
        } else if (own_size && (png || bits == 32)) {
            // A cached visit repeats the first visit's decode.
            ASSERT_EQ(delivered, first_visit);
        } else if (own_size) {
            // Integer TIFF depth: the reader divides by 255 or 65535, the 16-bit cache
            // multiplies by 1/65535, so the two can differ in the last bit.
            ASSERT_EQ(delivered.size(), first_visit.size());
            for (size_t i = 0; i < delivered.size(); ++i)
                ASSERT_NEAR(delivered[i], first_visit[i], 1.2e-7f) << "sample " << i;
        }
        ++request.sequence_id;
    }
    if (bits == 32) {
        const auto normal_path = directory_ / "normal.png";
        ASSERT_TRUE(lfs::core::save_png(normal_path, rgb.data(), width, height, 3, 8, 1));
        request.normal_path = normal_path;
        for (int pass = 0; pass < 2; ++pass) {
            loader.prefetch({request});
            auto ready = wait_for_ready(loader);
            ASSERT_TRUE(ready.depth.has_value());
            ASSERT_TRUE(ready.normal.has_value());
            EXPECT_EQ(fitted(ready), reference);
            if (ready.normal_ready_event) {
                ASSERT_EQ(cudaEventSynchronize(ready.normal_ready_event), cudaSuccess);
                ASSERT_EQ(cudaEventDestroy(ready.normal_ready_event), cudaSuccess);
                ready.normal_ready_event = nullptr;
            }
            if (pass == 0)
                ASSERT_TRUE(fs::remove(normal_path));
            ++request.sequence_id;
        }
    }
    const auto stats = loader.get_stats();
    if (spill)
        EXPECT_GT(stats.spill_cache_entries, 0u);
}

INSTANTIATE_TEST_SUITE_P(Formats, PipelinedDepthDecode,
                         ::testing::Combine(::testing::Values(DepthEncoding::Png8, DepthEncoding::Png16,
                                                              DepthEncoding::Tiff8, DepthEncoding::Tiff16,
                                                              DepthEncoding::TiffFloat),
                                            ::testing::Bool(), ::testing::Bool()));

TEST(PipelinedImageLoaderSidecarJpeg2k, MultiViewNormalCachePreservesEverySample) {
    int device_count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
    ASSERT_GT(device_count, 0);
    ASSERT_TRUE(lfs::io::NvCodecImageLoader::is_available());

    const auto temp_dir = fs::temp_directory_path() /
                          ("lfs_view_normal_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp_dir);
    struct DirCleanup {
        fs::path path;
        ~DirCleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{temp_dir};

    constexpr int W = 256;
    constexpr int H = 256;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3, 128u);
    std::vector<uint16_t> normal_u16(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float u = (static_cast<float>(x) / static_cast<float>(W - 1)) * 2.0f - 1.0f;
            const float v = (static_cast<float>(y) / static_cast<float>(H - 1)) * 2.0f - 1.0f;
            const float nx = 0.4f * u;
            const float ny = 0.4f * v;
            const float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
            const size_t idx = (static_cast<size_t>(y) * W + x) * 3;
            normal_u16[idx + 0] = static_cast<uint16_t>(std::lround((nx * 0.5f + 0.5f) * 65535.0f));
            normal_u16[idx + 1] = static_cast<uint16_t>(std::lround((ny * 0.5f + 0.5f) * 65535.0f));
            normal_u16[idx + 2] = static_cast<uint16_t>(std::lround((nz * 0.5f + 0.5f) * 65535.0f));
        }
    }
    const auto rgb_path = temp_dir / "img.png";
    const auto normal_path = temp_dir / "normal.png";
    ASSERT_TRUE(lfs::core::save_png(rgb_path, rgb.data(), W, H, 3, 8, 1));
    ASSERT_TRUE(lfs::core::save_png(normal_path, normal_u16.data(), W, H, 3, 16, 1));

    lfs::core::UndistortParams view{};
    view.src_fx = view.src_fy = 128.0f;
    view.src_cx = view.src_cy = 128.0f;
    view.dst_fx = view.dst_fy = 128.0f;
    view.dst_cx = view.dst_cy = 128.0f;
    view.src_width = view.dst_width = W;
    view.src_height = view.dst_height = H;
    view.model_type = lfs::core::CameraModelType::FISHEYE;
    view.view = true;
    view.view_rotation[0] = 1.0f;
    view.view_rotation[4] = 1.0f;
    view.view_rotation[8] = 1.0f;
    ASSERT_TRUE(lfs::core::is_view(view));

    lfs::io::PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.decoder_pool_size = 1;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    config.max_cache_bytes = 64ULL << 20;
    config.min_spill_free_bytes = 0;

    lfs::io::PipelinedImageLoader loader(config);
    lfs::io::ImageRequest req;
    req.sequence_id = 1;
    req.path = rgb_path;
    req.normal_path = normal_path;
    req.undistort = &view;
    req.params.undistort = &view;
    req.aux_target_width = W;
    req.aux_target_height = H;

    const auto fetch = [&](const size_t seq) {
        req.sequence_id = seq;
        loader.prefetch({req});
        auto ready = loader.try_get_for(std::chrono::seconds(20));
        EXPECT_TRUE(ready.has_value());
        EXPECT_TRUE(ready && ready->normal.has_value());
        if (ready && ready->normal_ready_event) {
            EXPECT_EQ(cudaEventSynchronize(ready->normal_ready_event), cudaSuccess);
            EXPECT_EQ(cudaEventDestroy(ready->normal_ready_event), cudaSuccess);
            ready->normal_ready_event = nullptr;
        }
        return ready->normal->cpu().to_vector();
    };

    const auto cold = fetch(1);
    const auto stats_after_cold = loader.get_stats();
    const size_t raw_normal_bytes = static_cast<size_t>(W) * H * 3 * sizeof(float);
    EXPECT_LT(stats_after_cold.jpeg_cache_bytes, raw_normal_bytes);
    ASSERT_TRUE(fs::remove(normal_path));
    const auto hot = fetch(2);
    ASSERT_EQ(cold.size(), hot.size());
    for (size_t i = 0; i < cold.size(); ++i) {
        EXPECT_NEAR(cold[i], hot[i], 2e-4f);
    }
    const size_t plane = static_cast<size_t>(W) * H;
    size_t valid = 0;
    for (size_t i = 0; i < plane; ++i) {
        const float length = std::hypot(hot[i], hot[plane + i], hot[2 * plane + i]);
        if (length > .5f) {
            EXPECT_NEAR(length, 1.0f, 1e-4f);
            ++valid;
        }
    }
    EXPECT_GT(valid, plane / 2);

    // Verify compressed RGB + 16-bit J2K view normals survive spill & re-promotion.
    const size_t released = loader.release_host_cache(stats_after_cold.jpeg_cache_bytes);
    ASSERT_GT(released, 0u);
    EXPECT_EQ(loader.get_stats().jpeg_cache_entries, 0u);
    EXPECT_GT(loader.get_stats().spill_cache_entries, 0u);
    const auto after_spill = fetch(3);
    ASSERT_EQ(after_spill.size(), hot.size());
    for (size_t i = 0; i < hot.size(); ++i) {
        EXPECT_NEAR(after_spill[i], hot[i], 1e-5f);
    }
}

TEST(PipelinedImageLoaderSidecarJpeg2k, UndistortedRgbDepthAndNormalsStayCompressedThroughSpillRecovery) {
    if (!lfs::io::NvCodecImageLoader::is_available()) {
        GTEST_SKIP() << "nvImageCodec unavailable";
    }
    const auto temp_dir = fs::temp_directory_path() / "lfs_test_undistort_rgb_depth_normal_spill";
    fs::remove_all(temp_dir);
    fs::create_directories(temp_dir);
    struct DirCleanup {
        fs::path path;
        ~DirCleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{temp_dir};

    constexpr int W = 256;
    constexpr int H = 256;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3);
    std::vector<uint16_t> depth_u16(static_cast<size_t>(W) * H);
    std::vector<uint16_t> normal_u16(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t px = static_cast<size_t>(y) * W + x;
            rgb[px * 3 + 0] = static_cast<uint8_t>((x * 255) / (W - 1));
            rgb[px * 3 + 1] = static_cast<uint8_t>((y * 255) / (H - 1));
            rgb[px * 3 + 2] = static_cast<uint8_t>(((x + y) * 127) / (W + H - 2));
            depth_u16[px] = static_cast<uint16_t>(1000 + ((x + y) * 40000) / (W + H));
            const float u = (static_cast<float>(x) / static_cast<float>(W - 1)) * 2.0f - 1.0f;
            const float v = (static_cast<float>(y) / static_cast<float>(H - 1)) * 2.0f - 1.0f;
            const float nx = 0.3f * u;
            const float ny = 0.3f * v;
            const float nz = std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
            normal_u16[px * 3 + 0] = static_cast<uint16_t>(std::lround((nx * 0.5f + 0.5f) * 65535.0f));
            normal_u16[px * 3 + 1] = static_cast<uint16_t>(std::lround((ny * 0.5f + 0.5f) * 65535.0f));
            normal_u16[px * 3 + 2] = static_cast<uint16_t>(std::lround((nz * 0.5f + 0.5f) * 65535.0f));
        }
    }
    const auto rgb_path = temp_dir / "img.png";
    const auto depth_path = temp_dir / "depth.png";
    const auto normal_path = temp_dir / "normal.png";
    ASSERT_TRUE(lfs::core::save_png(rgb_path, rgb.data(), W, H, 3, 8, 1));
    ASSERT_TRUE(lfs::core::save_png(depth_path, depth_u16.data(), W, H, 1, 16, 1));
    ASSERT_TRUE(lfs::core::save_png(normal_path, normal_u16.data(), W, H, 3, 16, 1));

    lfs::core::UndistortParams view{};
    view.src_fx = view.src_fy = 128.0f;
    view.src_cx = view.src_cy = 128.0f;
    view.dst_fx = view.dst_fy = 128.0f;
    view.dst_cx = view.dst_cy = 128.0f;
    view.src_width = view.dst_width = W;
    view.src_height = view.dst_height = H;
    view.model_type = lfs::core::CameraModelType::FISHEYE;
    view.view = true;
    view.view_rotation[0] = view.view_rotation[4] = view.view_rotation[8] = 1.0f;

    lfs::io::PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.decoder_pool_size = 1;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    config.max_cache_bytes = 64ULL << 20;
    config.min_spill_free_bytes = 0;

    lfs::io::PipelinedImageLoader loader(config);
    lfs::io::ImageRequest req;
    req.path = rgb_path;
    req.depth_path = depth_path;
    req.normal_path = normal_path;
    req.undistort = &view;
    req.params.undistort = &view;
    req.params.output_uint8 = true;
    req.aux_target_width = W;
    req.aux_target_height = H;

    struct FrameData {
        std::vector<float> depth;
        std::vector<float> normal;
    };
    const auto fetch = [&](const size_t seq) {
        req.sequence_id = seq;
        loader.prefetch({req});
        auto ready = loader.try_get_for(std::chrono::seconds(20));
        EXPECT_TRUE(ready.has_value());
        EXPECT_TRUE(ready && ready->depth.has_value() && ready->normal.has_value());
        if (ready && ready->depth_ready_event) {
            EXPECT_EQ(cudaEventSynchronize(ready->depth_ready_event), cudaSuccess);
            EXPECT_EQ(cudaEventDestroy(ready->depth_ready_event), cudaSuccess);
        }
        if (ready && ready->normal_ready_event) {
            EXPECT_EQ(cudaEventSynchronize(ready->normal_ready_event), cudaSuccess);
            EXPECT_EQ(cudaEventDestroy(ready->normal_ready_event), cudaSuccess);
        }
        return FrameData{ready->depth->cpu().to_vector(), ready->normal->cpu().to_vector()};
    };

    const auto cold = fetch(1);
    const auto cold_stats = loader.get_stats();
    ASSERT_EQ(cold_stats.jpeg_cache_entries, 3u);
    const size_t raw_combined = static_cast<size_t>(W) * H * (3 + sizeof(float) + 3 * sizeof(float));
    EXPECT_LT(cold_stats.jpeg_cache_bytes, raw_combined / 2);

    ASSERT_TRUE(fs::remove(depth_path));
    ASSERT_TRUE(fs::remove(normal_path));
    const auto hot = fetch(2);
    ASSERT_EQ(cold.depth.size(), hot.depth.size());
    for (size_t i = 0; i < cold.depth.size(); ++i)
        EXPECT_NEAR(cold.depth[i], hot.depth[i], 2e-4f);
    ASSERT_EQ(cold.normal.size(), hot.normal.size());
    for (size_t i = 0; i < cold.normal.size(); ++i)
        EXPECT_NEAR(cold.normal[i], hot.normal[i], 2e-4f);

    const size_t released = loader.release_host_cache(cold_stats.jpeg_cache_bytes);
    ASSERT_GT(released, 0u);
    EXPECT_EQ(loader.get_stats().jpeg_cache_entries, 0u);
    EXPECT_EQ(loader.get_stats().spill_cache_entries, 3u);

    const auto recovered = fetch(3);
    ASSERT_EQ(recovered.depth.size(), hot.depth.size());
    for (size_t i = 0; i < hot.depth.size(); ++i)
        EXPECT_NEAR(recovered.depth[i], hot.depth[i], 1e-4f);
    ASSERT_EQ(recovered.normal.size(), hot.normal.size());
    for (size_t i = 0; i < hot.normal.size(); ++i)
        EXPECT_NEAR(recovered.normal[i], hot.normal[i], 1e-4f);
}
