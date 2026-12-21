/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/camera.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "io/cache_image_loader.hpp"
#include "io/pipelined_image_loader.hpp"
#include "licht_test_support.hpp"
#include "training/dataset.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <tuple>

namespace {
    using namespace lfs::core;
    constexpr size_t width = 129, height = 97;

    std::vector<uint8_t> normalized_mask_bytes(const Tensor& mask) {
        const auto values = mask.to(DataType::Float32).cpu().to_vector();
        std::vector<uint8_t> bytes(values.size());
        std::transform(values.begin(), values.end(), bytes.begin(), [](const float value) {
            return static_cast<uint8_t>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        });
        return bytes;
    }

    void expect_only_canonical_classes(const Tensor& mask, const bool allow_segment) {
        const auto bytes = normalized_mask_bytes(mask);
        ASSERT_FALSE(bytes.empty());
        for (const uint8_t value : bytes) {
            EXPECT_TRUE(value == 0 || value == 255 || (allow_segment && value == 128))
                << static_cast<int>(value);
        }
    }

    class MaskResizedCache : public ::testing::Test {
    protected:
        lfs::test::licht::TemporaryDirectory temp{"mask-resized-cache"};
        void SetUp() override {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
                GTEST_SKIP() << "CUDA unavailable";
            // The loader is a process singleton that an earlier test's trainer may have switched to CPU
            // caching; its cache would keep serving the first mask.png after this test rewrites it.
            auto& cache = lfs::io::CacheLoader::getInstance(false);
            cache.reset_cache();
            cache.update_cache_params(false, 0, lfs::io::DEFAULT_MIN_FREE_GB, lfs::io::DEFAULT_MIN_FREE_MEMORY_RATIO,
                                      true, lfs::io::DEFAULT_PRINT_STATUS_FREQ);
            set_image_loader([](const ImageLoadParams& p) {
                return lfs::io::CacheLoader::getInstance().load_cached_image(p.path,
                                                                             {.resize_factor = p.resize_factor, .max_width = p.max_width, .cuda_stream = p.stream, .output_uint8 = p.output_uint8, .mask_grayscale = p.mask_grayscale});
            });
            const std::vector<uint8_t> rgb(width * height * 3, 96);
            ASSERT_TRUE(save_png(temp.path / "image.png", rgb.data(), width, height, 3, 8, 0));
        }
        auto config() {
            lfs::io::PipelinedLoaderConfig c;
            c.prefetch_count = 1;
            c.output_queue_size = 2;
            c.jpeg_batch_size = 1;
            c.decoder_pool_size = 1;
            c.io_threads = 1;
            c.cold_process_threads = 1;
            c.max_cache_bytes = 8 * 1024 * 1024;
            return c;
        }
        auto camera(bool warped) {
            auto radial = warped ? Tensor::from_vector({-.1f, .02f}, {2}, Device::CPU) : Tensor{};
            auto cam = std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                                110.f, 110.f, width / 2.f, height / 2.f, radial, Tensor{}, CameraModelType::PINHOLE,
                                                "image.png", temp.path / "image.png", temp.path / "mask.png", width, height, 0);
            if (warped)
                cam->prepare_undistortion();
            return cam;
        }

        void write_rgba_image(const std::vector<uint8_t>& alpha) {
            ASSERT_EQ(alpha.size(), width * height);
            std::vector<uint8_t> rgba(width * height * 4, 0);
            for (size_t i = 0; i < alpha.size(); ++i) {
                rgba[4 * i + 0] = 64;
                rgba[4 * i + 1] = 96;
                rgba[4 * i + 2] = 160;
                rgba[4 * i + 3] = alpha[i];
            }
            ASSERT_TRUE(save_png(temp.path / "image.png", rgba.data(), width, height, 4, 8, 0));
        }
    };
} // namespace

TEST(ThreeClassDominance, NearEqualMassUsesConservativePriority) {
    EXPECT_FLOAT_EQ(lfs::core::dominant_three_class(
                        0.4999999999999998, 0.5000000000000002, 0.0),
                    0.0f);
    EXPECT_FLOAT_EQ(lfs::core::dominant_three_class(
                        0.5000000000000002, 0.4999999999999998, 0.0),
                    0.0f);
}

TEST_F(MaskResizedCache, CameraColdHotAndSpilledMasksShareTheExistingByteGrid) {
    nlohmann::json evidence = nlohmann::json::array();
    for (const bool every_byte : {false, true}) {
        constexpr uint8_t bands[]{0, 1, 63, 127, 128, 129, 200, 249, 250, 251, 254, 255};
        std::vector<uint8_t> bytes(width * height);
        std::vector<float> normalized(bytes.size());
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = every_byte ? static_cast<uint8_t>(i % 256) : bands[(i % width) * 12 / width];
            normalized[i] = static_cast<float>(static_cast<double>(bytes[i]) / 255.0);
        }
        ASSERT_TRUE(save_png(temp.path / "mask.png", bytes.data(), width, height, 1, 8, 0));
        const auto reference_source = Tensor::from_vector(normalized, {height, width}, Device::CUDA);
        for (const bool warped : {false, true}) {
            for (const int resize : {1, 2, 4}) {
                auto cam = camera(warped);
                auto reference = reference_source;
                if (warped) {
                    const auto scaled = prepare_undistort_params(cam->undistort_params(), width, height, resize, 0);
                    reference = undistort_mask_area(reference_source, scaled, nullptr);
                } else if (resize != 1) {
                    const auto [w, h] = resized_image_dimensions(width, height, resize, 0);
                    reference = lanczos_resize_grayscale(reference_source, h, w);
                }
                auto grid = reference.cpu().to_vector();
                // Independent host version of the established cache truncation,
                // followed by correctly rounded normalization.
                for (float& value : grid) {
                    const auto byte = static_cast<uint8_t>(std::clamp(value * 255.f, 0.f, 255.f));
                    value = static_cast<float>(static_cast<double>(byte) / 255.0);
                }
                for (const bool invert : {false, true}) {
                    for (const float threshold : {0.f, std::nextafter(0.f, 1.f), .5f, 1.f}) {
                        SCOPED_TRACE(every_byte);
                        SCOPED_TRACE(warped);
                        SCOPED_TRACE(resize);
                        SCOPED_TRACE(invert);
                        SCOPED_TRACE(threshold);
                        std::vector<float> expected(grid.size());
                        for (size_t i = 0; i < grid.size(); ++i) {
                            const float value = invert ? 1.f - grid[i] : grid[i];
                            expected[i] = threshold > 0.f ? float(value >= threshold) : value;
                        }
                        lfs::io::PipelinedImageLoader loader(config());
                        lfs::io::ImageRequest r;
                        r.path = temp.path / "image.png";
                        r.mask_path = temp.path / "mask.png";
                        r.params.resize_factor = resize;
                        r.mask_params = {.invert = invert, .threshold = threshold};
                        if (warped)
                            r.params.undistort = r.undistort = &cam->undistort_params();
                        std::vector<float> first;
                        for (size_t visit = 0; visit < 3; ++visit) {
                            if (visit == 2) {
                                const auto stats = loader.get_stats();
                                ASSERT_GT(loader.release_host_cache(stats.jpeg_cache_bytes), 0u);
                            }
                            r.sequence_id = visit;
                            loader.prefetch({r});
                            const auto ready = loader.get();
                            ASSERT_TRUE(ready.error.empty()) << ready.error;
                            ASSERT_TRUE(ready.mask);
                            const auto actual = ready.mask->cpu().to_vector();
                            ASSERT_EQ(actual.size(), expected.size());
                            size_t wrong = 0;
                            for (size_t i = 0; i < actual.size(); ++i)
                                wrong += std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]);
                            EXPECT_EQ(wrong, 0u) << "visit=" << visit;
                            if (!visit)
                                first = actual;
                            if (!every_byte && !warped && !invert && visit == 1)
                                evidence.push_back({{"resize", resize}, {"threshold", threshold}, {"first", {{"shape", {ready.mask->shape()[0], ready.mask->shape()[1]}}, {"values", first}}}, {"second", {{"shape", {ready.mask->shape()[0], ready.mask->shape()[1]}}, {"values", actual}}}});
                        }
                        const auto evaluated = cam->load_and_get_mask(resize, 0, invert, threshold, threshold > 0.f).to(DataType::Float32).cpu().to_vector();
                        ASSERT_EQ(evaluated.size(), expected.size());
                        size_t wrong = 0;
                        for (size_t i = 0; i < evaluated.size(); ++i)
                            wrong += std::bit_cast<uint32_t>(evaluated[i]) != std::bit_cast<uint32_t>(expected[i]);
                        EXPECT_EQ(wrong, 0u) << "Camera evaluation";
                    }
                }
            }
        }
    }
    if (const char* path = std::getenv("LFS_MASK_RESIZED_EVIDENCE"))
        std::ofstream(path) << evidence.dump();
}

TEST_F(MaskResizedCache, ThreeClassPrewarpResizeDoesNotInventClasses) {
    std::vector<uint8_t> binary(width * height);
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x)
            binary[y * width + x] = x < width / 2 ? 0 : 255;
    ASSERT_TRUE(save_png(temp.path / "mask.png", binary.data(), width, height, 1, 8, 0));

    for (const auto [resize_factor, max_width] :
         std::array<std::pair<int, int>, 2>{{{2, 0}, {1, 53}}}) {
        auto cam = camera(false);
        const auto mask = cam->load_and_get_mask(
            resize_factor, max_width, false, 0.0f, false, false, MaskSampling::ThreeClass);
        expect_only_canonical_classes(mask, false);
    }

    std::vector<uint8_t> bands(width * height);
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            bands[y * width + x] = x < width / 3 ? 0 : (x < 2 * width / 3 ? 128 : 255);
        }
    }
    ASSERT_TRUE(save_png(temp.path / "mask.png", bands.data(), width, height, 1, 8, 0));
    auto cam = camera(false);
    const auto mask = cam->load_and_get_mask(
        1, 53, false, 0.0f, false, false, MaskSampling::ThreeClass);
    expect_only_canonical_classes(mask, true);

    const auto resample_pair = [](const uint8_t first, const uint8_t second) {
        auto source = Tensor::empty({1, 2}, Device::CPU, DataType::UInt8);
        source.ptr<uint8_t>()[0] = first;
        source.ptr<uint8_t>()[1] = second;
        source = source.to(Device::CUDA);
        return normalized_mask_bytes(lanczos_resize_grayscale(
            source, 1, 1, 2, nullptr, true, MaskSampling::ThreeClass));
    };
    EXPECT_EQ(resample_pair(0, 255), (std::vector<uint8_t>{0}));
    EXPECT_EQ(resample_pair(128, 255), (std::vector<uint8_t>{255}));
    EXPECT_EQ(resample_pair(0, 128), (std::vector<uint8_t>{0}));
}

TEST_F(MaskResizedCache, NonIntegerSymmetricTiesUseConservativePriority) {
    const std::array<std::tuple<uint8_t, uint8_t, uint8_t>, 6> cases{{
        {0, 128, 0},
        {128, 0, 0},
        {255, 128, 255},
        {128, 255, 255},
        {0, 255, 0},
        {255, 0, 0},
    }};
    for (const bool float_input : {false, true}) {
        for (const auto& [left, right, expected] : cases) {
            SCOPED_TRACE(float_input);
            SCOPED_TRACE(static_cast<int>(left));
            SCOPED_TRACE(static_cast<int>(right));
            std::vector<uint8_t> bytes(8, left);
            std::fill(bytes.begin() + 4, bytes.end(), right);
            Tensor source;
            if (float_input) {
                std::vector<float> values(bytes.size());
                std::transform(bytes.begin(), bytes.end(), values.begin(), [](const uint8_t value) {
                    return static_cast<float>(value) / 255.0f;
                });
                source = Tensor::from_vector(values, {1, 8}, Device::CUDA);
            } else {
                source = Tensor::empty({1, 8}, Device::CPU, DataType::UInt8);
                std::copy(bytes.begin(), bytes.end(), source.ptr<uint8_t>());
                source = source.to(Device::CUDA);
            }
            const auto resized = normalized_mask_bytes(lanczos_resize_grayscale(
                source, 1, 5, 2, nullptr, true, MaskSampling::ThreeClass));
            ASSERT_EQ(resized.size(), 5u);
            EXPECT_EQ(resized[2], expected);
        }
    }
}

TEST_F(MaskResizedCache, SemanticResizeMatchesNonContiguousAndCrossStreamInputs) {
    std::vector<float> values(24);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(std::array<uint8_t, 3>{0, 128, 255}[i % 3]) / 255.0f;
    const auto storage = Tensor::from_vector(values, {4, 6}, Device::CUDA);
    const auto view = storage.transpose(0, 1);
    ASSERT_FALSE(view.is_contiguous());
    const auto expected = lanczos_resize_grayscale(
        view.contiguous(), 3, 2, 2, nullptr, false, MaskSampling::ThreeClass);
    const auto actual = lanczos_resize_grayscale(
        view, 3, 2, 2, nullptr, false, MaskSampling::ThreeClass);
    EXPECT_EQ(normalized_mask_bytes(actual), normalized_mask_bytes(expected));

    cudaStream_t producer_stream = nullptr;
    cudaStream_t resize_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&producer_stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&resize_stream, cudaStreamNonBlocking), cudaSuccess);
    {
        auto produced = Tensor::empty({8, 8}, Device::CUDA, DataType::UInt8);
        produced.sync_to_stream(producer_stream);
        ASSERT_EQ(cudaMemsetAsync(produced.data_ptr(), 251, produced.bytes(), producer_stream), cudaSuccess);
        produced.set_stream(producer_stream);
        const auto resized = lanczos_resize_grayscale(
            produced, 4, 4, 2, resize_stream, true, MaskSampling::ThreeClass);
        const auto bytes = normalized_mask_bytes(resized);
        ASSERT_EQ(bytes.size(), 16u);
        EXPECT_TRUE(std::all_of(bytes.begin(), bytes.end(), [](const uint8_t value) { return value == 255; }));
    }
    EXPECT_EQ(cudaStreamDestroy(resize_stream), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(producer_stream), cudaSuccess);
}

TEST_F(MaskResizedCache, SemanticResizeMaterializesDeferredStridedView) {
    // A deferred permutation (large enough to exceed the 4 KiB eager threshold)
    // advertises dense storage and materializes as a strided view.
    constexpr size_t kRows = 64;
    constexpr size_t kCols = 96;
    std::vector<float> values(kRows * kCols);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(std::array<uint8_t, 3>{0, 128, 255}[i % 3]) / 255.0f;
    std::vector<float> halves(values.size());
    std::transform(values.begin(), values.end(), halves.begin(), [](const float value) { return value * 0.5f; });
    const auto deferred = Tensor::from_vector(halves, {kRows, kCols}, Device::CUDA).mul(2.0f).permute({1, 0});
    ASSERT_TRUE(deferred.is_deferred());
    const auto expected = lanczos_resize_grayscale(
        Tensor::from_vector(values, {kRows, kCols}, Device::CUDA).transpose(0, 1).contiguous(),
        static_cast<int>(kCols / 2), static_cast<int>(kRows / 2), 2, nullptr, false, MaskSampling::ThreeClass);
    const auto actual = lanczos_resize_grayscale(
        deferred, static_cast<int>(kCols / 2), static_cast<int>(kRows / 2), 2, nullptr, false,
        MaskSampling::ThreeClass);
    EXPECT_EQ(normalized_mask_bytes(actual), normalized_mask_bytes(expected));
}

TEST_F(MaskResizedCache, CameraSemanticMaskAcceptsNonContiguousFloatView) {
    std::vector<float> values(width * height);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(std::array<uint8_t, 3>{0, 128, 255}[i % 3]) / 255.0f;
    const auto storage = Tensor::from_vector(values, {width, height}, Device::CUDA);
    const auto view = storage.transpose(0, 1);
    ASSERT_EQ(view.shape(), TensorShape({height, width}));
    ASSERT_FALSE(view.is_contiguous());

    auto strided_camera = camera(false);
    strided_camera->set_mask_tensor(view);
    auto contiguous_camera = camera(false);
    contiguous_camera->set_mask_tensor(view.contiguous());
    const auto strided = strided_camera->load_and_get_mask(
        2, 0, false, 0.0f, false, false, MaskSampling::ThreeClass);
    const auto contiguous = contiguous_camera->load_and_get_mask(
        2, 0, false, 0.0f, false, false, MaskSampling::ThreeClass);
    EXPECT_EQ(normalized_mask_bytes(strided), normalized_mask_bytes(contiguous));
}

TEST_F(MaskResizedCache, ThreeClassUndistortDoesNotInventClasses) {
    auto run = [&](const std::vector<uint8_t>& bytes, const bool allow_segment) {
        std::vector<float> normalized(bytes.size());
        std::transform(bytes.begin(), bytes.end(), normalized.begin(), [](const uint8_t value) {
            return static_cast<float>(value) / 255.0f;
        });
        auto cam = camera(true);
        const auto scaled = prepare_undistort_params(
            cam->undistort_params(), static_cast<int>(width), static_cast<int>(height), 2, 0);
        const auto mask = undistort_mask_area(
            Tensor::from_vector(normalized, {height, width}, Device::CUDA),
            scaled, nullptr, MaskSampling::ThreeClass);
        expect_only_canonical_classes(mask, allow_segment);
    };

    std::vector<uint8_t> binary(width * height);
    std::vector<uint8_t> bands(width * height);
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            binary[y * width + x] = x < width / 2 ? 0 : 255;
            bands[y * width + x] = x < width / 3 ? 0 : (x < 2 * width / 3 ? 128 : 255);
        }
    }
    run(binary, false);
    run(bands, true);

    UndistortParams tie_params{};
    tie_params.src_fx = 2.0f;
    tie_params.src_fy = 1.0f;
    tie_params.src_cx = 1.0f;
    tie_params.src_cy = 0.5f;
    tie_params.dst_fx = 1.0f;
    tie_params.dst_fy = 1.0f;
    tie_params.dst_cx = 0.5f;
    tie_params.dst_cy = 0.5f;
    tie_params.src_width = 2;
    tie_params.src_height = 1;
    tie_params.dst_width = 1;
    tie_params.dst_height = 1;
    tie_params.model_type = CameraModelType::PINHOLE;
    const auto resample_pair = [&tie_params](const uint8_t first, const uint8_t second) {
        const auto source = Tensor::from_vector(
            std::vector<float>{static_cast<float>(first) / 255.0f,
                               static_cast<float>(second) / 255.0f},
            {1, 2}, Device::CUDA);
        return normalized_mask_bytes(undistort_mask_area(
            source, tie_params, nullptr, MaskSampling::ThreeClass));
    };
    EXPECT_EQ(resample_pair(0, 255), (std::vector<uint8_t>{0}));
    EXPECT_EQ(resample_pair(128, 255), (std::vector<uint8_t>{255}));
    EXPECT_EQ(resample_pair(0, 128), (std::vector<uint8_t>{0}));
}

TEST_F(MaskResizedCache, CameraMaskCacheSeparatesSamplingPoliciesInBothOrders) {
    const std::vector<uint8_t> authored(width * height, 64);
    ASSERT_TRUE(save_png(temp.path / "mask.png", authored.data(), width, height, 1, 8, 0));

    for (const bool semantic_first : {false, true}) {
        auto cam = camera(false);
        const auto first_sampling = semantic_first ? MaskSampling::ThreeClass : MaskSampling::Continuous;
        const auto second_sampling = semantic_first ? MaskSampling::Continuous : MaskSampling::ThreeClass;
        const auto first = normalized_mask_bytes(cam->load_and_get_mask(
            1, 0, false, 0.0f, false, false, first_sampling));
        const auto second = normalized_mask_bytes(cam->load_and_get_mask(
            1, 0, false, 0.0f, false, false, second_sampling));
        ASSERT_FALSE(first.empty());
        ASSERT_EQ(first.size(), second.size());
        EXPECT_EQ(first.front(), semantic_first ? 0 : 64);
        EXPECT_EQ(second.front(), semantic_first ? 64 : 0);
    }
}

TEST_F(MaskResizedCache, PipelinedSidecarAndAlphaCachesSeparateSamplingPolicies) {
    const std::vector<uint8_t> authored(width * height, 64);
    ASSERT_TRUE(save_png(temp.path / "mask.png", authored.data(), width, height, 1, 8, 0));

    const auto exercise = [&](const bool alpha_as_mask, const bool semantic_first) {
        lfs::io::PipelinedImageLoader loader(config());
        size_t sequence = 0;
        const auto load = [&](const MaskSampling sampling) {
            lfs::io::ImageRequest request;
            request.sequence_id = sequence++;
            request.path = temp.path / "image.png";
            if (alpha_as_mask) {
                request.extract_alpha_as_mask = true;
                request.alpha_mask_params.sampling = sampling;
            } else {
                request.mask_path = temp.path / "mask.png";
                request.mask_params.sampling = sampling;
            }
            loader.prefetch({request});
            const auto ready = loader.get();
            EXPECT_TRUE(ready.error.empty()) << ready.error;
            EXPECT_TRUE(ready.mask.has_value());
            return ready.mask ? normalized_mask_bytes(*ready.mask) : std::vector<uint8_t>{};
        };

        const auto first_sampling = semantic_first ? MaskSampling::ThreeClass : MaskSampling::Continuous;
        const auto second_sampling = semantic_first ? MaskSampling::Continuous : MaskSampling::ThreeClass;
        const auto first = load(first_sampling);
        const auto warm = load(first_sampling);
        const auto second = load(second_sampling);
        ASSERT_FALSE(first.empty());
        ASSERT_EQ(first, warm);
        ASSERT_EQ(first.size(), second.size());
        EXPECT_EQ(first.front(), semantic_first ? 0 : 64);
        EXPECT_EQ(second.front(), semantic_first ? 64 : 0);
    };

    for (const bool semantic_first : {false, true})
        exercise(false, semantic_first);

    write_rgba_image(authored);
    for (const bool semantic_first : {false, true})
        exercise(true, semantic_first);
}

TEST_F(MaskResizedCache, ContinuousMaskLoadingPreservesAlphaConsistentRamp) {
    std::vector<uint8_t> ramp(width * height);
    for (size_t i = 0; i < ramp.size(); ++i)
        ramp[i] = static_cast<uint8_t>(i % 256);
    ASSERT_TRUE(save_png(temp.path / "mask.png", ramp.data(), width, height, 1, 8, 0));

    lfs::io::PipelinedImageLoader loader(config());
    lfs::io::ImageRequest request;
    request.sequence_id = 0;
    request.path = temp.path / "image.png";
    request.mask_path = temp.path / "mask.png";
    request.mask_params.sampling = MaskSampling::Continuous;
    request.mask_params.threshold = 0.0f;
    loader.prefetch({request});
    const auto ready = loader.get();
    ASSERT_TRUE(ready.error.empty()) << ready.error;
    ASSERT_TRUE(ready.mask);
    const auto actual = normalized_mask_bytes(*ready.mask);
    ASSERT_EQ(actual.size(), ramp.size());
    EXPECT_EQ(actual, ramp);
    EXPECT_EQ(actual[64], 64);
    EXPECT_EQ(actual[192], 192);
}

TEST_F(MaskResizedCache, AlphaConsistentDatasetDoesNotBinarizeRamp) {
    std::vector<uint8_t> ramp(width * height);
    for (size_t i = 0; i < ramp.size(); ++i)
        ramp[i] = static_cast<uint8_t>(i % 256);
    ASSERT_TRUE(save_png(temp.path / "mask.png", ramp.data(), width, height, 1, 8, 0));
    auto mask = Tensor::empty({height, width}, Device::CPU, DataType::UInt8);
    std::copy(ramp.begin(), ramp.end(), mask.ptr<uint8_t>());
    auto cam = camera(false);
    cam->set_mask_tensor(std::move(mask));

    lfs::training::DatasetConfig dataset_config;
    dataset_config.resize_factor = 1;
    auto dataset = std::make_shared<lfs::training::CameraDataset>(
        std::vector<std::shared_ptr<Camera>>{cam}, dataset_config);
    lfs::training::PipelinedAuxiliaryImageConfig auxiliary;
    auxiliary.load_masks = true;
    auxiliary.mask_threshold = 0.5f;
    auxiliary.mask_mode = lfs::core::param::MaskMode::AlphaConsistent;
    {
        lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
            dataset, lfs::training::InfiniteRandomSampler(1, 7), config(), auxiliary);
        const auto ready = loader.next();
        ASSERT_TRUE(ready);
        ASSERT_TRUE(ready->mask);
        ASSERT_TRUE(ready->mask->is_valid());
        const auto actual = normalized_mask_bytes(*ready->mask);
        ASSERT_EQ(actual.size(), ramp.size());
        EXPECT_EQ(actual, ramp);
        EXPECT_EQ(actual[64], 64);
        EXPECT_EQ(actual[192], 192);
    }

    auto sidecar_dataset = std::make_shared<lfs::training::CameraDataset>(
        std::vector<std::shared_ptr<Camera>>{camera(false)}, dataset_config);
    {
        lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> sidecar_loader(
            sidecar_dataset, lfs::training::InfiniteRandomSampler(1, 11), config(), auxiliary);
        const auto sidecar_ready = sidecar_loader.next();
        ASSERT_TRUE(sidecar_ready);
        ASSERT_TRUE(sidecar_ready->mask);
        ASSERT_TRUE(sidecar_ready->mask->is_valid());
        EXPECT_EQ(normalized_mask_bytes(*sidecar_ready->mask), ramp);
    }

    write_rgba_image(ramp);
    auto alpha_cam = camera(false);
    alpha_cam->set_mask_path({});
    alpha_cam->set_has_alpha(true);
    auto alpha_dataset = std::make_shared<lfs::training::CameraDataset>(
        std::vector<std::shared_ptr<Camera>>{alpha_cam}, dataset_config);
    auxiliary.use_alpha_as_mask = true;
    lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> alpha_loader(
        alpha_dataset, lfs::training::InfiniteRandomSampler(1, 13), config(), auxiliary);
    const auto alpha_ready = alpha_loader.next();
    ASSERT_TRUE(alpha_ready);
    ASSERT_TRUE(alpha_ready->mask);
    ASSERT_TRUE(alpha_ready->mask->is_valid());
    EXPECT_EQ(normalized_mask_bytes(*alpha_ready->mask), ramp);
}
