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
        const auto v = mask.to(DataType::Float32).cpu().to_vector();
        std::vector<uint8_t> out(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            out[i] = static_cast<uint8_t>(std::lround(std::clamp(v[i], 0.0f, 1.0f) * 255.0f));
        return out;
    }
    Tensor byte_mask_tensor(const std::vector<uint8_t>& bytes, const TensorShape& shape, bool as_float) {
        auto t = Tensor::empty(shape, Device::CPU, DataType::UInt8);
        std::copy(bytes.begin(), bytes.end(), t.ptr<uint8_t>());
        return as_float ? t.to(Device::CUDA).to(DataType::Float32) / 255.0f : t.to(Device::CUDA);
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
            std::vector<uint8_t> rgba(width * height * 4, 96);
            for (size_t i = 0; i < alpha.size(); ++i)
                rgba[4 * i + 3] = alpha[i];
            ASSERT_TRUE(save_png(temp.path / "image.png", rgba.data(), width, height, 4, 8, 0));
        }
    };
} // namespace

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

TEST_F(MaskResizedCache, ThreeClassConservativeDominanceAndNonInvention) {
    EXPECT_FLOAT_EQ(lfs::core::dominant_three_class(0.4999999999999998, 0.5000000000000002, 0.0), 0.0f);
    EXPECT_FLOAT_EQ(lfs::core::dominant_three_class(0.5000000000000002, 0.4999999999999998, 0.0), 0.0f);

    const auto expect_canonical = [](const Tensor& mask, const bool allow_seg) {
        const auto bytes = normalized_mask_bytes(mask);
        ASSERT_FALSE(bytes.empty());
        for (const uint8_t v : bytes)
            EXPECT_TRUE(v == 0 || v == 255 || (allow_seg && v == 128)) << static_cast<int>(v);
    };
    std::vector<uint8_t> binary(width * height), bands(width * height);
    for (size_t y = 0; y < height; ++y)
        for (size_t x = 0; x < width; ++x) {
            binary[y * width + x] = x < width / 2 ? 0 : 255;
            bands[y * width + x] = x < width / 3 ? 0 : (x < 2 * width / 3 ? 128 : 255);
        }
    for (const auto& [bytes, allow_seg] : {std::pair{&binary, false}, {&bands, true}}) {
        ASSERT_TRUE(save_png(temp.path / "mask.png", bytes->data(), width, height, 1, 8, 0));
        for (const auto [rf, mw] : {std::pair{2, 0}, {1, 53}})
            expect_canonical(camera(false)->load_and_get_mask(rf, mw, false, 0.0f, false, false, MaskSampling::ThreeClass), allow_seg);
        auto warped = camera(true);
        const auto scaled = prepare_undistort_params(warped->undistort_params(), static_cast<int>(width), static_cast<int>(height), 2, 0);
        expect_canonical(undistort_mask_area(byte_mask_tensor(*bytes, {height, width}, true), scaled, nullptr, MaskSampling::ThreeClass), allow_seg);
    }

    const UndistortParams tie_p{.src_fx = 2.0f, .src_fy = 1.0f, .src_cx = 1.0f, .src_cy = 0.5f, .dst_fx = 1.0f, .dst_fy = 1.0f, .dst_cx = 0.5f, .dst_cy = 0.5f, .src_width = 2, .src_height = 1, .dst_width = 1, .dst_height = 1, .model_type = CameraModelType::PINHOLE};
    for (const auto& [l, r, exp] : std::array<std::tuple<uint8_t, uint8_t, uint8_t>, 6>{{{0, 128, 0}, {128, 0, 0}, {255, 128, 255}, {128, 255, 255}, {0, 255, 0}, {255, 0, 0}}}) {
        EXPECT_EQ(normalized_mask_bytes(lanczos_resize_grayscale(byte_mask_tensor({l, r}, {1, 2}, false), 1, 1, 2, nullptr, true, MaskSampling::ThreeClass)), (std::vector<uint8_t>{exp}));
        EXPECT_EQ(normalized_mask_bytes(undistort_mask_area(byte_mask_tensor({l, r}, {1, 2}, true), tie_p, nullptr, MaskSampling::ThreeClass)), (std::vector<uint8_t>{exp}));
        for (const bool as_f : {false, true})
            EXPECT_EQ(normalized_mask_bytes(lanczos_resize_grayscale(byte_mask_tensor({l, l, l, l, r, r, r, r}, {1, 8}, as_f), 1, 5, 2, nullptr, true, MaskSampling::ThreeClass)).at(2), exp);
    }
}

TEST_F(MaskResizedCache, SemanticResizeHandlesStridedDeferredAndCrossStreamViews) {
    const auto pattern = [](const size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = static_cast<float>(std::array<uint8_t, 3>{0, 128, 255}[i % 3]) / 255.0f;
        return v;
    };
    const auto small_view = Tensor::from_vector(pattern(24), {4, 6}, Device::CUDA).transpose(0, 1);
    ASSERT_FALSE(small_view.is_contiguous());
    EXPECT_EQ(normalized_mask_bytes(lanczos_resize_grayscale(small_view, 3, 2, 2, nullptr, false, MaskSampling::ThreeClass)),
              normalized_mask_bytes(lanczos_resize_grayscale(small_view.contiguous(), 3, 2, 2, nullptr, false, MaskSampling::ThreeClass)));

    auto values = pattern(64 * 96);
    const auto deferred = (Tensor::from_vector(values, {64, 96}, Device::CUDA) * 0.5f).mul(2.0f).permute({1, 0});
    ASSERT_TRUE(deferred.is_deferred());
    EXPECT_EQ(normalized_mask_bytes(lanczos_resize_grayscale(deferred, 48, 32, 2, nullptr, false, MaskSampling::ThreeClass)),
              normalized_mask_bytes(lanczos_resize_grayscale(Tensor::from_vector(values, {64, 96}, Device::CUDA).transpose(0, 1).contiguous(), 48, 32, 2, nullptr, false, MaskSampling::ThreeClass)));

    const auto cam_view = Tensor::from_vector(pattern(width * height), {width, height}, Device::CUDA).transpose(0, 1);
    auto strided_cam = camera(false), contig_cam = camera(false);
    strided_cam->set_mask_tensor(cam_view);
    contig_cam->set_mask_tensor(cam_view.contiguous());
    EXPECT_EQ(normalized_mask_bytes(strided_cam->load_and_get_mask(2, 0, false, 0.0f, false, false, MaskSampling::ThreeClass)),
              normalized_mask_bytes(contig_cam->load_and_get_mask(2, 0, false, 0.0f, false, false, MaskSampling::ThreeClass)));

    cudaStream_t prod_s = nullptr, res_s = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&prod_s, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&res_s, cudaStreamNonBlocking), cudaSuccess);
    {
        auto produced = Tensor::empty({8, 8}, Device::CUDA, DataType::UInt8);
        produced.sync_to_stream(prod_s);
        ASSERT_EQ(cudaMemsetAsync(produced.data_ptr(), 251, produced.bytes(), prod_s), cudaSuccess);
        produced.set_stream(prod_s);
        EXPECT_EQ(normalized_mask_bytes(lanczos_resize_grayscale(produced, 4, 4, 2, res_s, true, MaskSampling::ThreeClass)), std::vector<uint8_t>(16, 255));
    }
    EXPECT_EQ(cudaStreamDestroy(res_s), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(prod_s), cudaSuccess);
}

TEST_F(MaskResizedCache, MaskCachesSeparateSamplingPolicies) {
    const std::vector<uint8_t> authored(width * height, 64);
    ASSERT_TRUE(save_png(temp.path / "mask.png", authored.data(), width, height, 1, 8, 0));
    write_rgba_image(authored);
    for (const bool sem_first : {false, true}) {
        const auto s0 = sem_first ? MaskSampling::ThreeClass : MaskSampling::Continuous, s1 = sem_first ? MaskSampling::Continuous : MaskSampling::ThreeClass;
        const uint8_t e0 = sem_first ? 0 : 64, e1 = sem_first ? 64 : 0;
        auto cam = camera(false);
        EXPECT_EQ(normalized_mask_bytes(cam->load_and_get_mask(1, 0, false, 0.0f, false, false, s0)).front(), e0);
        EXPECT_EQ(normalized_mask_bytes(cam->load_and_get_mask(1, 0, false, 0.0f, false, false, s1)).front(), e1);
        for (const bool alpha : {false, true}) {
            lfs::io::PipelinedImageLoader loader(config());
            size_t seq = 0;
            const auto load = [&](MaskSampling s) {
                lfs::io::ImageRequest r{.sequence_id = seq++, .path = temp.path / "image.png"};
                if (alpha)
                    r.extract_alpha_as_mask = true, r.alpha_mask_params.sampling = s;
                else
                    r.mask_path = temp.path / "mask.png", r.mask_params.sampling = s;
                loader.prefetch({r});
                const auto ready = loader.get();
                EXPECT_TRUE(ready.error.empty() && ready.mask);
                return normalized_mask_bytes(*ready.mask);
            };
            const auto first = load(s0), warm = load(s0), second = load(s1);
            EXPECT_EQ(first, warm);
            EXPECT_EQ(first.front(), e0);
            EXPECT_EQ(second.front(), e1);
        }
    }
}

TEST_F(MaskResizedCache, AlphaConsistentPreservesContinuousRamp) {
    std::vector<uint8_t> ramp(width * height);
    for (size_t i = 0; i < ramp.size(); ++i)
        ramp[i] = static_cast<uint8_t>(i % 256);
    ASSERT_TRUE(save_png(temp.path / "mask.png", ramp.data(), width, height, 1, 8, 0));
    write_rgba_image(ramp);
    {
        lfs::io::PipelinedImageLoader loader(config());
        loader.prefetch({{.path = temp.path / "image.png", .mask_path = temp.path / "mask.png", .mask_params = {.threshold = 0.0f, .sampling = MaskSampling::Continuous}}});
        const auto ready = loader.get();
        ASSERT_TRUE(ready.error.empty() && ready.mask);
        EXPECT_EQ(normalized_mask_bytes(*ready.mask), ramp);
    }
    const auto check_ds = [&](std::shared_ptr<Camera> cam, bool use_alpha, uint64_t seed) {
        auto ds = std::make_shared<lfs::training::CameraDataset>(std::vector{std::move(cam)}, lfs::training::DatasetConfig{.resize_factor = 1});
        lfs::training::PipelinedAuxiliaryImageConfig aux{.load_masks = true, .mask_threshold = 0.5f, .mask_mode = lfs::core::param::MaskMode::AlphaConsistent, .use_alpha_as_mask = use_alpha};
        const auto ready = lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler>(ds, lfs::training::InfiniteRandomSampler(1, seed), config(), aux).next();
        ASSERT_TRUE(ready && ready->mask && ready->mask->is_valid());
        EXPECT_EQ(normalized_mask_bytes(*ready->mask), ramp);
    };
    auto mem_cam = camera(false), alpha_cam = camera(false);
    mem_cam->set_mask_tensor(byte_mask_tensor(ramp, {height, width}, false).cpu());
    alpha_cam->set_mask_path({});
    alpha_cam->set_has_alpha(true);
    check_ds(mem_cam, false, 7);
    check_ds(camera(false), false, 11);
    check_ds(alpha_cam, true, 13);
}
