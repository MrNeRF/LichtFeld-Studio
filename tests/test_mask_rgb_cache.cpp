/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/camera_views.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/slam_capture_path.hpp"
#include "core/tensor_backend.hpp"
#include "io/cache_image_loader.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/pipelined_image_loader.hpp"
#include "licht_test_support.hpp"
#include "training/dataset.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <string>

namespace {
    using namespace lfs::core;
    constexpr size_t width = 129, height = 97;
    class MaskRgbCache : public ::testing::Test {
    protected:
        lfs::test::licht::TemporaryDirectory temp{"mask-rgb-cache"};
        void SetUp() override {
            if (!gpu_backend_available(default_gpu_backend()))
                GTEST_SKIP() << "No device for selected tensor backend";
        }
        void check_memory_precedence();
        void check_memory_revision_cache();
        auto config() {
            lfs::io::PipelinedLoaderConfig c;
            c.backend = default_gpu_backend();
            c.prefetch_count = 1;
            c.output_queue_size = 2;
            c.jpeg_batch_size = 1;
            c.decoder_pool_size = 1;
            c.io_threads = 1;
            c.cold_process_threads = 1;
            c.max_cache_bytes = 8 * 1024 * 1024;
            return c;
        }
    };
} // namespace

TEST_F(MaskRgbCache, ImmediateLoaderUndistortsDecodedPixelsOnTheDestinationGrid) {
    constexpr int w = 128, h = 64;
    std::vector<uint8_t> pixels(w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                pixels[(y * w + x) * 3 + c] = (3 * x + 5 * y + c * 71) % 256;

    const auto bytes = Tensor::from_blob(pixels.data(), {h, w, 3}, Device::CPU, DataType::UInt8);
    const auto lens = compute_undistort_params(84, 81, w / 2, h / 2, w, h,
                                               Tensor::from_vector({-.18f, .04f}, {2}, Device::CPU), {},
                                               CameraModelType::PINHOLE);
    const Camera panorama(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 0, 0, 0, 0,
                          {}, {}, CameraModelType::EQUIRECTANGULAR, "source.png", temp.path / "source.png", {}, w, h, 0);
    const auto faces = plan_camera_views(panorama, 0);
    ASSERT_EQ(faces.size(), kPanoramaViewCount);
    auto& cache = lfs::io::CacheLoader::getInstance(true);
    cache.reset_cache();
    cache.update_cache_params(true, 1, lfs::io::DEFAULT_MIN_FREE_GB, lfs::io::DEFAULT_MIN_FREE_MEMORY_RATIO,
                              false, lfs::io::DEFAULT_PRINT_STATUS_FREQ);

    // The loader runs its kernels on the stream the caller passes; the result must be complete wherever it is read.
#if LFS_HAS_CUDA
    cudaStream_t side_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&side_stream, cudaStreamNonBlocking), cudaSuccess);
#else
    void* side_stream = nullptr; // Metal and Vulkan loaders take no stream
#endif
    const auto check = [&](const std::filesystem::path& path, const Tensor& decoded) {
        SCOPED_TRACE(path.extension().string());
        // Two faces share all calibration and size fields except their rotation.
        for (const auto* mapping : {&lens, &faces[0].params, &faces[1].params}) {
            for (const auto& [resize, cap] : {std::pair{1, 0}, std::pair{2, 0}, std::pair{2, 13}}) {
                const auto grid = prepare_undistort_params(*mapping, w, h, resize, cap);
                const auto expected = undistort_image(decoded, grid, nullptr).clamp(0.f, 1.f);
                for (const auto [u8, stream] : {std::pair{false, decltype(side_stream){}}, std::pair{true, decltype(side_stream){}},
                                                std::pair{false, side_stream}, std::pair{true, side_stream}}) {
                    SCOPED_TRACE(::testing::Message() << "view=" << is_view(*mapping) << " resize=" << resize
                                                      << " max_width=" << cap << " uint8=" << u8
                                                      << " side stream=" << (stream != nullptr));
                    cache.reset_cache();
                    cache.update_cache_params(true, 1, lfs::io::DEFAULT_MIN_FREE_GB, lfs::io::DEFAULT_MIN_FREE_MEMORY_RATIO,
                                              false, lfs::io::DEFAULT_PRINT_STATUS_FREQ);
                    const lfs::io::LoadParams params{
                        .resize_factor = resize,
                        .max_width = cap,
                        .cuda_stream = stream,
                        .undistort = mapping,
                        .output_uint8 = u8};
                    for (int visit = 0; visit < 2; ++visit) {
                        const auto image = cache.load_cached_image(path, params);
                        EXPECT_EQ(image.dtype(), u8 ? DataType::UInt8 : DataType::Float32);
                        EXPECT_EQ(image.shape(), expected.shape());
                        if (image.shape() != expected.shape())
                            continue;
                        auto actual = image.to(Device::GPU).to(DataType::Float32);
                        if (u8)
                            actual = actual / 255.f;
                        const float tolerance = u8 ? 1.f / 255.f : 1.f / 65535.f;
                        EXPECT_LE((actual - expected).abs().max().item(), tolerance) << "visit=" << visit;
                    }
                }
            }
        }
    };
    const auto png = temp.path / "source.png";
    ASSERT_TRUE(save_png(png, pixels.data(), w, h, 3, 8, 0));
    check(png, bytes.to(Device::GPU).to(DataType::Float32).permute({2, 0, 1}).contiguous() / 255.f);
    const auto jpeg = temp.path / "source.jpg";
    save_image_u8(jpeg, bytes, 100);
    // Each backend may use a different JPEG decoder. Compare the warp against
    // the source pixels actually produced by its unwarped decode.
    const auto decoded = cache.load_cached_image(jpeg, {}).to(Device::GPU);
    check(jpeg, decoded);
    cache.reset_cache();
#if LFS_HAS_CUDA
    ASSERT_EQ(cudaStreamDestroy(side_stream), cudaSuccess);
#endif
}

// An undistorted image decodes at its file's own depth; the result stays bit for bit the one of a 16-bit decode.
TEST_F(MaskRgbCache, UndistortedDecodeMatchesTheSixteenBitDecode) {
    constexpr int w = 128, h = 64;
    std::vector<uint8_t> bytes(w * h * 3);
    std::vector<uint16_t> words(w * h * 3);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<uint8_t>((i * 37 + i / 97) % 256);
        words[i] = static_cast<uint16_t>((i * 7919 + i / 13) % 65536);
    }
    const auto eight = temp.path / "eight.png", sixteen = temp.path / "sixteen.png";
    ASSERT_TRUE(save_png(eight, bytes.data(), w, h, 3, 8, 0));
    ASSERT_TRUE(save_png(sixteen, words.data(), w, h, 3, 16, 0));
    const auto lens = compute_undistort_params(84, 81, w / 2, h / 2, w, h,
                                               Tensor::from_vector({-.18f, .04f}, {2}, Device::CPU), {},
                                               CameraModelType::PINHOLE);
    for (const auto& path : {eight, sixteen}) {
        for (const bool u8 : {false, true}) {
            SCOPED_TRACE(::testing::Message() << path.filename().string() << " uint8=" << u8);
            const lfs::io::LoadParams params{.resize_factor = 2, .undistort = &lens, .output_uint8 = u8};
            const auto own_depth = lfs::io::load_rgb_image_cpu_decoded(path, params, false).cpu();
            const auto widened = lfs::io::load_rgb_image_cpu_decoded(path, params, true).cpu();
            ASSERT_EQ(own_depth.shape(), widened.shape());
            ASSERT_EQ(own_depth.dtype(), widened.dtype());
            EXPECT_EQ(std::memcmp(own_depth.data_ptr(), widened.data_ptr(), own_depth.bytes()), 0);
        }
    }
}

TEST_F(MaskRgbCache, IgnoredSourceColorsCannotChangeColdHotOrSpilledTargets) {
    check_memory_precedence();
    check_memory_revision_cache();
    for (const bool alpha : {false, true}) {
        for (const bool invert : {false, true}) {
            const size_t channels = alpha ? 4 : 3;
            std::vector<uint8_t> mask(width * height), original(width * height * channels), changed(original.size());
            for (size_t y = 0; y < height; ++y)
                for (size_t x = 0; x < width; ++x) {
                    const size_t i = y * width + x;
                    const bool keep = !(x >= 43 && x < 89 && y >= 21 && y < 76);
                    mask[i] = keep != invert ? 255 : 0;
                    for (size_t c = 0; c < channels; ++c) {
                        original[i * channels + c] = c == 3 ? mask[i] : static_cast<uint8_t>((x * 7 + y * 3 + c * 61) % 256);
                        changed[i * channels + c] = c == 3 || keep ? original[i * channels + c] : static_cast<uint8_t>((x * 41 + y * 79 + c * 113) % 256);
                    }
                }
            ASSERT_TRUE(save_png(temp.path / "mask.png", mask.data(), width, height, 1, 8, 0));
            ASSERT_TRUE(save_png(temp.path / "original.png", original.data(), width, height, channels, 8, 0));
            ASSERT_TRUE(save_png(temp.path / "changed.png", changed.data(), width, height, channels, 8, 0));
            for (const int resize : {1, 2, 4})
                for (const bool warped : {false, true}) {
                    SCOPED_TRACE(alpha);
                    SCOPED_TRACE(invert);
                    SCOPED_TRACE(resize);
                    SCOPED_TRACE(warped);
                    Camera cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 110.f, 110.f,
                               width / 2.f, height / 2.f, Tensor::from_vector({-.1f, .02f}, {2}, Device::CPU), Tensor{},
                               CameraModelType::PINHOLE, "original.png", temp.path / "original.png", temp.path / "mask.png", width, height, 0);
                    if (warped)
                        cam.prepare_undistortion();
                    std::vector<std::vector<std::vector<float>>> samples;
                    std::vector<std::vector<float>> masks;
                    for (const char* image : {"original.png", "original.png", "changed.png"}) {
                        lfs::io::PipelinedImageLoader loader(config());
                        lfs::io::ImageRequest req;
                        req.path = temp.path / image;
                        req.params.resize_factor = resize;
                        if (warped)
                            req.params.undistort = req.undistort = &cam.undistort_params();
                        req.extract_alpha_as_mask = alpha;
                        if (!alpha)
                            req.mask_path = temp.path / "mask.png";
                        req.mask_params = req.alpha_mask_params = {.invert = invert, .threshold = .5f};
                        std::vector<std::vector<float>> visits;
                        for (size_t visit = 0; visit < 3; ++visit) {
                            if (visit == 2)
                                ASSERT_GT(loader.release_host_cache(loader.get_stats().jpeg_cache_bytes), 0u);
                            req.sequence_id = visit;
                            loader.prefetch({req});
                            auto ready = loader.get();
                            ASSERT_TRUE(ready.error.empty()) << ready.error;
                            ASSERT_TRUE(ready.mask);
                            visits.push_back(ready.tensor.cpu().to_vector());
                            if (samples.empty())
                                masks.push_back(ready.mask->cpu().to_vector());
                        }
                        samples.push_back(std::move(visits));
                    }
                    for (size_t visit = 0; visit < 3; ++visit) {
                        EXPECT_EQ(samples[0][visit], samples[1][visit]) << "same-input repeat; tolerance = 0";
                        size_t wrong = 0;
                        size_t first_wrong = 0;
                        bool found_wrong = false;
                        float maximum = 0;
                        for (size_t i = 0; i < samples[0][visit].size(); ++i)
                            if (masks[visit][i % masks[visit].size()] > 0) {
                                const float delta = std::abs(samples[0][visit][i] - samples[2][visit][i]);
                                if (delta != 0.f && !found_wrong) {
                                    first_wrong = i;
                                    found_wrong = true;
                                }
                                wrong += delta != 0;
                                maximum = std::max(maximum, delta);
                            }
                        EXPECT_EQ(wrong, 0u) << "visit=" << visit << "; max delta=" << maximum
                                             << "; first index=" << first_wrong
                                             << "; original=" << samples[0][visit][first_wrong]
                                             << "; changed=" << samples[2][visit][first_wrong]
                                             << "; keep=" << masks[visit][first_wrong % masks[visit].size()];
                    }
                }
        }
    }
}

TEST_F(MaskRgbCache, ZeroThresholdKeepsInMemoryMasksContinuous) {
    std::vector<uint8_t> pixels(width * height * 3, 128);
    const auto image_path = temp.path / "continuous.png";
    ASSERT_TRUE(save_png(image_path, pixels.data(), width, height, 3, 8, 0));
    for (const auto mode : {lfs::core::param::MaskMode::Ignore, lfs::core::param::MaskMode::Segment}) {
        SCOPED_TRACE(static_cast<int>(mode));
        auto camera = std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 110.f,
                                               110.f, width / 2.f, height / 2.f, Tensor{}, Tensor{},
                                               CameraModelType::PINHOLE, "continuous.png", image_path,
                                               std::filesystem::path{}, width, height, 0);
        auto host_mask = Tensor::empty({height, width}, Device::CPU, DataType::UInt8);
        std::fill_n(host_mask.ptr<uint8_t>(), width * height, uint8_t{64});
        camera->set_mask_tensor(std::move(host_mask));
        auto dataset = std::make_shared<lfs::training::CameraDataset>(
            std::vector<std::shared_ptr<Camera>>{camera}, lfs::training::DatasetConfig{});
        lfs::training::PipelinedAuxiliaryImageConfig auxiliary;
        auxiliary.load_masks = true;
        auxiliary.mask_mode = mode;
        auxiliary.mask_threshold = 0.0f;
        lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
            dataset, lfs::training::InfiniteRandomSampler(1, 7), config(), auxiliary);
        const auto ready = loader.next();
        ASSERT_TRUE(ready);
        ASSERT_TRUE(ready->mask);
        const auto values = ready->mask->to(DataType::Float32).cpu().to_vector();
        ASSERT_FALSE(values.empty());
        EXPECT_TRUE(std::all_of(values.begin(), values.end(),
                                [](const float value) { return std::abs(value - 64.f / 255.f) < 1e-3f; }))
            << "a zero threshold must not binarize the mask";
    }
}

namespace {
    void MaskRgbCache::check_memory_precedence() {
        const auto dir = temp.path / "memory-precedence";
        std::filesystem::create_directories(dir);
        constexpr int factor = 2;
        std::vector<uint8_t> mask(width * height, 255), sidecar(mask.size(), 255);
        std::vector<uint8_t> original(width * height * 3), changed(original.size());
        for (size_t y = 21; y < 76; ++y)
            for (size_t x = 43; x < 89; ++x)
                mask[y * width + x] = 0;
        for (size_t y = 0; y < height; ++y)
            for (size_t x = 0; x < width; ++x) {
                const size_t pixel = y * width + x;
                const bool keep = mask[pixel] != 0;
                for (size_t c = 0; c < 3; ++c) {
                    const size_t i = pixel * 3 + c;
                    original[i] = static_cast<uint8_t>((x * 11 + y * 7 + c * 53) % 256);
                    changed[i] = keep ? original[i] : static_cast<uint8_t>((x * 67 + y * 37 + c * 97) % 256);
                }
            }
        ASSERT_TRUE(save_png(dir / "sidecar.png", sidecar.data(), width, height, 1, 8, 0));
        ASSERT_TRUE(save_png(dir / "original.png", original.data(), width, height, 3, 8, 0));
        ASSERT_TRUE(save_png(dir / "changed.png", changed.data(), width, height, 3, 8, 0));
        std::vector<std::vector<float>> images, masks;
        for (const char* name : {"original.png", "changed.png"}) {
            const auto image = dir / name;
            auto camera = std::make_shared<Camera>(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                                   110.f, 110.f, width / 2.f, height / 2.f, Tensor{}, Tensor{},
                                                   CameraModelType::PINHOLE, name, image, dir / "sidecar.png", width, height, 0);
            auto host_mask = Tensor::empty({height, width}, Device::CPU, DataType::UInt8);
            std::copy(mask.begin(), mask.end(), host_mask.ptr<uint8_t>());
            camera->set_mask_tensor(std::move(host_mask));
            lfs::training::DatasetConfig settings;
            settings.resize_factor = factor;
            auto dataset = std::make_shared<lfs::training::CameraDataset>(
                std::vector<std::shared_ptr<Camera>>{camera}, settings);
            lfs::training::PipelinedAuxiliaryImageConfig auxiliary;
            auxiliary.load_masks = auxiliary.fill_masked_rgb = true;
            auxiliary.mask_threshold = .5f;
            lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
                dataset, lfs::training::InfiniteRandomSampler(1, 7), config(), auxiliary);
            const auto ready = loader.next();
            ASSERT_TRUE(ready);
            ASSERT_TRUE(ready->mask);
            images.push_back(ready->data.image.to(DataType::Float32).cpu().to_vector());
            masks.push_back(ready->mask->to(DataType::Float32).cpu().to_vector());
        }
        ASSERT_EQ(masks[0], masks[1]);
        const size_t plane = masks[0].size();
        ASSERT_EQ(images[0].size(), 3 * plane);
        EXPECT_GT(std::count(masks[0].begin(), masks[0].end(), 0.f), 0);
        for (size_t c = 0; c < 3; ++c)
            for (size_t i = 0; i < plane; ++i)
                if (masks[0][i] > 0.f)
                    EXPECT_EQ(images[0][c * plane + i], images[1][c * plane + i])
                        << "channel=" << c << " output_pixel=" << i
                        << " keep=" << masks[0][i];
    }

    void MaskRgbCache::check_memory_revision_cache() {
        std::vector<uint8_t> pixels(width * height * 3);
        for (size_t i = 0; i < pixels.size(); ++i)
            pixels[i] = static_cast<uint8_t>((i * 37 + 19) % 256);
        const auto image_path = temp.path / "memory-revision.png";
        ASSERT_TRUE(save_png(image_path, pixels.data(), width, height, 3, 8, 0));

        auto cam = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 110.f, 110.f,
            width / 2.f, height / 2.f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
            image_path.filename().string(), image_path, std::filesystem::path{}, width, height, 0);
        auto host_mask = Tensor::empty({height, width}, Device::CPU, DataType::UInt8);
        std::fill_n(host_mask.ptr<uint8_t>(), width * height, uint8_t{255});
        std::fill_n(host_mask.ptr<uint8_t>() + width * height / 3, width * height / 3, uint8_t{0});
        cam->set_mask_tensor(host_mask);

        lfs::io::PipelinedImageLoader loader(config());
        lfs::io::ImageRequest request;
        request.path = image_path;
        request.params.resize_factor = 2;
        request.fill_masked_rgb = true;
        request.mask_params.threshold = .5f;
        request.rgb_mask = cam->raw_mask_tensor();
        request.rgb_mask_revision = cam->mask_revision();
        const auto load = [&](size_t sequence) {
            request.sequence_id = sequence;
            loader.prefetch({request});
            auto ready = loader.get();
            EXPECT_TRUE(ready.error.empty()) << ready.error;
            return ready.tensor.to(DataType::Float32).cpu().to_vector();
        };

        const auto first = load(0);
        ASSERT_FALSE(first.empty());
        const auto published = loader.get_stats();
        ASSERT_GT(published.jpeg_cache_entries, 0u) << "First filled RGB must be published before visit 2";
        ASSERT_EQ(published.cold_path_misses, 1u);

        const auto second = load(1);
        const auto hit = loader.get_stats();
        ASSERT_EQ(hit.hot_path_hits, published.hot_path_hits + 1) << "Visit 2 must use the filled RGB cache";
        ASSERT_EQ(hit.cold_path_misses, published.cold_path_misses);
        ASSERT_EQ(first.size(), second.size());
        ASSERT_TRUE(std::any_of(second.begin(), second.end(), [](float value) { return value > 0.f; }));

        const auto storage = cam->raw_mask_tensor().data_ptr();
        const auto revision = cam->mask_revision();
        std::fill_n(host_mask.ptr<uint8_t>(), width * height, uint8_t{0});
        cam->set_mask_tensor(host_mask);
        ASSERT_EQ(cam->raw_mask_tensor().data_ptr(), storage) << "Only the revision may change the cache key";
        ASSERT_GT(cam->mask_revision(), revision);
        request.rgb_mask = cam->raw_mask_tensor();
        request.rgb_mask_revision = cam->mask_revision();
        const auto third = load(2);
        const auto invalidated = loader.get_stats();
        ASSERT_EQ(invalidated.cold_path_misses, hit.cold_path_misses + 1);
        ASSERT_EQ(invalidated.hot_path_hits, hit.hot_path_hits);
        ASSERT_EQ(third.size(), first.size());
        EXPECT_TRUE(std::all_of(third.begin(), third.end(), [](float value) { return value == 0.f; }));
        EXPECT_NE(first, third);
    }

    TEST_F(MaskRgbCache, CameraMaskResolverAndAdditiveMinComposition) {
        auto& cache = lfs::io::CacheLoader::getInstance(false);
        cache.reset_cache();
        cache.update_cache_params(false, 0, lfs::io::DEFAULT_MIN_FREE_GB, lfs::io::DEFAULT_MIN_FREE_MEMORY_RATIO,
                                  true, lfs::io::DEFAULT_PRINT_STATUS_FREQ);
        set_image_loader([](const ImageLoadParams& p) {
            return lfs::io::CacheLoader::getInstance().load_cached_image(
                p.path, {.resize_factor = p.resize_factor,
                         .max_width = p.max_width,
                         .cuda_stream = p.stream,
                         .output_uint8 = p.output_uint8,
                         .mask_grayscale = p.mask_grayscale});
        });

        const auto root = temp.path / "camera-mask-dataset";
        const auto cam0_dir = root / "images" / "cam0";
        const auto cam1_dir = root / "images" / "cam1";
        std::filesystem::create_directories(cam0_dir);
        std::filesystem::create_directories(cam1_dir);

        constexpr size_t w = 64, h = 48;
        std::vector<uint8_t> rgb(w * h * 3, 200);
        const auto img_cam0_a = cam0_dir / "0001.png";
        const auto img_cam0_b = cam0_dir / "0002.png";
        const auto img_cam1_a = cam1_dir / "0001.png";
        ASSERT_TRUE(save_png(img_cam0_a, rgb.data(), w, h, 3, 8, 0));
        ASSERT_TRUE(save_png(img_cam0_b, rgb.data(), w, h, 3, 8, 0));
        ASSERT_TRUE(save_png(img_cam1_a, rgb.data(), w, h, 3, 8, 0));

        // Per-frame mask for cam0/0001: masks left quarter [0..16), segments middle-left [16..24) at 180.
        std::vector<uint8_t> frame_mask(w * h, 255);
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < 16; ++x)
                frame_mask[y * w + x] = 0;
            for (size_t x = 16; x < 24; ++x)
                frame_mask[y * w + x] = 180;
        }
        // Static camera mask for cam0: masks top strip y in [0..12).
        std::vector<uint8_t> cam0_static(w * h, 255);
        for (size_t y = 0; y < 12; ++y)
            for (size_t x = 0; x < w; ++x)
                cam0_static[y * w + x] = 0;
        // Global camera mask: masks right strip x in [48..64).
        std::vector<uint8_t> global_static(w * h, 255);
        for (size_t y = 0; y < h; ++y)
            for (size_t x = 48; x < w; ++x)
                global_static[y * w + x] = 0;
        // Wrong-size static mask.
        std::vector<uint8_t> bad_size_mask(16 * 16, 255);

        const auto frame_mask_path = root / "masks" / "cam0" / "0001.png";
        std::filesystem::create_directories(frame_mask_path.parent_path());
        const auto cam0_mask_path = temp.path / "cam0_outline.png";
        const auto global_mask_path = temp.path / "global_outline.png";
        const auto bad_size_path = temp.path / "bad_size.png";
        ASSERT_TRUE(save_png(frame_mask_path, frame_mask.data(), w, h, 1, 8, 0));
        ASSERT_TRUE(save_png(cam0_mask_path, cam0_static.data(), w, h, 1, 8, 0));
        ASSERT_TRUE(save_png(global_mask_path, global_static.data(), w, h, 1, 8, 0));
        ASSERT_TRUE(save_png(bad_size_path, bad_size_mask.data(), 16, 16, 1, 8, 0));

        const auto make_cam = [&](const std::string& name, const std::filesystem::path& img,
                                  const std::filesystem::path& mask, const int uid, const int cam_id) {
            return std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 50.f, 50.f,
                w / 2.f, h / 2.f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                name, img, mask, static_cast<int>(w), static_cast<int>(h), uid, cam_id);
        };

        auto c0a = make_cam("cam0/0001.png", img_cam0_a, frame_mask_path, 0, 1);
        auto c0b = make_cam("cam0/0002.png", img_cam0_b, {}, 1, 1);
        auto c1a = make_cam("cam1/0001.png", img_cam1_a, {}, 2, 2);
        std::vector<std::shared_ptr<Camera>> cams{c0a, c0b, c1a};

        // Unmatched camera folder fails cleanly without mutating cameras.
        {
            const std::vector<lfs::core::param::CameraMaskSpec> bad_specs{
                {.camera = "cam99", .file = cam0_mask_path}};
            const auto res = lfs::io::apply_camera_masks_to_cameras(cams, bad_specs, root, root / "images", true);
            ASSERT_FALSE(res);
            EXPECT_EQ(res.error().code, lfs::io::ErrorCode::INVALID_DATASET);
            EXPECT_TRUE(c0b->mask_path().empty());
        }
        // Size mismatch fails atomically without mutating any camera.
        {
            const std::vector<lfs::core::param::CameraMaskSpec> bad_specs{
                {.camera = "cam0", .file = bad_size_path}};
            const auto res = lfs::io::apply_camera_masks_to_cameras(cams, bad_specs, root, root / "images", true);
            ASSERT_FALSE(res);
            EXPECT_EQ(res.error().code, lfs::io::ErrorCode::MASK_SIZE_MISMATCH);
            EXPECT_TRUE(c0b->mask_path().empty());
            EXPECT_TRUE(c0a->extra_mask_paths().empty());
        }

        // Valid repeatable additive specs: cam0 gets per-frame + cam0_static + global; cam1 gets global only.
        const std::vector<lfs::core::param::CameraMaskSpec> specs{
            {.camera = "cam0", .file = cam0_mask_path},
            {.camera = "", .file = global_mask_path},
            {.camera = "cam0", .file = cam0_mask_path}, // duplicate is deduplicated
        };
        const auto applied = lfs::io::apply_camera_masks_to_cameras(cams, specs, root, root / "images", true);
        ASSERT_TRUE(applied) << applied.error().format();
        EXPECT_EQ(*applied, 3u);

        EXPECT_EQ(c0a->mask_path(), frame_mask_path);
        ASSERT_EQ(c0a->extra_mask_paths().size(), 2u);
        EXPECT_EQ(c0a->extra_mask_paths()[0], cam0_mask_path);
        EXPECT_EQ(c0a->extra_mask_paths()[1], global_mask_path);

        EXPECT_TRUE(c0b->mask_path().empty());
        ASSERT_EQ(c0b->extra_mask_paths().size(), 2u);
        EXPECT_EQ(c0b->extra_mask_paths()[0], cam0_mask_path);
        EXPECT_EQ(c0b->extra_mask_paths()[1], global_mask_path);

        EXPECT_TRUE(c1a->mask_path().empty());
        ASSERT_EQ(c1a->extra_mask_paths().size(), 1u);
        EXPECT_EQ(c1a->extra_mask_paths()[0], global_mask_path);

        // Verify exact pixel-wise min across Camera::load_and_get_mask AND PipelinedDataLoader (both Continuous and ThreeClass).
        for (const auto mode : {lfs::core::param::MaskMode::Ignore, lfs::core::param::MaskMode::SegmentAndIgnore}) {
            SCOPED_TRACE(static_cast<int>(mode));
            const auto sampling = mode == lfs::core::param::MaskMode::SegmentAndIgnore
                                      ? MaskSampling::ThreeClass
                                      : MaskSampling::Continuous;
            const bool binarize = mode == lfs::core::param::MaskMode::Ignore;
            const auto direct = c0a->load_and_get_mask(1, 0, false, binarize ? 0.5f : 0.0f, binarize, false, sampling)
                                    .to(DataType::Float32)
                                    .cpu()
                                    .to_vector();
            ASSERT_EQ(direct.size(), w * h);

            auto ds = std::make_shared<lfs::training::CameraDataset>(
                std::vector<std::shared_ptr<Camera>>{c0a}, lfs::training::DatasetConfig{});
            lfs::training::PipelinedAuxiliaryImageConfig aux;
            aux.load_masks = true;
            aux.mask_mode = mode;
            aux.mask_threshold = binarize ? 0.5f : 0.0f;
            lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
                ds, lfs::training::InfiniteRandomSampler(1, 11), config(), aux);
            for (int visit = 0; visit < 2; ++visit) {
                const auto ready = loader.next();
                ASSERT_TRUE(ready);
                ASSERT_TRUE(ready->mask);
                const auto streamed = ready->mask->to(DataType::Float32).cpu().to_vector();
                ASSERT_EQ(streamed.size(), w * h);
                for (size_t i = 0; i < w * h; ++i) {
                    EXPECT_NEAR(streamed[i], direct[i], 1e-4f) << "visit=" << visit << " idx=" << i;
                }
            }

            // Check specific pixels representing each mask layer and their intersection:
            // (4, 24): masked by per-frame mask -> 0
            EXPECT_NEAR(direct[24 * w + 4], 0.0f, 1e-4f);
            // (32, 4): masked by static cam0 mask -> 0
            EXPECT_NEAR(direct[4 * w + 32], 0.0f, 1e-4f);
            // (56, 24): masked by global static mask -> 0
            EXPECT_NEAR(direct[24 * w + 56], 0.0f, 1e-4f);
            // (32, 24): kept by all three -> 1
            EXPECT_NEAR(direct[24 * w + 32], 1.0f, 1e-4f);
            // (20, 24): per-frame=180/255 (segment band [128..250]), static=255, global=255 -> canonical 128/255 in ThreeClass, 1.0 when binarized@0.5
            if (mode == lfs::core::param::MaskMode::SegmentAndIgnore) {
                EXPECT_NEAR(direct[24 * w + 20], 128.0f / 255.0f, 2.0f / 255.0f);
                // (20, 4): per-frame=180/255, static=0 -> min=0 (ignore beats segment)
                EXPECT_NEAR(direct[4 * w + 20], 0.0f, 1e-4f);
            } else {
                EXPECT_NEAR(direct[24 * w + 20], 1.0f, 1e-4f);
            }
        }

        // Verify inverted-mask polarity: min(1 - A, 1 - B) = 1 - max(A, B) matches between Camera and PipelinedDataLoader.
        {
            const auto direct_inv = c0a->load_and_get_mask(1, 0, true, 0.5f, true, false, MaskSampling::Continuous)
                                        .to(DataType::Float32)
                                        .cpu()
                                        .to_vector();
            ASSERT_EQ(direct_inv.size(), w * h);
            auto ds = std::make_shared<lfs::training::CameraDataset>(
                std::vector<std::shared_ptr<Camera>>{c0a}, lfs::training::DatasetConfig{});
            lfs::training::PipelinedAuxiliaryImageConfig aux;
            aux.load_masks = true;
            aux.mask_mode = lfs::core::param::MaskMode::Ignore;
            aux.invert_masks = true;
            aux.mask_threshold = 0.5f;
            lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
                ds, lfs::training::InfiniteRandomSampler(1, 13), config(), aux);
            for (int visit = 0; visit < 2; ++visit) {
                const auto ready = loader.next();
                ASSERT_TRUE(ready);
                ASSERT_TRUE(ready->mask);
                const auto streamed_inv = ready->mask->to(DataType::Float32).cpu().to_vector();
                ASSERT_EQ(streamed_inv.size(), w * h);
                for (size_t i = 0; i < w * h; ++i) {
                    EXPECT_NEAR(streamed_inv[i], direct_inv[i], 1e-4f) << "inv visit=" << visit << " idx=" << i;
                }
            }
            // Under invert_masks=true, raw 255 -> 0 (excluded) and raw 0 -> 1 (kept).
            // (32, 24) is 255 in all three -> max=255 -> inverted=0.
            EXPECT_NEAR(direct_inv[24 * w + 32], 0.0f, 1e-4f);
            // (4, 4) is 0 in frame_mask & 0 in cam0_static, 255 in global_static -> max=255 -> inverted=0.
            EXPECT_NEAR(direct_inv[4 * w + 4], 0.0f, 1e-4f);
            // Only a pixel that is 0 in ALL masks stays 1 after invert; test that on c0b with a shared-0 mask.
            std::vector<uint8_t> inv_a(w * h, 255), inv_b(w * h, 255);
            for (size_t y = 0; y < 12; ++y)
                for (size_t x = 0; x < 16; ++x) {
                    inv_a[y * w + x] = 0;
                    inv_b[y * w + x] = 0;
                }
            for (size_t y = 0; y < 12; ++y)
                for (size_t x = 16; x < 32; ++x)
                    inv_a[y * w + x] = 0; // only inv_a has 0 here; inv_b has 255 -> inverted min must be 0
            const auto inv_a_path = temp.path / "inv_a.png";
            const auto inv_b_path = temp.path / "inv_b.png";
            ASSERT_TRUE(save_png(inv_a_path, inv_a.data(), w, h, 1, 8, 0));
            ASSERT_TRUE(save_png(inv_b_path, inv_b.data(), w, h, 1, 8, 0));
            auto ci = make_cam("cam0/0001.png", img_cam0_a, inv_a_path, 9, 1);
            ci->set_extra_mask_paths({inv_b_path});
            const auto inv_res = ci->load_and_get_mask(1, 0, true, 0.5f, true, false, MaskSampling::Continuous)
                                     .to(DataType::Float32)
                                     .cpu()
                                     .to_vector();
            EXPECT_NEAR(inv_res[4 * w + 4], 1.0f, 1e-4f);  // 0 in both -> 1 in both -> min=1
            EXPECT_NEAR(inv_res[4 * w + 20], 0.0f, 1e-4f); // 0 in A, 255 in B -> 1 vs 0 -> min=0
        }

        // Verify flat multi-camera dataset matches COLMAP camera_id cleanly.
        {
            const auto flat_dir = root / "flat_images";
            std::filesystem::create_directories(flat_dir);
            const auto f1 = flat_dir / "rig_001.png";
            const auto f2 = flat_dir / "rig_002.png";
            ASSERT_TRUE(save_png(f1, rgb.data(), w, h, 3, 8, 0));
            ASSERT_TRUE(save_png(f2, rgb.data(), w, h, 3, 8, 0));
            auto fc1 = make_cam("rig_001.png", f1, {}, 0, 1);
            auto fc2 = make_cam("rig_002.png", f2, {}, 1, 2);
            std::vector<std::shared_ptr<Camera>> flat_cams{fc1, fc2};
            const std::vector<lfs::core::param::CameraMaskSpec> flat_specs{
                {.camera = "1", .file = cam0_mask_path}};
            const auto ok = lfs::io::apply_camera_masks_to_cameras(flat_cams, flat_specs, root, flat_dir, true);
            ASSERT_TRUE(ok) << ok.error().format();
            EXPECT_EQ(*ok, 1u);
            EXPECT_TRUE(fc1->mask_path().empty());
            ASSERT_EQ(fc1->extra_mask_paths().size(), 1u);
            EXPECT_EQ(fc1->extra_mask_paths()[0], cam0_mask_path);
            EXPECT_TRUE(fc2->mask_path().empty());
            EXPECT_TRUE(fc2->extra_mask_paths().empty());
        }

        // Verify attaching an in-memory Float32 mask AFTER static camera masks keeps static masks
        // additive AND preserves exact 0.5f threshold semantics without byte truncation under fill_masked_rgb.
        {
            auto cm = make_cam("cam0/0002.png", img_cam0_b, {}, 10, 1);
            cm->set_extra_mask_paths({cam0_mask_path});
            // In-memory mask: 0.5f everywhere except bottom 12 rows (0.0f).
            std::vector<float> mem_vals(w * h, 0.5f);
            for (size_t y = h - 12; y < h; ++y)
                for (size_t x = 0; x < w; ++x)
                    mem_vals[y * w + x] = 0.0f;
            cm->set_mask_tensor(Tensor::from_vector(mem_vals, TensorShape{h, w}, Device::CPU));

            const auto direct = cm->load_and_get_mask(1, 0, false, 0.5f, true, false, MaskSampling::Continuous)
                                    .to(DataType::Float32)
                                    .cpu()
                                    .to_vector();
            ASSERT_EQ(direct.size(), w * h);
            EXPECT_NEAR(direct[4 * w + 32], 0.0f, 1e-4f);       // masked by static cam0 mask (top strip)
            EXPECT_NEAR(direct[(h - 4) * w + 32], 0.0f, 1e-4f); // masked by in-memory mask (bottom strip)
            EXPECT_NEAR(direct[24 * w + 32], 1.0f, 1e-4f);      // 0.5f >= 0.5f threshold -> kept!

            auto ds = std::make_shared<lfs::training::CameraDataset>(
                std::vector<std::shared_ptr<Camera>>{cm}, lfs::training::DatasetConfig{});
            lfs::training::PipelinedAuxiliaryImageConfig aux;
            aux.load_masks = true;
            aux.fill_masked_rgb = true;
            aux.mask_mode = lfs::core::param::MaskMode::Ignore;
            aux.mask_threshold = 0.5f;
            lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
                ds, lfs::training::InfiniteRandomSampler(1, 17), config(), aux);
            std::vector<float> first_rgb;
            for (int visit = 0; visit < 2; ++visit) {
                const auto ready = loader.next();
                ASSERT_TRUE(ready);
                ASSERT_TRUE(ready->mask);
                const auto streamed_mask = ready->mask->to(DataType::Float32).cpu().to_vector();
                ASSERT_EQ(streamed_mask.size(), w * h);
                EXPECT_NEAR(streamed_mask[4 * w + 32], 0.0f, 1e-4f) << "visit=" << visit;
                EXPECT_NEAR(streamed_mask[(h - 4) * w + 32], 0.0f, 1e-4f) << "visit=" << visit;
                EXPECT_NEAR(streamed_mask[24 * w + 32], 1.0f, 1e-4f) << "visit=" << visit;
                const auto rgb_vec = ready->data.image.to(DataType::Float32).cpu().to_vector();
                if (visit == 0) {
                    first_rgb = rgb_vec;
                } else {
                    ASSERT_EQ(rgb_vec.size(), first_rgb.size());
                    for (size_t i = 0; i < rgb_vec.size(); ++i)
                        EXPECT_NEAR(rgb_vec[i], first_rgb[i], 1e-4f) << "rgb parity idx=" << i;
                }
            }
        }

        // Verify resized (resize_factor=2) cold vs cached RGB fill parity with stacked masks.
        {
            lfs::training::DatasetConfig ds_cfg;
            ds_cfg.resize_factor = 2;
            auto ds = std::make_shared<lfs::training::CameraDataset>(
                std::vector<std::shared_ptr<Camera>>{c0a}, ds_cfg);
            lfs::training::PipelinedAuxiliaryImageConfig aux;
            aux.load_masks = true;
            aux.fill_masked_rgb = true;
            aux.mask_mode = lfs::core::param::MaskMode::Ignore;
            aux.mask_threshold = 0.5f;
            const auto direct_half = c0a->load_and_get_mask(2, 0, false, 0.5f, true, false, MaskSampling::Continuous)
                                         .to(DataType::Float32)
                                         .cpu()
                                         .to_vector();
            lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
                ds, lfs::training::InfiniteRandomSampler(1, 19), config(), aux);
            std::vector<float> cold_rgb;
            for (int visit = 0; visit < 2; ++visit) {
                const auto ready = loader.next();
                ASSERT_TRUE(ready);
                ASSERT_TRUE(ready->mask);
                const auto streamed_mask = ready->mask->to(DataType::Float32).cpu().to_vector();
                ASSERT_EQ(streamed_mask.size(), direct_half.size());
                for (size_t i = 0; i < direct_half.size(); ++i)
                    EXPECT_NEAR(streamed_mask[i], direct_half[i], 1e-4f) << "visit=" << visit << " idx=" << i;
                const auto rgb_vec = ready->data.image.to(DataType::Float32).cpu().to_vector();
                if (visit == 0) {
                    cold_rgb = rgb_vec;
                } else {
                    ASSERT_EQ(rgb_vec.size(), cold_rgb.size());
                    for (size_t i = 0; i < rgb_vec.size(); ++i)
                        EXPECT_NEAR(rgb_vec[i], cold_rgb[i], 1e-4f) << "resized rgb parity idx=" << i;
                }
            }
        }

        // Verify missing extra mask file fails loudly even after warming Camera::_cached_mask,
        // and in-place replacement invalidates Camera::_cached_mask (both primary & extra) and PipelinedDataLoader.
        {
            const auto live_primary = temp.path / "live_primary.png";
            const auto live_extra = temp.path / "live_extra.png";
            ASSERT_TRUE(save_png(live_primary, frame_mask.data(), w, h, 1, 8, 0));
            ASSERT_TRUE(save_png(live_extra, cam0_static.data(), w, h, 1, 8, 0));
            auto cv = make_cam("cam0/0002.png", img_cam0_b, live_primary, 11, 1);
            cv->set_extra_mask_paths({live_extra});
            const auto first = cv->load_and_get_mask(1, 0, false, 0.5f, true, false, MaskSampling::Continuous)
                                   .to(DataType::Float32)
                                   .cpu()
                                   .to_vector();
            EXPECT_NEAR(first[24 * w + 4], 0.0f, 1e-4f);  // left strip masked by primary
            EXPECT_NEAR(first[4 * w + 32], 0.0f, 1e-4f);  // top strip masked by extra
            EXPECT_NEAR(first[24 * w + 32], 1.0f, 1e-4f); // middle kept initially

            // Warm a SINGLE PipelinedDataLoader's hot cache on the initial stack, replace BOTH
            // masks in place while the loader is live, and verify the SAME loader invalidates
            // its hot cache and yields the updated all-white mask (and Camera::_cached_mask too).
            auto ds = std::make_shared<lfs::training::CameraDataset>(
                std::vector<std::shared_ptr<Camera>>{cv}, lfs::training::DatasetConfig{});
            lfs::training::PipelinedAuxiliaryImageConfig aux;
            aux.load_masks = true;
            aux.fill_masked_rgb = true;
            aux.mask_mode = lfs::core::param::MaskMode::Ignore;
            aux.mask_threshold = 0.5f;
            auto live_cfg = config();
            live_cfg.prefetch_count = 1;
            lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
                ds, lfs::training::InfiniteRandomSampler(1, 23), live_cfg, aux);
            for (int visit = 0; visit < 2; ++visit) {
                const auto sample = loader.next();
                ASSERT_TRUE(sample && sample->mask);
                const auto m = sample->mask->to(DataType::Float32).cpu().to_vector();
                EXPECT_NEAR(m[24 * w + 4], 0.0f, 1e-4f) << "visit=" << visit;
                EXPECT_NEAR(m[4 * w + 32], 0.0f, 1e-4f) << "visit=" << visit;
            }

            // Step 1: Replace ONLY the primary mask in place; extra mask must still mask top strip.
            std::vector<uint8_t> all_white(w * h, 255);
            ASSERT_TRUE(save_png(live_primary, all_white.data(), w, h, 1, 8, 0));
            std::filesystem::last_write_time(
                live_primary,
                std::filesystem::last_write_time(live_primary) + std::chrono::seconds(2));

            const auto primary_only = cv->load_and_get_mask(1, 0, false, 0.5f, true, false, MaskSampling::Continuous)
                                          .to(DataType::Float32)
                                          .cpu()
                                          .to_vector();
            EXPECT_NEAR(primary_only[24 * w + 4], 1.0f, 1e-4f); // primary updated
            EXPECT_NEAR(primary_only[4 * w + 32], 0.0f, 1e-4f); // extra still masks top strip

            bool observed_primary_only = false;
            for (int attempt = 0; attempt < 16; ++attempt) {
                const auto sample = loader.next();
                ASSERT_TRUE(sample && sample->mask);
                const auto m = sample->mask->to(DataType::Float32).cpu().to_vector();
                if (m[24 * w + 4] > 0.99f && m[4 * w + 32] < 0.01f) {
                    observed_primary_only = true;
                    break;
                }
            }
            EXPECT_TRUE(observed_primary_only);

            // Step 2: Now replace ONLY the extra mask in place; both strips must become 1.0f.
            ASSERT_TRUE(save_png(live_extra, all_white.data(), w, h, 1, 8, 0));
            std::filesystem::last_write_time(
                live_extra,
                std::filesystem::last_write_time(live_extra) + std::chrono::seconds(2));

            const auto updated = cv->load_and_get_mask(1, 0, false, 0.5f, true, false, MaskSampling::Continuous)
                                     .to(DataType::Float32)
                                     .cpu()
                                     .to_vector();
            EXPECT_NEAR(updated[24 * w + 4], 1.0f, 1e-4f);
            EXPECT_NEAR(updated[4 * w + 32], 1.0f, 1e-4f);

            bool observed_fresh = false;
            for (int attempt = 0; attempt < 16; ++attempt) {
                const auto sample = loader.next();
                ASSERT_TRUE(sample && sample->mask);
                const auto m = sample->mask->to(DataType::Float32).cpu().to_vector();
                if (m[24 * w + 4] > 0.99f && m[4 * w + 32] > 0.99f) {
                    observed_fresh = true;
                    break;
                }
            }
            EXPECT_TRUE(observed_fresh);

            // Deleting the cached static file must throw immediately instead of serving _cached_mask.
            ASSERT_TRUE(std::filesystem::remove(live_extra));
            EXPECT_TRUE(cv->has_mask());
            EXPECT_THROW(
                (void)cv->load_and_get_mask(1, 0, false, 0.5f, true, false, MaskSampling::Continuous),
                std::runtime_error);
        }

        // Verify independent static ownership: if a static spec matches the existing primary file,
        // attaching an in-memory mask later must still preserve the static mask layer.
        {
            auto cs = make_cam("cam0/0001.png", img_cam0_a, frame_mask_path, 12, 1);
            std::vector<std::shared_ptr<Camera>> single{cs};
            const std::vector<lfs::core::param::CameraMaskSpec> same_as_primary{
                {.camera = "cam0", .file = frame_mask_path}};
            const auto res = lfs::io::apply_camera_masks_to_cameras(single, same_as_primary, root, root / "images", true);
            ASSERT_TRUE(res) << res.error().format();
            ASSERT_EQ(cs->extra_mask_paths().size(), 1u);
            EXPECT_EQ(cs->extra_mask_paths()[0], frame_mask_path);

            // Attach an all-white in-memory mask; static frame_mask_path (left strip masked) must still apply.
            cs->set_mask_tensor(Tensor::full(TensorShape{h, w}, 1.0f, Device::CPU));
            const auto combined = cs->load_and_get_mask(1, 0, false, 0.5f, true, false, MaskSampling::Continuous)
                                      .to(DataType::Float32)
                                      .cpu()
                                      .to_vector();
            EXPECT_NEAR(combined[24 * w + 4], 0.0f, 1e-4f);  // still masked by static layer
            EXPECT_NEAR(combined[24 * w + 32], 1.0f, 1e-4f); // kept by both
        }
    }

    TEST_F(MaskRgbCache, DescribeGroupsAndSyncCameraMasksAtomicReconciliation) {
        const auto root = temp.path / "ds";
        const auto cam0_dir = root / "images" / "cam0";
        const auto cam1_dir = root / "images" / "cam1";
        std::filesystem::create_directories(cam0_dir);
        std::filesystem::create_directories(cam1_dir);

        constexpr size_t w = 32, h = 24;
        std::vector<uint8_t> rgb(w * h * 3, 180);
        std::vector<uint8_t> valid_mask(w * h, 255);
        std::vector<uint8_t> wrong_mask(16 * 16, 255);
        const auto img0 = cam0_dir / "a.png";
        const auto img1 = cam1_dir / "b.png";
        const auto primary_mask = root / "masks" / "cam0" / "a.png";
        std::filesystem::create_directories(primary_mask.parent_path());
        const auto mask_a = temp.path / "mask_a.png";
        const auto mask_b = temp.path / "mask_b.png";
        const auto mask_bad = temp.path / "mask_bad.png";
        ASSERT_TRUE(save_png(img0, rgb.data(), w, h, 3, 8, 0));
        ASSERT_TRUE(save_png(img1, rgb.data(), w, h, 3, 8, 0));
        ASSERT_TRUE(save_png(primary_mask, valid_mask.data(), w, h, 1, 8, 0));
        ASSERT_TRUE(save_png(mask_a, valid_mask.data(), w, h, 1, 8, 0));
        ASSERT_TRUE(save_png(mask_b, valid_mask.data(), w, h, 1, 8, 0));
        ASSERT_TRUE(save_png(mask_bad, wrong_mask.data(), 16, 16, 1, 8, 0));

        const auto make_cam = [&](const std::string& name, const std::filesystem::path& img,
                                  const std::filesystem::path& mask, const int uid, const int cam_id) {
            return std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 30.f, 30.f,
                w / 2.f, h / 2.f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                name, img, mask, w, h, uid, cam_id);
        };

        // 1. Folder-based grouping.
        auto c0 = make_cam("cam0/a.png", img0, primary_mask, 0, 1);
        auto c1 = make_cam("cam1/b.png", img1, {}, 1, 2);
        std::vector<std::shared_ptr<Camera>> folder_cams{c0, c1};
        const auto groups = lfs::io::describe_dataset_camera_groups(folder_cams, root, root / "images");
        ASSERT_EQ(groups.size(), 2u);
        EXPECT_EQ(groups[0].key, "cam0");
        EXPECT_TRUE(groups[0].is_folder);
        EXPECT_EQ(groups[0].image_count, 1u);
        EXPECT_EQ(groups[0].width, static_cast<int>(w));
        EXPECT_EQ(groups[0].height, static_cast<int>(h));
        EXPECT_EQ(groups[1].key, "cam1");

        // 2. Sync attaches additive masks without disturbing primary mask_path.
        const std::vector<lfs::core::param::CameraMaskSpec> two_masks{
            {.camera = "cam0", .file = mask_a},
            {.camera = "", .file = mask_b},
        };
        auto synced = lfs::io::sync_camera_masks_on_cameras(folder_cams, two_masks, root, root / "images", true);
        ASSERT_TRUE(synced) << synced.error().format();
        EXPECT_EQ(*synced, 2u);
        EXPECT_EQ(c0->mask_path(), primary_mask);
        ASSERT_EQ(c0->extra_mask_paths().size(), 2u);
        ASSERT_EQ(c1->extra_mask_paths().size(), 1u);

        // 3. Atomic failure on size mismatch leaves previous bindings intact.
        const std::vector<lfs::core::param::CameraMaskSpec> bad_specs{
            {.camera = "cam0", .file = mask_a},
            {.camera = "cam1", .file = mask_bad},
        };
        const auto failed = lfs::io::sync_camera_masks_on_cameras(folder_cams, bad_specs, root, root / "images", true);
        ASSERT_FALSE(failed);
        EXPECT_EQ(failed.error().code, lfs::io::ErrorCode::MASK_SIZE_MISMATCH);
        EXPECT_EQ(c0->extra_mask_paths().size(), 2u);
        EXPECT_EQ(c1->extra_mask_paths().size(), 1u);

        // 4. Removing one mask reconciles cleanly; clearing removes all static masks while keeping primary mask_path.
        const std::vector<lfs::core::param::CameraMaskSpec> cam0_only{
            {.camera = "cam0", .file = mask_a},
        };
        synced = lfs::io::sync_camera_masks_on_cameras(folder_cams, cam0_only, root, root / "images", true);
        ASSERT_TRUE(synced) << synced.error().format();
        EXPECT_EQ(c0->extra_mask_paths().size(), 1u);
        EXPECT_TRUE(c1->extra_mask_paths().empty());

        synced = lfs::io::sync_camera_masks_on_cameras(folder_cams, {}, root, root / "images", true);
        ASSERT_TRUE(synced) << synced.error().format();
        EXPECT_EQ(*synced, 0u);
        EXPECT_TRUE(c0->extra_mask_paths().empty());
        EXPECT_EQ(c0->mask_path(), primary_mask);

        // 5. Flat COLMAP datasets collapse to a single global group in UI metadata while
        //    still supporting explicit CLI --camera-mask=<id>:file resolution.
        const auto flat_img = root / "images" / "flat.png";
        ASSERT_TRUE(save_png(flat_img, rgb.data(), w, h, 3, 8, 0));
        auto f10 = make_cam("img10.png", flat_img, {}, 10, 10);
        auto f2 = make_cam("img2.png", flat_img, {}, 2, 2);
        auto f1 = make_cam("img1.png", flat_img, {}, 1, 1);
        std::vector<std::shared_ptr<Camera>> flat_cams{f10, f2, f1};
        const auto flat_groups = lfs::io::describe_dataset_camera_groups(flat_cams, root, root / "images");
        ASSERT_EQ(flat_groups.size(), 1u);
        EXPECT_FALSE(flat_groups[0].is_folder);
        EXPECT_TRUE(flat_groups[0].key.empty());
        EXPECT_EQ(flat_groups[0].image_count, 3u);
        EXPECT_EQ(flat_groups[0].total_image_count, 3u);

        const std::vector<lfs::core::param::CameraMaskSpec> cli_id_spec{
            {.camera = "2", .file = mask_a},
        };
        const auto flat_synced =
            lfs::io::sync_camera_masks_on_cameras(flat_cams, cli_id_spec, root, root / "images", true);
        ASSERT_TRUE(flat_synced) << flat_synced.error().format();
        EXPECT_EQ(*flat_synced, 1u);
        EXPECT_TRUE(f10->extra_mask_paths().empty());
        ASSERT_EQ(f2->extra_mask_paths().size(), 1u);
        EXPECT_EQ(f2->extra_mask_paths()[0], mask_a);
        EXPECT_TRUE(f1->extra_mask_paths().empty());

        // 6. Source image dimensions override mismatched COLMAP calibration dimensions (P1.1).
        {
            auto scaled_cam = std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 60.f, 60.f,
                32.f, 24.f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                "cam0/a.png", img0, std::filesystem::path{}, 64, 48, 20, 1);
            std::vector<std::shared_ptr<Camera>> scaled_cams{scaled_cam};

            // Group metadata must report actual 32x24 source image dimensions, not 64x48 calibration.
            const auto scaled_groups =
                lfs::io::describe_dataset_camera_groups(scaled_cams, root, root / "images");
            ASSERT_EQ(scaled_groups.size(), 1u);
            EXPECT_EQ(scaled_groups[0].width, static_cast<int>(w));
            EXPECT_EQ(scaled_groups[0].height, static_cast<int>(h));

            // 64x48 mask matching calibration must be rejected; 32x24 mask matching actual image must pass.
            std::vector<uint8_t> calib_mask(64 * 48, 255);
            const auto mask_calib = temp.path / "mask_calib_64x48.png";
            ASSERT_TRUE(save_png(mask_calib, calib_mask.data(), 64, 48, 1, 8, 0));
            const std::vector<lfs::core::param::CameraMaskSpec> wrong_calib_spec{
                {.camera = "cam0", .file = mask_calib},
            };
            const auto rej = lfs::io::sync_camera_masks_on_cameras(
                scaled_cams, wrong_calib_spec, root, root / "images", true);
            ASSERT_FALSE(rej);
            EXPECT_EQ(rej.error().code, lfs::io::ErrorCode::MASK_SIZE_MISMATCH);

            const std::vector<lfs::core::param::CameraMaskSpec> ok_src_spec{
                {.camera = "cam0", .file = mask_a},
            };
            const auto acc = lfs::io::sync_camera_masks_on_cameras(
                scaled_cams, ok_src_spec, root, root / "images", true);
            ASSERT_TRUE(acc) << acc.error().format();
            ASSERT_EQ(scaled_cam->extra_mask_paths().size(), 1u);
            EXPECT_EQ(scaled_cam->extra_mask_paths()[0], mask_a);
        }

        // 7. Tolerant reconciliation lets removal proceed when another configured mask disappeared (P2.5).
        {
            const auto gone_a = temp.path / "gone_a.png";
            const auto gone_b = temp.path / "gone_b.png";
            c0->set_extra_mask_paths({mask_a, gone_a, gone_b});
            const std::vector<lfs::core::param::CameraMaskSpec> remaining_with_missing{
                {.camera = "cam0", .file = mask_a},
                {.camera = "cam0", .file = gone_b},
            };
            // Strict mode rejects missing mask; tolerant removal mode keeps valid mask_a and skips gone_b.
            EXPECT_FALSE(lfs::io::sync_camera_masks_on_cameras(
                folder_cams, remaining_with_missing, root, root / "images", true, false));
            const auto repaired = lfs::io::sync_camera_masks_on_cameras(
                folder_cams, remaining_with_missing, root, root / "images", true, true);
            ASSERT_TRUE(repaired) << repaired.error().format();
            ASSERT_EQ(c0->extra_mask_paths().size(), 1u);
            EXPECT_EQ(c0->extra_mask_paths()[0], mask_a);
        }

        // 8. Tolerant reconciliation validates all specs before deduplicating per camera (P2.2),
        //    and mixed flat+folder datasets report true total_image_count (P2.3).
        {
            const auto flat_root_img = root / "images" / "root_flat.png";
            ASSERT_TRUE(save_png(flat_root_img, rgb.data(), w, h, 3, 8, 0));
            auto flat_cam = make_cam("root_flat.png", flat_root_img, {}, 30, 3);
            std::vector<std::shared_ptr<Camera>> mixed_cams{c0, flat_cam};
            const auto mixed_groups =
                lfs::io::describe_dataset_camera_groups(mixed_cams, root, root / "images");
            ASSERT_EQ(mixed_groups.size(), 1u);
            EXPECT_EQ(mixed_groups[0].key, "cam0");
            EXPECT_EQ(mixed_groups[0].image_count, 1u);
            EXPECT_EQ(mixed_groups[0].total_image_count, 2u);

            // Global 32x24 mask fails on 64x48 cam1, while cam0-specific spec with same file stays attached.
            const auto big_dir = root / "images" / "cam_big";
            std::filesystem::create_directories(big_dir);
            const auto big_img = big_dir / "big.png";
            std::vector<uint8_t> big_rgb(64 * 48 * 3, 128);
            ASSERT_TRUE(save_png(big_img, big_rgb.data(), 64, 48, 3, 8, 0));
            auto c_big = std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU), 60.f, 60.f,
                32.f, 24.f, Tensor{}, Tensor{}, CameraModelType::PINHOLE,
                "cam_big/big.png", big_img, std::filesystem::path{}, 64, 48, 31, 4);
            std::vector<std::shared_ptr<Camera>> heterog{c0, c_big};
            const std::vector<lfs::core::param::CameraMaskSpec> global_and_specific{
                {.camera = "", .file = mask_a},
                {.camera = "cam0", .file = mask_a},
            };
            const auto tol = lfs::io::sync_camera_masks_on_cameras(
                heterog, global_and_specific, root, root / "images", true, true);
            ASSERT_TRUE(tol) << tol.error().format();
            ASSERT_EQ(c0->extra_mask_paths().size(), 1u);
            EXPECT_EQ(c0->extra_mask_paths()[0], mask_a);
            EXPECT_TRUE(c_big->extra_mask_paths().empty());
        }
    }

    TEST(SlamCaptureDropClassify, FolderVideoAndMaskDropPreservesPairing) {
        lfs::test::licht::TemporaryDirectory temp{"slam-drop-folder-mask"};
        const auto touch = [](const std::filesystem::path& p) {
            std::filesystem::create_directories(p.parent_path());
            std::ofstream(p, std::ios::binary) << "stub";
        };

        // 1. Two video folders dropped in reverse natural order with matching masks.
        const auto dir_z = temp.path / "z_cam";
        const auto dir_a = temp.path / "a_cam";
        const auto vid_z = dir_z / "vz.mp4";
        const auto vid_a = dir_a / "va.mp4";
        const auto mask_z = temp.path / "mz.png";
        const auto mask_a = temp.path / "ma.png";
        touch(vid_z);
        touch(vid_a);
        touch(mask_z);
        touch(mask_a);

        const auto folders_bundle = lfs::core::classify_slam_capture_drop({dir_z, dir_a, mask_z, mask_a});
        EXPECT_EQ(folders_bundle.videos, (std::vector<std::filesystem::path>{vid_a, vid_z}));
        EXPECT_EQ(folders_bundle.mask_paths, (std::vector<std::filesystem::path>{mask_a, mask_z}));

        // 2. One video folder + one loose video file with matching masks.
        const auto rig_dir = temp.path / "rig";
        const auto folder_sub = rig_dir / "folder";
        const auto vid_sub = folder_sub / "cam1.mp4";
        const auto vid_file = rig_dir / "cam2.mp4";
        const auto m1 = temp.path / "m1.png";
        const auto m2 = temp.path / "m2.png";
        touch(vid_sub);
        touch(vid_file);
        touch(m1);
        touch(m2);

        const auto mixed_bundle = lfs::core::classify_slam_capture_drop({folder_sub, vid_file, m1, m2});
        EXPECT_EQ(mixed_bundle.videos, (std::vector<std::filesystem::path>{vid_file, vid_sub}));
        EXPECT_EQ(mixed_bundle.mask_paths, (std::vector<std::filesystem::path>{m2, m1}));
    }
} // namespace
