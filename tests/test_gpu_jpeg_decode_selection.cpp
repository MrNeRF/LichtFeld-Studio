/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "io/nvcodec_image_loader.hpp"
#include "io/pipelined_image_loader.hpp"
#include "io/scene_chapter_adapter.hpp"
#include "training/dataset.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {
    using lfs::core::Camera;
    using lfs::core::CameraModelType;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Scene;
    using lfs::core::Tensor;
    using lfs::io::ImageRequest;
    using lfs::io::PipelinedImageLoader;
    using lfs::io::PipelinedLoaderConfig;
    using lfs::io::project::capture_scene_graph;
    using lfs::io::project::hydrate_scene_graph;
    using lfs::io::project::SceneGraphChapter;
    using lfs::io::project::ScenePayloadBindings;
    using lfs::io::project::ScenePayloadResolver;
    using lfs::training::dataset_wants_gpu_jpeg_decode;

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    std::shared_ptr<Camera> make_camera(const int width,
                                        const int height,
                                        const bool distorted,
                                        const int uid = 1,
                                        const std::filesystem::path& image_path = {}) {
        const auto empty_distortion = Tensor::zeros({0}, Device::CPU, DataType::Float32);
        const auto radial = distorted
                                ? Tensor::from_vector({0.15f, -0.05f}, {2}, Device::CPU)
                                : empty_distortion;
        const float focal = static_cast<float>(width) * 0.8f;
        return std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            focal, focal,
            static_cast<float>(width) * 0.5f,
            static_cast<float>(height) * 0.5f,
            radial,
            empty_distortion,
            CameraModelType::PINHOLE,
            "frame_" + std::to_string(uid) + ".jpg",
            image_path,
            std::filesystem::path{},
            width,
            height,
            uid);
    }

    struct ScopedTempDir {
        std::filesystem::path path;

        explicit ScopedTempDir(const std::string& prefix) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            path = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(stamp));
            std::filesystem::create_directories(path);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };
} // namespace

TEST(GpuJpegDecodeSelectionTest, CompactPlainJpegDatasetKeepsCpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    const auto cam = make_camera(1237, 822, false);
    EXPECT_FALSE(dataset_wants_gpu_jpeg_decode({cam}, false, false, false, false));
}

TEST(GpuJpegDecodeSelectionTest, RestoredOutputSizeDoesNotSelectCpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    // Simulate a 3860x2413 source camera whose image dimensions were updated to
    // 1600x1001 during training and restored from a saved project file.
    const auto cam = make_camera(3860, 2413, false);
    cam->set_image_dimensions(1600, 1001);
    EXPECT_EQ(cam->camera_width(), 3860);
    EXPECT_EQ(cam->camera_height(), 2413);
    EXPECT_EQ(cam->image_width(), 1600);
    EXPECT_EQ(cam->image_height(), 1001);
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, false, false, false, false));
}

TEST(GpuJpegDecodeSelectionTest, UndistortedCompactDatasetKeepsGpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    const auto cam = make_camera(1237, 822, true);
    cam->prepare_undistortion();
    ASSERT_TRUE(cam->is_undistort_prepared());
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, false, false, false, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, false, false, true, false));
}

TEST(GpuJpegDecodeSelectionTest, UndistortRequestedBeforePreparationKeepsGpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    const auto cam = make_camera(1237, 822, true);
    ASSERT_FALSE(cam->is_undistort_prepared());
    ASSERT_TRUE(cam->has_distortion());
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, false, false, true, false));
    EXPECT_FALSE(dataset_wants_gpu_jpeg_decode({cam}, false, false, false, false));
}

TEST(GpuJpegDecodeSelectionTest, SharpenEnabledKeepsGpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    const auto cam = make_camera(1237, 822, false);
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, false, false, false, true));
    EXPECT_FALSE(dataset_wants_gpu_jpeg_decode({cam}, false, false, false, false));
}

TEST(GpuJpegDecodeSelectionTest, SixteenBitSidecarsOrNoCamerasKeepGpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    const auto cam = make_camera(1237, 822, false);
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, true, false, false, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({cam}, false, true, false, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({}, false, false, false, false));
    const auto zero_cam = std::make_shared<Camera>();
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({zero_cam}, false, false, false, false));
}

TEST(GpuJpegDecodeSelectionTest, PreparedCameraProjectRoundTripKeepsGpuDecodeSelection) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    auto source = std::make_unique<Scene>();
    const auto dataset = source->addDataset("Dataset");
    const auto group = source->addCameraGroup("Training", dataset, 2);
    ASSERT_NE(dataset, lfs::core::NULL_NODE);
    ASSERT_NE(group, lfs::core::NULL_NODE);

    auto high_res = make_camera(3860, 2413, true, 1);
    auto compact = make_camera(1237, 822, true, 2);
    ASSERT_NE(source->addCamera("high_res.jpg", group, high_res), lfs::core::NULL_NODE);
    ASSERT_NE(source->addCamera("compact.jpg", group, compact), lfs::core::NULL_NODE);

    high_res->prepare_undistortion();
    high_res->set_image_dimensions(1600, 1001);
    compact->prepare_undistortion();
    compact->set_image_dimensions(1024, 680);

    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({high_res}, false, false, true, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({compact}, false, false, true, false));

    auto chapter = capture_scene_graph(*source, ScenePayloadBindings{});
    ASSERT_TRUE(chapter) << lfs::format_for_developer(chapter.error());
    auto decoded = SceneGraphChapter::from_bytes(chapter->to_bytes());
    ASSERT_TRUE(decoded) << lfs::format_for_developer(decoded.error());

    auto restored = std::make_unique<Scene>();
    auto hydrated = hydrate_scene_graph(*decoded, *restored, ScenePayloadResolver{});
    ASSERT_TRUE(hydrated) << lfs::format_for_developer(hydrated.error());

    const auto* high_res_node = restored->getNode("high_res.jpg");
    const auto* compact_node = restored->getNode("compact.jpg");
    ASSERT_NE(high_res_node, nullptr);
    ASSERT_NE(high_res_node->camera, nullptr);
    ASSERT_NE(compact_node, nullptr);
    ASSERT_NE(compact_node->camera, nullptr);

    const auto restored_high_res = high_res_node->camera;
    const auto restored_compact = compact_node->camera;

    EXPECT_EQ(restored_high_res->camera_width(), 3860);
    EXPECT_EQ(restored_high_res->camera_height(), 2413);
    EXPECT_EQ(restored_high_res->image_width(), 1600);
    EXPECT_EQ(restored_high_res->image_height(), 1001);
    EXPECT_TRUE(restored_high_res->has_distortion());
    EXPECT_FALSE(restored_high_res->is_undistort_prepared());

    EXPECT_EQ(restored_compact->camera_width(), 1237);
    EXPECT_EQ(restored_compact->camera_height(), 822);
    EXPECT_EQ(restored_compact->image_width(), 1024);
    EXPECT_EQ(restored_compact->image_height(), 680);
    EXPECT_TRUE(restored_compact->has_distortion());
    EXPECT_FALSE(restored_compact->is_undistort_prepared());

    // Pre-preparation (e.g. decoder prewarm right after opening a project):
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({restored_high_res}, false, false, true, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({restored_high_res}, false, false, false, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({restored_compact}, false, false, true, false));

    // Post-preparation (right before building the training dataloader):
    restored_high_res->prepare_undistortion();
    restored_compact->prepare_undistortion();
    ASSERT_TRUE(restored_high_res->is_undistort_prepared());
    ASSERT_TRUE(restored_compact->is_undistort_prepared());
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({restored_high_res}, false, false, true, false));
    EXPECT_TRUE(dataset_wants_gpu_jpeg_decode({restored_compact}, false, false, true, false));
}

TEST(GpuJpegDecodeSelectionTest, UndistortedRepeatIsAHotHitOnlyWithGpuDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    if (!lfs::io::NvCodecImageLoader::is_available()) {
        GTEST_SKIP() << "nvImageCodec unavailable";
    }

    ScopedTempDir temp_dir("lfs_gpu_jpeg_decode_sel");
    const auto jpg_path = temp_dir.path / "distorted_sample.jpg";

    constexpr int WIDTH = 320;
    constexpr int HEIGHT = 240;
    std::vector<unsigned char> rgb(static_cast<size_t>(WIDTH) * HEIGHT * 3);
    for (int y = 0; y < HEIGHT; ++y) {
        for (int x = 0; x < WIDTH; ++x) {
            const size_t idx = (static_cast<size_t>(y) * WIDTH + static_cast<size_t>(x)) * 3;
            rgb[idx + 0] = static_cast<unsigned char>((x * 255) / (WIDTH - 1));
            rgb[idx + 1] = static_cast<unsigned char>((y * 255) / (HEIGHT - 1));
            rgb[idx + 2] = static_cast<unsigned char>(((x + y) * 127) / (WIDTH + HEIGHT - 2));
        }
    }
    ASSERT_TRUE(lfs::core::save_img_data(jpg_path, {rgb.data(), WIDTH, HEIGHT, 3}));

    const auto cam = make_camera(WIDTH, HEIGHT, true, 1, jpg_path);
    cam->prepare_undistortion();
    ASSERT_TRUE(cam->is_undistort_prepared());

    const auto make_undistort_request = [&](const size_t seq_id) {
        ImageRequest req;
        req.sequence_id = seq_id;
        req.path = jpg_path;
        req.params.resize_factor = 1;
        req.params.max_width = 0;
        req.params.output_uint8 = true;
        req.undistort = &cam->undistort_params();
        req.params.undistort = req.undistort;
        return req;
    };

    const auto run_two_visits = [&](const bool use_gpu_jpeg_decode) {
        PipelinedLoaderConfig cfg;
        cfg.jpeg_batch_size = 1;
        cfg.prefetch_count = 2;
        cfg.output_queue_size = 2;
        cfg.decoder_pool_size = 1;
        cfg.io_threads = 1;
        cfg.cold_process_threads = 1;
        cfg.max_cache_bytes = 32ull * 1024 * 1024;
        cfg.use_16bit_color = false;
        cfg.use_gpu_jpeg_decode = use_gpu_jpeg_decode;

        PipelinedImageLoader loader(cfg);
        loader.prefetch({make_undistort_request(0)});
        auto first = loader.get();
        EXPECT_TRUE(first.error.empty()) << first.error;
        EXPECT_TRUE(first.tensor.is_valid());
        EXPECT_GT(first.tensor.numel(), 0u);

        loader.prefetch({make_undistort_request(1)});
        auto second = loader.get();
        EXPECT_TRUE(second.error.empty()) << second.error;
        EXPECT_TRUE(second.tensor.is_valid());
        EXPECT_EQ(second.tensor.shape(), first.tensor.shape());

        const auto stats = loader.get_stats();
        loader.shutdown();
        return stats;
    };

    const auto gpu_stats = run_two_visits(true);
    EXPECT_EQ(gpu_stats.cold_path_misses, 1u);
    EXPECT_EQ(gpu_stats.hot_path_hits, 1u);

    const auto cpu_stats = run_two_visits(false);
    EXPECT_EQ(cpu_stats.hot_path_hits, 0u);
    EXPECT_EQ(cpu_stats.cold_path_misses, 2u);
}
