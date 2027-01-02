/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "io/cache_image_loader.hpp"
#include "io/filesystem_utils.hpp"
#include "io/formats/colmap.hpp"
#include "io/loaders/blender_loader.hpp"
#include "io/loaders/colmap_loader.hpp"
#include "io/pipelined_image_loader.hpp"
#include "training/dataset.hpp"
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

    class ColmapImageLayoutTest : public ::testing::Test {
    protected:
        void SetUp() override {
            temp_dir_ = fs::temp_directory_path() / "lfs_colmap_image_layout_test";
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
            fs::create_directories(temp_dir_);
        }

        void TearDown() override {
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
        }

        void write_text_file(const fs::path& path, const std::string& contents) {
            fs::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            ASSERT_TRUE(out.is_open()) << "Failed to open " << path;
            out << contents;
            out.close();
            ASSERT_TRUE(out.good()) << "Failed to write " << path;
        }

        void write_png(const fs::path& path) {
            static const std::vector<unsigned char> PNG_1X1 = {
                0x89,
                0x50,
                0x4E,
                0x47,
                0x0D,
                0x0A,
                0x1A,
                0x0A,
                0x00,
                0x00,
                0x00,
                0x0D,
                0x49,
                0x48,
                0x44,
                0x52,
                0x00,
                0x00,
                0x00,
                0x01,
                0x00,
                0x00,
                0x00,
                0x01,
                0x08,
                0x06,
                0x00,
                0x00,
                0x00,
                0x1F,
                0x15,
                0xC4,
                0x89,
                0x00,
                0x00,
                0x00,
                0x0D,
                0x49,
                0x44,
                0x41,
                0x54,
                0x78,
                0x9C,
                0x63,
                0x00,
                0x01,
                0x00,
                0x00,
                0x05,
                0x00,
                0x01,
                0x0D,
                0x0A,
                0x2D,
                0xB4,
                0x00,
                0x00,
                0x00,
                0x00,
                0x49,
                0x45,
                0x4E,
                0x44,
                0xAE,
                0x42,
                0x60,
                0x82,
            };

            fs::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            ASSERT_TRUE(out.is_open()) << "Failed to open " << path;
            out.write(reinterpret_cast<const char*>(PNG_1X1.data()),
                      static_cast<std::streamsize>(PNG_1X1.size()));
            out.close();
            ASSERT_TRUE(out.good()) << "Failed to write " << path;
        }

        void write_minimal_colmap_text_dataset(const fs::path& dataset_dir,
                                               const std::vector<std::string>& image_names) {
            write_text_file(dataset_dir / "cameras.txt",
                            "1 PINHOLE 1 1 1 1 0.5 0.5\n");

            std::ostringstream images;
            for (size_t i = 0; i < image_names.size(); ++i) {
                images << (i + 1) << " 1 0 0 0 0 0 0 1 " << image_names[i] << "\n";
            }
            write_text_file(dataset_dir / "images.txt", images.str());
        }

        void write_minimal_colmap_text_dataset(const fs::path& dataset_dir,
                                               const std::string& image_name) {
            write_minimal_colmap_text_dataset(dataset_dir, std::vector<std::string>{image_name});
        }

        void write_ascii_double_ply(const fs::path& path, const size_t vertex_count) {
            fs::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            ASSERT_TRUE(out.is_open()) << "Failed to open " << path;
            out << "ply\n";
            out << "format ascii 1.0\n";
            out << "element vertex " << vertex_count << "\n";
            out << "property double x\n";
            out << "property double y\n";
            out << "property double z\n";
            out << "end_header\n";
            for (size_t i = 0; i < vertex_count; ++i) {
                out << static_cast<double>(i) << ' '
                    << static_cast<double>(i) * 0.5 << ' '
                    << static_cast<double>(i) * -0.25 << '\n';
            }
            out.close();
            ASSERT_TRUE(out.good()) << "Failed to write " << path;
        }

        void write_nerf_sidecars(const fs::path& dataset, const std::string& image_folder,
                                 const std::string& sidecar_prefix, bool unique_names = false) {
            nlohmann::json frames = nlohmann::json::array();
            for (const auto* group : {"setA", "setB"}) {
                const std::string name = unique_names ? std::string(group) + ".png" : "shared.png";
                const auto image = fs::path(image_folder) / group / name;
                write_png(dataset / image);
                frames.push_back({{"file_path", image.generic_string()},
                                  {"transform_matrix", {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}}});
                for (const bool depth : {true, false}) {
                    const auto path = dataset / (depth ? "depth" : "normal") / sidecar_prefix / group / name;
                    fs::create_directories(path.parent_path());
                    const uint8_t pixels[] = {128, 128, 255};
                    ASSERT_TRUE(lfs::core::save_png(path, pixels, 1, 1, depth ? 1 : 3, 8, 6));
                }
            }
            write_text_file(dataset / "transforms.json",
                            nlohmann::json({{"w", 1}, {"h", 1}, {"fl_x", 1}, {"fl_y", 1}, {"cx", 0.5}, {"cy", 0.5}, {"frames", frames}}).dump());
        }

        fs::path temp_dir_;
    };

    bool has_cuda_device() {
        int device_count = 0;
        return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
    }

    void install_camera_image_loader() {
        static const bool installed = [] {
            lfs::io::CacheLoader::getInstance(false);
            lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
                return lfs::io::CacheLoader::getInstance().load_cached_image(
                    p.path,
                    {.resize_factor = p.resize_factor,
                     .max_width = p.max_width,
                     .cuda_stream = p.stream,
                     .output_uint8 = p.output_uint8,
                     .skip_blob_cache = p.skip_blob_cache,
                     .mask_grayscale = p.mask_grayscale});
            });
            return true;
        }();
        (void)installed;
    }

    struct BicyclePixels {
        int width = 0;
        int height = 0;
        std::vector<unsigned char> rgb;
    };

    BicyclePixels read_bicycle_pixels() {
        const fs::path source = fs::path(PROJECT_ROOT_PATH) / "data/bicycle/images_4/_DSC8679.JPG";
        auto [data, width, height, channels] = lfs::core::load_image(source);
        if (!data || width <= 0 || height <= 0 || channels != 3)
            throw std::runtime_error("Failed to read bicycle source image");
        BicyclePixels pixels{width, height,
                             std::vector<unsigned char>(data, data + static_cast<size_t>(width) * height * 3)};
        lfs::core::free_image(data);
        return pixels;
    }

    void write_derived_image(const fs::path& path,
                             const BicyclePixels& source,
                             const int width,
                             const int height) {
        fs::create_directories(path.parent_path());
        std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 3);
        for (int y = 0; y < height; ++y) {
            const int source_y = std::min(source.height - 1, y * source.height / height);
            for (int x = 0; x < width; ++x) {
                const int source_x = std::min(source.width - 1, x * source.width / width);
                const size_t dst = (static_cast<size_t>(y) * width + x) * 3;
                const size_t src = (static_cast<size_t>(source_y) * source.width + source_x) * 3;
                pixels[dst + 0] = source.rgb[src + 0];
                pixels[dst + 1] = source.rgb[src + 1];
                pixels[dst + 2] = source.rgb[src + 2];
            }
        }
        if (!lfs::core::save_png(path, pixels.data(), width, height, 3, 8, 6))
            throw std::runtime_error("Failed to write derived image");
    }

    void write_derived_depth(const fs::path& path,
                             const BicyclePixels& source,
                             const int width,
                             const int height) {
        fs::create_directories(path.parent_path());
        std::vector<uint16_t> depth(static_cast<size_t>(width) * height);
        for (int y = 0; y < height; ++y) {
            const int source_y = std::min(source.height - 1, y * source.height / height);
            for (int x = 0; x < width; ++x) {
                const int source_x = std::min(source.width - 1, x * source.width / width);
                const size_t src = (static_cast<size_t>(source_y) * source.width + source_x) * 3;
                const uint32_t luma = static_cast<uint32_t>(source.rgb[src + 0]) * 77u +
                                      static_cast<uint32_t>(source.rgb[src + 1]) * 150u +
                                      static_cast<uint32_t>(source.rgb[src + 2]) * 29u;
                depth[static_cast<size_t>(y) * width + x] = static_cast<uint16_t>((luma >> 8u) * 257u);
            }
        }
        if (!lfs::core::save_png(path, depth.data(), width, height, 1, 16, 6))
            throw std::runtime_error("Failed to write derived depth");
    }

} // namespace

TEST_F(ColmapImageLayoutTest, ResolvesNestedImagesByBasename) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path nested_image =
        dataset_dir / "images" / "Photogrammetry Sekal pipes" / "frame_0001.png";
    const fs::path nested_mask =
        dataset_dir / "masks" / "Photogrammetry Sekal pipes" / "frame_0001.png";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(nested_image);
    write_png(nested_mask);

    auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_masks = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);

    ASSERT_EQ(cameras.size(), 1u);
    EXPECT_EQ(cameras[0]->image_name(), "frame_0001.png");
    EXPECT_TRUE(fs::equivalent(cameras[0]->image_path(), nested_image));
    EXPECT_TRUE(fs::equivalent(cameras[0]->mask_path(), nested_mask));
}

TEST_F(ColmapImageLayoutTest, AssociatesMaskPathWhenMaskLoadingDisabled) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path image_path = dataset_dir / "images" / "frame_0001.png";
    const fs::path mask_path = dataset_dir / "masks" / "frame_0001.png";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(image_path);
    write_png(mask_path);

    auto result = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {});
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);

    ASSERT_EQ(cameras.size(), 1u);
    EXPECT_TRUE(cameras[0]->has_mask());
    EXPECT_TRUE(fs::equivalent(cameras[0]->mask_path(), mask_path));
}

TEST_F(ColmapImageLayoutTest, LoadsDatasetWithPartialMaskCoverage) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path image_1 = dataset_dir / "images" / "frame_0001.png";
    const fs::path image_2 = dataset_dir / "images" / "frame_0002.png";
    const fs::path mask_1 = dataset_dir / "masks" / "frame_0001.png";

    write_minimal_colmap_text_dataset(
        dataset_dir,
        std::vector<std::string>{"frame_0001.png", "frame_0002.png"});
    write_png(image_1);
    write_png(image_2);
    write_png(mask_1);

    auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_masks = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);

    ASSERT_EQ(cameras.size(), 2u);
    EXPECT_TRUE(cameras[0]->has_mask());
    EXPECT_TRUE(fs::equivalent(cameras[0]->mask_path(), mask_1));
    EXPECT_FALSE(cameras[1]->has_mask());
    EXPECT_TRUE(cameras[1]->mask_path().empty());
}

TEST_F(ColmapImageLayoutTest, AcceptsZeroBasedColmapIds) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_text_file(dataset_dir / "cameras.txt",
                    "0 PINHOLE 1 1 1 1 0.5 0.5\n");
    write_text_file(dataset_dir / "images.txt",
                    "0 1 0 0 0 0 0 0 0 frame_0.png\n");
    write_png(dataset_dir / "images" / "frame_0.png");

    auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);

    ASSERT_EQ(cameras.size(), 1u);
    EXPECT_EQ(cameras[0]->image_name(), "frame_0.png");
}

TEST_F(ColmapImageLayoutTest, AcceptsZeroBasedPoint3DIds) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "dataset";
    write_text_file(dataset_dir / "points3D.txt",
                    "0 0 0 0 255 0 0 0.1 0 0\n");

    const auto result = lfs::io::read_colmap_point_cloud_text_with_stats(
        dataset_dir,
        lfs::io::LoadOptions{});

    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->value.point_cloud.size(), 1u);
    EXPECT_EQ(result->value.total_points, 1u);
}

TEST_F(ColmapImageLayoutTest, FiltersTextPointCloudByMinimumTrackLength) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP point cloud load";
    }

    const fs::path dataset_dir = temp_dir_ / "dataset";
    write_text_file(dataset_dir / "points3D.txt",
                    "1 0 0 0 255 0 0 0.1 1 0\n"
                    "2 1 0 0 0 255 0 0.2 1 0 2 0 3 0\n"
                    "3 2 0 0 0 0 255 0.3 1 0 2 0\n");

    const auto result = lfs::io::read_colmap_point_cloud_text_with_stats(
        dataset_dir,
        lfs::io::LoadOptions{.min_track_length = 3});

    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(result->value.track_filter_applied);
    EXPECT_EQ(result->value.total_points, 3u);
    EXPECT_EQ(result->value.points_after_filtering, 1u);
    EXPECT_EQ(result->value.point_cloud.size(), 1u);
}

TEST_F(ColmapImageLayoutTest, SkipsMinTrackLengthFilterForTracklessExportsWhilePreservingSfMGuard) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP point cloud load";
    }

    auto write_points3d_bin = [&](const fs::path& path, const std::vector<uint64_t>& track_lengths) {
        fs::create_directories(path.parent_path());
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        const uint64_t count = track_lengths.size();
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (size_t i = 0; i < track_lengths.size(); ++i) {
            const uint64_t pid = static_cast<uint64_t>(i + 1);
            const double xyz[3] = {static_cast<double>(i), 0.5, 1.0};
            const uint8_t rgb[3] = {100, 150, 200};
            const double err = 0.0;
            const uint64_t tlen = track_lengths[i];
            out.write(reinterpret_cast<const char*>(&pid), sizeof(pid));
            out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            out.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
            out.write(reinterpret_cast<const char*>(&err), sizeof(err));
            out.write(reinterpret_cast<const char*>(&tlen), sizeof(tlen));
            for (uint64_t t = 0; t < tlen; ++t) {
                const uint32_t img_id = static_cast<uint32_t>(t + 1);
                const uint32_t pt2d_idx = static_cast<uint32_t>(i);
                out.write(reinterpret_cast<const char*>(&img_id), sizeof(img_id));
                out.write(reinterpret_cast<const char*>(&pt2d_idx), sizeof(pt2d_idx));
            }
        }
        out.close();
        ASSERT_TRUE(out.good());
    };

    // 1. Trackless text points3D.txt (SLAM/LiDAR export): keep all points even when min_track_length > 0.
    const fs::path trackless_txt_dir = temp_dir_ / "trackless_txt";
    write_text_file(trackless_txt_dir / "points3D.txt",
                    "1 0 0 0 255 0 0 0.0\n"
                    "2 1 0 0 0 255 0 0.0\n"
                    "3 2 0 0 0 0 255 0.0\n");
    const auto txt_trackless = lfs::io::read_colmap_point_cloud_text_with_stats(
        trackless_txt_dir, lfs::io::LoadOptions{.min_track_length = 3});
    ASSERT_TRUE(txt_trackless.has_value()) << txt_trackless.error().format();
    EXPECT_FALSE(txt_trackless->value.track_filter_applied);
    EXPECT_EQ(txt_trackless->value.total_points, 3u);
    EXPECT_EQ(txt_trackless->value.points_after_filtering, 3u);
    EXPECT_EQ(txt_trackless->value.point_cloud.size(), 3u);

    // 2. Trackless binary points3D.bin: keep all points even when min_track_length > 0.
    const fs::path trackless_bin_dir = temp_dir_ / "trackless_bin";
    write_points3d_bin(trackless_bin_dir / "points3D.bin", {0, 0, 0});
    const auto bin_trackless = lfs::io::read_colmap_point_cloud_with_stats(
        trackless_bin_dir, lfs::io::LoadOptions{.min_track_length = 3});
    ASSERT_TRUE(bin_trackless.has_value()) << bin_trackless.error().format();
    EXPECT_FALSE(bin_trackless->value.track_filter_applied);
    EXPECT_EQ(bin_trackless->value.total_points, 3u);
    EXPECT_EQ(bin_trackless->value.points_after_filtering, 3u);
    EXPECT_EQ(bin_trackless->value.point_cloud.size(), 3u);

    // 3. Track-bearing SfM text and binary datasets: filter strictly even when all points fall below threshold.
    const fs::path sfm_txt_dir = temp_dir_ / "sfm_txt_high_min";
    write_text_file(sfm_txt_dir / "points3D.txt",
                    "1 0 0 0 255 0 0 0.1 1 0 2 0\n"
                    "2 1 0 0 0 255 0 0.2 1 1 2 1\n");
    const auto txt_sfm = lfs::io::read_colmap_point_cloud_text_with_stats(
        sfm_txt_dir, lfs::io::LoadOptions{.min_track_length = 5});
    ASSERT_TRUE(txt_sfm.has_value()) << txt_sfm.error().format();
    EXPECT_TRUE(txt_sfm->value.track_filter_applied);
    EXPECT_EQ(txt_sfm->value.total_points, 2u);
    EXPECT_EQ(txt_sfm->value.points_after_filtering, 0u);
    EXPECT_EQ(txt_sfm->value.point_cloud.size(), 0u);

    const fs::path sfm_bin_dir = temp_dir_ / "sfm_bin_high_min";
    write_points3d_bin(sfm_bin_dir / "points3D.bin", {2, 2, 1});
    const auto bin_sfm = lfs::io::read_colmap_point_cloud_with_stats(
        sfm_bin_dir, lfs::io::LoadOptions{.min_track_length = 5});
    ASSERT_TRUE(bin_sfm.has_value()) << bin_sfm.error().format();
    EXPECT_TRUE(bin_sfm->value.track_filter_applied);
    EXPECT_EQ(bin_sfm->value.total_points, 3u);
    EXPECT_EQ(bin_sfm->value.points_after_filtering, 0u);
    EXPECT_EQ(bin_sfm->value.point_cloud.size(), 0u);
}

TEST_F(ColmapImageLayoutTest, ColmapLoaderPreservesTracklessPointsAndPlyNormalsUnderMinTrackLength) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP point cloud load";
    }

    const fs::path dataset = temp_dir_ / "slam_colmap_export";
    write_text_file(dataset / "sparse" / "0" / "cameras.txt", "1 PINHOLE 1 1 100 100 0.5 0.5\n");
    write_text_file(dataset / "sparse" / "0" / "images.txt", "1 1 0 0 0 0 0 0 1 a.png\n\n");
    write_png(dataset / "images" / "a.png");

    // Trackless binary points3D.bin (all track_length == 0).
    {
        std::ofstream out(dataset / "sparse" / "0" / "points3D.bin", std::ios::binary);
        ASSERT_TRUE(out.is_open());
        const uint64_t count = 3;
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t pid = i + 1;
            const double xyz[3] = {static_cast<double>(i), 1.0, 2.0};
            const uint8_t rgb[3] = {10, 20, 30};
            const double err = 0.0;
            const uint64_t tlen = 0;
            out.write(reinterpret_cast<const char*>(&pid), sizeof(pid));
            out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            out.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
            out.write(reinterpret_cast<const char*>(&err), sizeof(err));
            out.write(reinterpret_cast<const char*>(&tlen), sizeof(tlen));
        }
        out.close();
        ASSERT_TRUE(out.good());
    }

    // Companion points3D.ply carrying surface normals (like LiDAR SLAM exports).
    write_text_file(dataset / "sparse" / "0" / "points3D.ply",
                    "ply\n"
                    "format ascii 1.0\n"
                    "element vertex 3\n"
                    "property float x\n"
                    "property float y\n"
                    "property float z\n"
                    "property float nx\n"
                    "property float ny\n"
                    "property float nz\n"
                    "property uchar red\n"
                    "property uchar green\n"
                    "property uchar blue\n"
                    "end_header\n"
                    "0 1 2 0 0 1 10 20 30\n"
                    "1 1 2 0 0 1 10 20 30\n"
                    "2 1 2 0 0 1 10 20 30\n");

    lfs::io::ColmapLoader loader;
    const lfs::io::LoadOptions opts{
        .min_track_length = 3,
        .allow_random_seed = true,
    };

    // With companion points3D.ply: skips track filter, reloads points3D.ply with normals, no random fallback.
    {
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 3u);
        EXPECT_TRUE(scene.point_cloud->normals.is_valid());
        EXPECT_TRUE(std::ranges::any_of(loaded->warnings, [](const std::string& w) {
            return w.find("min track length filter skipped") != std::string::npos;
        }));
        EXPECT_FALSE(std::ranges::any_of(loaded->warnings, [](const std::string& w) {
            return w.find("random initialization") != std::string::npos;
        }));
    }

    // Without points3D.ply (only trackless points3D.bin): keeps all 3 points, no random fallback.
    fs::remove(dataset / "sparse" / "0" / "points3D.ply");
    {
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 3u);
        EXPECT_TRUE(std::ranges::any_of(loaded->warnings, [](const std::string& w) {
            return w.find("min track length filter skipped") != std::string::npos;
        }));
        EXPECT_FALSE(std::ranges::any_of(loaded->warnings, [](const std::string& w) {
            return w.find("random initialization") != std::string::npos;
        }));
    }
}

TEST_F(ColmapImageLayoutTest, ColmapLoaderMergesSiblingSurfaceSeedsPlyWithMixedNormals) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP point cloud load";
    }

    const fs::path dataset = temp_dir_ / "lsfm_surface_seeds_merge";
    write_text_file(dataset / "sparse" / "0" / "cameras.txt", "1 PINHOLE 1 1 100 100 0.5 0.5\n");
    write_text_file(dataset / "sparse" / "0" / "images.txt", "1 1 0 0 0 0 0 0 1 a.png\n\n");
    write_png(dataset / "images" / "a.png");
    write_text_file(dataset / "sparse" / "0" / "points3D.txt",
                    "1 0.0 0.0 1.0 10 20 30 0.1 1 0\n"
                    "2 1.0 0.0 1.0 40 50 60 0.2 1 0\n");
    write_text_file(dataset / "sparse" / "0" / "surface_seeds.ply",
                    "ply\n"
                    "format ascii 1.0\n"
                    "element vertex 2\n"
                    "property float x\n"
                    "property float y\n"
                    "property float z\n"
                    "property float nx\n"
                    "property float ny\n"
                    "property float nz\n"
                    "property uchar red\n"
                    "property uchar green\n"
                    "property uchar blue\n"
                    "end_header\n"
                    "0.5 0.0 1.0 0.0 1.0 0.0 100 110 120\n"
                    "1.5 0.0 1.0 1.0 0.0 0.0 130 140 150\n");

    lfs::io::ColmapLoader loader;
    {
        const lfs::io::LoadOptions opts{.centralize = lfs::io::CentralizeDataset::Off};
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        ASSERT_EQ(scene.point_cloud->size(), 4u);
        ASSERT_TRUE(scene.point_cloud->normals.is_valid());
        const auto n_cpu = scene.point_cloud->normals.cpu().contiguous();
        const float* np = n_cpu.ptr<float>();
        // Sparse points [0..1] keep zero normals; surface seeds [2..3] keep unit normals.
        for (size_t k = 0; k < 6; ++k) {
            EXPECT_FLOAT_EQ(np[k], 0.0f);
        }
        EXPECT_FLOAT_EQ(np[6], 0.0f);
        EXPECT_FLOAT_EQ(np[7], 1.0f);
        EXPECT_FLOAT_EQ(np[8], 0.0f);
        EXPECT_FLOAT_EQ(np[9], 1.0f);
        EXPECT_FLOAT_EQ(np[10], 0.0f);
        EXPECT_FLOAT_EQ(np[11], 0.0f);
    }

    // Track filter explicitly requests filtered sparse tracks only; surface_seeds.ply is not merged.
    {
        const lfs::io::LoadOptions opts{
            .min_track_length = 1,
            .centralize = lfs::io::CentralizeDataset::Off,
        };
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 2u);
    }

    // Explicit custom points3D.ply takes precedence without merging sibling surface_seeds.ply.
    write_text_file(dataset / "sparse" / "0" / "points3D.ply",
                    "ply\n"
                    "format ascii 1.0\n"
                    "element vertex 1\n"
                    "property float x\n"
                    "property float y\n"
                    "property float z\n"
                    "property uchar red\n"
                    "property uchar green\n"
                    "property uchar blue\n"
                    "end_header\n"
                    "2.0 3.0 4.0 200 210 220\n");
    {
        const lfs::io::LoadOptions opts{.centralize = lfs::io::CentralizeDataset::Off};
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 1u);
    }
}

namespace {

    std::string test_sha256_hex(const std::string& data) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u,
            0x71374491u,
            0xb5c0fbcfu,
            0xe9b5dba5u,
            0x3956c25bu,
            0x59f111f1u,
            0x923f82a4u,
            0xab1c5ed5u,
            0xd807aa98u,
            0x12835b01u,
            0x243185beu,
            0x550c7dc3u,
            0x72be5d74u,
            0x80deb1feu,
            0x9bdc06a7u,
            0xc19bf174u,
            0xe49b69c1u,
            0xefbe4786u,
            0x0fc19dc6u,
            0x240ca1ccu,
            0x2de92c6fu,
            0x4a7484aau,
            0x5cb0a9dcu,
            0x76f988dau,
            0x983e5152u,
            0xa831c66du,
            0xb00327c8u,
            0xbf597fc7u,
            0xc6e00bf3u,
            0xd5a79147u,
            0x06ca6351u,
            0x14292967u,
            0x27b70a85u,
            0x2e1b2138u,
            0x4d2c6dfcu,
            0x53380d13u,
            0x650a7354u,
            0x766a0abbu,
            0x81c2c92eu,
            0x92722c85u,
            0xa2bfe8a1u,
            0xa81a664bu,
            0xc24b8b70u,
            0xc76c51a3u,
            0xd192e819u,
            0xd6990624u,
            0xf40e3585u,
            0x106aa070u,
            0x19a4c116u,
            0x1e376c08u,
            0x2748774cu,
            0x34b0bcb5u,
            0x391c0cb3u,
            0x4ed8aa4au,
            0x5b9cca4fu,
            0x682e6ff3u,
            0x748f82eeu,
            0x78a5636fu,
            0x84c87814u,
            0x8cc70208u,
            0x90befffau,
            0xa4506cebu,
            0xbef9a3f7u,
            0xc67178f2u,
        };
        auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
        uint32_t h[8] = {
            0x6a09e667u,
            0xbb67ae85u,
            0x3c6ef372u,
            0xa54ff53au,
            0x510e527fu,
            0x9b05688cu,
            0x1f83d9abu,
            0x5be0cd19u,
        };
        std::vector<uint8_t> msg(data.begin(), data.end());
        const uint64_t bit_len = static_cast<uint64_t>(msg.size()) * 8ull;
        msg.push_back(0x80u);
        while ((msg.size() % 64u) != 56u)
            msg.push_back(0u);
        for (int shift = 56; shift >= 0; shift -= 8)
            msg.push_back(static_cast<uint8_t>((bit_len >> shift) & 0xffu));
        for (size_t off = 0; off < msg.size(); off += 64u) {
            uint32_t w[64]{};
            for (int i = 0; i < 16; ++i) {
                w[i] = (uint32_t(msg[off + 4 * i]) << 24) | (uint32_t(msg[off + 4 * i + 1]) << 16) |
                       (uint32_t(msg[off + 4 * i + 2]) << 8) | uint32_t(msg[off + 4 * i + 3]);
            }
            for (int i = 16; i < 64; ++i) {
                const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }
            uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
            for (int i = 0; i < 64; ++i) {
                const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                const uint32_t ch = (e & f) ^ ((~e) & g);
                const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
                const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                const uint32_t t2 = S0 + maj;
                hh = g;
                g = f;
                f = e;
                e = d + t1;
                d = c;
                c = b;
                b = a;
                a = t1 + t2;
            }
            h[0] += a;
            h[1] += b;
            h[2] += c;
            h[3] += d;
            h[4] += e;
            h[5] += f;
            h[6] += g;
            h[7] += hh;
        }
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (uint32_t word : h) {
            for (int shift = 28; shift >= 0; shift -= 4)
                out.push_back(kHex[(word >> shift) & 0xfu]);
        }
        return out;
    }

} // namespace

TEST_F(ColmapImageLayoutTest, SurfaceSeedsJsonValidationFailsClosedAndRejectsDuplicates) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP point cloud load";
    }
    ASSERT_EQ(test_sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    const fs::path dataset = temp_dir_ / "lsfm_surface_seeds_validation";
    write_text_file(dataset / "sparse" / "0" / "cameras.txt", "1 PINHOLE 1 1 100 100 0.5 0.5\n");
    write_text_file(dataset / "sparse" / "0" / "images.txt", "1 1 0 0 0 0 0 0 1 a.png\n\n");
    write_png(dataset / "images" / "a.png");
    write_text_file(dataset / "sparse" / "0" / "points3D.txt",
                    "1 0.0 0.0 1.0 10 20 30 0.1 1 0\n"
                    "2 1.0 0.0 1.0 40 50 60 0.2 1 0\n");

    // 1st vertex duplicates sparse point #1 (0,0,1); 2nd vertex is unique with an unnormalized finite normal.
    const std::string seeds_ply =
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 2\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
        "0.0 0.0 1.0 0.0 0.0 1.0 10 20 30\n"
        "2.5 0.0 1.0 0.0 2.0 0.0 130 140 150\n";
    const fs::path seeds_ply_path = dataset / "sparse" / "0" / "surface_seeds.ply";
    const fs::path seeds_json_path = dataset / "sparse" / "0" / "surface_seeds.json";
    write_text_file(seeds_ply_path, seeds_ply);
    const std::string actual_sha = test_sha256_hex(seeds_ply);

    lfs::io::ColmapLoader loader;
    const lfs::io::LoadOptions opts{.centralize = lfs::io::CentralizeDataset::Off};

    // Case 1: Stale 0-accepted JSON paired with non-empty PLY MUST fail closed.
    write_text_file(seeds_json_path, nlohmann::json{
                                         {"schema_version", 2},
                                         {"seed_ply_vertices", 0},
                                         {"stats", {{"seeds_accepted", 0}, {"seeds_fused", 0}}},
                                     }
                                         .dump(2));
    {
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 2u);
        EXPECT_TRUE(std::ranges::any_of(loaded->warnings, [](const std::string& w) {
            return w.find("Rejected surface_seeds.ply") != std::string::npos;
        }));
    }

    // Case 2: SHA-256 mismatch MUST fail closed.
    write_text_file(seeds_json_path, nlohmann::json{
                                         {"schema_version", 2},
                                         {"seed_ply_vertices", 2},
                                         {"seed_ply_sha256", std::string(64, '0')},
                                         {"stats", {{"seeds_accepted", 4}, {"seeds_fused", 2}}},
                                     }
                                         .dump(2));
    {
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 2u);
    }

    // Case 3: Already-merged manifest MUST fail closed.
    write_text_file(seeds_json_path, nlohmann::json{
                                         {"schema_version", 2},
                                         {"seed_ply_vertices", 2},
                                         {"seed_ply_sha256", actual_sha},
                                         {"options", {{"merged", true}}},
                                         {"stats", {{"seeds_accepted", 4}, {"seeds_fused", 2}}},
                                     }
                                         .dump(2));
    {
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->size(), 2u);
    }

    // Case 4: Valid matching provenance merges ONLY the unique seed (duplicate rejected, normal re-normalized).
    write_text_file(seeds_json_path, nlohmann::json{
                                         {"schema_version", 2},
                                         {"seed_ply_vertices", 2},
                                         {"seed_ply_sha256", actual_sha},
                                         {"provenance",
                                          {{"seed_ply_sha256", actual_sha},
                                           {"seed_ply_bytes", seeds_ply.size()},
                                           {"seed_ply_vertices", 2},
                                           {"train_only", true},
                                           {"total_views_count", 1}}},
                                         {"options", {{"merged", false}}},
                                         {"stats", {{"seeds_accepted", 3}, {"seeds_fused", 2}}},
                                     }
                                         .dump(2));
    {
        const auto loaded = loader.load(dataset, opts);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
        const auto& scene = std::get<lfs::io::LoadedScene>(loaded->data);
        ASSERT_NE(scene.point_cloud, nullptr);
        ASSERT_EQ(scene.point_cloud->size(), 3u);
        ASSERT_TRUE(scene.point_cloud->normals.is_valid());
        const auto n_cpu = scene.point_cloud->normals.cpu().contiguous();
        const float* np = n_cpu.ptr<float>();
        // Point [2] is the unique surface seed whose (0,2,0) normal was normalized to (0,1,0).
        EXPECT_NEAR(np[6], 0.0f, 1e-5f);
        EXPECT_NEAR(np[7], 1.0f, 1e-5f);
        EXPECT_NEAR(np[8], 0.0f, 1e-5f);
    }
}

TEST_F(ColmapImageLayoutTest, WriteColmapReconstructionPreservesRefinedIntrinsicsAndTwoAxisRollingShutter) {
    const fs::path dataset = temp_dir_ / "rs_intrinsics_roundtrip";
    const fs::path src_sparse = dataset / "sparse" / "0";
    write_text_file(src_sparse / "cameras.txt",
                    "1 OPENCV 640 480 500 505 320 240 -0.1 0.02 0.001 -0.002\n");
    write_text_file(src_sparse / "images.txt",
                    "1 1 0 0 0 0 0 0 1 a.png\n\n"
                    "2 1 0 0 0 1 0 0 1 b.png\n\n");
    write_text_file(src_sparse / "points3D.txt",
                    "1 0.0 0.0 4.0 10 20 30 0.1\n");

    const nlohmann::json rs_in = {
        {"version", 1},
        {"shutter_type", "ROLLING_TOP_TO_BOTTOM"},
        {"readout_seconds", {0.004, 0.012}},
        {"cameras",
         {{{"camera_id", 1},
           {"shutter_type", "ROLLING_TOP_TO_BOTTOM"},
           {"readout_seconds", {0.004, 0.012}},
           {"fraction_frame_step", {0.1, 0.3}},
           {"motion_time_unit", "second"}}}},
        {"views",
         {{{"image_id", 1},
           {"camera_id", 1},
           {"name", "a.png"},
           {"shutter_type", "ROLLING_TOP_TO_BOTTOM"},
           {"readout_seconds", {0.004, 0.012}},
           {"omega_camera", {0.0, 0.4, 0.0}},
           {"velocity_camera", {1.2, 0.0, 0.0}},
           {"pose_start", {{"qvec", {1.0, 0.0, 0.0, 0.0}}, {"tvec", {-0.02, 0.0, 0.0}}}},
           {"pose_end", {{"qvec", {1.0, 0.0, 0.0, 0.0}}, {"tvec", {0.02, 0.0, 0.0}}}}},
          {{"image_id", 2},
           {"camera_id", 1},
           {"name", "b.png"},
           {"shutter_type", "ROLLING_TOP_TO_BOTTOM"},
           {"readout_seconds", {0.004, 0.012}},
           {"omega_camera", {0.0, 0.2, 0.0}},
           {"velocity_camera", {0.6, 0.0, 0.0}},
           {"pose_start", {{"qvec", {1.0, 0.0, 0.0, 0.0}}, {"tvec", {0.98, 0.0, 0.0}}}},
           {"pose_end", {{"qvec", {1.0, 0.0, 0.0, 0.0}}, {"tvec", {1.02, 0.0, 0.0}}}}}}},
    };
    write_text_file(src_sparse / "rolling-shutter.json", rs_in.dump(2));

    const auto loaded = lfs::io::read_colmap_cameras_only(src_sparse);
    ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
    const auto& cams = std::get<0>(*loaded);
    ASSERT_EQ(cams.size(), 2u);
    const float expected_readout = std::hypot(0.004f, 0.012f);
    for (const auto& cam : cams) {
        ASSERT_TRUE(cam->has_rolling_shutter());
        EXPECT_NEAR(cam->rolling_shutter().readout_seconds, expected_readout, 1e-6f);
    }

    // Refine intrinsics differently on camera 0 vs camera 1 (forcing camera_id split) and apply rigid+scale transform.
    auto rad0 = lfs::core::Tensor::from_vector({-0.12f, 0.03f}, {2}, lfs::core::Device::CPU);
    auto tan0 = lfs::core::Tensor::from_vector({0.002f, -0.003f}, {2}, lfs::core::Device::CPU);
    cams[0]->set_physical_intrinsics(525.0f, 530.0f, 318.5f, 241.5f, rad0, tan0);

    auto rad1 = lfs::core::Tensor::from_vector({-0.08f, 0.01f}, {2}, lfs::core::Device::CPU);
    auto tan1 = lfs::core::Tensor::from_vector({-0.001f, 0.001f}, {2}, lfs::core::Device::CPU);
    cams[1]->set_physical_intrinsics(540.0f, 545.0f, 322.0f, 238.0f, rad1, tan1);

    const glm::mat4 world_tf = glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(2.0f, 0.0f, 0.0f)),
                                          glm::vec3(2.0f));
    std::vector<lfs::io::ColmapCameraWriteData> write_cams;
    for (const auto& cam : cams) {
        write_cams.push_back({.camera = cam, .data_world_transform = world_tf});
    }

    const fs::path out_sparse = temp_dir_ / "rs_intrinsics_out" / "sparse" / "0";
    const auto write_res = lfs::io::write_colmap_reconstruction(dataset, out_sparse, write_cams, nullptr);
    ASSERT_TRUE(write_res.has_value()) << write_res.error().format();

    // Verify native two-axis readout_seconds vector and fraction_frame_step survived into rolling-shutter.json.
    const fs::path out_rs_path = out_sparse / "rolling-shutter.json";
    ASSERT_TRUE(fs::exists(out_rs_path));
    std::ifstream rs_file(out_rs_path);
    ASSERT_TRUE(rs_file.is_open());
    const nlohmann::json rs_out = nlohmann::json::parse(rs_file);
    ASSERT_TRUE(rs_out.contains("readout_seconds") && rs_out["readout_seconds"].is_array());
    ASSERT_EQ(rs_out["readout_seconds"].size(), 2u);
    EXPECT_NEAR(rs_out["readout_seconds"][0].get<double>(), 0.004, 1e-6);
    EXPECT_NEAR(rs_out["readout_seconds"][1].get<double>(), 0.012, 1e-6);
    ASSERT_TRUE(rs_out.contains("cameras") && rs_out["cameras"].is_array());
    EXPECT_EQ(rs_out["cameras"].size(), 2u);
    for (const auto& cj : rs_out["cameras"]) {
        ASSERT_TRUE(cj.contains("readout_seconds") && cj["readout_seconds"].is_array());
        EXPECT_NEAR(cj["readout_seconds"][0].get<double>(), 0.004, 1e-6);
        EXPECT_NEAR(cj["readout_seconds"][1].get<double>(), 0.012, 1e-6);
        ASSERT_TRUE(cj.contains("fraction_frame_step") && cj["fraction_frame_step"].is_array());
        EXPECT_NEAR(cj["fraction_frame_step"][0].get<double>(), 0.1, 1e-6);
        EXPECT_NEAR(cj["fraction_frame_step"][1].get<double>(), 0.3, 1e-6);
    }

    // Reload exported sparse reconstruction and verify refined intrinsics AND scaled RS endpoints survived.
    const auto reloaded = lfs::io::read_colmap_cameras_only(out_sparse);
    ASSERT_TRUE(reloaded.has_value()) << reloaded.error().format();
    const auto& rcams = std::get<0>(*reloaded);
    ASSERT_EQ(rcams.size(), 2u);
    for (const auto& rc : rcams) {
        ASSERT_TRUE(rc->has_rolling_shutter());
        EXPECT_NEAR(rc->rolling_shutter().readout_seconds, expected_readout, 1e-6f);
        // Under uniform scale 2.0, relative endpoint translation [-0.02, +0.02] scales to [-0.04, +0.04].
        EXPECT_NEAR(rc->rolling_shutter().start_rel[3], -0.04f, 1e-4f);
        EXPECT_NEAR(rc->rolling_shutter().end_rel[3], 0.04f, 1e-4f);
        if (rc->image_name() == "a.png") {
            EXPECT_NEAR(rc->focal_x(), 525.0f, 1e-3f);
            EXPECT_NEAR(rc->focal_y(), 530.0f, 1e-3f);
            EXPECT_NEAR(rc->center_x(), 318.5f, 1e-3f);
            EXPECT_NEAR(rc->center_y(), 241.5f, 1e-3f);
        } else {
            EXPECT_EQ(rc->image_name(), "b.png");
            EXPECT_NEAR(rc->focal_x(), 540.0f, 1e-3f);
            EXPECT_NEAR(rc->focal_y(), 545.0f, 1e-3f);
            EXPECT_NEAR(rc->center_x(), 322.0f, 1e-3f);
            EXPECT_NEAR(rc->center_y(), 238.0f, 1e-3f);
        }
    }
}

// Catches a wrong parallax limit or ray centre, resolved points that move, a far point clamped off its ray, depths
// along the baseline (no resolvable parallax) treated as resolvable, and viewer imports without camera views that
// clamp. Two cameras 1 apart with a 100 px focal resolve 0.25 px of parallax straight ahead out to 400.
TEST_F(ColmapImageLayoutTest, PullsUnresolvedPointDepthsToTheirTracksParallaxLimit) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP point cloud load";
    }

    const fs::path dataset_dir = temp_dir_ / "far_points";
    write_text_file(dataset_dir / "cameras.txt", "1 PINHOLE 100 100 100 100 50 50\n");
    write_text_file(dataset_dir / "images.txt",
                    "1 1 0 0 0 0 0 0 1 a.png\n\n"
                    "2 1 0 0 0 -1 0 0 1 b.png\n\n");
    write_png(dataset_dir / "images" / "a.png");
    write_png(dataset_dir / "images" / "b.png");
    write_text_file(dataset_dir / "points3D.txt",
                    "1 0.5 0 10 255 0 0 0.1 1 0 2 0\n"
                    "2 0.5 0 4000 0 255 0 0.1 1 1 2 1\n"
                    "3 1000 0 0 0 0 255 0.1 1 2 2 2\n");

    lfs::io::ColmapPointCloudRecords records;
    const auto cameras = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {}, &records);
    ASSERT_TRUE(cameras.has_value()) << cameras.error().format();
    const auto clamped = lfs::io::read_colmap_point_cloud_text(dataset_dir, {}, &records);
    ASSERT_TRUE(clamped.has_value()) << clamped.error().format();
    const auto unclamped = lfs::io::read_colmap_point_cloud_text(dataset_dir);
    ASSERT_TRUE(unclamped.has_value()) << unclamped.error().format();

    const auto positions = clamped->value.means.cpu();
    const auto original = unclamped->value.means.cpu();
    ASSERT_EQ(positions.shape()[0], 3u);
    const float* p = positions.ptr<float>();
    const float* o = original.ptr<float>();
    const float expected[9] = {0.5f, 0.0f, 10.0f, 0.5f, 0.0f, 400.0f, 1000.0f, 0.0f, 0.0f};
    for (int i = 0; i < 9; ++i) {
        EXPECT_NEAR(p[i], expected[i], 1e-3f) << "coordinate " << i;
    }
    EXPECT_FLOAT_EQ(o[5], 4000.0f);
}

TEST_F(ColmapImageLayoutTest, ResolvesDepthMapsByImageName) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path image_path = dataset_dir / "images" / "frame_0000.png";
    const fs::path depth_path = dataset_dir / "depth" / "frame_0000.png";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0000.png");
    write_png(image_path);
    fs::create_directories(depth_path.parent_path());
    const uint16_t depth_value = 32768;
    ASSERT_TRUE(lfs::core::save_png(depth_path, &depth_value, 1, 1, 1, 16, 6));

    auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_depths = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);

    ASSERT_EQ(cameras.size(), 1u);
    EXPECT_TRUE(cameras[0]->has_depth());
    EXPECT_TRUE(fs::equivalent(cameras[0]->depth_path(), depth_path));
}

TEST_F(ColmapImageLayoutTest, BrokenDepthIsIgnoredUnlessDepthLoadingIsEnabled) {
    const fs::path dataset_dir = temp_dir_ / "broken_depth_dataset";
    write_minimal_colmap_text_dataset(dataset_dir, "frame_0000.png");
    write_png(dataset_dir / "images" / "frame_0000.png");
    write_text_file(dataset_dir / "depth" / "frame_0000.png", "not an image");

    const auto without_depth =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_TRUE(without_depth.has_value()) << without_depth.error().format();
    ASSERT_EQ(std::get<0>(without_depth->value).size(), 1u);
    EXPECT_TRUE(std::get<0>(without_depth->value)[0]->has_depth()); // associated, unvalidated

    const auto with_depth =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_depths = true});
    ASSERT_FALSE(with_depth.has_value());
    EXPECT_EQ(with_depth.error().code, lfs::io::ErrorCode::CORRUPTED_DATA);

    const auto with_auto_depth = lfs::io::read_colmap_cameras_and_images_text(
        dataset_dir, "images", {.load_depths = true, .depth_auto_generate = true});
    ASSERT_TRUE(with_auto_depth.has_value()) << with_auto_depth.error().format();
    ASSERT_EQ(std::get<0>(with_auto_depth->value).size(), 1u);
    EXPECT_FALSE(std::get<0>(with_auto_depth->value)[0]->has_depth());
}

TEST_F(ColmapImageLayoutTest, CorruptNormalFailsWithoutAutoGenerateAndClearsWithAutoGenerate) {
    const fs::path dataset_dir = temp_dir_ / "broken_normal_dataset";
    write_minimal_colmap_text_dataset(dataset_dir, "frame_0000.png");
    write_png(dataset_dir / "images" / "frame_0000.png");
    const fs::path normal_path = dataset_dir / "normals" / "frame_0000.png";
    fs::create_directories(normal_path.parent_path());
    std::array<uint16_t, 8 * 8 * 3> pixels{};
    pixels.fill(32768);
    ASSERT_TRUE(lfs::core::save_png(normal_path, pixels.data(), 8, 8, 3, 16, 1));
    const auto full_size = fs::file_size(normal_path);
    ASSERT_GT(full_size, 40u);
    fs::resize_file(normal_path, full_size / 2);

    const auto without_auto =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_normals = true});
    ASSERT_FALSE(without_auto.has_value());
    EXPECT_EQ(without_auto.error().code, lfs::io::ErrorCode::CORRUPTED_DATA);

    const auto with_auto = lfs::io::read_colmap_cameras_and_images_text(
        dataset_dir, "images", {.load_normals = true, .normal_auto_generate = true});
    ASSERT_TRUE(with_auto.has_value()) << with_auto.error().format();
    ASSERT_EQ(std::get<0>(with_auto->value).size(), 1u);
    EXPECT_FALSE(std::get<0>(with_auto->value)[0]->has_normal());
}

TEST_F(ColmapImageLayoutTest, AmbiguousMaskOnlyFailsWhenMaskLoadingEnabled) {
    const fs::path dataset_dir = temp_dir_ / "ambiguous_mask_dataset";
    const fs::path image_path = dataset_dir / "images" / "frame_0001.png";
    const fs::path mask_a = dataset_dir / "masks" / "Frame_0001.png";
    const fs::path mask_b = dataset_dir / "masks" / "FRAME_0001.PNG";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(image_path);
    write_png(mask_a);
    write_png(mask_b);
    if (fs::equivalent(mask_a, mask_b)) {
        GTEST_SKIP() << "case-insensitive filesystem";
    }

    const auto without_masks =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_TRUE(without_masks.has_value()) << without_masks.error().format();
    ASSERT_EQ(std::get<0>(without_masks->value).size(), 1u);
    EXPECT_TRUE(std::get<0>(without_masks->value)[0]->mask_path().empty());

    const auto with_masks =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_masks = true});
    ASSERT_FALSE(with_masks.has_value());
}

TEST_F(ColmapImageLayoutTest, CaseVariantMaskResolvedByExactPathMatch) {
    const fs::path dataset_dir = temp_dir_ / "exact_mask_dataset";
    const fs::path image_path = dataset_dir / "images" / "frame_0001.png";
    const fs::path mask_a = dataset_dir / "masks" / "frame_0001.png";
    const fs::path mask_b = dataset_dir / "masks" / "FRAME_0001.PNG";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(image_path);
    write_png(mask_a);
    write_png(mask_b);
    if (fs::equivalent(mask_a, mask_b)) {
        GTEST_SKIP() << "case-insensitive filesystem";
    }

    const auto with_masks =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_masks = true});
    ASSERT_TRUE(with_masks.has_value()) << with_masks.error().format();
    ASSERT_EQ(std::get<0>(with_masks->value).size(), 1u);
    EXPECT_TRUE(fs::equivalent(std::get<0>(with_masks->value)[0]->mask_path(), mask_a));
}

TEST_F(ColmapImageLayoutTest, AcceptsIntegerRatioDepthForScaledImages) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP camera load";
    }

    const fs::path dataset_dir = temp_dir_ / "scaled_dataset";
    const fs::path image_path = dataset_dir / "images_2" / "frame.png";
    const fs::path depth_path = dataset_dir / "depth" / "frame.png";
    const BicyclePixels source = read_bicycle_pixels();

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE " + std::to_string(source.width) + " " + std::to_string(source.height) +
                        " 1000 1000 618.5 411\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
    write_derived_image(image_path, source, source.width / 2, source.height / 2);
    // The source is 1237x822; use 1236x822 so this is not the original size,
    // but is exactly 2x the requested 618x411 image dimensions.
    write_derived_depth(depth_path, source, source.width - 1, source.height);

    const auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images_2", {.load_depths = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    ASSERT_EQ(std::get<0>(result->value).size(), 1u);
    EXPECT_TRUE(std::get<0>(result->value)[0]->has_depth());
}

TEST_F(ColmapImageLayoutTest, RejectsAspectMismatchedDepthForScaledImages) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP camera load";
    }

    const fs::path dataset_dir = temp_dir_ / "mismatched_scaled_dataset";
    const fs::path image_path = dataset_dir / "images_2" / "frame.png";
    const fs::path depth_path = dataset_dir / "depth" / "frame.png";
    const BicyclePixels source = read_bicycle_pixels();

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE " + std::to_string(source.width) + " " + std::to_string(source.height) +
                        " 1000 1000 618.5 411\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
    write_derived_image(image_path, source, source.width / 2, source.height / 2);
    write_derived_depth(depth_path, source, source.width, source.height / 2);

    const auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images_2", {.load_depths = true});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::DEPTH_SIZE_MISMATCH);
}

TEST_F(ColmapImageLayoutTest, SkipsAspectMismatchedDepthWhenAutoGenerate) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP camera load";
    }

    const fs::path dataset_dir = temp_dir_ / "regen_depth_dataset";
    const fs::path image_path = dataset_dir / "images_2" / "frame.png";
    const fs::path depth_path = dataset_dir / "depth" / "frame.png";
    const BicyclePixels source = read_bicycle_pixels();

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE " + std::to_string(source.width) + " " + std::to_string(source.height) +
                        " 1000 1000 618.5 411\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
    write_derived_image(image_path, source, source.width / 2, source.height / 2);
    write_derived_depth(depth_path, source, source.width, source.height / 2);

    const auto result = lfs::io::read_colmap_cameras_and_images_text(
        dataset_dir, "images_2", {.load_depths = true, .depth_auto_generate = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    ASSERT_EQ(std::get<0>(result->value).size(), 1u);
    EXPECT_FALSE(std::get<0>(result->value)[0]->has_depth());
}

TEST(SidecarDimensionsContract, OriginalSizePassesForSmallerTrainingImage) {
    // Integer rounding in selected image folders stays inside the 1% tolerance.
    EXPECT_TRUE(lfs::io::sidecar_dimensions_match_contract(1237, 822, 154, 102));
    EXPECT_TRUE(lfs::io::sidecar_dimensions_match_contract(400, 200, 50, 25));
    EXPECT_TRUE(lfs::io::sidecar_dimensions_match_contract(100, 50, 50, 25));
    EXPECT_TRUE(lfs::io::sidecar_dimensions_match_contract(154, 102, 1237, 822));
    EXPECT_FALSE(lfs::io::sidecar_dimensions_match_contract(51, 25, 50, 25));
    EXPECT_TRUE(lfs::io::sidecar_dimensions_match_contract(75, 50, 300, 200));
    EXPECT_TRUE(lfs::io::sidecar_dimensions_match_contract(201, 100, 200, 100));
    EXPECT_FALSE(lfs::io::sidecar_dimensions_match_contract(203, 100, 200, 100));
    EXPECT_FALSE(lfs::io::sidecar_dimensions_match_contract(0, 0, 200, 100));
}

TEST_F(ColmapImageLayoutTest, HalfResolutionDepthAndNormalReachTrainingSize) {
    if (!has_cuda_device())
        GTEST_SKIP() << "CUDA device required";
    install_camera_image_loader();
    const auto source = read_bicycle_pixels();
    for (const bool blender : {false, true}) {
        for (const int bits : {8, 16}) {
            const auto dataset = temp_dir_ / (std::to_string(blender) + "_" + std::to_string(bits));
            write_derived_image(dataset / "images/frame.png", source, 154, 102);
            fs::create_directories(dataset / "depth");
            fs::create_directories(dataset / "normals");
            std::vector<uint16_t> depth(77 * 51, 49151);
            std::vector<uint16_t> normals(77 * 51 * 3, 32768);
            for (size_t i = 0; i < depth.size(); ++i) {
                if (i % 77 < 25)
                    depth[i] = 0;
                else
                    normals[i * 3 + 2] = 65535;
            }
            ASSERT_TRUE(lfs::core::save_png(dataset / "depth/frame.png", depth.data(), 77, 51, 1, 16, 6));
            if (bits == 16) {
                ASSERT_TRUE(lfs::core::save_png(dataset / "normals/frame.png", normals.data(), 77, 51, 3, 16, 6));
            } else {
                std::vector<uint8_t> normal8(normals.size());
                std::transform(normals.begin(), normals.end(), normal8.begin(), [](uint16_t v) { return v >> 8; });
                ASSERT_TRUE(lfs::core::save_png(dataset / "normals/frame.png", normal8.data(), 77, 51, 3, 8, 6));
            }
            const lfs::io::LoadOptions options{.max_width = 120, .load_depths = true, .load_normals = true};
            std::shared_ptr<lfs::core::Camera> camera;
            if (blender) {
                write_text_file(dataset / "transforms.json", R"({"w":154,"h":102,"fl_x":100,"fl_y":100,"cx":77,"cy":51,"frames":[{"file_path":"images/frame.png","transform_matrix":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]})");
                lfs::io::BlenderLoader loader;
                auto result = loader.load(dataset, options);
                ASSERT_TRUE(result.has_value()) << result.error().format();
                camera = std::get<lfs::io::LoadedScene>(result->data).cameras.at(0);
            } else {
                write_text_file(dataset / "cameras.txt", "1 PINHOLE 154 102 100 100 77 51\n");
                write_text_file(dataset / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
                const auto result = lfs::io::read_colmap_cameras_and_images_text(dataset, "images", options);
                ASSERT_TRUE(result.has_value()) << result.error().format();
                camera = std::get<0>(result->value).at(0);
            }
            const auto check = [](const lfs::core::Tensor& d, const lfs::core::Tensor& n) {
                ASSERT_EQ(d.shape(), lfs::core::TensorShape({79, 120}));
                ASSERT_EQ(n.shape(), lfs::core::TensorShape({3, 79, 120}));
                const auto dv = d.cpu().to_vector();
                const auto nv = n.cpu().to_vector();
                for (size_t i = 0; i < dv.size(); ++i) {
                    const size_t x = i % 120;
                    const int nearest = static_cast<int>((x + 0.5f) * 77 / 120);
                    const bool valid = nearest >= 25;
                    ASSERT_NEAR(dv[i], valid ? 49151.0f / 65535.0f : 0.0f, 2e-5f) << i;
                    const float norm = std::sqrt(nv[i] * nv[i] + nv[dv.size() + i] * nv[dv.size() + i] + nv[2 * dv.size() + i] * nv[2 * dv.size() + i]);
                    ASSERT_NEAR(norm, valid ? 1.0f : 0.0f, 5e-5f) << i;
                }
            };
            // Exercise fallback with no preceding RGB pixel load.
            ASSERT_NO_FATAL_FAILURE(check(camera->load_and_get_depth(1, 120), camera->load_and_get_normal(1, 120, {})));
            const auto rgb = camera->load_and_get_image(1, 120);
            ASSERT_EQ(rgb.shape()[1], 79u);
            ASSERT_EQ(rgb.shape()[2], 120u);
            // The loader's slots are sized from the priors' own size.
            EXPECT_EQ(camera->depth_prior_size().width, 77);
            EXPECT_EQ(camera->depth_prior_size().height, 51);
            EXPECT_EQ(camera->normal_prior_size().width, 77);
            EXPECT_EQ(camera->normal_prior_size().height, 51);
            lfs::io::PipelinedLoaderConfig config;
            config.io_threads = 1;
            config.cold_process_threads = 1;
            config.decoder_pool_size = 1;
            lfs::io::PipelinedImageLoader pipeline(config);
            lfs::io::ImageRequest request;
            request.path = camera->image_path();
            request.depth_path = camera->depth_path();
            request.normal_path = camera->normal_path();
            request.params.max_width = 120;
            request.aux_target_width = camera->image_width();
            request.aux_target_height = camera->image_height();
            // Priors smaller than the training image travel at their own size.
            request.depth_own_size = true;
            request.normal_own_size = true;
            for (size_t sequence = 0; sequence < 2; ++sequence) {
                request.sequence_id = sequence;
                pipeline.prefetch({request});
                auto ready = pipeline.get();
                ASSERT_TRUE(ready.error.empty()) << ready.error;
                ASSERT_TRUE(ready.depth.has_value());
                ASSERT_TRUE(ready.normal.has_value());
                for (auto* const event : {&ready.depth_ready_event, &ready.normal_ready_event}) {
                    if (*event) {
                        ASSERT_EQ(cudaEventSynchronize(*event), cudaSuccess);
                        ASSERT_EQ(cudaEventDestroy(*event), cudaSuccess);
                        *event = nullptr;
                    }
                }
                // The priors arrive at their own size and reach the training size where the loss reads them.
                ASSERT_EQ(ready.depth->shape(), lfs::core::TensorShape({51, 77}));
                ASSERT_EQ(ready.normal->shape(), lfs::core::TensorShape({3, 51, 77}));
                ASSERT_EQ(ready.prior_target_width, 120);
                ASSERT_EQ(ready.prior_target_height, 79);
                ASSERT_TRUE(ready.depth_own_size);
                ASSERT_TRUE(ready.normal_own_size);
                ASSERT_NO_FATAL_FAILURE(check(
                    lfs::core::fit_depth_prior(*ready.depth, ready.prior_target_height, ready.prior_target_width,
                                               79, 120),
                    lfs::core::fit_normal_prior(*ready.normal, ready.prior_target_height, ready.prior_target_width,
                                                79, 120)));
            }
            // Both loaders must retain their existing failure codes.
            write_derived_image(dataset / "normals/frame.png", source, 32, 32);
            if (blender) {
                lfs::io::BlenderLoader loader;
                const auto result = loader.load(dataset, options);
                ASSERT_FALSE(result.has_value());
                EXPECT_EQ(result.error().code, lfs::io::ErrorCode::NORMAL_SIZE_MISMATCH);
            }
        }
    }
}

// Training requests keep a prior at its own size only when it holds no more pixels than the
// training image. A larger prior reaches the trainer at the training image's size, on the first
// visit and on cached visits; a smaller one at its own size.
TEST_F(ColmapImageLayoutTest, TrainingRequestsResizePriorsLargerThanTheTrainingImage) {
    if (!has_cuda_device())
        GTEST_SKIP() << "CUDA device required";
    install_camera_image_loader();
    const auto source = read_bicycle_pixels();
    for (const bool larger : {true, false}) {
        SCOPED_TRACE(larger ? "prior at the photo's 154 x 102" : "prior at 77 x 51");
        const int prior_w = larger ? 154 : 77;
        const int prior_h = larger ? 102 : 51;
        const auto dataset = temp_dir_ / (larger ? "larger" : "smaller");
        write_derived_image(dataset / "images/frame.png", source, 154, 102);
        fs::create_directories(dataset / "depth");
        fs::create_directories(dataset / "normals");
        const std::vector<uint16_t> depth(static_cast<size_t>(prior_w) * prior_h, 49151);
        std::vector<uint16_t> normals(static_cast<size_t>(prior_w) * prior_h * 3, 32768);
        for (size_t i = 2; i < normals.size(); i += 3)
            normals[i] = 65535;
        ASSERT_TRUE(lfs::core::save_png(dataset / "depth/frame.png", depth.data(), prior_w, prior_h, 1, 16, 6));
        ASSERT_TRUE(lfs::core::save_png(dataset / "normals/frame.png", normals.data(), prior_w, prior_h, 3, 16, 6));
        write_text_file(dataset / "cameras.txt", "1 PINHOLE 154 102 100 100 77 51\n");
        write_text_file(dataset / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
        const lfs::io::LoadOptions options{.max_width = 120, .load_depths = true, .load_normals = true};
        const auto result = lfs::io::read_colmap_cameras_and_images_text(dataset, "images", options);
        ASSERT_TRUE(result.has_value()) << result.error().format();
        auto cameras = std::get<0>(result->value);
        ASSERT_EQ(cameras.size(), 1u);

        lfs::training::DatasetConfig dataset_config;
        dataset_config.max_width = 120;
        const auto camera_dataset = std::make_shared<lfs::training::CameraDataset>(std::move(cameras), dataset_config);
        lfs::io::PipelinedLoaderConfig config;
        config.io_threads = 1;
        config.cold_process_threads = 1;
        config.decoder_pool_size = 1;
        config.prefetch_count = 2;
        lfs::training::PipelinedAuxiliaryImageConfig aux_config;
        aux_config.load_depths = true;
        aux_config.load_normals = true;
        lfs::training::PipelinedDataLoader<lfs::training::InfiniteRandomSampler> loader(
            camera_dataset, lfs::training::InfiniteRandomSampler(1, 7), config, aux_config);
        // Two requests are in flight from the start; the visits after them read the cache.
        for (int visit = 0; visit < 4; ++visit) {
            SCOPED_TRACE(visit);
            auto example = loader.next();
            ASSERT_TRUE(example.has_value());
            for (auto* const event : {&example->depth_ready_event, &example->normal_ready_event}) {
                if (*event) {
                    ASSERT_EQ(cudaEventSynchronize(*event), cudaSuccess);
                    ASSERT_EQ(cudaEventDestroy(*event), cudaSuccess);
                    *event = nullptr;
                }
            }
            ASSERT_TRUE(example->depth.has_value());
            ASSERT_TRUE(example->normal.has_value());
            const size_t height = larger ? 79 : 51;
            const size_t width = larger ? 120 : 77;
            EXPECT_EQ(example->depth->shape(), lfs::core::TensorShape({height, width}));
            EXPECT_EQ(example->normal->shape(), lfs::core::TensorShape({3, height, width}));
            EXPECT_EQ(example->depth_own_size, !larger);
            EXPECT_EQ(example->normal_own_size, !larger);
            EXPECT_EQ(example->prior_target_width, 120);
            EXPECT_EQ(example->prior_target_height, 79);
        }
        EXPECT_GE(loader.get_stats().hot_path_hits, 4u);
    }
}

TEST_F(ColmapImageLayoutTest, AcceptsOriginalSizeNormalForScaledImages) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP camera load";
    }

    const fs::path dataset_dir = temp_dir_ / "original_normal_dataset";
    const fs::path image_path = dataset_dir / "images_2" / "frame.png";
    const fs::path normal_path = dataset_dir / "normals" / "frame.png";
    const BicyclePixels source = read_bicycle_pixels();

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE " + std::to_string(source.width) + " " + std::to_string(source.height) +
                        " 1000 1000 618.5 411\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
    write_derived_image(image_path, source, source.width / 2, source.height / 2);
    write_derived_image(normal_path, source, source.width, source.height);

    const auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images_2", {.load_normals = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    ASSERT_EQ(std::get<0>(result->value).size(), 1u);
    EXPECT_TRUE(std::get<0>(result->value)[0]->has_normal());
}

TEST_F(ColmapImageLayoutTest, RejectsMismatchedNormalWithoutAutoGenerate) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP camera load";
    }

    const fs::path dataset_dir = temp_dir_ / "mismatched_normal_dataset";
    const fs::path image_path = dataset_dir / "images_2" / "frame.png";
    const fs::path normal_path = dataset_dir / "normals" / "frame.png";
    const BicyclePixels source = read_bicycle_pixels();

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE " + std::to_string(source.width) + " " + std::to_string(source.height) +
                        " 1000 1000 618.5 411\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
    write_derived_image(image_path, source, source.width / 2, source.height / 2);
    // Square prior does not match the image aspect ratio.
    write_derived_image(normal_path, source, 8, 8);

    const auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images_2", {.load_normals = true});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::NORMAL_SIZE_MISMATCH);
}

TEST_F(ColmapImageLayoutTest, SkipsMismatchedNormalWhenAutoGenerate) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for COLMAP camera load";
    }

    const fs::path dataset_dir = temp_dir_ / "regen_normal_dataset";
    const fs::path image_path = dataset_dir / "images_2" / "frame.png";
    const fs::path normal_path = dataset_dir / "normals" / "frame.png";
    const BicyclePixels source = read_bicycle_pixels();

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE " + std::to_string(source.width) + " " + std::to_string(source.height) +
                        " 1000 1000 618.5 411\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n");
    write_derived_image(image_path, source, source.width / 2, source.height / 2);
    write_derived_image(normal_path, source, 8, 8);

    const auto result = lfs::io::read_colmap_cameras_and_images_text(
        dataset_dir, "images_2", {.load_normals = true, .normal_auto_generate = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    ASSERT_EQ(std::get<0>(result->value).size(), 1u);
    EXPECT_FALSE(std::get<0>(result->value)[0]->has_normal());
}

TEST_F(ColmapImageLayoutTest, DepthDirCacheResolvesDepthsFolderAndDepthExtension) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path depth_path = dataset_dir / "depths" / "nested" / "frame_0001.depth.png";

    write_png(depth_path);

    const lfs::io::DepthDirCache cache(dataset_dir);
    const auto result = cache.lookup("nested/frame_0001.png");

    ASSERT_TRUE(result.found());
    EXPECT_TRUE(fs::equivalent(result.path, depth_path));
}

TEST_F(ColmapImageLayoutTest, DepthDirCacheFallsBackToTrailingFrameNumber) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path depth_path = dataset_dir / "depth" / "DEPTH_0042.png";

    write_png(depth_path);

    const lfs::io::DepthDirCache cache(dataset_dir);
    const auto result = cache.lookup("RENDER_0042.png");

    ASSERT_TRUE(result.found());
    EXPECT_TRUE(fs::equivalent(result.path, depth_path));
}

TEST_F(ColmapImageLayoutTest, DepthDirCacheFrameNumberFallbackSkipsAmbiguousMatches) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    write_png(dataset_dir / "depth" / "DEPTH_0042.png");
    write_png(dataset_dir / "depth" / "CONF_0042.png");

    const lfs::io::DepthDirCache cache(dataset_dir);
    const auto result = cache.lookup("RENDER_0042.png");

    EXPECT_FALSE(result.found());
    EXPECT_FALSE(result.ambiguous());
}

TEST_F(ColmapImageLayoutTest, MaskCachePrefersRelativePathAcrossExtensionsAndRoots) {
    const auto root = temp_dir_ / "mask_extension_priority";
    const auto wrong_camera = root / "masks/back/frame.jpg";
    const auto correct_camera = root / "segmentation/front/frame.png";
    write_png(wrong_camera);
    write_png(correct_camera);
    const lfs::io::MaskDirCache cache(root);
    const auto result = cache.lookup("front/frame.jpg");
    ASSERT_TRUE(result.found());
    EXPECT_EQ(result.path, correct_camera);
}

TEST_F(ColmapImageLayoutTest, MaskCacheRetainsUniqueBasenameFallback) {
    const auto root = temp_dir_ / "mask_basename_fallback";
    const auto mask = root / "masks/frame.png";
    write_png(mask);
    const lfs::io::MaskDirCache cache(root);
    const auto result = cache.lookup("front/frame.jpg");
    ASSERT_TRUE(result.found());
    EXPECT_EQ(result.path, mask);
}

TEST_F(ColmapImageLayoutTest, MaskCachePreservesUnicodeRelativeKeys) {
    const auto root = temp_dir_ / "unicode_mask_keys";
    const auto relative = fs::path(u8"cam \u00e8/frame \u6d4b\u8bd5.png");
    const auto mask = root / "masks" / relative;
    write_png(mask);
    const lfs::io::MaskDirCache cache(root);
    const auto result = cache.lookup(lfs::core::path_to_utf8(relative));
    ASSERT_TRUE(result.found());
    EXPECT_EQ(result.path, mask);
}

TEST_F(ColmapImageLayoutTest, ResolvesDuplicateNestedImagesAndMasksByRelativePath) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path image_a = dataset_dir / "images" / "img1" / "frame_0001.png";
    const fs::path image_b = dataset_dir / "images" / "img2" / "frame_0001.png";
    const fs::path mask_a = dataset_dir / "masks" / "img1" / "frame_0001.png";
    const fs::path mask_b = dataset_dir / "masks" / "img2" / "frame_0001.png";

    write_minimal_colmap_text_dataset(
        dataset_dir,
        std::vector<std::string>{"img1/frame_0001.png", "img2/frame_0001.png"});
    write_png(image_a);
    write_png(image_b);
    write_png(mask_a);
    write_png(mask_b);

    auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images", {.load_masks = true});
    ASSERT_TRUE(result.has_value()) << result.error().format();

    auto& [cameras, scene_center] = result->value;
    (void)scene_center;

    ASSERT_EQ(cameras.size(), 2u);
    EXPECT_EQ(cameras[0]->image_name(), "img1/frame_0001.png");
    EXPECT_EQ(cameras[1]->image_name(), "img2/frame_0001.png");
    EXPECT_TRUE(fs::equivalent(cameras[0]->image_path(), image_a));
    EXPECT_TRUE(fs::equivalent(cameras[1]->image_path(), image_b));
    EXPECT_TRUE(fs::equivalent(cameras[0]->mask_path(), mask_a));
    EXPECT_TRUE(fs::equivalent(cameras[1]->mask_path(), mask_b));
}

TEST_F(ColmapImageLayoutTest, FailsWhenDuplicateNestedImagesAreReferencedByBasename) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path image_a = dataset_dir / "images" / "img1" / "frame_0001.png";
    const fs::path image_b = dataset_dir / "images" / "img2" / "frame_0001.png";

    write_minimal_colmap_text_dataset(
        dataset_dir,
        std::vector<std::string>{"frame_0001.png", "frame_0001.png"});
    write_png(image_a);
    write_png(image_b);

    const auto result = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::CORRUPTED_DATA);
}

TEST_F(ColmapImageLayoutTest, ValidationFailsWhenDuplicateBasenameWasCollapsedInMetadata) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(dataset_dir / "images" / "img1" / "frame_0001.png");
    write_png(dataset_dir / "images" / "img2" / "frame_0001.png");

    auto result = lfs::io::validate_colmap_dataset_layout(dataset_dir, "images");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    EXPECT_NE(result.error().message.find("basename only"), std::string::npos);
    EXPECT_NE(result.error().message.find("Metadata contains 1 record"), std::string::npos);
    EXPECT_NE(result.error().message.find("flattened or dropped"), std::string::npos);
}

TEST_F(ColmapImageLayoutTest, RecursiveFileCacheObserverVisitsOnlyRegularFiles) {
    const fs::path images_dir = temp_dir_ / "images";
    const fs::path image = images_dir / "nested" / "frame_0001.png";
    const fs::path duplicate_image = images_dir / "other" / "frame_0001.png";
    const fs::path text_file = images_dir / "nested" / "notes.txt";
    write_png(image);
    write_png(duplicate_image);
    write_text_file(text_file, "not an image");
    fs::create_directories(images_dir / "other" / "directory.png");

    std::vector<fs::path> visited;
    lfs::io::RecursiveFileCache cache(images_dir, nullptr, [&](const fs::path& path) {
        visited.push_back(path);
    });

    ASSERT_EQ(visited.size(), 3u);
    EXPECT_NE(std::find(visited.begin(), visited.end(), image.lexically_relative(images_dir)),
              visited.end());
    EXPECT_NE(std::find(visited.begin(), visited.end(), duplicate_image.lexically_relative(images_dir)),
              visited.end());
    EXPECT_NE(std::find(visited.begin(), visited.end(), text_file.lexically_relative(images_dir)),
              visited.end());
    EXPECT_TRUE(cache.lookup("frame_0001.png").ambiguous());
}

TEST_F(ColmapImageLayoutTest, ValidationFailsWhenMasksDoNotMirrorRelativeImageLayout) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(
        dataset_dir,
        std::vector<std::string>{"img1/frame_0001.png", "img2/frame_0001.png"});
    write_png(dataset_dir / "images" / "img1" / "frame_0001.png");
    write_png(dataset_dir / "images" / "img2" / "frame_0001.png");
    write_png(dataset_dir / "masks" / "cam_a" / "frame_0001.png");
    write_png(dataset_dir / "masks" / "cam_b" / "frame_0001.png");

    auto result = lfs::io::validate_colmap_dataset_layout(dataset_dir, "images", {.load_masks = true});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    EXPECT_NE(result.error().message.find("mask"), std::string::npos);
    EXPECT_NE(result.error().message.find("masks/img1/frame_0001.png"), std::string::npos);
}

TEST_F(ColmapImageLayoutTest, FailsEarlyWhenReferencedImageIsMissing) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(dataset_dir, "missing_frame.png");

    auto result =
        lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::PATH_NOT_FOUND);
}

TEST_F(ColmapImageLayoutTest, ValidateOnlyRunsColmapPreflight) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(dataset_dir / "images" / "img1" / "frame_0001.png");
    write_png(dataset_dir / "images" / "img2" / "frame_0001.png");

    lfs::io::ColmapLoader loader;
    auto result = loader.load(dataset_dir, {.validate_only = true});

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::INVALID_DATASET);
    EXPECT_NE(result.error().message.find("basename only"), std::string::npos);
}

TEST_F(ColmapImageLayoutTest, ValidationCanBeCancelledDuringFilesystemScan) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(dataset_dir / "images" / "frame_0001.png");

    int cancel_checks = 0;
    auto result = lfs::io::validate_colmap_dataset_layout(dataset_dir, "images", {
                                                                                     .cancel_requested = [&cancel_checks]() {
                                                                                         return ++cancel_checks >= 1;
                                                                                     },
                                                                                 });

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::CANCELLED);
}

TEST_F(ColmapImageLayoutTest, LoadCanBeCancelledDuringMetadataParse) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(dataset_dir / "images" / "frame_0001.png");

    int cancel_checks = 0;
    lfs::io::ColmapLoader loader;
    auto result = loader.load(dataset_dir, {
                                               .cancel_requested = [&cancel_checks]() {
                                                   return ++cancel_checks >= 2;
                                               },
                                           });

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::CANCELLED);
}

TEST_F(ColmapImageLayoutTest, LoadCancelsInsteadOfFallingBackFromCustomPointCloudPly) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_minimal_colmap_text_dataset(dataset_dir, "frame_0001.png");
    write_png(dataset_dir / "images" / "frame_0001.png");
    write_ascii_double_ply(dataset_dir / "points3D.ply", 300000);

    std::atomic<bool> cancel_requested{false};
    std::atomic<int> cancel_checks{0};
    cancel_requested.store(true, std::memory_order_relaxed);

    lfs::io::ColmapLoader loader;
    auto result = loader.load(dataset_dir, {
                                               .cancel_requested = [&cancel_requested, &cancel_checks]() {
                                                   const int check_count = cancel_checks.fetch_add(1, std::memory_order_relaxed) + 1;
                                                   return cancel_requested.load(std::memory_order_relaxed) && check_count >= 50;
                                               },
                                           });

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::CANCELLED);
}

TEST_F(ColmapImageLayoutTest, DetectDatasetInfoCountsNestedImagesAndMasks) {
    const fs::path dataset_dir = temp_dir_ / "dataset";

    write_png(dataset_dir / "images" / "img1" / "frame_0001.png");
    write_png(dataset_dir / "images" / "img2" / "frame_0002.png");
    write_png(dataset_dir / "masks" / "img1" / "frame_0001.png");
    write_png(dataset_dir / "masks" / "img2" / "frame_0002.png");
    write_png(dataset_dir / "depth" / "img1" / "frame_0001.png");
    write_png(dataset_dir / "depth" / "img2" / "frame_0002.png");
    write_text_file(dataset_dir / "sparse" / "0" / "cameras.txt",
                    "1 PINHOLE 1 1 1 1 0.5 0.5\n");

    const lfs::io::DatasetInfo info = lfs::io::detect_dataset_info(dataset_dir);

    EXPECT_TRUE(fs::equivalent(info.images_path, dataset_dir / "images"));
    EXPECT_TRUE(fs::equivalent(info.masks_path, dataset_dir / "masks"));
    EXPECT_EQ(info.image_count, 2);
    EXPECT_TRUE(info.has_masks);
    EXPECT_EQ(info.mask_count, 2);
    EXPECT_TRUE(fs::equivalent(info.depths_path, dataset_dir / "depth"));
    EXPECT_TRUE(info.has_depths);
    EXPECT_EQ(info.depth_count, 2);
}

// Fails if a chosen images folder is ignored: a reconstruction kept beside its photos has no images folder of its
// own, so the photos must be named explicitly, absolute or relative to the dataset folder.
TEST_F(ColmapImageLayoutTest, DetectDatasetInfoUsesAChosenImagesFolderOutsideTheDataset) {
    const fs::path dataset_dir = temp_dir_ / "reconstruction";
    const fs::path photos = temp_dir_ / "photos";

    write_png(photos / "frame_0001.png");
    write_png(photos / "frame_0002.png");
    write_png(photos / "frame_0003.png");
    write_text_file(dataset_dir / "sparse" / "0" / "cameras.txt",
                    "1 PINHOLE 1 1 1 1 0.5 0.5\n");

    EXPECT_EQ(lfs::io::detect_dataset_info(dataset_dir).image_count, 0);
    for (const fs::path& chosen : {photos, fs::path("../photos")}) {
        const lfs::io::DatasetInfo info = lfs::io::detect_dataset_info(dataset_dir, chosen);
        EXPECT_TRUE(fs::equivalent(info.images_path, photos));
        EXPECT_EQ(info.image_count, 3);
    }
}

TEST_F(ColmapImageLayoutTest, WriteBackAppliesSceneTransformsToTextSparseModel) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for Camera-backed COLMAP write-back";
    }

    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path output_dir = temp_dir_ / "out_sparse";

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE 640 480 500 500 320 240\n");
    write_text_file(dataset_dir / "images.txt",
                    "1 1 0 0 0 0 0 0 1 frame_0001.png\n"
                    "12 34 7\n");
    write_text_file(dataset_dir / "points3D.txt",
                    "7 10 20 30 1 2 3 0.25 1 0\n");

    auto cameras_result = lfs::io::read_colmap_cameras_only(dataset_dir);
    ASSERT_TRUE(cameras_result.has_value()) << cameras_result.error().format();
    auto [cameras, scene_center] = std::move(*cameras_result);
    (void)scene_center;
    ASSERT_EQ(cameras.size(), 1u);

    lfs::io::PointCloud point_cloud(
        lfs::io::Tensor::from_vector({10.0f, 20.0f, 30.0f}, {1, 3}, lfs::io::Device::CPU),
        lfs::io::Tensor::from_vector({1.0f / 255.0f, 2.0f / 255.0f, 3.0f / 255.0f}, {1, 3}, lfs::io::Device::CPU));
    const glm::mat4 transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f));
    const std::vector<lfs::io::ColmapCameraWriteData> camera_data{
        lfs::io::ColmapCameraWriteData{
            .camera = cameras[0],
            .data_world_transform = transform,
        },
    };

    auto write_result = lfs::io::write_colmap_reconstruction(
        dataset_dir,
        output_dir,
        camera_data,
        &point_cloud,
        transform,
        lfs::io::ColmapWriteOptions{.format = lfs::io::ColmapWriteFormat::Text});
    ASSERT_TRUE(write_result.has_value()) << write_result.error().format();

    std::ifstream images_file(output_dir / "images.txt");
    std::stringstream images_contents;
    images_contents << images_file.rdbuf();
    const std::string images_text = images_contents.str();
    EXPECT_NE(images_text.find("12 34 7"), std::string::npos);

    std::istringstream image_lines(images_text);
    std::string image_line;
    while (std::getline(image_lines, image_line) && (image_line.empty() || image_line.starts_with("#"))) {
    }
    ASSERT_FALSE(image_line.empty());

    uint32_t image_id = 0;
    uint32_t camera_id = 0;
    double qw = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double tx = 0.0;
    double ty = 0.0;
    double tz = 0.0;
    std::string image_name;
    std::istringstream image_pose(image_line);
    ASSERT_TRUE(image_pose >> image_id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> camera_id >> image_name);
    EXPECT_EQ(image_id, 1u);
    EXPECT_EQ(camera_id, 1u);
    EXPECT_EQ(image_name, "frame_0001.png");
    EXPECT_NEAR(qw, 1.0, 1e-6);
    EXPECT_NEAR(qx, 0.0, 1e-6);
    EXPECT_NEAR(qy, 0.0, 1e-6);
    EXPECT_NEAR(qz, 0.0, 1e-6);
    EXPECT_NEAR(tx, -1.0, 1e-6);
    EXPECT_NEAR(ty, -2.0, 1e-6);
    EXPECT_NEAR(tz, -3.0, 1e-6);

    std::ifstream points_file(output_dir / "points3D.txt");
    std::stringstream points_contents;
    points_contents << points_file.rdbuf();
    const std::string points_text = points_contents.str();
    EXPECT_NE(points_text.find("0.25 1 0"), std::string::npos);

    std::istringstream point_lines(points_text);
    std::string point_line;
    while (std::getline(point_lines, point_line) && (point_line.empty() || point_line.starts_with("#"))) {
    }
    ASSERT_FALSE(point_line.empty());

    uint64_t point_id = 0;
    int r = 0;
    int g = 0;
    int b = 0;
    double px = 0.0;
    double py = 0.0;
    double pz = 0.0;
    double error = 0.0;
    uint32_t track_image_id = 0;
    uint32_t track_point_idx = 0;
    std::istringstream point_record(point_line);
    ASSERT_TRUE(point_record >> point_id >> px >> py >> pz >> r >> g >> b >> error >> track_image_id >> track_point_idx);
    EXPECT_EQ(point_id, 7u);
    EXPECT_NEAR(px, 11.0, 1e-6);
    EXPECT_NEAR(py, 22.0, 1e-6);
    EXPECT_NEAR(pz, 33.0, 1e-6);
    EXPECT_EQ(r, 1);
    EXPECT_EQ(g, 2);
    EXPECT_EQ(b, 3);
    EXPECT_NEAR(error, 0.25, 1e-6);
    EXPECT_EQ(track_image_id, 1u);
    EXPECT_EQ(track_point_idx, 0u);
}

TEST_F(ColmapImageLayoutTest, WriteBackAcceptsTrackObservingOneImageTwice) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path output_dir = temp_dir_ / "out_sparse";

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE 640 480 500 500 320 240\n");
    write_text_file(dataset_dir / "images.txt",
                    "1 1 0 0 0 0 0 0 1 frame_0001.png\n"
                    "12 34 7 56 78 7\n");
    write_text_file(dataset_dir / "points3D.txt",
                    "7 10 20 30 1 2 3 0.25 1 0 1 1\n");

    auto cameras_result = lfs::io::read_colmap_cameras_only(dataset_dir);
    ASSERT_TRUE(cameras_result.has_value()) << cameras_result.error().format();
    auto [cameras, scene_center] = std::move(*cameras_result);
    (void)scene_center;
    ASSERT_EQ(cameras.size(), 1u);

    lfs::io::PointCloud point_cloud(
        lfs::io::Tensor::from_vector({10.0f, 20.0f, 30.0f}, {1, 3}, lfs::io::Device::CPU),
        lfs::io::Tensor::from_vector({1.0f / 255.0f, 2.0f / 255.0f, 3.0f / 255.0f}, {1, 3}, lfs::io::Device::CPU));
    const std::vector<lfs::io::ColmapCameraWriteData> camera_data{
        lfs::io::ColmapCameraWriteData{.camera = cameras[0], .data_world_transform = glm::mat4(1.0f)},
    };

    for (const auto format : {lfs::io::ColmapWriteFormat::Text, lfs::io::ColmapWriteFormat::Binary}) {
        const auto write_result = lfs::io::write_colmap_reconstruction(
            dataset_dir, output_dir, camera_data, &point_cloud, glm::mat4(1.0f),
            lfs::io::ColmapWriteOptions{.format = format});
        ASSERT_TRUE(write_result.has_value()) << write_result.error().format();
    }

    const auto points = lfs::io::read_colmap_point_cloud(output_dir);
    ASSERT_TRUE(points.has_value()) << points.error().format();
    EXPECT_EQ(points->value.size(), 1);
}

TEST_F(ColmapImageLayoutTest, WriteBackRoundTripsZeroCameraImageAndPointIds) {
    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path text_dir = temp_dir_ / "out_text";
    const fs::path binary_dir = temp_dir_ / "out_binary";

    write_text_file(dataset_dir / "cameras.txt",
                    "0 PINHOLE 640 480 500 500 320 240\n");
    write_text_file(dataset_dir / "images.txt",
                    "0 1 0 0 0 0 0 0 0 frame_0000.png\n"
                    "12 34 0 56 78 -1\n"
                    "1 1 0 0 0 1 2 3 0 frame_0001.png\n"
                    "90 12 0\n");
    write_text_file(dataset_dir / "points3D.txt",
                    "0 10 20 30 1 2 3 0.25 0 0 1 0\n");

    // Text output from the source, then binary output from the re-read text output.
    for (const auto& [source, output, format] :
         {std::tuple{dataset_dir, text_dir, lfs::io::ColmapWriteFormat::Text},
          std::tuple{text_dir, binary_dir, lfs::io::ColmapWriteFormat::Binary}}) {
        auto cameras_result = lfs::io::read_colmap_cameras_only(source);
        ASSERT_TRUE(cameras_result.has_value()) << cameras_result.error().format();
        const auto& cameras = std::get<0>(*cameras_result);
        ASSERT_EQ(cameras.size(), 2u);
        std::vector<lfs::io::ColmapCameraWriteData> camera_data;
        for (const auto& camera : cameras) {
            EXPECT_EQ(camera->camera_id(), 0);
            camera_data.push_back({.camera = camera, .data_world_transform = glm::mat4(1.0f)});
        }
        const auto write_result = lfs::io::write_colmap_reconstruction(
            source, output, camera_data, nullptr, glm::mat4(1.0f),
            lfs::io::ColmapWriteOptions{.format = format});
        ASSERT_TRUE(write_result.has_value()) << write_result.error().format();
    }

    const auto images = lfs::io::read_colmap_images_binary(binary_dir / "images.bin");
    ASSERT_TRUE(images.has_value()) << images.error().format();
    ASSERT_EQ(images->value.size(), 2u);
    const auto& first = images->value[0];
    const auto& second = images->value[1];
    EXPECT_EQ(first.image_id, 0u);
    EXPECT_EQ(first.camera_id, 0u);
    EXPECT_EQ(first.name, "frame_0000.png");
    ASSERT_EQ(first.points2D.size(), 2u);
    EXPECT_EQ(first.points2D[0].x, 12.0);
    EXPECT_EQ(first.points2D[0].y, 34.0);
    EXPECT_EQ(first.points2D[0].point3D_id, 0u);
    EXPECT_EQ(first.points2D[1].point3D_id, lfs::io::INVALID_POINT3D_ID);
    EXPECT_EQ(second.image_id, 1u);
    EXPECT_EQ(second.camera_id, 0u);
    EXPECT_EQ(second.name, "frame_0001.png");
    ASSERT_EQ(second.points2D.size(), 1u);
    EXPECT_EQ(second.points2D[0].point3D_id, 0u);
    ASSERT_EQ(second.tvec.size(), 3u);
    EXPECT_NEAR(second.tvec[0], 1.0f, 1e-6f);
    EXPECT_NEAR(second.tvec[1], 2.0f, 1e-6f);
    EXPECT_NEAR(second.tvec[2], 3.0f, 1e-6f);

    const auto points = lfs::io::read_colmap_point3D_binary_records(binary_dir / "points3D.bin");
    ASSERT_TRUE(points.has_value()) << points.error().format();
    ASSERT_EQ(points->value.size(), 1u);
    const auto& point = points->value[0];
    EXPECT_EQ(point.point3D_id, 0u);
    EXPECT_EQ(point.xyz[0], 10.0);
    EXPECT_EQ(point.xyz[1], 20.0);
    EXPECT_EQ(point.xyz[2], 30.0);
    EXPECT_EQ(point.error, 0.25);
    ASSERT_EQ(point.track.size(), 2u);
    EXPECT_EQ(point.track[0].image_id, 0u);
    EXPECT_EQ(point.track[0].point2D_idx, 0u);
    EXPECT_EQ(point.track[1].image_id, 1u);
    EXPECT_EQ(point.track[1].point2D_idx, 0u);
}

TEST_F(ColmapImageLayoutTest, WriteBackRemovesStaleOppositeFormatSparseFiles) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for Camera-backed COLMAP write-back";
    }

    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path output_dir = temp_dir_ / "out_sparse";

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE 640 480 500 500 320 240\n");
    write_text_file(dataset_dir / "images.txt",
                    "1 1 0 0 0 0 0 0 1 frame_0001.png\n"
                    "\n");
    write_text_file(dataset_dir / "points3D.txt",
                    "7 10 20 30 1 2 3 0.25\n");

    write_text_file(output_dir / "cameras.bin", "stale cameras\n");
    write_text_file(output_dir / "images.bin", "stale images\n");
    write_text_file(output_dir / "points3D.bin", "stale points\n");

    auto cameras_result = lfs::io::read_colmap_cameras_only(dataset_dir);
    ASSERT_TRUE(cameras_result.has_value()) << cameras_result.error().format();
    auto [cameras, scene_center] = std::move(*cameras_result);
    (void)scene_center;
    ASSERT_EQ(cameras.size(), 1u);

    const std::vector<lfs::io::ColmapCameraWriteData> camera_data{
        lfs::io::ColmapCameraWriteData{
            .camera = cameras[0],
            .data_world_transform = glm::mat4(1.0f),
        },
    };

    auto write_result = lfs::io::write_colmap_reconstruction(
        dataset_dir,
        output_dir,
        camera_data,
        nullptr,
        glm::mat4(1.0f),
        lfs::io::ColmapWriteOptions{.format = lfs::io::ColmapWriteFormat::Text});
    ASSERT_TRUE(write_result.has_value()) << write_result.error().format();

    EXPECT_TRUE(fs::exists(output_dir / "cameras.txt"));
    EXPECT_TRUE(fs::exists(output_dir / "images.txt"));
    EXPECT_TRUE(fs::exists(output_dir / "points3D.txt"));
    EXPECT_FALSE(fs::exists(output_dir / "cameras.bin"));
    EXPECT_FALSE(fs::exists(output_dir / "images.bin"));
    EXPECT_FALSE(fs::exists(output_dir / "points3D.bin"));
}

TEST_F(ColmapImageLayoutTest, WriteBackStagesAndPublishesOneValidatedGeneration) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for Camera-backed COLMAP write-back";
    }

    const fs::path sparse_dir = temp_dir_ / "sparse";
    write_text_file(sparse_dir / "cameras.txt",
                    "1 PINHOLE 640 480 500 500 320 240\n");
    write_text_file(sparse_dir / "images.txt",
                    "1 1 0 0 0 0 0 0 1 frame_0001.png\n"
                    "\n");
    write_text_file(sparse_dir / "rigs.bin", "auxiliary sparse metadata\n");

    auto cameras_result = lfs::io::read_colmap_cameras_only(sparse_dir);
    ASSERT_TRUE(cameras_result.has_value()) << cameras_result.error().format();
    auto [cameras, scene_center] = std::move(*cameras_result);
    (void)scene_center;
    ASSERT_EQ(cameras.size(), 1u);

    const glm::mat4 transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f));
    const std::vector<lfs::io::ColmapCameraWriteData> camera_data{
        lfs::io::ColmapCameraWriteData{
            .camera = cameras[0],
            .data_world_transform = transform,
        },
    };

    const auto write_result = lfs::io::write_colmap_reconstruction(
        sparse_dir,
        sparse_dir,
        camera_data,
        nullptr,
        glm::mat4(1.0f),
        lfs::io::ColmapWriteOptions{.format = lfs::io::ColmapWriteFormat::Text});
    ASSERT_TRUE(write_result.has_value()) << write_result.error().format();

    const auto reopened = lfs::io::read_colmap_cameras_only(sparse_dir);
    ASSERT_TRUE(reopened.has_value()) << reopened.error().format();
    EXPECT_EQ(std::get<0>(*reopened).size(), 1u);

    std::ifstream images_stream(sparse_dir / "images.txt");
    const std::string images_text{std::istreambuf_iterator<char>(images_stream),
                                  std::istreambuf_iterator<char>()};
    EXPECT_NE(images_text.find(" -1 -2 -3 1 frame_0001.png"), std::string::npos);

    std::ifstream auxiliary_stream(sparse_dir / "rigs.bin");
    const std::string auxiliary_text{std::istreambuf_iterator<char>(auxiliary_stream),
                                     std::istreambuf_iterator<char>()};
    EXPECT_EQ(auxiliary_text, "auxiliary sparse metadata\n");

    for (const auto& entry : fs::directory_iterator(temp_dir_)) {
        EXPECT_FALSE(entry.path().filename().string().starts_with("sparse."))
            << "staging generation was not cleaned up: " << entry.path();
    }
}

TEST_F(ColmapImageLayoutTest, WriteBackDropsImagesForDeletedCamerasAndClearsTracks) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required for Camera-backed COLMAP write-back";
    }

    const fs::path dataset_dir = temp_dir_ / "dataset";
    const fs::path output_dir = temp_dir_ / "out_sparse";

    write_text_file(dataset_dir / "cameras.txt",
                    "1 PINHOLE 640 480 500 500 320 240\n");
    write_text_file(dataset_dir / "images.txt",
                    "1 1 0 0 0 0 0 0 1 frame_a.png\n"
                    "10 20 7\n"
                    "2 1 0 0 0 1 0 0 1 frame_b.png\n"
                    "30 40 7\n");
    write_text_file(dataset_dir / "points3D.txt",
                    "7 10 20 30 1 2 3 0.25 1 0 2 0\n");

    auto cameras_result = lfs::io::read_colmap_cameras_only(dataset_dir);
    ASSERT_TRUE(cameras_result.has_value()) << cameras_result.error().format();
    auto [cameras, scene_center] = std::move(*cameras_result);
    (void)scene_center;
    ASSERT_EQ(cameras.size(), 2u);

    std::shared_ptr<const lfs::core::Camera> kept_camera;
    for (const auto& camera : cameras) {
        ASSERT_NE(camera, nullptr);
        if (camera->image_name() == "frame_a.png") {
            kept_camera = camera;
        }
    }
    ASSERT_NE(kept_camera, nullptr);

    const std::vector<lfs::io::ColmapCameraWriteData> camera_data{
        lfs::io::ColmapCameraWriteData{
            .camera = kept_camera,
            .data_world_transform = glm::mat4(1.0f),
        },
    };

    const auto write_result = lfs::io::write_colmap_reconstruction(
        dataset_dir,
        output_dir,
        camera_data,
        nullptr,
        glm::mat4(1.0f),
        lfs::io::ColmapWriteOptions{.format = lfs::io::ColmapWriteFormat::Text});
    ASSERT_TRUE(write_result.has_value()) << write_result.error().format();

    std::ifstream images_stream(output_dir / "images.txt");
    const std::string images_text{std::istreambuf_iterator<char>(images_stream),
                                  std::istreambuf_iterator<char>()};
    EXPECT_NE(images_text.find("frame_a.png"), std::string::npos);
    EXPECT_EQ(images_text.find("frame_b.png"), std::string::npos);

    std::istringstream image_lines(images_text);
    std::string image_line;
    while (std::getline(image_lines, image_line) && (image_line.empty() || image_line.starts_with("#"))) {
    }
    ASSERT_FALSE(image_line.empty());
    uint32_t image_id = 0;
    uint32_t camera_id = 0;
    double qw = 0.0;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double tx = 0.0;
    double ty = 0.0;
    double tz = 0.0;
    std::string image_name;
    std::istringstream image_pose(image_line);
    ASSERT_TRUE(image_pose >> image_id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> camera_id >> image_name);
    EXPECT_EQ(image_id, 1u);
    EXPECT_EQ(image_name, "frame_a.png");

    std::string points2d_line;
    ASSERT_TRUE(std::getline(image_lines, points2d_line));
    std::istringstream points2d(points2d_line);
    double x = 0.0;
    double y = 0.0;
    std::string point3d_token;
    ASSERT_TRUE(points2d >> x >> y >> point3d_token);
    EXPECT_NEAR(x, 10.0, 1e-6);
    EXPECT_NEAR(y, 20.0, 1e-6);
    EXPECT_EQ(point3d_token, "-1");

    std::ifstream points_stream(output_dir / "points3D.txt");
    const std::string points_text{std::istreambuf_iterator<char>(points_stream),
                                  std::istreambuf_iterator<char>()};
    std::istringstream point_lines(points_text);
    std::string point_line;
    while (std::getline(point_lines, point_line) && (point_line.empty() || point_line.starts_with("#"))) {
    }
    ASSERT_FALSE(point_line.empty());
    uint64_t point_id = 0;
    double px = 0.0;
    double py = 0.0;
    double pz = 0.0;
    int r = 0;
    int g = 0;
    int b = 0;
    double error = 0.0;
    std::istringstream point_record(point_line);
    ASSERT_TRUE(point_record >> point_id >> px >> py >> pz >> r >> g >> b >> error);
    EXPECT_EQ(point_id, 7u);
    int track_image_id = 0;
    EXPECT_FALSE(point_record >> track_image_id)
        << "tracks must be cleared after dropping images so no dangling image_id remains";
}

TEST(SidecarResampling, InvalidDepthAndNormalVectorsStayZero) {
    if (!has_cuda_device())
        GTEST_SKIP() << "CUDA device required";
    using namespace lfs::core;
    const std::vector<float> depth{0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(), 0.75f, 0.75f};
    auto d = Tensor::from_blob(const_cast<float*>(depth.data()), TensorShape({1, 6}), Device::CPU, DataType::Float32).to(Device::CUDA);
    const auto result = resize_depth_prior(d, 2, 12).cpu().to_vector();
    for (size_t i = 0; i < result.size(); ++i)
        EXPECT_FLOAT_EQ(result[i], i % 12 < 8 ? 0.0f : 0.75f);
    // Opposing valid vectors cancel at the center: the epsilon guard yields zero.
    std::vector<float> normal{1, -1, 0, 0, 0, 0};
    auto n = Tensor::from_blob(normal.data(), TensorShape({3, 1, 2}), Device::CPU, DataType::Float32).to(Device::CUDA);
    const auto resized = resize_normal_prior(n, 1, 3).cpu().to_vector();
    EXPECT_FLOAT_EQ(resized[0], 1.0f);
    EXPECT_FLOAT_EQ(resized[1], 0.0f);
    EXPECT_FLOAT_EQ(resized[2], -1.0f);
}

namespace {
    class ScopedCurrentPath {
    public:
        explicit ScopedCurrentPath(const fs::path& path) : previous_(fs::current_path()) { fs::current_path(path); }
        ~ScopedCurrentPath() {
            std::error_code ec;
            fs::current_path(previous_, ec);
        }
        ScopedCurrentPath(const ScopedCurrentPath&) = delete;
        ScopedCurrentPath& operator=(const ScopedCurrentPath&) = delete;

    private:
        fs::path previous_;
    };
} // namespace

TEST_F(ColmapImageLayoutTest, ResolvesImagesFolderNextToDatasetFromWorkingDirectory) {
    // The parent directory name carries an "_2" that must not be read as an images_N scale.
    const fs::path shot_dir = temp_dir_ / "take_2";
    write_text_file(shot_dir / "colmap" / "sparse" / "0" / "cameras.txt", "1 PINHOLE 2 2 2 2 1 1\n");
    write_text_file(shot_dir / "colmap" / "sparse" / "0" / "images.txt", "1 1 0 0 0 0 0 0 1 sub/frame_0001.png\n");
    const fs::path image_path = shot_dir / "im01" / "sub" / "frame_0001.png";
    fs::create_directories(image_path.parent_path());
    const std::vector<unsigned char> pixels(2 * 2 * 3, 128);
    ASSERT_TRUE(lfs::core::save_png(image_path, pixels.data(), 2, 2, 3, 8, 6));

    const ScopedCurrentPath cwd(shot_dir);
    lfs::io::ColmapLoader loader;
    auto result = loader.load("colmap", {.images_folder = "im01"});
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<lfs::io::LoadedScene>(result->data).cameras;
    ASSERT_EQ(cameras.size(), 1u);
    EXPECT_TRUE(fs::equivalent(cameras[0]->image_path(), image_path));
    EXPECT_FLOAT_EQ(cameras[0]->focal_x(), 2.0f);
}

TEST_F(ColmapImageLayoutTest, MissingImagesFolderNamesBothSearchedLocations) {
    write_minimal_colmap_text_dataset(temp_dir_ / "colmap" / "sparse" / "0", "frame_0001.png");

    const ScopedCurrentPath cwd(temp_dir_);
    lfs::io::ColmapLoader loader;
    auto result = loader.load("colmap", {.images_folder = "im01"});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::MISSING_REQUIRED_FILES);
    EXPECT_NE(result.error().message.find("dataset or the working directory"), std::string::npos);
}

// 5187 is not divisible by 4: scaling through the truncated 1296 px nominal width biases fx by 0.06 % and cx by 0.4 px.
TEST_F(ColmapImageLayoutTest, DownscaledIntrinsicsUseExactImageRatios) {
    const auto binary_dir = temp_dir_ / "binary";
    const auto text_dir = temp_dir_ / "text";
    const auto images_dir = temp_dir_ / "images_4";
    fs::create_directories(binary_dir);
    fs::create_directories(images_dir);
    const int width = 1297, height = 840;
    const std::vector<unsigned char> pixels(width * height * 3, 128);
    ASSERT_TRUE(lfs::core::save_png(images_dir / "frame.png", pixels.data(), width, height, 3, 8, 6));

    const auto write = [](std::ofstream& out, const auto&... values) {
        (out.write(reinterpret_cast<const char*>(&values), sizeof(values)), ...);
    };
    std::ofstream cameras(binary_dir / "cameras.bin", std::ios::binary);
    write(cameras, uint64_t{1}, uint32_t{1}, int32_t{1}, uint64_t{5187}, uint64_t{3361},
          3800.0, 3900.0, 2593.5, 1680.5);
    cameras.close();
    ASSERT_TRUE(cameras.good());
    std::ofstream images(binary_dir / "images.bin", std::ios::binary);
    write(images, uint64_t{1}, uint32_t{1}, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
          uint32_t{1}, "frame.png", uint64_t{0});
    images.close();
    ASSERT_TRUE(images.good());
    write_text_file(text_dir / "cameras.txt", "1 PINHOLE 5187 3361 3800 3900 2593.5 1680.5\n");
    write_text_file(text_dir / "images.txt", "1 1 0 0 0 0 0 0 1 frame.png\n\n");

    install_camera_image_loader();
    const auto check = [&](const std::shared_ptr<lfs::core::Camera>& camera) {
        if (camera->image_path().empty()) {
            camera->set_image_dimensions(width, height);
        } else {
            ASSERT_TRUE(camera->load_and_get_image(1, 0).is_valid());
            ASSERT_EQ(camera->image_width(), width);
            ASSERT_EQ(camera->image_height(), height);
        }
        const auto [fx, fy, cx, cy] = camera->get_intrinsics();
        EXPECT_NEAR(fx, 3800.0 * width / 5187, 2e-4);
        EXPECT_NEAR(fy, 3900.0 * height / 3361, 2e-4);
        EXPECT_NEAR(cx, 2593.5 * width / 5187, 2e-4);
        EXPECT_NEAR(cy, 1680.5 * height / 3361, 2e-4);
    };
    for (const auto& dir : {binary_dir, text_dir}) {
        SCOPED_TRACE(dir.filename().string());
        const auto loaded = dir == binary_dir
                                ? lfs::io::read_colmap_cameras_and_images(dir, images_dir.string())
                                : lfs::io::read_colmap_cameras_and_images_text(dir, images_dir.string());
        ASSERT_TRUE(loaded) << loaded.error().format();
        ASSERT_EQ(std::get<0>(loaded->value).size(), 1u);
        EXPECT_TRUE(loaded->warnings.empty());
        check(std::get<0>(loaded->value).front());
        const auto metadata = lfs::io::read_colmap_cameras_only(dir, 4.0f);
        ASSERT_TRUE(metadata) << metadata.error().format();
        ASSERT_EQ(std::get<0>(*metadata).size(), 1u);
        check(std::get<0>(*metadata).front());
    }
}

TEST_F(ColmapImageLayoutTest, ManyAspectMismatchesAreSummarized) {
    const auto dataset = temp_dir_ / "many_cropped";
    fs::create_directories(dataset / "images");
    write_text_file(dataset / "cameras.txt", "1 PINHOLE 648 420 480 481 324 210\n");
    std::ostringstream image_text;
    const std::vector<unsigned char> pixels(324 * 420 * 3, 128);
    for (int i = 0; i < 12; ++i) {
        const auto name = std::format("cropped_{:02}.png", i);
        ASSERT_TRUE(lfs::core::save_png(dataset / "images" / name, pixels.data(), 324, 420, 3, 8, 6));
        image_text << i + 1 << " 1 0 0 0 0 0 0 1 " << name << "\n\n";
    }
    write_text_file(dataset / "images.txt", image_text.str());
    const auto loaded = lfs::io::read_colmap_cameras_and_images_text(dataset, "images");
    ASSERT_TRUE(loaded) << loaded.error().format();
    EXPECT_EQ(std::get<0>(loaded->value).size(), 12u);
    ASSERT_EQ(loaded->warnings.size(), 9u);
    EXPECT_NE(loaded->warnings.back().message.find("4 more image(s)"), std::string::npos);
}

TEST_F(ColmapImageLayoutTest, WarnsOnImageAspectMismatchWithoutChangingCameraCalibration) {
    const auto write = [](std::ofstream& out, const auto&... values) {
        (out.write(reinterpret_cast<const char*>(&values), sizeof(values)), ...);
    };
    for (const bool binary : {false, true}) {
        const auto dataset = temp_dir_ / (binary ? "binary" : "text");
        fs::create_directories(dataset / "images");
        struct ImageCase {
            const char* name;
            int width, height;
            bool warn;
        };
        const std::vector<ImageCase> cases{
            {"original.png", 648, 420, false},
            {"cropped.png", 324, 420, true},
            {"stretched.png", 1296, 420, true},
            {"rescaled.png", 1296, 840, false},
            {"rounded.png", 649, 420, false}};
        std::ostringstream image_text;
        std::ofstream image_bin;
        if (binary) {
            std::ofstream cameras(dataset / "cameras.bin", std::ios::binary);
            write(cameras, uint64_t{1}, uint32_t{1}, int32_t{1}, uint64_t{648}, uint64_t{420},
                  480.0, 481.0, 324.0, 210.0);
            image_bin.open(dataset / "images.bin", std::ios::binary);
            write(image_bin, static_cast<uint64_t>(cases.size()));
        } else {
            write_text_file(dataset / "cameras.txt", "1 PINHOLE 648 420 480 481 324 210\n");
        }
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto& entry = cases[i];
            const std::vector<unsigned char> pixels(entry.width * entry.height * 3, 128);
            ASSERT_TRUE(lfs::core::save_png(dataset / "images" / entry.name, pixels.data(),
                                            entry.width, entry.height, 3, 8, 6));
            if (binary) {
                write(image_bin, static_cast<uint32_t>(i + 1), 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, uint32_t{1});
                image_bin.write(entry.name, std::char_traits<char>::length(entry.name) + 1);
                write(image_bin, uint64_t{0});
            } else {
                image_text << i + 1 << " 1 0 0 0 0 0 0 1 " << entry.name << "\n\n";
            }
        }
        if (binary)
            image_bin.close();
        else
            write_text_file(dataset / "images.txt", image_text.str());
        const auto loaded = binary ? lfs::io::read_colmap_cameras_and_images(dataset, "images")
                                   : lfs::io::read_colmap_cameras_and_images_text(dataset, "images");
        ASSERT_TRUE(loaded) << loaded.error().format();
        const auto& cameras = std::get<0>(loaded->value);
        ASSERT_EQ(cameras.size(), cases.size());
        EXPECT_EQ(loaded->warnings.size(), 2u);
        for (const auto& entry : cases) {
            SCOPED_TRACE(std::string(binary ? "binary: " : "text: ") + entry.name);
            const auto camera = std::find_if(cameras.begin(), cameras.end(), [&](const auto& c) {
                return c->image_name() == entry.name;
            });
            ASSERT_NE(camera, cameras.end());
            (*camera)->set_image_dimensions(entry.width, entry.height);
            const auto [fx, fy, cx, cy] = (*camera)->get_intrinsics();
            EXPECT_NEAR(fx, 480.0 * entry.width / 648, 1e-4);
            EXPECT_NEAR(fy, 481.0 * entry.height / 420, 1e-4);
            EXPECT_NEAR(cx, 324.0 * entry.width / 648, 1e-4);
            EXPECT_NEAR(cy, 210.0 * entry.height / 420, 1e-4);
            const auto warning = std::find_if(loaded->warnings.begin(), loaded->warnings.end(), [&](const auto& d) {
                return d.message.find(entry.name) != std::string::npos;
            });
            EXPECT_EQ(warning != loaded->warnings.end(), entry.warn);
            if (warning != loaded->warnings.end()) {
                EXPECT_NE(warning->message.find("648x420"), std::string::npos);
                EXPECT_NE(warning->message.find(std::to_string(entry.width) + "x" + std::to_string(entry.height)), std::string::npos);
                EXPECT_NE(warning->message.find("aspect ratio"), std::string::npos);
            }
        }
        lfs::io::ColmapLoader loader;
        const auto result = loader.load(dataset, {});
        ASSERT_TRUE(result) << result.error().format();
        EXPECT_EQ(std::count_if(result->warnings.begin(), result->warnings.end(), [](const auto& warning) {
                      return warning.find("aspect ratio") != std::string::npos;
                  }),
                  2);
    }
}

TEST_F(ColmapImageLayoutTest, SkipsInvalidFocalCameraBeforeAmbiguousImageLookup) {
    fs::create_directories(temp_dir_ / "images");
    write_text_file(temp_dir_ / "cameras.txt",
                    "1 PINHOLE 1 1 1 1 0.5 0.5\n"
                    "2 PINHOLE 1 1 0 1 0.5 0.5\n");
    write_text_file(temp_dir_ / "images.txt",
                    "1 1 0 0 0 0 0 0 1 valid.png\n\n"
                    "2 1 0 0 0 0 0 0 2 zero.png\n\n");
    write_png(temp_dir_ / "images" / "valid.png");
    write_png(temp_dir_ / "images" / "first" / "zero.png");
    write_png(temp_dir_ / "images" / "second" / "zero.png");

    const auto loaded = lfs::io::read_colmap_cameras_and_images_text(temp_dir_, "images");
    ASSERT_TRUE(loaded) << loaded.error().format();
    const auto& cameras = std::get<0>(loaded->value);
    ASSERT_EQ(cameras.size(), 1u);
    EXPECT_EQ(cameras.front()->image_name(), "valid.png");
    ASSERT_EQ(loaded->warnings.size(), 1u);
    EXPECT_NE(loaded->warnings.front().message.find("zero.png"), std::string::npos);
}

TEST_F(ColmapImageLayoutTest, UnreadableImageHeaderDoesNotRejectCameraImport) {
    write_minimal_colmap_text_dataset(temp_dir_, "frame.jpg");
    write_text_file(temp_dir_ / "images/frame.jpg", "unreadable image header");
    const auto loaded = lfs::io::read_colmap_cameras_and_images_text(temp_dir_, "images");
    ASSERT_TRUE(loaded) << loaded.error().format();
    ASSERT_EQ(std::get<0>(loaded->value).size(), 1u);
    EXPECT_TRUE(std::get<0>(loaded->value).front()->has_image());
    ASSERT_EQ(loaded->warnings.size(), 1u);
    EXPECT_NE(loaded->warnings.front().message.find("frame.jpg"), std::string::npos);
}

TEST_F(ColmapImageLayoutTest, NerfNestedDuplicateSidecars) {
    if (!has_cuda_device())
        GTEST_SKIP() << "CUDA device required";
    for (const std::string folder : {"images", "images_8", "train", ""}) {
        for (const bool mirror_root : {false, true}) {
            const std::string prefix = mirror_root ? folder : "";
            const auto dataset = temp_dir_ / (folder + std::to_string(mirror_root));
            write_nerf_sidecars(dataset, folder, prefix);
            for (const bool depth : {true, false}) {
                for (const bool enabled : {true, false}) {
                    SCOPED_TRACE(folder + ":" + prefix + ":" + std::to_string(depth) + ":" + std::to_string(enabled));
                    lfs::io::BlenderLoader loader;
                    const auto result = loader.load(dataset, {.load_depths = depth && enabled, .load_normals = !depth && enabled});
                    EXPECT_TRUE(result.has_value()) << result.error().format();
                    if (!result)
                        continue;
                    const auto& cameras = std::get<lfs::io::LoadedScene>(result->data).cameras;
                    ASSERT_EQ(cameras.size(), 2u);
                    for (size_t i = 0; i < cameras.size(); ++i) {
                        EXPECT_EQ(cameras[i]->image_name(), "shared.png");
                        const auto relative = fs::path(prefix) / (i == 0 ? "setA" : "setB") / "shared.png";
                        EXPECT_EQ(cameras[i]->depth_path(), dataset / "depth" / relative);
                        EXPECT_EQ(cameras[i]->normal_path(), dataset / "normal" / relative);
                    }
                }
            }
        }
    }
}

TEST_F(ColmapImageLayoutTest, NerfSidecarLegacyMatchesAndTrueAmbiguity) {
    if (!has_cuda_device())
        GTEST_SKIP() << "CUDA device required";
    for (const bool unique : {true, false}) {
        const auto dataset = temp_dir_ / std::to_string(unique);
        write_nerf_sidecars(dataset, "images_8", "unrelated", unique);
        lfs::io::BlenderLoader loader;
        for (const bool depth : {true, false}) {
            const auto result = loader.load(dataset, {.load_depths = depth, .load_normals = !depth});
            if (!unique) {
                ASSERT_FALSE(result.has_value());
                EXPECT_EQ(result.error().code, lfs::io::ErrorCode::INVALID_DATASET);
            } else {
                ASSERT_TRUE(result.has_value()) << result.error().format();
                for (const auto& camera : std::get<lfs::io::LoadedScene>(result->data).cameras) {
                    EXPECT_EQ(camera->depth_path(), lfs::io::DepthDirCache(dataset).find(camera->image_name()));
                    EXPECT_EQ(camera->normal_path(), lfs::io::NormalDirCache(dataset).find(camera->image_name()));
                }
            }
        }
        if (!unique) {
            const auto disabled = loader.load(dataset, {});
            ASSERT_TRUE(disabled.has_value()) << disabled.error().format();
            for (const auto& camera : std::get<lfs::io::LoadedScene>(disabled->data).cameras) {
                EXPECT_TRUE(camera->depth_path().empty());
                EXPECT_TRUE(camera->normal_path().empty());
            }
            // A root-level match already won over nested duplicates; retain that choice.
            fs::copy_file(dataset / "depth/unrelated/setA/shared.png", dataset / "depth/shared.png");
            fs::copy_file(dataset / "normal/unrelated/setA/shared.png", dataset / "normal/shared.png");
            const auto flat = loader.load(dataset, {.load_depths = true, .load_normals = true});
            ASSERT_TRUE(flat.has_value()) << flat.error().format();
            for (const auto& camera : std::get<lfs::io::LoadedScene>(flat->data).cameras) {
                EXPECT_EQ(camera->depth_path(), dataset / "depth/shared.png");
                EXPECT_EQ(camera->normal_path(), dataset / "normal/shared.png");
            }
        }
    }
}
