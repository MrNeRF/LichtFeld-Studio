/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "io/filesystem_utils.hpp"
#include "io/formats/colmap.hpp"
#include "io/formats/transforms.hpp"
#include "io/loaders/blender_loader.hpp"
#include "io/loaders/colmap_loader.hpp"
#include "training/components/temporal_capture.hpp"
#include "training/dataset.hpp"
#include "training/training_setup.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

    bool has_cuda_device() {
        int device_count = 0;
        return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
    }

    class MissingDatasetImagesTest : public ::testing::Test {
    protected:
        void SetUp() override {
            temp_dir_ = fs::temp_directory_path() / "lfs_missing_dataset_images_test";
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

        void write_bytes(const fs::path& path, const std::vector<char>& bytes) {
            fs::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            ASSERT_TRUE(out.is_open()) << "Failed to open " << path;
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            out.close();
            ASSERT_TRUE(out.good()) << "Failed to write " << path;
        }

        void write_png(const fs::path& path) {
            static constexpr unsigned char png[] = {
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
                0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
                0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00,
                0x0d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x00, 0x01, 0x00, 0x00,
                0x05, 0x00, 0x01, 0x0d, 0x0a, 0x2d, 0xb4, 0x00, 0x00, 0x00, 0x00, 0x49,
                0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82};
            fs::create_directories(path.parent_path());
            std::ofstream out(path, std::ios::binary);
            ASSERT_TRUE(out.is_open()) << "Failed to open " << path;
            out.write(reinterpret_cast<const char*>(png), sizeof(png));
            out.close();
            ASSERT_TRUE(out.good()) << "Failed to write " << path;
        }

        void write_valid_png(const fs::path& path) {
            const unsigned char pixel[] = {64, 128, 192};
            fs::create_directories(path.parent_path());
            ASSERT_TRUE(lfs::core::save_png(path, pixel, 1, 1, 3, 8, 6));
            const auto [decoded, width, height, channels] = lfs::core::load_image(path);
            ASSERT_NE(decoded, nullptr);
            EXPECT_EQ(width, 1);
            EXPECT_EQ(height, 1);
            EXPECT_EQ(channels, 3);
            EXPECT_EQ(decoded[0], pixel[0]);
            EXPECT_EQ(decoded[1], pixel[1]);
            EXPECT_EQ(decoded[2], pixel[2]);
            lfs::core::free_image(decoded);
        }

        void write_colmap_text(const fs::path& dataset_dir, const std::vector<std::string>& image_names) {
            write_text_file(dataset_dir / "cameras.txt", "1 PINHOLE 1 1 1 1 0.5 0.5\n");
            std::ostringstream images;
            for (size_t i = 0; i < image_names.size(); ++i) {
                images << (i + 1) << " 1 0 0 0 0 0 0 1 " << image_names[i] << "\n";
            }
            write_text_file(dataset_dir / "images.txt", images.str());
            fs::create_directories(dataset_dir / "images");
        }

        template <class T>
        void append_pod(std::vector<char>& bytes, const T value) {
            const auto* begin = reinterpret_cast<const char*>(&value);
            bytes.insert(bytes.end(), begin, begin + sizeof(T));
        }

        void write_colmap_binary(const fs::path& dataset_dir, const std::vector<std::string>& image_names) {
            std::vector<char> cameras;
            append_pod(cameras, uint64_t{1});
            append_pod(cameras, uint32_t{1});
            append_pod(cameras, int32_t{1});
            append_pod(cameras, uint64_t{1});
            append_pod(cameras, uint64_t{1});
            append_pod(cameras, 1.0);
            append_pod(cameras, 1.0);
            append_pod(cameras, 0.5);
            append_pod(cameras, 0.5);
            write_bytes(dataset_dir / "cameras.bin", cameras);

            std::vector<char> images;
            append_pod(images, static_cast<uint64_t>(image_names.size()));
            for (size_t i = 0; i < image_names.size(); ++i) {
                append_pod(images, static_cast<uint32_t>(i + 1));
                append_pod(images, 1.0);
                append_pod(images, 0.0);
                append_pod(images, 0.0);
                append_pod(images, 0.0);
                append_pod(images, 0.0);
                append_pod(images, 0.0);
                append_pod(images, 0.0);
                append_pod(images, uint32_t{1});
                images.insert(images.end(), image_names[i].begin(), image_names[i].end());
                images.push_back('\0');
                append_pod(images, uint64_t{0});
            }
            write_bytes(dataset_dir / "images.bin", images);
            fs::create_directories(dataset_dir / "images");
        }

        void write_transforms(const fs::path& dataset_dir, const std::vector<std::string>& image_names) {
            const nlohmann::json identity = {
                {1.0, 0.0, 0.0, 0.0},
                {0.0, 1.0, 0.0, 0.0},
                {0.0, 0.0, 1.0, 0.0},
                {0.0, 0.0, 0.0, 1.0},
            };
            nlohmann::json frames = nlohmann::json::array();
            for (const auto& name : image_names) {
                frames.push_back({
                    {"file_path", name},
                    {"transform_matrix", identity},
                });
            }
            nlohmann::json transforms = {
                {"w", 1},
                {"h", 1},
                {"fl_x", 1.0},
                {"fl_y", 1.0},
                {"cx", 0.5},
                {"cy", 0.5},
                {"frames", frames},
            };
            write_text_file(dataset_dir / "transforms.json", transforms.dump());
        }

        void expect_partial_missing(
            const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras,
            const std::vector<std::string>& warnings,
            const std::string& missing_name,
            const std::string& present_name) {
            ASSERT_EQ(cameras.size(), 2u);
            std::vector<std::string> missing;
            std::vector<std::string> present;
            for (const auto& camera : cameras) {
                if (camera->has_image()) {
                    present.push_back(camera->image_name());
                } else {
                    missing.push_back(camera->image_name());
                }
            }
            ASSERT_EQ(missing.size(), 1u);
            EXPECT_EQ(missing.front(), missing_name);
            ASSERT_EQ(present.size(), 1u);
            EXPECT_EQ(present.front(), present_name);

            ASSERT_FALSE(warnings.empty());
            bool found_warning = false;
            for (const auto& warning : warnings) {
                if (warning.find(missing_name) != std::string::npos &&
                    warning.find("missing") != std::string::npos) {
                    found_warning = true;
                }
                EXPECT_EQ(warning.find(present_name), std::string::npos);
            }
            EXPECT_TRUE(found_warning);

            lfs::training::DatasetConfig config;
            lfs::training::CameraDataset dataset(cameras, config, lfs::training::CameraDataset::Split::ALL);
            EXPECT_EQ(dataset.size(), 1u);
            EXPECT_EQ(dataset.get_camera(0)->image_name(), present_name);
            EXPECT_EQ(dataset.get_cameras().size(), 2u);
        }

        std::shared_ptr<lfs::core::Camera> make_scene_camera(
            const std::string& name,
            const fs::path& image_path,
            const int uid) {
            const auto empty_distortion = lfs::core::Tensor::zeros(
                {0}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
            return std::make_shared<lfs::core::Camera>(
                lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
                lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
                1.0f, 1.0f, 0.5f, 0.5f, empty_distortion, empty_distortion,
                lfs::core::CameraModelType::PINHOLE, name, image_path,
                fs::path{}, 1, 1, uid);
        }

        lfs::core::Camera* camera_by_name(
            lfs::core::Scene& scene,
            const std::string& name) {
            for (const auto& camera : scene.getAllCameras()) {
                if (camera && camera->image_name() == name) {
                    return camera.get();
                }
            }
            return nullptr;
        }

        fs::path temp_dir_;
    };

} // namespace

TEST_F(MissingDatasetImagesTest, ColmapTextLoadsWhenOneImageIsMissing) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "colmap_text";
    write_colmap_text(dataset_dir, {"present.png", "missing.png"});
    write_png(dataset_dir / "images" / "present.png");

    auto result = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);
    std::vector<std::string> warnings;
    for (const auto& diagnostic : result->warnings) {
        warnings.push_back(diagnostic.message);
        EXPECT_EQ(diagnostic.code, lfs::ErrorCode::NotFound);
    }
    ASSERT_NO_FATAL_FAILURE(expect_partial_missing(cameras, warnings, "missing.png", "present.png"));
}

TEST_F(MissingDatasetImagesTest, ColmapTextReportsUnreadableImageWithoutChangingCameras) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "colmap_unreadable";
    write_colmap_text(dataset_dir, {"present.png", "unreadable.png"});
    write_png(dataset_dir / "images" / "present.png");
    write_text_file(dataset_dir / "images" / "unreadable.png", "");

    lfs::io::ColmapLoader loader;
    auto result = loader.load(dataset_dir, {});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
    ASSERT_NE(scene, nullptr);
    ASSERT_EQ(scene->cameras.size(), 2u);
    EXPECT_TRUE(scene->cameras[0]->has_image());
    EXPECT_TRUE(scene->cameras[1]->has_image());
    EXPECT_TRUE(std::any_of(result->warnings.begin(), result->warnings.end(), [](const auto& warning) {
        return warning.find("unreadable.png") != std::string::npos;
    }));

    lfs::training::DatasetConfig config;
    lfs::training::CameraDataset training(scene->cameras, config,
                                          lfs::training::CameraDataset::Split::ALL);
    EXPECT_EQ(training.size(), 2u);
}

TEST_F(MissingDatasetImagesTest, ColmapTextAllMissingFails) {
    const fs::path dataset_dir = temp_dir_ / "colmap_text_all_missing";
    write_colmap_text(dataset_dir, {"missing_a.png", "missing_b.png"});

    auto result = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::EMPTY_DATASET);
    EXPECT_NE(result.error().message.find("All 2 dataset image files are missing"), std::string::npos);
    EXPECT_NE(result.error().message.find("missing_a.png"), std::string::npos);
}

TEST_F(MissingDatasetImagesTest, ColmapTextValidationAllowsPartialMissing) {
    const fs::path dataset_dir = temp_dir_ / "colmap_text_validate";
    write_colmap_text(dataset_dir, {"present.png", "missing.png"});
    write_png(dataset_dir / "images" / "present.png");

    auto result = lfs::io::validate_colmap_dataset_layout(dataset_dir, "images");
    ASSERT_TRUE(result.has_value()) << result.error().format();
}

TEST_F(MissingDatasetImagesTest, ColmapTextStillFailsWhenImagesFolderIsMissing) {
    const fs::path dataset_dir = temp_dir_ / "colmap_text_no_folder";
    write_text_file(dataset_dir / "cameras.txt", "1 PINHOLE 1 1 1 1 0.5 0.5\n");
    write_text_file(dataset_dir / "images.txt", "1 1 0 0 0 0 0 0 1 missing.png\n");

    auto result = lfs::io::validate_colmap_dataset_layout(dataset_dir, "images");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::PATH_NOT_FOUND);
}

TEST_F(MissingDatasetImagesTest, ColmapTextResolvesMissingAgainstLoadResolutionFolder) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "colmap_text_images_2";
    write_colmap_text(dataset_dir, {"present.png", "missing.png"});
    // images_2 applies scale_factor 2; 1x1 cameras become 0x0 and are skipped.
    write_text_file(dataset_dir / "cameras.txt", "1 PINHOLE 2 2 1 1 0.5 0.5\n");
    write_png(dataset_dir / "images" / "present.png");
    write_png(dataset_dir / "images" / "missing.png");
    write_png(dataset_dir / "images_2" / "present.png");

    auto full_result = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images");
    ASSERT_TRUE(full_result.has_value()) << full_result.error().format();
    EXPECT_TRUE(full_result->warnings.empty());

    auto scaled_result = lfs::io::read_colmap_cameras_and_images_text(dataset_dir, "images_2");
    ASSERT_TRUE(scaled_result.has_value()) << scaled_result.error().format();
    const auto& cameras = std::get<0>(scaled_result->value);
    std::vector<std::string> warnings;
    for (const auto& diagnostic : scaled_result->warnings) {
        warnings.push_back(diagnostic.message);
    }
    ASSERT_NO_FATAL_FAILURE(expect_partial_missing(cameras, warnings, "missing.png", "present.png"));
}

TEST_F(MissingDatasetImagesTest, ColmapBinaryLoadsWhenOneImageIsMissing) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "colmap_bin";
    write_colmap_binary(dataset_dir, {"present.png", "missing.png"});
    write_png(dataset_dir / "images" / "present.png");

    auto result = lfs::io::read_colmap_cameras_and_images(dataset_dir, "images");
    ASSERT_TRUE(result.has_value()) << result.error().format();

    const auto& cameras = std::get<0>(result->value);
    std::vector<std::string> warnings;
    for (const auto& diagnostic : result->warnings) {
        warnings.push_back(diagnostic.message);
        EXPECT_EQ(diagnostic.code, lfs::ErrorCode::NotFound);
    }
    ASSERT_NO_FATAL_FAILURE(expect_partial_missing(cameras, warnings, "missing.png", "present.png"));
}

TEST_F(MissingDatasetImagesTest, ColmapBinaryAllMissingFails) {
    const fs::path dataset_dir = temp_dir_ / "colmap_bin_all_missing";
    write_colmap_binary(dataset_dir, {"missing_a.png", "missing_b.png"});

    auto result = lfs::io::read_colmap_cameras_and_images(dataset_dir, "images");
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::EMPTY_DATASET);
    EXPECT_NE(result.error().message.find("All 2 dataset image files are missing"), std::string::npos);
}

TEST_F(MissingDatasetImagesTest, ColmapLoaderReportsMissingSet) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "colmap_loader";
    write_colmap_text(dataset_dir, {"present.png", "missing.png"});
    write_png(dataset_dir / "images" / "present.png");

    lfs::io::ColmapLoader loader;
    auto result = loader.load(dataset_dir, {});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
    ASSERT_NE(scene, nullptr);
    ASSERT_NO_FATAL_FAILURE(expect_partial_missing(scene->cameras, result->warnings, "missing.png", "present.png"));
}

TEST_F(MissingDatasetImagesTest, TransformsLoadsWhenOneImageIsMissing) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "transforms";
    write_transforms(dataset_dir, {"present.png", "missing.png"});
    write_png(dataset_dir / "present.png");

    lfs::io::BlenderLoader loader;
    auto result = loader.load(dataset_dir, {});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
    ASSERT_NE(scene, nullptr);
    ASSERT_NO_FATAL_FAILURE(expect_partial_missing(scene->cameras, result->warnings, "missing.png", "present.png"));
}

TEST_F(MissingDatasetImagesTest, TemporalCaptureLoadsObservationsAtTheirSourceTimes) {
    if (!has_cuda_device())
        GTEST_SKIP() << "CUDA device required";

    const auto first = temp_dir_ / "frames" / "000000" / "dataset";
    const auto second = temp_dir_ / "frames" / "000001" / "dataset";
    for (const auto& dataset : {first, second}) {
        write_transforms(dataset, {"view_a.png", "view_b.png"});
        write_valid_png(dataset / "view_a.png");
        write_valid_png(dataset / "view_b.png");
    }
    write_text_file(first / "pointcloud.ply", "ply\nformat ascii 1.0\nelement vertex 1\n"
                                              "property float x\nproperty float y\nproperty float z\n"
                                              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                                              "end_header\n1 2 3 128 128 128\n");
    nlohmann::json moved_views;
    {
        std::ifstream transforms(second / "transforms.json");
        transforms >> moved_views;
    }
    for (auto& view : moved_views["frames"])
        view["transform_matrix"][0][3] = 0.25;
    write_text_file(second / "transforms.json", moved_views.dump());
    const std::array frames{lfs::training::TemporalCaptureFrame{-2, 0.0, first},
                            lfs::training::TemporalCaptureFrame{0, 1.0 / 12.0, second}};
    lfs::core::param::TrainingParameters params;
    const auto loaded = lfs::training::loadTemporalTrainingCapture(params, frames);
    ASSERT_TRUE(loaded.has_value()) << loaded.error().user_message();
    ASSERT_EQ(loaded->size(), 2u);
    EXPECT_EQ(loaded->front().frame, -2);
    EXPECT_DOUBLE_EQ(loaded->back().seconds, 1.0 / 12.0);
    ASSERT_EQ(loaded->front().capture.cameras.size(), 2u);
    ASSERT_EQ(loaded->back().capture.cameras.size(), 2u);
    ASSERT_NE(loaded->front().capture.point_cloud, nullptr);
    ASSERT_EQ(loaded->front().capture.point_cloud->size(), 1);
    const auto seed = loaded->front().capture.point_cloud->means.cpu();
    EXPECT_FLOAT_EQ(seed.ptr<float>()[0], 1.0f);
    EXPECT_FLOAT_EQ(seed.ptr<float>()[1], -2.0f);
    EXPECT_FLOAT_EQ(seed.ptr<float>()[2], -3.0f);
    EXPECT_EQ(loaded->back().capture.point_cloud, nullptr);
    EXPECT_EQ(loaded->front().capture.cameras.front()->image_name(), loaded->back().capture.cameras.front()->image_name());
    EXPECT_FLOAT_EQ(loaded->front().capture.cameras.front()->cam_position().cpu().ptr<float>()[0], 0.0f);
    EXPECT_FLOAT_EQ(loaded->back().capture.cameras.front()->cam_position().cpu().ptr<float>()[0], 0.25f);

    write_text_file(second / "pointcloud.ply", "ply\nformat ascii 1.0\nelement vertex 3\n"
                                               "property float x\nproperty float y\nproperty float z\n"
                                               "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                                               "end_header\n4 2 3 128 128 128\n5 2 3 128 128 128\n6 2 3 128 128 128\n");
    auto seeded = lfs::training::loadTemporalTrainingCapture(params, frames);
    ASSERT_TRUE(seeded) << seeded.error().user_message();
    params.optimization.strategy = "mcmc";
    params.optimization.max_cap = 3;
    const auto prepared = lfs::training::prepareTemporalTrainingInput(params, std::move(*seeded));
    ASSERT_TRUE(prepared) << prepared.error().user_message();
    ASSERT_EQ(prepared->motion.size(), 3u);
    const auto means = prepared->scene->getTrainingModel()->means().cpu();
    for (size_t row = 0; row < prepared->motion.size(); ++row) {
        const auto& motion = prepared->motion[row];
        EXPECT_DOUBLE_EQ(motion.anchor.x, means.ptr<float>()[3 * row]);
        EXPECT_DOUBLE_EQ(motion.anchor.y, -2.0);
        EXPECT_DOUBLE_EQ(motion.anchor.z, -3.0);
        EXPECT_DOUBLE_EQ(motion.center_seconds, motion.anchor.x == 1.0 ? 0.0 : 1.0 / 12.0);
        EXPECT_NEAR(std::exp(motion.log_duration), 1.0 / 12.0, 1e-12);
    }
    std::set<int> observation_ids;
    for (const auto& camera : prepared->scene->getActiveCameras()) {
        observation_ids.insert(camera->uid());
        ASSERT_TRUE(camera->capture_seconds());
        EXPECT_DOUBLE_EQ(*camera->capture_seconds(),
                         camera->image_path().parent_path() == first ? 0.0 : 1.0 / 12.0);
    }
    EXPECT_EQ(observation_ids.size(), 4u);

    params.temporal_training = true;
    params.dataset.data_path = temp_dir_ / "sequence.json";
    write_text_file(params.dataset.data_path, R"({"frames":[
        {"frame":-2,"seconds":0,"dataset":"frames/000000/dataset"},
        {"frame":0,"seconds":0.08333333333333333,"dataset":"frames/000001/dataset"}]})");
    auto selected = prepared->scene->getActiveCameras();
    std::erase_if(selected, [&](const auto& camera) {
        return camera->image_name() != loaded->front().capture.cameras.front()->image_name();
    });
    ASSERT_EQ(selected.size(), 2u);
    selected.front()->rebase_asset_paths(temp_dir_, temp_dir_ / ".");
    auto subset = lfs::training::loadSelectedTemporalTrainingCapture(params, selected, false);
    ASSERT_TRUE(subset) << subset.error().user_message();
    ASSERT_EQ(subset->size(), 2u);
    for (const auto& frame : *subset) {
        ASSERT_EQ(frame.capture.cameras.size(), 1u);
        EXPECT_EQ(frame.capture.cameras.front()->image_name(), selected.front()->image_name());
    }
    selected.push_back(selected.front());
    EXPECT_FALSE(lfs::training::loadSelectedTemporalTrainingCapture(params, selected, false));
    selected.pop_back();
    const auto saved_time = selected.back()->capture_seconds();
    selected.back()->set_capture_seconds(2.0);
    auto missing_time = lfs::training::loadSelectedTemporalTrainingCapture(params, selected, false);
    ASSERT_FALSE(missing_time);
    EXPECT_NE(missing_time.error().user_message().find("absent from the manifest"), std::string_view::npos);
    selected.back()->set_capture_seconds(saved_time);
    selected.back()->rebase_asset_paths(temp_dir_, temp_dir_ / "moved");
    auto missing_image = lfs::training::loadSelectedTemporalTrainingCapture(params, selected, false);
    ASSERT_FALSE(missing_image);
    EXPECT_NE(missing_image.error().user_message().find("absent from capture frame"), std::string_view::npos);
    selected.back()->set_capture_seconds(std::nullopt);
    EXPECT_FALSE(lfs::training::loadSelectedTemporalTrainingCapture(params, selected, false));
    lfs::io::LoadResult invalid;
    invalid.data = lfs::io::LoadedScene{selected, nullptr};
    lfs::core::Scene unchanged;
    const auto nodes = unchanged.getNodeCount();
    auto applied = lfs::training::applyLoadResultToScene(params, unchanged, std::move(invalid));
    ASSERT_FALSE(applied);
    EXPECT_NE(applied.error().find(lfs::core::path_to_utf8(selected.back()->image_path().filename())), std::string::npos);
    EXPECT_EQ(unchanged.getNodeCount(), nodes);

    ASSERT_TRUE(lfs::core::native_fs::remove(second / "view_b.png"));
    const auto incomplete = lfs::training::loadTemporalTrainingCapture(params, frames);
    EXPECT_FALSE(incomplete);
}

TEST_F(MissingDatasetImagesTest, SynchronizedColmapFollowsSymlinkedCamerasAndValidatesLayout) {
    const fs::path root = temp_dir_ / "sync_colmap";
    const fs::path sparse = root / "sparse" / "0";
    write_text_file(sparse / "cameras.txt", "1 PINHOLE 1 1 1 1 0.5 0.5\n");
    write_text_file(sparse / "images.txt",
                    "1 1 0 0 0 0 0 0 1 cam01.png\n\n"
                    "2 1 0 0 0 1 0 0 1 cam02.png\n\n");
    write_text_file(sparse / "points3D.txt", "1 0 0 1 255 255 255 0\n");

    const fs::path external_cam01 = temp_dir_ / "external_cam01";
    write_png(external_cam01 / "0000.png");
    write_png(external_cam01 / "0001.png");
    fs::create_directories(root / "images");
#ifndef _WIN32
    fs::create_directory_symlink(external_cam01, root / "images" / "cam01");
#else
    write_png(root / "images" / "cam01" / "0000.png");
    write_png(root / "images" / "cam01" / "0001.png");
#endif
    write_png(root / "images" / "cam02" / "0000.png");
    write_png(root / "images" / "cam02" / "0001.png");

    // Verify symlink loops do not hang RecursiveFileCache.
#ifndef _WIN32
    fs::create_directory_symlink(root / "images", root / "images" / "loop_dir");
#endif

    const fs::path timestamps = root / "frame_timestamps.json";
    write_text_file(timestamps, R"({
        "logical_origin_timestamp_ns": 0,
        "cameras": {
            "cam01": {"timestamp_ns": [0, 100000000]},
            "cam02": {"timestamp_ns": [0, 100000000]}
        }
    })");

    const auto parsed = lfs::training::read_temporal_capture(timestamps, root);
    ASSERT_TRUE(parsed) << parsed.error().user_message();
    ASSERT_EQ(parsed->size(), 2u);
    EXPECT_TRUE(parsed->front().colmap);

    // Symlink loop directory inside images/ is not a camera; remove it before full sync COLMAP load.
#ifndef _WIN32
    {
        lfs::io::RecursiveFileCache cache(root / "images");
        EXPECT_TRUE(cache.lookup("cam01/0000.png").found());
        EXPECT_TRUE(cache.lookup("cam02/0001.png").found());
    }
    fs::remove(root / "images" / "loop_dir");
#endif

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = timestamps;
    params.temporal_training = true;
    const auto loaded = lfs::training::loadTemporalTrainingCapture(params, *parsed);
    ASSERT_TRUE(loaded) << loaded.error().user_message();
    ASSERT_EQ(loaded->size(), 2u);
    EXPECT_EQ(loaded->at(0).capture.cameras.size(), 2u);
    EXPECT_EQ(loaded->at(1).capture.cameras.size(), 2u);

    // Frame count mismatch across cameras is rejected cleanly.
    write_png(root / "images" / "cam02" / "0002.png");
    const auto mismatched = lfs::training::loadTemporalTrainingCapture(params, *parsed);
    EXPECT_FALSE(mismatched);
    fs::remove(root / "images" / "cam02" / "0002.png");

    // Non-numeric frame filenames are rejected cleanly.
    write_png(root / "images" / "cam02" / "badname.png");
    const auto non_numeric = lfs::training::loadTemporalTrainingCapture(params, *parsed);
    EXPECT_FALSE(non_numeric);
    fs::remove(root / "images" / "cam02" / "badname.png");
}

TEST_F(MissingDatasetImagesTest, TransformsImagePathResolvesUppercasePngWithoutExtension) {
    const fs::path dataset_dir = temp_dir_ / "uppercase_png";
    write_text_file(dataset_dir / "images_8/frame-one.PNG", "image");
    write_text_file(dataset_dir / "images_8/frame-two.PNG", "image");

    EXPECT_TRUE(lfs::core::native_fs::equivalent(
        lfs::io::GetTransformImagePath(dataset_dir, "images_8/frame-one"), dataset_dir / "images_8/frame-one.PNG"));
    EXPECT_TRUE(lfs::core::native_fs::equivalent(
        lfs::io::GetTransformImagePath(dataset_dir, "images_8/frame-two"), dataset_dir / "images_8/frame-two.PNG"));
    EXPECT_TRUE(lfs::core::native_fs::equivalent(
        lfs::io::GetTransformImagePath(dataset_dir, "images_8\\frame-one"), dataset_dir / "images_8/frame-one.PNG"));
}

TEST_F(MissingDatasetImagesTest, TransformsImagePathKeepsExistingResolutionPrecedence) {
    const fs::path dataset_dir = temp_dir_ / "path_precedence";
    write_text_file(dataset_dir / "frame", "image");
    write_text_file(dataset_dir / "frame.png", "image");
    write_text_file(dataset_dir / "frame.PNG", "image");
    write_text_file(dataset_dir / "images/frame", "image");
    write_text_file(dataset_dir / "photo.JPG", "image");

    EXPECT_EQ(lfs::io::GetTransformImagePath(dataset_dir, "frame"), dataset_dir / "images/frame");
    fs::remove(dataset_dir / "images/frame");
    EXPECT_EQ(lfs::io::GetTransformImagePath(dataset_dir, "frame"), dataset_dir / "frame.png");
    fs::remove(dataset_dir / "frame.png");
    EXPECT_EQ(lfs::io::GetTransformImagePath(dataset_dir, "frame"), dataset_dir / "frame");
    EXPECT_EQ(lfs::io::GetTransformImagePath(dataset_dir, "frame.PNG"), dataset_dir / "frame.PNG");
    EXPECT_EQ(lfs::io::GetTransformImagePath(dataset_dir, "photo"), dataset_dir / "photo");
    EXPECT_EQ(lfs::io::GetTransformImagePath(dataset_dir, "missing"), dataset_dir / "missing");
}

TEST_F(MissingDatasetImagesTest, TransformsReportsUnreadableImageWithoutChangingCameras) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "transforms_unreadable";
    write_transforms(dataset_dir, {"present.png", "unreadable.png"});
    write_png(dataset_dir / "present.png");
    write_text_file(dataset_dir / "unreadable.png", "non-image bytes");

    lfs::io::BlenderLoader loader;
    auto result = loader.load(dataset_dir, {});
    ASSERT_TRUE(result.has_value()) << result.error().format();
    auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
    ASSERT_NE(scene, nullptr);
    ASSERT_EQ(scene->cameras.size(), 2u);
    EXPECT_TRUE(scene->cameras[0]->has_image());
    EXPECT_TRUE(scene->cameras[1]->has_image());
    EXPECT_TRUE(std::any_of(result->warnings.begin(), result->warnings.end(), [](const auto& warning) {
        return warning.find("unreadable.png") != std::string::npos;
    }));

    lfs::training::DatasetConfig config;
    lfs::training::CameraDataset training(scene->cameras, config,
                                          lfs::training::CameraDataset::Split::ALL);
    EXPECT_EQ(training.size(), 2u);
}

TEST_F(MissingDatasetImagesTest, TransformsMislabelledPngProbeAvoidsPixelDecode) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path dataset_dir = temp_dir_ / "transforms_mislabelled_png";
    write_transforms(dataset_dir, {"first.jpg", "second.jpg", "third.jpg", "broken.jpg"});
    for (const auto* name : {"first.jpg", "second.jpg", "third.jpg"})
        write_valid_png(dataset_dir / name);
    write_text_file(dataset_dir / "broken.jpg", "not an image");

    const auto decodes_before = lfs::core::image_info_full_decode_count_for_testing();
    lfs::io::BlenderLoader loader;
    auto result = loader.load(dataset_dir, {});
    const auto decode_count = lfs::core::image_info_full_decode_count_for_testing() - decodes_before;

    ASSERT_TRUE(result.has_value()) << result.error().format();
    auto* scene = std::get_if<lfs::io::LoadedScene>(&result->data);
    ASSERT_NE(scene, nullptr);
    EXPECT_EQ(scene->cameras.size(), 4u);
    for (const auto* name : {"first.jpg", "second.jpg", "third.jpg"}) {
        EXPECT_FALSE(std::any_of(result->warnings.begin(), result->warnings.end(), [name](const auto& warning) {
            return warning.find(name) != std::string::npos;
        }));
    }
    EXPECT_TRUE(std::any_of(result->warnings.begin(), result->warnings.end(), [](const auto& warning) {
        return warning.find("broken.jpg") != std::string::npos;
    }));
    EXPECT_EQ(decode_count, 0u);
}

TEST_F(MissingDatasetImagesTest, TransformsAllMissingFails) {
    const fs::path dataset_dir = temp_dir_ / "transforms_all_missing";
    write_transforms(dataset_dir, {"missing_a.png", "missing_b.png"});

    lfs::io::BlenderLoader loader;
    auto result = loader.load(dataset_dir, {});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::EMPTY_DATASET);
    EXPECT_NE(result.error().message.find("All 2 dataset image files are missing"), std::string::npos);
}

TEST_F(MissingDatasetImagesTest, TransformsValidateOnlyAllMissingFails) {
    const fs::path dataset_dir = temp_dir_ / "transforms_validate_all_missing";
    write_transforms(dataset_dir, {"missing_a.png", "missing_b.png"});

    lfs::io::BlenderLoader loader;
    auto result = loader.load(dataset_dir, {.validate_only = true});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, lfs::io::ErrorCode::EMPTY_DATASET);
}

TEST_F(MissingDatasetImagesTest, TransformsRawReaderKeepsMissingCameraRecords) {
    const fs::path dataset_dir = temp_dir_ / "transforms_raw";
    write_transforms(dataset_dir, {"present.png", "missing.png"});
    write_png(dataset_dir / "present.png");

    auto [cameras, center, splits] =
        lfs::io::read_transforms_cameras_and_images(dataset_dir / "transforms.json", {});
    (void)center;
    (void)splits;
    ASSERT_EQ(cameras.size(), 2u);
    EXPECT_TRUE(cameras[0]._has_image);
    EXPECT_FALSE(cameras[1]._has_image);
    EXPECT_EQ(cameras[1]._image_name, "missing.png");
}

TEST_F(MissingDatasetImagesTest, RevalidateMarksDeletedImageMissing) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    write_png(temp_dir_ / "present.png");
    write_png(temp_dir_ / "missing.png");

    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 2);
    ASSERT_NE(group, lfs::core::NULL_NODE);
    ASSERT_NE(scene.addCamera("present.png", group,
                              make_scene_camera("present.png", temp_dir_ / "present.png", 0)),
              lfs::core::NULL_NODE);
    ASSERT_NE(scene.addCamera("missing.png", group,
                              make_scene_camera("missing.png", temp_dir_ / "missing.png", 1)),
              lfs::core::NULL_NODE);

    fs::remove(temp_dir_ / "missing.png");
    const auto missing = scene.revalidateCameraImagePresence();
    ASSERT_EQ(missing.size(), 1u);
    EXPECT_EQ(missing.front(), "missing.png");

    auto* present = camera_by_name(scene, "present.png");
    auto* deleted = camera_by_name(scene, "missing.png");
    ASSERT_NE(present, nullptr);
    ASSERT_NE(deleted, nullptr);
    EXPECT_TRUE(present->has_image());
    EXPECT_FALSE(deleted->has_image());

    lfs::training::DatasetConfig config;
    lfs::training::CameraDataset dataset(
        scene.getAllCameras(), config, lfs::training::CameraDataset::Split::ALL);
    EXPECT_EQ(dataset.size(), 1u);
    EXPECT_EQ(dataset.get_camera(0)->image_name(), "present.png");
    EXPECT_EQ(dataset.get_cameras().size(), 2u);
}

TEST_F(MissingDatasetImagesTest, RevalidateIncludesRestoredImage) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    write_png(temp_dir_ / "present.png");

    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 2);
    ASSERT_NE(group, lfs::core::NULL_NODE);
    ASSERT_NE(scene.addCamera("present.png", group,
                              make_scene_camera("present.png", temp_dir_ / "present.png", 0)),
              lfs::core::NULL_NODE);
    auto restored = make_scene_camera("restored.png", temp_dir_ / "restored.png", 1);
    restored->set_has_image(false);
    ASSERT_NE(scene.addCamera("restored.png", group, restored), lfs::core::NULL_NODE);

    write_png(temp_dir_ / "restored.png");
    const auto missing = scene.revalidateCameraImagePresence();
    EXPECT_TRUE(missing.empty());

    auto* present = camera_by_name(scene, "present.png");
    auto* included = camera_by_name(scene, "restored.png");
    ASSERT_NE(present, nullptr);
    ASSERT_NE(included, nullptr);
    EXPECT_TRUE(present->has_image());
    EXPECT_TRUE(included->has_image());

    lfs::training::DatasetConfig config;
    lfs::training::CameraDataset dataset(
        scene.getAllCameras(), config, lfs::training::CameraDataset::Split::ALL);
    EXPECT_EQ(dataset.size(), 2u);
    EXPECT_EQ(dataset.get_cameras().size(), 2u);
}

TEST_F(MissingDatasetImagesTest, RevalidateAllMissingExcludesEveryCamera) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 2);
    ASSERT_NE(group, lfs::core::NULL_NODE);
    ASSERT_NE(scene.addCamera("missing_a.png", group,
                              make_scene_camera("missing_a.png", temp_dir_ / "missing_a.png", 0)),
              lfs::core::NULL_NODE);
    ASSERT_NE(scene.addCamera("missing_b.png", group,
                              make_scene_camera("missing_b.png", temp_dir_ / "missing_b.png", 1)),
              lfs::core::NULL_NODE);

    const auto missing = scene.revalidateCameraImagePresence();
    ASSERT_EQ(missing.size(), 2u);

    for (const auto& camera : scene.getAllCameras()) {
        ASSERT_NE(camera, nullptr);
        EXPECT_FALSE(camera->has_image());
    }

    lfs::training::DatasetConfig config;
    lfs::training::CameraDataset dataset(
        scene.getAllCameras(), config, lfs::training::CameraDataset::Split::ALL);
    EXPECT_EQ(dataset.size(), 0u);
    EXPECT_EQ(dataset.get_cameras().size(), 2u);
    EXPECT_TRUE(scene.hasTrainingData());
}

namespace {
    class BlenderSeedPathTest : public MissingDatasetImagesTest {
    protected:
        void SetUp() override {
            MissingDatasetImagesTest::SetUp();
            if (!has_cuda_device()) {
                GTEST_SKIP() << "CUDA device required";
            }
            write_transforms(temp_dir_, {"present.png"});
            write_png(temp_dir_ / "present.png");
            std::ifstream input(temp_dir_ / "transforms.json");
            transforms_ = nlohmann::json::parse(input);
            write_seed(temp_dir_ / "seed" / "points.ply");
        }

        void write_seed(const fs::path& path, int count = 4) {
            std::ostringstream ply;
            ply << "ply\nformat ascii 1.0\nelement vertex " << count
                << "\nproperty float x\nproperty float y\nproperty float z"
                   "\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
            for (int i = 0; i < count; ++i)
                ply << i << " 2 3 10 20 30\n";
            write_text_file(path, ply.str());
        }

        auto load_seed(const nlohmann::json& path) {
            auto json = transforms_;
            if (!path.is_null())
                json["ply_file_path"] = path;
            write_text_file(temp_dir_ / "transforms.json", json.dump());
            lfs::io::BlenderLoader loader;
            return loader.load(temp_dir_, {});
        }

        void expect_seed(const nlohmann::json& path, int count = 4) {
            auto result = load_seed(path);
            ASSERT_TRUE(result.has_value()) << result.error().format();
            const auto& scene = std::get<lfs::io::LoadedScene>(result->data);
            ASSERT_EQ(scene.cameras.size(), 1u);
            ASSERT_NE(scene.point_cloud, nullptr);
            ASSERT_EQ(scene.point_cloud->size(), count);
            EXPECT_TRUE(result->warnings.empty());
            // The seed remains in the existing transforms-to-COLMAP world frame.
            const auto means = scene.point_cloud->means.cpu().to_vector();
            const auto colors = scene.point_cloud->colors.to(lfs::core::DataType::Float32).cpu().to_vector();
            for (int i = 0; i < count; ++i) {
                EXPECT_FLOAT_EQ(means[3 * i], i);
                EXPECT_FLOAT_EQ(means[3 * i + 1], -2);
                EXPECT_FLOAT_EQ(means[3 * i + 2], -3);
                EXPECT_EQ(colors[3 * i], 10);
                EXPECT_EQ(colors[3 * i + 1], 20);
                EXPECT_EQ(colors[3 * i + 2], 30);
            }
        }

        void expect_unusable_normalized_seed_fallback() {
            write_seed(temp_dir_ / "pointcloud.ply", 2);
            expect_seed(R"(seed\points.ply)", 2);
            fs::remove(temp_dir_ / "pointcloud.ply");

            const auto reference = load_seed("missing.ply");
            ASSERT_TRUE(reference.has_value()) << reference.error().format();
            const auto result = load_seed(R"(seed\points.ply)");
            ASSERT_TRUE(result.has_value()) << result.error().format();
            const auto& expected = std::get<lfs::io::LoadedScene>(reference->data);
            const auto& actual = std::get<lfs::io::LoadedScene>(result->data);
            ASSERT_EQ(actual.cameras.size(), 1u);
            ASSERT_NE(actual.point_cloud, nullptr);
            EXPECT_EQ(actual.point_cloud->size(), 10000);
            EXPECT_EQ(result->warnings, reference->warnings);
            EXPECT_EQ(actual.point_cloud->means.cpu().to_vector(),
                      expected.point_cloud->means.cpu().to_vector());
            EXPECT_EQ(actual.point_cloud->colors.to(lfs::core::DataType::Float32).cpu().to_vector(),
                      expected.point_cloud->colors.to(lfs::core::DataType::Float32).cpu().to_vector());
        }

        nlohmann::json transforms_;
    };
} // namespace

TEST_F(BlenderSeedPathTest, WindowsAndMixedSeparators) {
    for (const auto* path : {R"(seed\points.ply)", R"(seed\\points.ply)", R"(.\seed/points.ply)"}) {
        SCOPED_TRACE(path);
        expect_seed(path);
    }
}

TEST_F(BlenderSeedPathTest, ForwardAbsoluteAndUnicodePaths) {
    expect_seed("seed/points.ply");
    expect_seed(lfs::core::path_to_utf8(temp_dir_ / "seed" / "points.ply"));
    const auto unicode_path = lfs::core::utf8_to_path("seed/nuage é.ply");
    fs::copy_file(temp_dir_ / "seed" / "points.ply", temp_dir_ / unicode_path);
    expect_seed(lfs::core::path_to_utf8(unicode_path));
}

TEST_F(BlenderSeedPathTest, WindowsSeparatorsWithUnicode) {
    fs::copy_file(temp_dir_ / "seed" / "points.ply",
                  temp_dir_ / lfs::core::utf8_to_path("seed/nuage é.ply"));
    expect_seed("seed\\nuage é.ply");
}

TEST_F(BlenderSeedPathTest, DefaultAndMissingReferenceFallback) {
    write_seed(temp_dir_ / "pointcloud.ply", 2);
    for (const auto& path : {nlohmann::json(), nlohmann::json("missing.ply"),
                             nlohmann::json(42)}) {
        SCOPED_TRACE(path.dump());
        expect_seed(path, 2);
    }
    expect_seed("seed/points.ply");
}

TEST_F(BlenderSeedPathTest, WindowsReferencePrecedesDefault) {
    write_seed(temp_dir_ / "pointcloud.ply", 2);
    expect_seed(R"(seed\points.ply)");
}

TEST_F(BlenderSeedPathTest, InvalidNativeSeedRetainsExistingError) {
    write_seed(temp_dir_ / "pointcloud.ply", 2);
    write_text_file(temp_dir_ / "seed" / "points.ply", "not a PLY file\n");
    const auto result = load_seed("seed/points.ply");
    EXPECT_FALSE(result.has_value());
}

TEST_F(BlenderSeedPathTest, MissingSeedStillUsesRandomInitialization) {
    auto result = load_seed("missing.ply");
    ASSERT_TRUE(result.has_value()) << result.error().format();
    const auto& scene = std::get<lfs::io::LoadedScene>(result->data);
    ASSERT_EQ(scene.point_cloud->size(), 10000);
    EXPECT_EQ(result->warnings, std::vector<std::string>{"No point cloud file found, using random initialization"});
}

#ifndef _WIN32
TEST_F(BlenderSeedPathTest, DirectoryNormalizedSeedKeepsFallback) {
    fs::remove(temp_dir_ / "seed" / "points.ply");
    fs::create_directory(temp_dir_ / "seed" / "points.ply");
    expect_unusable_normalized_seed_fallback();
}

TEST_F(BlenderSeedPathTest, MalformedNormalizedSeedKeepsFallback) {
    write_text_file(temp_dir_ / "seed" / "points.ply", "not a PLY file\n");
    expect_unusable_normalized_seed_fallback();
}

TEST_F(BlenderSeedPathTest, UnreadableNormalizedSeedKeepsFallback) {
    const auto path = temp_dir_ / "seed" / "points.ply";
    fs::permissions(path, fs::perms::none);
    if (std::ifstream input(path); input) {
        GTEST_SKIP() << "File permissions do not prevent reading in this environment";
    }
    expect_unusable_normalized_seed_fallback();
}

TEST_F(BlenderSeedPathTest, ExistingLiteralBackslashFilenameKeepsPrecedence) {
    write_seed(temp_dir_ / R"(seed\points.ply)", 2);
    expect_seed(R"(seed\points.ply)", 2);
}
#endif
