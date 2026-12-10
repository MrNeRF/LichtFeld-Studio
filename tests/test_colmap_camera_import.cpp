/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/scene.hpp"
#include "io/formats/colmap.hpp"
#include "visualizer/core/services.hpp"
#include "visualizer/scene/scene_manager.hpp"
#include "visualizer/training/training_manager.hpp"

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

    class ColmapCameraImportTest : public ::testing::Test {
    protected:
        void SetUp() override {
            temp_dir_ = fs::temp_directory_path() / "lfs_colmap_camera_import_test";
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
            fs::create_directories(temp_dir_);
        }

        void TearDown() override {
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
        }

        // A text COLMAP model with identity rotations; image i sits at translation z = depths[i].
        fs::path write_model(const std::string& name, const std::vector<double>& depths) {
            const fs::path sparse = temp_dir_ / name;
            fs::create_directories(sparse);
            std::ofstream cameras(sparse / "cameras.txt");
            cameras << "1 PINHOLE 64 48 50 50 32 24\n";
            std::ofstream images(sparse / "images.txt");
            for (size_t i = 0; i < depths.size(); ++i)
                images << i + 1 << " 1 0 0 0 0 0 " << depths[i] << " 1 " << name << "_" << i << ".png\n\n";
            return sparse;
        }

        fs::path temp_dir_;
    };

} // namespace

TEST_F(ColmapCameraImportTest, SecondImportGetsUidsAboveTheFirstAndKeepsItsPoses) {
    const fs::path first = write_model("first", {1.0, 2.0});
    const fs::path second = write_model("second", {30.0, 40.0, 50.0});

    lfs::vis::SceneManager scene_manager;
    scene_manager.loadColmapCamerasOnly(first);
    scene_manager.loadColmapCamerasOnly(second);

    const auto& scene = scene_manager.getScene();
    const auto cameras = scene.getAllCameras();
    ASSERT_EQ(cameras.size(), 5u);

    const std::map<std::string, double> depth_by_image = {
        {"first_0.png", 1.0},
        {"first_1.png", 2.0},
        {"second_0.png", 30.0},
        {"second_1.png", 40.0},
        {"second_2.png", 50.0}};
    std::set<int> uids;
    for (const auto& camera : cameras) {
        uids.insert(camera->uid());
        const auto found = scene.getCameraByUid(camera->uid());
        ASSERT_NE(found, nullptr);
        EXPECT_EQ(found->image_name(), camera->image_name());
        EXPECT_FLOAT_EQ(found->T().to_vector()[2], depth_by_image.at(camera->image_name()));
    }
    EXPECT_EQ(uids.size(), cameras.size());
}

TEST_F(ColmapCameraImportTest, ResetReloadsInMemorySlamHandoffWithoutColmapFiles) {
    const fs::path staging = temp_dir_ / "lichtfeld_slam_handoff_test_0";
    fs::create_directories(staging / "images");

    auto makeCam = [&](const int uid, const std::string& name) {
        auto R = lfs::core::Tensor::eye(3, lfs::core::Device::CPU);
        auto T = lfs::core::Tensor::from_vector(
            std::vector<float>{static_cast<float>(uid), 0.0f, 0.0f}, {3}, lfs::core::Device::CPU);
        return std::make_shared<lfs::core::Camera>(
            std::move(R), std::move(T), 500.0f, 500.0f, 32.0f, 24.0f,
            lfs::core::Tensor{}, lfs::core::Tensor{},
            lfs::core::CameraModelType::PINHOLE,
            name, staging / "images" / name, fs::path{},
            64, 48, uid, 1);
    };

    auto pc = std::make_shared<lfs::core::PointCloud>();
    pc->means = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 2.f, 1.f, 0.f, 2.f, 0.f, 1.f, 2.f, 1.f, 1.f, 2.f},
        {4, 3}, lfs::core::Device::CPU);
    pc->colors = lfs::core::Tensor::full({4, 3}, uint8_t{128}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);

    lfs::io::LoadResult handoff{
        .data = lfs::io::LoadedScene{
            .cameras = {makeCam(0, "frame_0000.jpg"), makeCam(1, "frame_0001.jpg")},
            .point_cloud = pc,
        },
        .scene_center = lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
        .images_have_alpha = false,
        .loader_used = "slam_in_memory",
        .load_time = std::chrono::milliseconds{0},
        .warnings = {},
    };

    lfs::core::param::TrainingParameters params;
    params.dataset.data_path = staging;
    params.dataset.min_track_length = 0;

    lfs::vis::TrainerManager trainer_manager;
    lfs::vis::SceneManager sm;
    struct ServiceGuard {
        lfs::vis::TrainerManager* prev_tm;
        lfs::vis::SceneManager* prev_sm;
        ~ServiceGuard() {
            lfs::vis::services().set(prev_tm);
            lfs::vis::services().set(prev_sm);
        }
    } guard{lfs::vis::services().trainerOrNull(), lfs::vis::services().sceneOrNull()};
    lfs::vis::services().set(&trainer_manager);
    lfs::vis::services().set(&sm);

    ASSERT_FALSE(lfs::io::Loader::isDatasetPath(staging));
    const auto applied = sm.applyLoadedDataset(staging, params, std::move(handoff));
    ASSERT_TRUE(applied.has_value()) << applied.error();
    ASSERT_EQ(sm.getScene().getAllCameras().size(), 2u);
    ASSERT_NE(sm.getScene().getInitialPointCloud(), nullptr);
    EXPECT_EQ(sm.getScene().getInitialPointCloud()->size(), 4);

    // Simulates Reset Training reloading lichtfeld_slam_handoff_* which has no COLMAP .bin/.txt files.
    for (int reset_pass = 0; reset_pass < 2; ++reset_pass) {
        const auto reloaded = sm.loadDataset(staging, params);
        ASSERT_TRUE(reloaded.has_value()) << "Reset pass " << reset_pass << " failed: " << reloaded.error();
        EXPECT_EQ(sm.getScene().getAllCameras().size(), 2u);
        ASSERT_NE(sm.getScene().getInitialPointCloud(), nullptr);
        EXPECT_EQ(sm.getScene().getInitialPointCloud()->size(), 4);
    }

    const auto source = sm.getColmapExportSource();
    ASSERT_TRUE(source.has_value());
    EXPECT_TRUE(source->from_scene);
    ASSERT_NE(source->original_points, nullptr);

    const auto snapshot = sm.captureColmapExportSnapshot(source->original_points);
    const auto destination = temp_dir_ / "exported" / "sparse" / "0";
    const auto written = lfs::io::write_colmap_reconstruction(
        staging, destination, snapshot.cameras, snapshot.point_cloud.get(), snapshot.point_cloud_transform,
        {.from_scene = source->from_scene});
    ASSERT_TRUE(written.has_value()) << written.error().message;
    EXPECT_TRUE(fs::exists(destination / "cameras.bin"));
    EXPECT_TRUE(fs::exists(destination / "points3D.bin"));
    const auto roundtrip = lfs::io::read_colmap_cameras_only(destination);
    ASSERT_TRUE(roundtrip.has_value()) << roundtrip.error().message;
    const auto& cameras = std::get<0>(*roundtrip);
    ASSERT_EQ(cameras.size(), 2u);
    EXPECT_EQ(cameras.at(1)->image_name(), "frame_0001.jpg");
    EXPECT_FLOAT_EQ(cameras.at(1)->T().to_vector()[0], 1.0f);

    // Clearing the scene drops the in-memory backup so unrelated loads still validate disk paths.
    ASSERT_TRUE(sm.clear());
    const auto after_clear = sm.loadDataset(staging, params);
    EXPECT_FALSE(after_clear.has_value());
}
