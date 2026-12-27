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
#include <iterator>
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
            lfs::core::Tensor::from_vector({0.1f, 0.02f}, {2}, lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector({0.003f, 0.004f}, {2}, lfs::core::Device::CPU),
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
        for (const auto& camera : sm.getScene().getAllCameras()) {
            EXPECT_TRUE(camera->is_undistort_precomputed());
            EXPECT_FALSE(camera->is_undistort_prepared());
            EXPECT_EQ(camera->camera_width(), 64);
            EXPECT_EQ(camera->camera_height(), 48);
        }
        ASSERT_NE(sm.getScene().getInitialPointCloud(), nullptr);
        EXPECT_EQ(sm.getScene().getInitialPointCloud()->size(), 4);
    }

    // Training can prepare only the enabled cameras. Both still reference the original files.
    const auto live_cameras = sm.getScene().getAllCameras();
    auto& prepared = *live_cameras.at(1);
    prepared.prepare_undistortion();
    ASSERT_TRUE(prepared.is_undistort_prepared());
    ASSERT_FALSE(live_cameras.at(0)->is_undistort_prepared());
    ASSERT_TRUE(prepared.camera_width() != 64 || prepared.camera_height() != 48 ||
                prepared.focal_x() != 500.0f || prepared.focal_y() != 500.0f ||
                prepared.center_x() != 32.0f || prepared.center_y() != 24.0f);

    const auto source = sm.getColmapExportSource();
    ASSERT_TRUE(source.has_value());
    EXPECT_TRUE(source->from_scene);
    ASSERT_NE(source->original_points, nullptr);

    const auto* cloud_node = sm.getScene().getDatasetPointCloudNode();
    ASSERT_NE(cloud_node, nullptr);
    sm.getScene().setNodeVisibility(cloud_node->id, false);
    const auto snapshot = sm.captureColmapExportSnapshot(source->original_points);
    ASSERT_EQ(snapshot.point_cloud, source->original_points);
    for (const auto& overlapping_path : {staging, staging / "sparse", staging.parent_path()}) {
        const auto overlaps = lfs::io::write_colmap_reconstruction(
            staging, overlapping_path, snapshot.cameras, snapshot.point_cloud.get(), snapshot.point_cloud_transform,
            {.from_scene = true});
        ASSERT_FALSE(overlaps);
        EXPECT_EQ(overlaps.error().code, lfs::io::ErrorCode::PATH_NOT_WRITABLE);
    }
    EXPECT_FALSE(fs::exists(staging / "sparse"));
    EXPECT_FALSE(fs::exists(staging / "cameras.bin"));
    EXPECT_FALSE(fs::exists(staging.parent_path() / "cameras.bin"));

    const auto destination = temp_dir_ / "exported" / "sparse" / "0";
    const auto written = lfs::io::write_colmap_reconstruction(
        staging, destination, snapshot.cameras, snapshot.point_cloud.get(), snapshot.point_cloud_transform,
        {.from_scene = source->from_scene});
    ASSERT_TRUE(written.has_value()) << written.error().message;
    EXPECT_TRUE(fs::exists(destination / "cameras.bin"));
    const auto points = lfs::io::read_colmap_point3D_binary_records(destination / "points3D.bin");
    ASSERT_TRUE(points);
    EXPECT_EQ(points->value.size(), 4);
    const auto roundtrip = lfs::io::read_colmap_cameras_only(destination);
    ASSERT_TRUE(roundtrip.has_value()) << roundtrip.error().message;
    const auto& cameras = std::get<0>(*roundtrip);
    ASSERT_EQ(cameras.size(), 2u);
    EXPECT_EQ(cameras.at(1)->image_name(), "frame_0001.jpg");
    EXPECT_FLOAT_EQ(cameras.at(1)->T().to_vector()[0], 1.0f);

    EXPECT_EQ(cameras.at(1)->camera_width(), 64);
    EXPECT_EQ(cameras.at(1)->camera_height(), 48);
    EXPECT_FLOAT_EQ(cameras.at(1)->focal_x(), 500.0f);
    EXPECT_FLOAT_EQ(cameras.at(1)->focal_y(), 500.0f);
    EXPECT_FLOAT_EQ(cameras.at(1)->center_x(), 32.0f);
    EXPECT_FLOAT_EQ(cameras.at(1)->center_y(), 24.0f);
    EXPECT_EQ(cameras.at(1)->radial_distortion().to_vector(), (std::vector{0.1f, 0.02f}));
    EXPECT_EQ(cameras.at(1)->tangential_distortion().to_vector(), (std::vector{0.003f, 0.004f}));
    EXPECT_EQ(cameras.at(0)->camera_id(), cameras.at(1)->camera_id());
    for (const auto& camera : cameras) {
        EXPECT_TRUE(camera->is_undistort_precomputed());
        EXPECT_FALSE(camera->is_undistort_prepared());
    }

    // Clearing the scene drops the in-memory backup so unrelated loads still validate disk paths.
    ASSERT_TRUE(sm.clear());
    const auto after_clear = sm.loadDataset(staging, params);
    EXPECT_FALSE(after_clear.has_value());
}

TEST_F(ColmapCameraImportTest, DiskWriteBackPreservesFormatFromDatasetRootOrSparseFolder) {
    const auto text_sparse = write_model("flat", {1.0, 2.0});
    const auto imported = lfs::io::read_colmap_cameras_only(text_sparse);
    ASSERT_TRUE(imported);
    std::vector<lfs::io::ColmapCameraWriteData> cameras;
    for (const auto& camera : std::get<0>(*imported))
        cameras.push_back({.camera = camera});

    const auto binary_root = temp_dir_ / "dataset";
    const auto binary_sparse = binary_root / "sparse" / "0";
    ASSERT_TRUE(lfs::io::write_colmap_reconstruction(
        text_sparse, binary_sparse, cameras, nullptr, glm::mat4{1.0f},
        {.format = lfs::io::ColmapWriteFormat::Binary}));

    for (const bool expected_binary : {false, true}) {
        const auto root = expected_binary ? binary_root : text_sparse;
        const auto sparse = expected_binary ? binary_sparse : text_sparse;
        bool binary = !expected_binary;
        const auto resolved = lfs::io::find_colmap_sparse_model_path(root, &binary);
        ASSERT_TRUE(resolved);
        EXPECT_EQ(*resolved, sparse);
        EXPECT_EQ(binary, expected_binary);

        const auto extension = expected_binary ? ".bin" : ".txt";
        const auto first = temp_dir_ / (expected_binary ? "bin-from-root" : "txt-from-root");
        const auto second = temp_dir_ / (expected_binary ? "bin-from-sparse" : "txt-from-sparse");
        ASSERT_TRUE(lfs::io::write_colmap_reconstruction(root, first, cameras, nullptr, glm::mat4{1.0f}));
        ASSERT_TRUE(lfs::io::write_colmap_reconstruction(sparse, second, cameras, nullptr, glm::mat4{1.0f}));
        for (const auto name : {"cameras", "images", "points3D"}) {
            const auto leaf = std::string(name) + extension;
            std::ifstream a(first / leaf, std::ios::binary);
            std::ifstream b(second / leaf, std::ios::binary);
            ASSERT_TRUE(a && b);
            EXPECT_EQ(std::string(std::istreambuf_iterator<char>(a), {}),
                      std::string(std::istreambuf_iterator<char>(b), {}));
        }
    }
}

TEST_F(ColmapCameraImportTest, RollingShutterSidecarV1ParsesPosesAndMotionAndIgnoresMalformed) {
    // 1. Absent sidecar -> GLOBAL zero-overhead default.
    const auto plain_sparse = write_model("rs_plain", {2.0, 3.0});
    {
        const auto loaded = lfs::io::read_colmap_cameras_only(plain_sparse);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
        const auto& cams = std::get<0>(*loaded);
        ASSERT_EQ(cams.size(), 2u);
        for (const auto& cam : cams) {
            EXPECT_FALSE(cam->has_rolling_shutter());
            EXPECT_EQ(cam->shutter_type(), lfs::core::ShutterType::GLOBAL);
            EXPECT_EQ(cam->world_view_transform_start_ptr(), nullptr);
            EXPECT_EQ(cam->world_view_transform_end_ptr(), nullptr);
        }
    }

    // 2. Valid lsfm rolling-shutter.json v1: view 1 supplies explicit pose_start/pose_end,
    //    view 2 supplies (omega_camera, velocity_camera) fallback.
    const auto rs_sparse = write_model("rs_valid", {2.0, 3.0});
    {
        // Half-angle = 0.05 rad around +Y: start uses +0.05 rad, end uses -0.05 rad.
        const double half = 0.05;
        const double cw = std::cos(0.5 * half);
        const double sy = std::sin(0.5 * half);
        std::ofstream rs_out(rs_sparse / "rolling-shutter.json");
        rs_out << "{\n"
                  "  \"version\": 1,\n"
                  "  \"pose_convention\": \"world_to_camera_colmap\",\n"
                  "  \"cameras\": [\n"
                  "    {\n"
                  "      \"camera_id\": 1,\n"
                  "      \"width\": 64,\n"
                  "      \"height\": 48,\n"
                  "      \"shutter_type\": \"ROLLING_TOP_TO_BOTTOM\",\n"
                  "      \"fraction_frame_step\": [0.0, 0.0121],\n"
                  "      \"readout_seconds\": [0.0, 0.0121],\n"
                  "      \"residual_reduction\": 0.45,\n"
                  "      \"motion_time_unit\": \"second\"\n"
                  "    }\n"
                  "  ],\n"
                  "  \"views\": [\n"
                  "    {\n"
                  "      \"image_id\": 1,\n"
                  "      \"name\": \"rs_valid_0.png\",\n"
                  "      \"camera_id\": 1,\n"
                  "      \"omega_camera\": [0.0, 8.26446, 0.0],\n"
                  "      \"velocity_camera\": [0.0, 0.0, 0.0],\n"
                  "      \"pose_start\": { \"qvec\": ["
               << cw << ", 0.0, " << sy << ", 0.0], \"tvec\": [0.1, 0.0, 2.0] },\n"
                                           "      \"pose_end\":   { \"qvec\": ["
               << cw << ", 0.0, " << -sy << ", 0.0], \"tvec\": [-0.1, 0.0, 2.0] }\n"
                                            "    },\n"
                                            "    {\n"
                                            "      \"image_id\": 2,\n"
                                            "      \"name\": \"rs_valid_1.png\",\n"
                                            "      \"camera_id\": 1,\n"
                                            "      \"omega_camera\": [0.0, 10.0, 0.0],\n"
                                            "      \"velocity_camera\": [4.0, 0.0, 0.0]\n"
                                            "    }\n"
                                            "  ]\n"
                                            "}\n";
    }
    {
        const auto loaded = lfs::io::read_colmap_cameras_only(rs_sparse);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
        const auto& cams = std::get<0>(*loaded);
        ASSERT_EQ(cams.size(), 2u);

        const auto& c0 = *cams[0];
        EXPECT_TRUE(c0.has_rolling_shutter());
        EXPECT_EQ(c0.shutter_type(), lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM);
        EXPECT_NEAR(c0.rolling_shutter().readout_seconds, 0.0121f, 1e-6f);
        ASSERT_NE(c0.world_view_transform_start_ptr(), nullptr);
        ASSERT_NE(c0.world_view_transform_end_ptr(), nullptr);
        const auto s0 = c0.world_view_transform_start().cpu().to_vector();
        const auto e0 = c0.world_view_transform_end().cpu().to_vector();
        ASSERT_EQ(s0.size(), 16u);
        ASSERT_EQ(e0.size(), 16u);
        EXPECT_NEAR(s0[3], 0.1f, 1e-5f);
        EXPECT_NEAR(e0[3], -0.1f, 1e-5f);
        EXPECT_NEAR(s0[2], static_cast<float>(std::sin(0.05)), 1e-5f);
        EXPECT_NEAR(e0[2], static_cast<float>(-std::sin(0.05)), 1e-5f);

        const auto& c1 = *cams[1];
        EXPECT_TRUE(c1.has_rolling_shutter());
        EXPECT_EQ(c1.shutter_type(), lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM);
        ASSERT_NE(c1.world_view_transform_start_ptr(), nullptr);
        ASSERT_NE(c1.world_view_transform_end_ptr(), nullptr);
        const auto s1 = c1.world_view_transform_start().cpu().to_vector();
        const auto e1 = c1.world_view_transform_end().cpu().to_vector();
        // omega_dt_y = 10 * 0.0121 = 0.121 rad -> start rotates by +0.0605 rad, end by -0.0605 rad.
        EXPECT_NEAR(s1[2], static_cast<float>(std::sin(0.0605)), 1e-5f);
        EXPECT_NEAR(e1[2], static_cast<float>(-std::sin(0.0605)), 1e-5f);
    }

    // 3. Malformed sidecar logs a warning and degrades cleanly to GLOBAL without failing dataset load.
    const auto bad_sparse = write_model("rs_bad", {2.0});
    {
        std::ofstream bad_out(bad_sparse / "rolling-shutter.json");
        bad_out << "{ not valid json";
    }
    {
        const auto loaded = lfs::io::read_colmap_cameras_only(bad_sparse);
        ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
        const auto& cams = std::get<0>(*loaded);
        ASSERT_EQ(cams.size(), 1u);
        EXPECT_FALSE(cams[0]->has_rolling_shutter());
        EXPECT_EQ(cams[0]->world_view_transform_start_ptr(), nullptr);
    }
}

TEST_F(ColmapCameraImportTest, RollingShutterCameraMaintainsSymmetricStartEndAcrossPoseUpdates) {
    auto R0 = lfs::core::Tensor::eye(3, lfs::core::Device::CPU);
    auto T0 = lfs::core::Tensor::from_vector({0.0f, 0.0f, 2.0f}, {3}, lfs::core::Device::CPU);
    lfs::core::Camera cam(R0, T0, 50.0f, 50.0f, 32.0f, 24.0f, {}, {},
                          lfs::core::CameraModelType::PINHOLE, "rs_cam.png", "", "", 64, 48, 0, 1);

    // GLOBAL default has zero extra allocations and null start/end pointers.
    EXPECT_FALSE(cam.has_rolling_shutter());
    EXPECT_EQ(cam.world_view_transform_start_ptr(), nullptr);
    EXPECT_EQ(cam.world_view_transform_end_ptr(), nullptr);
    EXPECT_FALSE(cam.world_view_transform_start().is_valid());
    EXPECT_FALSE(cam.world_view_transform_end().is_valid());

    const auto cam_center = [](const std::vector<float>& w2c) {
        std::array<float, 3> c{};
        for (int j = 0; j < 3; ++j)
            c[j] = -(w2c[j] * w2c[3] + w2c[4 + j] * w2c[7] + w2c[8 + j] * w2c[11]);
        return c;
    };

    const std::array<float, 3> omega_dt{0.0f, 0.08f, 0.0f};
    const std::array<float, 3> vel_dt{0.20f, 0.0f, 0.0f};
    cam.set_rolling_shutter(lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM, omega_dt, vel_dt, 0.0121f);
    ASSERT_TRUE(cam.has_rolling_shutter());
    const float* const start_ptr_orig = cam.world_view_transform_start_ptr();
    const float* const end_ptr_orig = cam.world_view_transform_end_ptr();
    ASSERT_NE(start_ptr_orig, nullptr);
    ASSERT_NE(end_ptr_orig, nullptr);

    // Symmetric around mid-frame center (0, 0, -2): c_start = (-0.1, 0, -2), c_end = (+0.1, 0, -2).
    {
        const auto s = cam.world_view_transform_start().cpu().to_vector();
        const auto e = cam.world_view_transform_end().cpu().to_vector();
        const auto cs = cam_center(s);
        const auto ce = cam_center(e);
        EXPECT_NEAR(cs[0], -0.10f, 1e-5f);
        EXPECT_NEAR(ce[0], 0.10f, 1e-5f);
        EXPECT_NEAR(cs[2], -2.0f, 1e-5f);
        EXPECT_NEAR(ce[2], -2.0f, 1e-5f);
        EXPECT_NEAR(s[2], static_cast<float>(std::sin(0.04)), 1e-5f);
        EXPECT_NEAR(e[2], static_cast<float>(-std::sin(0.04)), 1e-5f);
    }

    // translate() shifts mid, start, and end camera centers identically in world space.
    cam.translate(lfs::core::Tensor::from_vector({1.5f, -0.5f, 0.25f}, {3}, lfs::core::Device::CPU));
    {
        const auto s = cam.world_view_transform_start().cpu().to_vector();
        const auto e = cam.world_view_transform_end().cpu().to_vector();
        const auto cs = cam_center(s);
        const auto ce = cam_center(e);
        EXPECT_NEAR(cs[0], 1.40f, 1e-5f);
        EXPECT_NEAR(ce[0], 1.60f, 1e-5f);
        EXPECT_NEAR(cs[1], -0.50f, 1e-5f);
        EXPECT_NEAR(ce[1], -0.50f, 1e-5f);
        EXPECT_NEAR(cs[2], -1.75f, 1e-5f);
        EXPECT_NEAR(ce[2], -1.75f, 1e-5f);
    }

    // set_pose() preserves start_rel / end_rel in the rotated camera frame and keeps device pointers stable.
    const auto R90 = lfs::core::Tensor::from_vector({0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.0f},
                                                    {3, 3}, lfs::core::Device::CPU);
    const auto T_new = lfs::core::Tensor::from_vector({0.5f, -1.0f, 3.0f}, {3}, lfs::core::Device::CPU);
    cam.set_pose(R90, T_new, nullptr);
    EXPECT_EQ(cam.world_view_transform_start_ptr(), start_ptr_orig);
    EXPECT_EQ(cam.world_view_transform_end_ptr(), end_ptr_orig);
    {
        const auto mid = cam.world_view_transform().cpu().to_vector();
        const auto s = cam.world_view_transform_start().cpu().to_vector();
        const auto e = cam.world_view_transform_end().cpu().to_vector();
        const auto cm = cam_center(mid);
        const auto cs = cam_center(s);
        const auto ce = cam_center(e);
        // Camera +X maps to world +Z under R90^T (row 0 of R90 is [0, 0, 1]), so start/end shift along +Z by 0.20.
        EXPECT_NEAR(0.5f * (cs[0] + ce[0]), cm[0], 1e-5f);
        EXPECT_NEAR(0.5f * (cs[1] + ce[1]), cm[1], 1e-5f);
        EXPECT_NEAR(0.5f * (cs[2] + ce[2]), cm[2], 1e-5f);
        EXPECT_NEAR(ce[2] - cs[2], 0.20f, 1e-5f);
    }

    // set_device_pose() updates GPU start/end poses asynchronously without breaking pointer stability.
    const auto dev_w2c = lfs::core::Tensor::from_vector(
        {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 4.0f, 0.0f, 0.0f, 0.0f, 1.0f},
        {16}, lfs::core::Device::CUDA);
    const auto dev_pos = lfs::core::Tensor::from_vector({0.0f, 0.0f, -4.0f}, {3}, lfs::core::Device::CUDA);
    cam.set_device_pose(dev_w2c.ptr<float>(), dev_pos.ptr<float>(), nullptr);
    EXPECT_EQ(cam.world_view_transform_start_ptr(), start_ptr_orig);
    EXPECT_EQ(cam.world_view_transform_end_ptr(), end_ptr_orig);
    {
        const auto s = cam.world_view_transform_start().cpu().to_vector();
        const auto e = cam.world_view_transform_end().cpu().to_vector();
        const auto cs = cam_center(s);
        const auto ce = cam_center(e);
        EXPECT_NEAR(cs[0], -0.10f, 1e-5f);
        EXPECT_NEAR(ce[0], 0.10f, 1e-5f);
        EXPECT_NEAR(cs[2], -4.0f, 1e-5f);
        EXPECT_NEAR(ce[2], -4.0f, 1e-5f);
    }

    // Pose-clone constructor preserves rolling shutter state cleanly.
    lfs::core::Camera cloned(cam, cam.world_view_transform().clone());
    EXPECT_TRUE(cloned.has_rolling_shutter());
    EXPECT_EQ(cloned.shutter_type(), lfs::core::ShutterType::ROLLING_TOP_TO_BOTTOM);
    const auto cs_clone = cloned.world_view_transform_start().cpu().to_vector();
    const auto cs_orig = cam.world_view_transform_start().cpu().to_vector();
    for (size_t i = 0; i < 16; ++i)
        EXPECT_NEAR(cs_clone[i], cs_orig[i], 1e-6f);

    cam.clear_rolling_shutter();
    EXPECT_FALSE(cam.has_rolling_shutter());
    EXPECT_EQ(cam.world_view_transform_start_ptr(), nullptr);
    EXPECT_EQ(cam.world_view_transform_end_ptr(), nullptr);
}
