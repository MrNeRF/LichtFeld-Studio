/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/camera.hpp"
#include "core/events.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "slam/session.hpp"
#include "visualizer/rendering/camera_frustum_style.hpp"
#include "visualizer/scene/slam_scene_publisher.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

namespace {

    lfs::core::Tensor makeNativeDensePrefix(const lfs::core::Tensor& storage, size_t count) {
        auto owner = std::make_shared<lfs::core::Tensor>(storage);
        return lfs::core::Tensor::from_external_owner(
            owner->data_ptr(),
            {count, 3},
            storage.device(),
            storage.dtype(),
            owner,
            storage.shape()[0],
            storage.stream(),
            "slam.native_dense");
    }

    std::shared_ptr<lfs::slam::Snapshot> makeSnapshot(uint64_t rev,
                                                      uint64_t depth_updates,
                                                      const lfs::core::Tensor& dense_points,
                                                      size_t reported_depth_count) {
        auto s = std::make_shared<lfs::slam::Snapshot>();
        s->revision = rev;
        s->bulk_revision = 1;
        s->map_version = 1;
        s->running = true;
        s->image_width = 640;
        s->image_height = 480;
        s->fx = 500.0;
        s->fy = 500.0;
        s->cx = 319.5;
        s->cy = 239.5;

        s->map_points = 4;
        s->points = lfs::core::Tensor::from_vector(
            std::vector<float>{0.f, 0.f, 1.f, 1.f, 0.f, 1.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f},
            {4, 3}, lfs::core::Device::CPU);
        s->colors = lfs::core::Tensor::from_vector(
            std::vector<float>{1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f},
            {4, 3}, lfs::core::Device::CPU);

        s->depth_points = dense_points;
        s->depth_colors = dense_points;
        s->depth_point_count = reported_depth_count;
        s->depth_revision = 1;
        s->depth_updates = depth_updates;
        s->depth_map_version = 1;
        s->depth_surface_stale = false;
        return s;
    }

} // namespace

TEST(SlamScenePublisherTest, DatasetPlacementExcludesPublishedGravityAlignment) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    auto snapshot = makeSnapshot(1, 0, {}, 0);
    snapshot->gravity_alignment.rotation = glm::mat3_cast(glm::angleAxis(0.7, glm::dvec3(1, 0, 0)));
    ASSERT_NO_THROW(publisher.publishSnapshot(snapshot, scene, false));
    const auto* root = scene.getNode("Camera Tracking");
    ASSERT_NE(root, nullptr);
    EXPECT_FALSE(publisher.datasetOutputTransform(scene).has_value());

    const auto alignment = glm::mat4(snapshot->outputAlignment());
    glm::mat4 user(glm::mat3_cast(glm::angleAxis(1.2f, glm::vec3(0, 0, 1))) * 1.5f);
    user[3] = glm::vec4(5, -4, 2, 1);
    scene.setNodeTransform(root->id, user * alignment);
    const auto placed = publisher.datasetOutputTransform(scene);
    ASSERT_TRUE(placed.has_value());
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            EXPECT_NEAR((*placed)[4 * c + r], user[c][r], 1e-5);

    auto updated = makeSnapshot(2, 0, {}, 0);
    updated->gravity_alignment.rotation = glm::mat3_cast(glm::angleAxis(0.3, glm::dvec3(0, 1, 0)));
    ASSERT_NO_THROW(publisher.publishSnapshot(updated, scene, false));
    const auto new_placement = publisher.datasetOutputTransform(scene);
    ASSERT_TRUE(new_placement.has_value());
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            EXPECT_NEAR((*new_placement)[4 * c + r], user[c][r], 1e-5);
    lfs::core::Scene unrelated;
    EXPECT_FALSE(publisher.datasetOutputTransform(unrelated).has_value());
}

TEST(SlamScenePublisherTest, IncrementalLidarAppendHandlesCapacityGrowthAndCountMismatch) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setLidarColor(true);

    // Pre-allocate storage larger than active point count (exercises capacity > active prefix).
    constexpr size_t kCap = 80000;
    std::vector<float> host_pts(kCap * 3);
    for (size_t i = 0; i < kCap; ++i) {
        host_pts[3 * i + 0] = float(i % 100) * 0.1f;
        host_pts[3 * i + 1] = float(i) * 0.001f - 10.0f;
        host_pts[3 * i + 2] = 2.0f;
    }
    const auto gpu_storage = lfs::core::Tensor::from_vector(host_pts, {kCap, 3}, lfs::core::Device::CUDA);

    // 1. Initial publish: storage capacity (80000) > prefix (128), AND reported depth_point_count (96) != shape()[0] (128).
    // Must never throw Tensor::copy_from shape mismatch!
    const auto s1 = makeSnapshot(1, 1, makeNativeDensePrefix(gpu_storage, 128), /*reported_depth_count=*/96);
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));

    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    ASSERT_EQ(depth_node->point_cloud->means.shape()[0], 128u);
    ASSERT_EQ(depth_node->point_cloud->colors.shape()[0], 128u);
    ASSERT_EQ(depth_node->gaussian_count, 128u);

    const auto colors_initial_cpu = depth_node->point_cloud->colors.cpu().contiguous();
    std::vector<float> prefix_colors_128(128 * 3);
    std::copy_n(colors_initial_cpu.ptr<float>(), 128 * 3, prefix_colors_128.begin());

    // 2. Incremental append within initial 65536 color storage capacity (128 -> 200).
    const auto s2 = makeSnapshot(2, 2, makeNativeDensePrefix(gpu_storage, 200), /*reported_depth_count=*/150);
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_EQ(depth_node->point_cloud->colors.shape()[0], 200u);
    EXPECT_EQ(publisher.renderCacheStats().depth_append_publications, 1u);

    // 3. Incremental append crossing 65536 capacity boundary (200 -> 70000 -> forces doubling to 131072).
    const auto s3 = makeSnapshot(3, 3, makeNativeDensePrefix(gpu_storage, 70000), /*reported_depth_count=*/69500);
    ASSERT_NO_THROW(publisher.publishSnapshot(s3, scene, true));
    ASSERT_EQ(depth_node->point_cloud->means.shape()[0], 70000u);
    ASSERT_EQ(depth_node->point_cloud->colors.shape()[0], 70000u);
    EXPECT_EQ(depth_node->gaussian_count, 70000u);
    EXPECT_EQ(publisher.renderCacheStats().depth_append_publications, 2u);

    // Verify prefix colors were preserved identically across reallocation and new colors are valid Turbo RGB.
    const auto colors_final_cpu = depth_node->point_cloud->colors.cpu().contiguous();
    const float* cf = colors_final_cpu.ptr<float>();
    for (size_t i = 0; i < 128 * 3; ++i) {
        EXPECT_FLOAT_EQ(cf[i], prefix_colors_128[i]);
    }
    for (size_t i = 128 * 3; i < 70000 * 3; i += 97) {
        EXPECT_TRUE(std::isfinite(cf[i]));
        EXPECT_GE(cf[i], 0.0f);
        EXPECT_LE(cf[i], 1.0f);
    }
}

TEST(SlamScenePublisherTest, ColorModeTogglePreservesMatchingCountsWhenDensePublishSkipped) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setLidarColor(true);

    const auto pts_a = lfs::core::Tensor::zeros({8716, 3}, lfs::core::Device::CUDA);
    const auto pts_b = lfs::core::Tensor::zeros({7277, 3}, lfs::core::Device::CUDA);

    const auto s1 = makeSnapshot(1, 1, pts_a, 8716);
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));

    // Publish a newer snapshot whose dense surface shrank, with publish_dense=false.
    const auto s2 = makeSnapshot(2, 2, pts_b, 7277);
    s2->depth_revision = 2;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, false));

    // Toggling to RGB must keep colors aligned with the currently displayed 8716-point mesh.
    ASSERT_NO_THROW(publisher.setLidarColor(false));
    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    EXPECT_EQ(depth_node->point_cloud->means.shape()[0], 8716u);
    EXPECT_EQ(depth_node->point_cloud->colors.shape()[0], 8716u);

    // Toggling back to LiDAR must also keep matching counts.
    ASSERT_NO_THROW(publisher.setLidarColor(true));
    EXPECT_EQ(depth_node->point_cloud->means.shape()[0], 8716u);
    EXPECT_EQ(depth_node->point_cloud->colors.shape()[0], 8716u);
}

TEST(SlamScenePublisherTest, SparseGapFillKeepsUncoveredRegionsVisibleAndHidesCovered) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setLidarColor(false);

    // Dense cloud covers region A (x in [0, 10]) with 20000 points; sparse has 4 points in region A
    // and 4 points far away in uncovered region B (x in [50, 53]).
    constexpr size_t kDenseCount = 20000;
    std::vector<float> dense_a(kDenseCount * 3);
    for (size_t i = 0; i < kDenseCount; ++i) {
        dense_a[3 * i + 0] = float(i % 200) * 0.05f;
        dense_a[3 * i + 1] = float((i / 200) % 100) * 0.05f;
        dense_a[3 * i + 2] = 0.0f;
    }
    const auto dense_a_gpu = lfs::core::Tensor::from_vector(dense_a, {kDenseCount, 3}, lfs::core::Device::CUDA);

    auto s1 = makeSnapshot(1, 1, dense_a_gpu, kDenseCount);
    s1->map_points = 8;
    s1->points = lfs::core::Tensor::from_vector(
        std::vector<float>{
            1.0f,
            1.0f,
            0.0f, // covered by region A
            2.0f,
            2.0f,
            0.0f, // covered by region A
            5.0f,
            2.0f,
            0.0f, // covered by region A
            8.0f,
            3.0f,
            0.0f, // covered by region A
            50.0f,
            0.0f,
            0.0f, // uncovered region B
            51.0f,
            0.0f,
            0.0f, // uncovered region B
            52.0f,
            0.0f,
            0.0f, // uncovered region B
            53.0f,
            0.0f,
            0.0f, // uncovered region B
        },
        {8, 3}, lfs::core::Device::CPU);
    s1->colors = lfs::core::Tensor::ones({8, 3}, lfs::core::Device::CPU);

    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    auto* sparse_node = scene.getNode("Camera Tracking Points");
    ASSERT_NE(sparse_node, nullptr);
    ASSERT_NE(sparse_node->point_cloud, nullptr);
    // Must stay visible (never hidden by raw count) and retain only the 4 uncovered sparse points.
    EXPECT_TRUE(sparse_node->visible);
    EXPECT_EQ(sparse_node->point_cloud->means.shape()[0], 4u);
    EXPECT_EQ(sparse_node->point_cloud->colors.shape()[0], 4u);
    EXPECT_EQ(sparse_node->gaussian_count, 4u);

    // Toggling LiDAR <-> RGB must preserve matching counts on the filtered sparse cloud.
    ASSERT_NO_THROW(publisher.setLidarColor(true));
    EXPECT_EQ(sparse_node->point_cloud->means.shape()[0], 4u);
    EXPECT_EQ(sparse_node->point_cloud->colors.shape()[0], 4u);
    ASSERT_NO_THROW(publisher.setLidarColor(false));
    EXPECT_EQ(sparse_node->point_cloud->means.shape()[0], 4u);
    EXPECT_EQ(sparse_node->point_cloud->colors.shape()[0], 4u);

    // Now expand dense cloud to cover region B too -> 100% spatial coverage auto-hides sparse cleanly.
    std::vector<float> dense_ab = dense_a;
    for (float x = 50.0f; x <= 53.0f; x += 0.5f) {
        dense_ab.push_back(x);
        dense_ab.push_back(0.0f);
        dense_ab.push_back(0.0f);
    }
    const size_t ab_count = dense_ab.size() / 3;
    const auto dense_ab_gpu = lfs::core::Tensor::from_vector(dense_ab, {ab_count, 3}, lfs::core::Device::CUDA);
    auto s2 = makeSnapshot(2, 2, dense_ab_gpu, ab_count);
    s2->depth_revision = 2;
    s2->map_points = s1->map_points;
    s2->points = s1->points;
    s2->colors = s1->colors;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_FALSE(sparse_node->visible);
}

TEST(SlamScenePublisherTest, AutoIndoorCeilingCutawayHidesOverheadSlabWithoutMutatingSource) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);

    // Dataset convention: +Y is down, so up_vec = (0, -1, 0) for identity alignment.
    // Camera sits at y = 0; floor is at y = +1.0 (dh = -1.0, normal up = (0, -1, 0));
    // indoor ceiling is at y = -0.8 (dh = +0.8, normal down = (0, +1, 0)).
    constexpr size_t kFloor = 600;
    constexpr size_t kCeil = 400;
    constexpr size_t kTotal = kFloor + kCeil;
    std::vector<float> pts(kTotal * 3);
    std::vector<float> nrms(kTotal * 3);
    std::vector<float> cols(kTotal * 3, 0.5f);
    for (size_t i = 0; i < kFloor; ++i) {
        pts[3 * i + 0] = float(i % 30) * 0.1f;
        pts[3 * i + 1] = 1.0f;
        pts[3 * i + 2] = float(i / 30) * 0.1f;
        nrms[3 * i + 0] = 0.0f;
        nrms[3 * i + 1] = -1.0f;
        nrms[3 * i + 2] = 0.0f;
    }
    for (size_t i = 0; i < kCeil; ++i) {
        const size_t idx = kFloor + i;
        pts[3 * idx + 0] = float(i % 20) * 0.1f;
        pts[3 * idx + 1] = -0.8f;
        pts[3 * idx + 2] = float(i / 20) * 0.1f;
        nrms[3 * idx + 0] = 0.0f;
        nrms[3 * idx + 1] = 1.0f;
        nrms[3 * idx + 2] = 0.0f;
    }
    const auto pts_gpu = lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto nrms_gpu = lfs::core::Tensor::from_vector(nrms, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto cols_gpu = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);

    auto s = makeSnapshot(1, 1, pts_gpu, kTotal);
    s->depth_colors = cols_gpu;
    s->depth_normals = nrms_gpu;
    lfs::slam::CameraSample cam;
    cam.id = 0;
    cam.center = {1.0, 0.0, 1.0};
    s->trajectory = {cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));
    EXPECT_TRUE(publisher.ceilingCutawayActive());

    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    const auto disp_cpu = depth_node->point_cloud->means.cpu().contiguous();
    const float* d = disp_cpu.ptr<float>();
    size_t floor_finite = 0;
    size_t ceil_nan = 0;
    for (size_t i = 0; i < kFloor; ++i)
        floor_finite += std::isfinite(d[3 * i]) ? 1 : 0;
    for (size_t i = kFloor; i < kTotal; ++i)
        ceil_nan += std::isnan(d[3 * i]) ? 1 : 0;
    EXPECT_EQ(floor_finite, kFloor);
    EXPECT_EQ(ceil_nan, kCeil);

    // Source snapshot points must remain 100% finite & unmutated (lossless PLY export).
    const auto src_cpu = pts_gpu.cpu().contiguous();
    for (size_t i = 0; i < kTotal * 3; ++i)
        EXPECT_TRUE(std::isfinite(src_cpu.ptr<float>()[i]));

    // Toggling cutaway off restores all ceiling points immediately.
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);
    EXPECT_FALSE(publisher.ceilingCutawayActive());
    const auto full_cpu = depth_node->point_cloud->means.cpu().contiguous();
    for (size_t i = 0; i < kTotal * 3; ++i)
        EXPECT_TRUE(std::isfinite(full_cpu.ptr<float>()[i]));
}

TEST(SlamScenePublisherTest, AutoIndoorCeilingCutawayStaysOffForOutdoorScene) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);

    // Outdoor scene: ground below camera (normal up) + tall vertical facades above camera (horizontal normals).
    constexpr size_t kTotal = 800;
    std::vector<float> pts(kTotal * 3);
    std::vector<float> nrms(kTotal * 3);
    std::vector<float> cols(kTotal * 3, 0.5f);
    for (size_t i = 0; i < 400; ++i) {
        pts[3 * i + 0] = float(i % 20) * 0.2f;
        pts[3 * i + 1] = 1.5f;
        pts[3 * i + 2] = float(i / 20) * 0.2f;
        nrms[3 * i + 1] = -1.0f; // ground up
    }
    for (size_t i = 400; i < kTotal; ++i) {
        pts[3 * i + 0] = float((i - 400) % 20) * 0.2f;
        pts[3 * i + 1] = -2.5f; // high facade
        pts[3 * i + 2] = 4.0f;
        nrms[3 * i + 2] = -1.0f; // horizontal wall normal
    }
    auto s = makeSnapshot(1, 1, lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA), kTotal);
    s->depth_colors = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);
    s->depth_normals = lfs::core::Tensor::from_vector(nrms, {kTotal, 3}, lfs::core::Device::CUDA);
    lfs::slam::CameraSample cam;
    cam.center = {2.0, 0.0, 2.0};
    s->trajectory = {cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));
    EXPECT_FALSE(publisher.ceilingCutawayActive());
    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    const auto disp_cpu = depth_node->point_cloud->means.cpu().contiguous();
    for (size_t i = 0; i < kTotal * 3; ++i)
        EXPECT_TRUE(std::isfinite(disp_cpu.ptr<float>()[i]));
}

TEST(SlamScenePublisherTest, VisualOptionsToggleOverlaysWavefrontAndSparseGapFill) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    const auto dense_storage = lfs::core::Tensor::from_vector(
        {0.0f, 0.0f, 2.0f, 0.2f, 0.0f, 2.0f}, {2, 3}, lfs::core::Device::CUDA);
    const auto dense_col_storage = lfs::core::Tensor::from_vector(
        {0.5f, 0.2f, 0.1f, 0.5f, 0.2f, 0.1f}, {2, 3}, lfs::core::Device::CUDA);
    auto s = makeSnapshot(1, 1, makeNativeDensePrefix(dense_storage, 2), 2);
    s->running = true;
    s->depth_colors = makeNativeDensePrefix(dense_col_storage, 2);
    s->depth_normals = lfs::core::Tensor::from_vector({0.0f, -1.0f, 0.0f, 0.0f, -1.0f, 0.0f}, {2, 3},
                                                      lfs::core::Device::CUDA);
    s->points = lfs::core::Tensor::from_vector({0.0f, 0.0f, 2.0f, 4.0f, 0.0f, 2.0f}, {2, 3}, lfs::core::Device::CPU);
    s->colors = lfs::core::Tensor::from_vector({0.8f, 0.4f, 0.2f, 0.2f, 0.8f, 0.4f}, {2, 3}, lfs::core::Device::CPU);

    lfs::slam::CameraSample cam0;
    cam0.id = 0;
    cam0.center = {0.0, 0.0, 0.0};
    lfs::slam::CameraSample cam1;
    cam1.id = UINT32_MAX;
    cam1.center = {0.0, 0.0, 1.75};
    s->trajectory = {cam0, cam1};
    s->cameras = {cam1};

    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));

    // Defaults: overlays active, trajectory populated, sparse gap-fill visible, cyan wavefront active.
    auto overlay = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(overlay.active);
    EXPECT_TRUE(overlay.options.show_overlays);
    EXPECT_FALSE(overlay.trajectory_segments.empty());
    EXPECT_FALSE(overlay.live_frustums.empty());

    auto* depth_node = scene.getNode("Camera Tracking Depth");
    auto* sparse_node = scene.getNode("Camera Tracking Points");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(sparse_node, nullptr);
    EXPECT_TRUE(sparse_node->visible);

    const auto cols_wave_on = depth_node->point_cloud->colors.cpu().contiguous();
    const float blue_wave_on = cols_wave_on.ptr<float>()[2];

    // Turn scan wavefront off: cyan tint drops immediately without mutating source RGB.
    auto opts = publisher.visualOptions();
    opts.scan_wavefront = false;
    publisher.setVisualOptions(opts);
    const auto cols_wave_off = depth_node->point_cloud->colors.cpu().contiguous();
    EXPECT_LT(cols_wave_off.ptr<float>()[2], blue_wave_on);

    // Toggle individual overlay layers off while keeping master overlays enabled.
    opts.show_trajectory_ribbon = false;
    opts.show_scan_beam = false;
    opts.show_sighting_rays = false;
    publisher.setVisualOptions(opts);
    overlay = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(overlay.active);
    EXPECT_TRUE(overlay.trajectory_segments.empty());
    EXPECT_FALSE(overlay.options.show_scan_beam);
    EXPECT_FALSE(overlay.options.show_sighting_rays);
    EXPECT_TRUE(overlay.options.show_camera_frustum);

    // Master overlay switch clears live overlay data immediately.
    opts.show_overlays = false;
    publisher.setVisualOptions(opts);
    overlay = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_FALSE(overlay.active);

    // Turning sparse gap-fill off hides the sparse cloud when dense surface exists, and back on restores it.
    opts.sparse_gap_fill = false;
    publisher.setVisualOptions(opts);
    EXPECT_FALSE(sparse_node->visible);

    opts.sparse_gap_fill = true;
    opts.show_overlays = true;
    opts.show_trajectory_ribbon = true;
    publisher.setVisualOptions(opts);
    EXPECT_TRUE(sparse_node->visible);
    overlay = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(overlay.active);
    EXPECT_FALSE(overlay.trajectory_segments.empty());
}

TEST(SlamScenePublisherTest, FinishedTrajectoryFollowsSceneScale) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    auto opts = publisher.visualOptions();
    opts.scan_wavefront = false;
    publisher.setVisualOptions(opts);

    auto snapshot = makeSnapshot(1, 1, {}, 0);
    snapshot->running = false;
    lfs::slam::CameraSample cam0;
    cam0.id = 0;
    cam0.center = {0.0, 0.0, 0.0};
    lfs::slam::CameraSample cam1;
    cam1.id = UINT32_MAX;
    cam1.center = {0.0, 0.0, 0.5};
    const double diagonal = std::sqrt(0.5);
    cam1.rotation = glm::dmat3(diagonal, 0.0, -diagonal,
                               0.0, 1.0, 0.0,
                               diagonal, 0.0, diagonal);
    snapshot->trajectory = {cam0, cam1};
    snapshot->cameras = {cam1};
    publisher.publishSnapshot(snapshot, scene, true);

    const auto* root = scene.getNode("Camera Tracking");
    ASSERT_NE(root, nullptr);
    const auto original_transform = scene.getNodeTransform(root->id);
    const auto before = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(before.trajectory_segments.size(), 1);
    ASSERT_EQ(before.trajectory_segments.front().size(), 2);
    EXPECT_FALSE(publisher.tickVisuals());

    auto scaled_transform = original_transform;
    scaled_transform[1] *= 8.0f;
    scaled_transform[2] *= 4.0f;
    scene.setNodeTransform(root->id, scaled_transform);
    const auto after = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(after.trajectory_segments.size(), 1);
    ASSERT_EQ(after.trajectory_segments.front().size(), 2);
    const auto& original = before.trajectory_segments.front();
    const auto& scaled = after.trajectory_segments.front();
    EXPECT_NEAR(glm::distance(scaled[0], scaled[1]), 4.0f * glm::distance(original[0], original[1]), 1e-5f);
    EXPECT_GT(after.scale_unit, before.scale_unit);
    ASSERT_EQ(before.live_frustums.size(), 1);
    ASSERT_EQ(after.live_frustums.size(), 1);
    const auto& frustum = after.live_frustums.front();
    EXPECT_NEAR(glm::distance(frustum.center, scaled.back()), 0.0f, 1e-5f);
    EXPECT_NEAR(glm::dot(frustum.right, frustum.forward), 0.0f, 1e-5f);
    EXPECT_NEAR(glm::dot(frustum.down, frustum.forward), 0.0f, 1e-5f);
    EXPECT_NEAR(glm::dot(frustum.right, frustum.down), 0.0f, 1e-5f);
    EXPECT_NEAR(glm::length(frustum.forward), 1.0f, 1e-5f);

    scene.setNodeVisibility(root->id, false);
    EXPECT_FALSE(lfs::vis::getSlamLiveOverlayData(scene).active);
    scene.setNodeVisibility(root->id, true);
    EXPECT_TRUE(lfs::vis::getSlamLiveOverlayData(scene).active);
    EXPECT_FALSE(publisher.tickVisuals());

    scene.setNodeTransform(root->id, original_transform);
    const auto restored = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(restored.trajectory_segments.size(), 1);
    ASSERT_EQ(restored.trajectory_segments.front().size(), original.size());
    const auto& restored_points = restored.trajectory_segments.front();
    for (size_t i = 0; i < original.size(); ++i)
        EXPECT_NEAR(glm::distance(restored_points[i], original[i]), 0.0f, 1e-5f);
    EXPECT_FALSE(publisher.tickVisuals());
}

TEST(SlamScenePublisherTest, DualFisheyeRigPublishesPerLensModelsAndWideAngleVisibility) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setLidarColor(false);

    auto s = makeSnapshot(1, 0, lfs::core::Tensor{}, 0);
    s->running = true;
    s->fisheye = true;
    s->lens_count = 2;
    s->image_width = 2880;
    s->image_height = 2880;
    s->fx = 825.0;
    s->fy = 825.0;
    s->cx = 1440.0;
    s->cy = 1440.0;

    // Sparse map has points in front of lens 0 (+Z), wide to the side slightly behind lens 0's equator
    // (angle ~94.6 deg from +Z, visible to a 200-deg fisheye), and directly behind the rig (-Z, seen by lens 1).
    s->points = lfs::core::Tensor::from_vector(
        std::vector<float>{
            0.0f,
            0.0f,
            2.5f, // in front of lens 0
            2.5f,
            0.0f,
            -0.2f, // ~94.6 deg off lens 0 axis (super-hemispherical)
            0.0f,
            0.0f,
            -2.5f, // directly in front of rear lens 1
        },
        {3, 3}, lfs::core::Device::CPU);
    s->colors = lfs::core::Tensor::from_vector(
        std::vector<float>{
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            1.0f,
        },
        {3, 3}, lfs::core::Device::CPU);

    // Lens 0: 200-deg THIN_PRISM_FISHEYE facing +Z.
    lfs::slam::CameraSample lens0;
    lens0.id = UINT32_MAX;
    lens0.lens_index = 0;
    lens0.center = {0.0, 0.0, 0.0};
    lens0.rotation = glm::dmat3(1.0);
    lens0.image_width = 2880;
    lens0.image_height = 2880;
    lens0.fx = 825.0;
    lens0.fy = 825.0;
    lens0.cx = 1440.0;
    lens0.cy = 1440.0;
    lens0.colmap_model_id = 10; // THIN_PRISM_FISHEYE
    lens0.colmap_width = 2880;
    lens0.colmap_height = 2880;
    lens0.colmap_params = {825.0, 825.0, 1440.0, 1440.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // Lens 1: 150-deg OPENCV_FISHEYE facing -Z (rotated 180 deg around Y), with distinct intrinsics.
    lfs::slam::CameraSample lens1;
    lens1.id = UINT32_MAX - 1;
    lens1.lens_index = 1;
    lens1.center = {0.0, 0.0, -0.05};
    lens1.rotation = glm::dmat3(
        -1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, -1.0);
    lens1.image_width = 1920;
    lens1.image_height = 1200;
    lens1.fx = 740.0;
    lens1.fy = 740.0;
    lens1.cx = 960.0;
    lens1.cy = 600.0;
    lens1.colmap_model_id = 5; // OPENCV_FISHEYE
    lens1.colmap_width = 1920;
    lens1.colmap_height = 1200;
    lens1.colmap_params = {740.0, 740.0, 960.0, 600.0, 0.0, 0.0, 0.0, 0.0};

    s->cameras = {lens1, lens0};
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, false));

    // Verify published live core::Camera nodes carry exact per-lens camera model types.
    const auto* cam_node_0 = scene.getNode("Live camera lens 1");
    const auto* cam_node_1 = scene.getNode("Live camera lens 2");
    ASSERT_NE(cam_node_0, nullptr);
    ASSERT_NE(cam_node_1, nullptr);
    ASSERT_NE(cam_node_0->camera, nullptr);
    ASSERT_NE(cam_node_1->camera, nullptr);
    EXPECT_EQ(cam_node_0->camera->camera_model_type(), lfs::core::CameraModelType::THIN_PRISM_FISHEYE);
    EXPECT_EQ(cam_node_1->camera->camera_model_type(), lfs::core::CameraModelType::FISHEYE);

    // Verify live overlay frustums preserve per-lens model types and true angular FOVs.
    const auto overlay = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(overlay.live_frustums.size(), 2u);
    EXPECT_EQ(overlay.live_frustums[0].model_type, lfs::core::CameraModelType::THIN_PRISM_FISHEYE);
    EXPECT_EQ(overlay.live_frustums[1].model_type, lfs::core::CameraModelType::FISHEYE);
    EXPECT_GT(overlay.live_frustums[0].theta_x_rad, 1.57f); // > 90 deg half-FOV (200 deg lens)
    EXPECT_GT(overlay.live_frustums[1].theta_x_rad, overlay.live_frustums[1].theta_y_rad + 0.3f);

    // All 3 landmarks (front, wide side past 90 deg, and rear seen by lens 1) must be visible.
    EXPECT_EQ(overlay.active_landmarks.size(), 3u);
    EXPECT_EQ(overlay.sighting_rays.size(), 3u);
}

TEST(SlamScenePublisherTest, AutoIndoorCeilingCutawayStaysOffForOutdoorTreeCanopy) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);

    // Outdoor scene: flat ground below camera (y = +1.0) plus scattered overhead forest canopy
    // at varied heights (y in [-0.7, -3.5]) and varied normals (not a planar indoor ceiling).
    constexpr size_t kGround = 600;
    constexpr size_t kCanopy = 500;
    constexpr size_t kTotal = kGround + kCanopy;
    std::vector<float> pts(kTotal * 3);
    std::vector<float> nrms(kTotal * 3);
    std::vector<float> cols(kTotal * 3, 0.4f);
    for (size_t i = 0; i < kGround; ++i) {
        pts[3 * i + 0] = float(i % 30) * 0.1f - 1.5f;
        pts[3 * i + 1] = 1.0f;
        pts[3 * i + 2] = float(i / 30) * 0.1f - 1.0f;
        nrms[3 * i + 0] = 0.0f;
        nrms[3 * i + 1] = -1.0f;
        nrms[3 * i + 2] = 0.0f;
    }
    for (size_t i = 0; i < kCanopy; ++i) {
        const size_t idx = kGround + i;
        const float angle = float(i) * 0.37f;
        const float ring = 0.5f + float(i % 10) * 0.5f;
        pts[3 * idx + 0] = std::cos(angle) * ring;
        pts[3 * idx + 1] = -(0.7f + float(i % 28) * 0.1f); // 2.8m vertical spread -> non-planar canopy
        pts[3 * idx + 2] = std::sin(angle) * ring;
        // Varied foliage normals (mostly angled, not purely downward slab)
        const float ny = 0.55f + 0.15f * float(i % 3);
        const float nx = std::sqrt(std::max(0.0f, 1.0f - ny * ny));
        nrms[3 * idx + 0] = nx * std::cos(angle);
        nrms[3 * idx + 1] = ny;
        nrms[3 * idx + 2] = nx * std::sin(angle);
    }
    const auto pts_gpu = lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto nrms_gpu = lfs::core::Tensor::from_vector(nrms, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto cols_gpu = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);

    auto s = makeSnapshot(1, 1, pts_gpu, kTotal);
    s->depth_colors = cols_gpu;
    s->depth_normals = nrms_gpu;
    lfs::slam::CameraSample cam;
    cam.id = 0;
    cam.center = {0.0, 0.0, 0.0};
    s->trajectory = {cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));
    EXPECT_FALSE(publisher.ceilingCutawayActive());

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const auto disp_pts = depth_node->point_cloud->means.cpu().contiguous();
    const float* p = disp_pts.ptr<float>();
    for (size_t i = 0; i < kTotal * 3; ++i) {
        EXPECT_TRUE(std::isfinite(p[i])) << "unexpected NaN at float index " << i;
    }
}

TEST(SlamScenePublisherTest, FinalizedSnapshotPublishesFiniteSettledSurface) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);

    // Indoor room: triggers live ceiling cutaway while running, then settles clean & finite on finish.
    constexpr size_t kFloor = 600;
    constexpr size_t kCeil = 400;
    constexpr size_t kTotal = kFloor + kCeil;
    std::vector<float> pts(kTotal * 3);
    std::vector<float> nrms(kTotal * 3);
    std::vector<float> cols(kTotal * 3);
    for (size_t i = 0; i < kFloor; ++i) {
        pts[3 * i + 0] = float(i % 30) * 0.1f - 1.5f;
        pts[3 * i + 1] = 1.0f;
        pts[3 * i + 2] = float(i / 30) * 0.1f - 1.0f;
        nrms[3 * i + 0] = 0.0f;
        nrms[3 * i + 1] = -1.0f;
        nrms[3 * i + 2] = 0.0f;
        cols[3 * i + 0] = 0.6f;
        cols[3 * i + 1] = 0.3f;
        cols[3 * i + 2] = 0.2f;
    }
    for (size_t i = 0; i < kCeil; ++i) {
        const size_t idx = kFloor + i;
        pts[3 * idx + 0] = float(i % 20) * 0.1f - 1.0f;
        pts[3 * idx + 1] = -0.8f;
        pts[3 * idx + 2] = float(i / 20) * 0.1f - 1.0f;
        nrms[3 * idx + 0] = 0.0f;
        nrms[3 * idx + 1] = 1.0f;
        nrms[3 * idx + 2] = 0.0f;
        cols[3 * idx + 0] = 0.8f;
        cols[3 * idx + 1] = 0.7f;
        cols[3 * idx + 2] = 0.5f;
    }
    const auto pts_gpu = lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto nrms_gpu = lfs::core::Tensor::from_vector(nrms, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto cols_gpu = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);

    auto s1 = makeSnapshot(1, 1, pts_gpu, kTotal);
    s1->depth_colors = cols_gpu;
    s1->depth_normals = nrms_gpu;
    lfs::slam::CameraSample cam;
    cam.id = 0;
    cam.center = {0.0, 0.0, 0.0};
    s1->trajectory = {cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    EXPECT_TRUE(publisher.ceilingCutawayActive());

    // Finalized snapshot (running == false) with the same depth revision must clear ceiling NaNs
    // and settle display colors to raw RGB without wavefront tint.
    auto s2 = makeSnapshot(2, 1, pts_gpu, kTotal);
    s2->running = false;
    s2->depth_colors = cols_gpu;
    s2->depth_normals = nrms_gpu;
    s2->trajectory = {cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_FALSE(publisher.ceilingCutawayActive());

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const auto final_pts = depth_node->point_cloud->means.cpu().contiguous();
    const auto final_cols = depth_node->point_cloud->colors.cpu().contiguous();
    for (size_t i = 0; i < kTotal * 3; ++i) {
        EXPECT_FLOAT_EQ(final_pts.ptr<float>()[i], pts[i]);
    }
    // LiveRgb settled without cyan wavefront preserves warm red > green > blue ordering.
    for (size_t i = 0; i < kTotal; ++i) {
        const float r = final_cols.ptr<float>()[3 * i + 0];
        const float g = final_cols.ptr<float>()[3 * i + 1];
        const float b = final_cols.ptr<float>()[3 * i + 2];
        EXPECT_TRUE(std::isfinite(r) && std::isfinite(g) && std::isfinite(b));
        EXPECT_GT(r, g);
        EXPECT_GT(g, b);
    }
}

TEST(SlamScenePublisherTest, NonBlockingStreamDisplaySyncProducesExactHostCopy) {
    cudaStream_t nb_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking), cudaSuccess);
    struct StreamGuard {
        cudaStream_t s;
        ~StreamGuard() {
            if (s) {
                (void)cudaStreamSynchronize(s);
                lfs::core::CudaMemoryPool::instance().release_stream(s);
                cudaStreamDestroy(s);
            }
        }
    } guard{nb_stream};

    constexpr size_t kN = 1024;
    std::vector<float> host_pts(kN * 3);
    std::vector<float> host_cols(kN * 3);
    for (size_t i = 0; i < kN; ++i) {
        host_pts[3 * i + 0] = float(i) * 0.01f;
        host_pts[3 * i + 1] = 1.0f;
        host_pts[3 * i + 2] = 2.0f;
        host_cols[3 * i + 0] = 0.25f;
        host_cols[3 * i + 1] = 0.50f;
        host_cols[3 * i + 2] = 0.75f;
    }
    auto pts_gpu = lfs::core::Tensor::from_vector(host_pts, {kN, 3}, lfs::core::Device::CPU).to(lfs::core::Device::CUDA, nb_stream);
    auto cols_gpu = lfs::core::Tensor::from_vector(host_cols, {kN, 3}, lfs::core::Device::CPU).to(lfs::core::Device::CUDA, nb_stream);
    pts_gpu.set_stream(nb_stream);
    cols_gpu.set_stream(nb_stream);

    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::RawRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    auto s = makeSnapshot(1, 1, pts_gpu, kN);
    s->running = false;
    s->depth_colors = cols_gpu;
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const auto disp_pts = depth_node->point_cloud->means.cpu().contiguous();
    const auto disp_cols = depth_node->point_cloud->colors.cpu().contiguous();
    for (size_t i = 0; i < kN * 3; ++i) {
        EXPECT_FLOAT_EQ(disp_pts.ptr<float>()[i], host_pts[i]);
        EXPECT_NEAR(disp_cols.ptr<float>()[i], host_cols[i], 1e-4f);
    }
}

TEST(SlamScenePublisherTest, ColorModeToggleAfterFinalizationPreservesSettledCutawayAndUpdatesColors) {
    constexpr size_t kFloor = 400;
    constexpr size_t kCeil = 400;
    constexpr size_t kTotal = kFloor + kCeil;

    std::vector<float> pts(kTotal * 3);
    std::vector<float> cols(kTotal * 3);
    std::vector<float> nrms(kTotal * 3);
    for (size_t i = 0; i < kFloor; ++i) {
        const float x = float(i % 20) * 0.2f - 2.0f;
        const float z = float(i / 20) * 0.2f - 2.0f;
        pts[3 * i + 0] = x;
        pts[3 * i + 1] = -1.0f;
        pts[3 * i + 2] = z;
        cols[3 * i + 0] = 0.9f;
        cols[3 * i + 1] = 0.2f;
        cols[3 * i + 2] = 0.1f;
        nrms[3 * i + 0] = 0.0f;
        nrms[3 * i + 1] = 1.0f;
        nrms[3 * i + 2] = 0.0f;
    }
    for (size_t i = 0; i < kCeil; ++i) {
        const size_t k = kFloor + i;
        const float x = float(i % 20) * 0.2f - 2.0f;
        const float z = float(i / 20) * 0.2f - 2.0f;
        pts[3 * k + 0] = x;
        pts[3 * k + 1] = 1.5f;
        pts[3 * k + 2] = z;
        cols[3 * k + 0] = 0.9f;
        cols[3 * k + 1] = 0.2f;
        cols[3 * k + 2] = 0.1f;
        nrms[3 * k + 0] = 0.0f;
        nrms[3 * k + 1] = -1.0f;
        nrms[3 * k + 2] = 0.0f;
    }

    auto pts_gpu = lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA);
    auto cols_gpu = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);
    auto nrms_gpu = lfs::core::Tensor::from_vector(nrms, {kTotal, 3}, lfs::core::Device::CUDA);

    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);

    lfs::slam::CameraSample cam;
    cam.center = glm::dvec3(0.0, 0.0, 0.0);

    // Live indoor snapshot activates cutaway, finalized snapshot settles cutaway off.
    auto s1 = makeSnapshot(1, 1, pts_gpu, kTotal);
    s1->running = true;
    s1->depth_colors = cols_gpu;
    s1->depth_normals = nrms_gpu;
    s1->trajectory = {cam};
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    EXPECT_TRUE(publisher.ceilingCutawayActive());

    auto s2 = makeSnapshot(2, 1, pts_gpu, kTotal);
    s2->running = false;
    s2->depth_colors = cols_gpu;
    s2->depth_normals = nrms_gpu;
    s2->trajectory = {cam};
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_FALSE(publisher.ceilingCutawayActive());

    // Switching to LiDAR height coloring after finalization must recolor without re-activating ceiling cutaway.
    publisher.setColorMode(lfs::vis::SlamColorMode::LidarHeight);
    EXPECT_FALSE(publisher.ceilingCutawayActive());
    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const auto lidar_pts = depth_node->point_cloud->means.cpu().contiguous();
    const auto lidar_cols = depth_node->point_cloud->colors.cpu().contiguous();
    for (size_t i = 0; i < kTotal * 3; ++i)
        EXPECT_TRUE(std::isfinite(lidar_pts.ptr<float>()[i]));
    // Floor (y=-1) and ceiling (y=+1.5) must get distinct LiDAR height ramp colors (unlike uniform raw RGB).
    const float floor_b = lidar_cols.ptr<float>()[2];
    const float ceil_b = lidar_cols.ptr<float>()[3 * kFloor + 2];
    EXPECT_NE(floor_b, ceil_b);

    // Switching back to RawRgb restores exact source RGB and keeps cutaway settled off.
    publisher.setColorMode(lfs::vis::SlamColorMode::RawRgb);
    EXPECT_FALSE(publisher.ceilingCutawayActive());
    const auto raw_cols = depth_node->point_cloud->colors.cpu().contiguous();
    EXPECT_NEAR(raw_cols.ptr<float>()[0], 0.9f, 1e-3f);
    EXPECT_NEAR(raw_cols.ptr<float>()[1], 0.2f, 1e-3f);
    EXPECT_NEAR(raw_cols.ptr<float>()[2], 0.1f, 1e-3f);
}

TEST(SlamScenePublisherTest, FinalizedAppendClearsPriorLiveWavefrontTint) {
    constexpr size_t kInitial = 512;
    constexpr size_t kFinal = 768;

    std::vector<float> pts(kFinal * 3);
    std::vector<float> cols(kFinal * 3);
    for (size_t i = 0; i < kFinal; ++i) {
        pts[3 * i + 0] = float(i) * 0.01f;
        pts[3 * i + 1] = 0.0f;
        pts[3 * i + 2] = 2.0f;
        cols[3 * i + 0] = 0.9f;
        cols[3 * i + 1] = 0.2f;
        cols[3 * i + 2] = 0.1f;
    }

    auto pts1 = lfs::core::Tensor::from_vector(std::vector<float>(pts.begin(), pts.begin() + kInitial * 3),
                                               {kInitial, 3}, lfs::core::Device::CUDA);
    auto cols1 = lfs::core::Tensor::from_vector(std::vector<float>(cols.begin(), cols.begin() + kInitial * 3),
                                                {kInitial, 3}, lfs::core::Device::CUDA);
    auto pts2 = lfs::core::Tensor::from_vector(pts, {kFinal, 3}, lfs::core::Device::CUDA);
    auto cols2 = lfs::core::Tensor::from_vector(cols, {kFinal, 3}, lfs::core::Device::CUDA);

    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    // First live snapshot starts a cyan scan wavefront over [0, kInitial).
    auto s1 = makeSnapshot(1, 1, pts1, kInitial);
    s1->running = true;
    s1->depth_colors = cols1;
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));

    // Finalized snapshot (running == false) that ALSO appends new depth points [kInitial, kFinal)
    // must still repaint [0, kInitial) so no stale cyan wavefront tint remains anywhere.
    auto s2 = makeSnapshot(2, 2, pts2, kFinal);
    s2->running = false;
    s2->depth_colors = cols2;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const auto final_cols = depth_node->point_cloud->colors.cpu().contiguous();
    ASSERT_EQ(final_cols.shape()[0], kFinal);
    for (size_t i = 0; i < kFinal; ++i) {
        const float r = final_cols.ptr<float>()[3 * i + 0];
        const float g = final_cols.ptr<float>()[3 * i + 1];
        const float b = final_cols.ptr<float>()[3 * i + 2];
        EXPECT_GT(r, 0.7f) << "stale cyan wavefront tint at point " << i;
        EXPECT_GT(r, g) << "unexpected cyan tint at point " << i;
        EXPECT_GT(g, b) << "unexpected blue/cyan tint at point " << i;
    }
}

TEST(SlamScenePublisherTest, PostFinalizationCutawayToggleKeepsSettledCloudFinite) {
    constexpr size_t kFloor = 400;
    constexpr size_t kCeil = 400;
    constexpr size_t kTotal = kFloor + kCeil;

    std::vector<float> pts(kTotal * 3);
    std::vector<float> cols(kTotal * 3, 0.5f);
    std::vector<float> nrms(kTotal * 3);
    for (size_t i = 0; i < kFloor; ++i) {
        pts[3 * i + 0] = float(i % 20) * 0.2f - 2.0f;
        pts[3 * i + 1] = 1.0f;
        pts[3 * i + 2] = float(i / 20) * 0.2f - 2.0f;
        nrms[3 * i + 0] = 0.0f;
        nrms[3 * i + 1] = -1.0f;
        nrms[3 * i + 2] = 0.0f;
    }
    for (size_t i = 0; i < kCeil; ++i) {
        const size_t k = kFloor + i;
        pts[3 * k + 0] = float(i % 20) * 0.2f - 2.0f;
        pts[3 * k + 1] = -0.8f;
        pts[3 * k + 2] = float(i / 20) * 0.2f - 2.0f;
        nrms[3 * k + 0] = 0.0f;
        nrms[3 * k + 1] = 1.0f;
        nrms[3 * k + 2] = 0.0f;
    }

    auto pts_gpu = lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA);
    auto cols_gpu = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);
    auto nrms_gpu = lfs::core::Tensor::from_vector(nrms, {kTotal, 3}, lfs::core::Device::CUDA);

    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);

    lfs::slam::CameraSample cam;
    cam.center = glm::dvec3(0.0, 0.0, 0.0);

    auto s1 = makeSnapshot(1, 1, pts_gpu, kTotal);
    s1->running = true;
    s1->depth_colors = cols_gpu;
    s1->depth_normals = nrms_gpu;
    s1->trajectory = {cam};
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    EXPECT_TRUE(publisher.ceilingCutawayActive());

    auto s2 = makeSnapshot(2, 1, pts_gpu, kTotal);
    s2->running = false;
    s2->depth_colors = cols_gpu;
    s2->depth_normals = nrms_gpu;
    s2->trajectory = {cam};
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_FALSE(publisher.ceilingCutawayActive());

    // Toggling cutaway Off -> Auto after finalization must never re-hide the settled cloud with NaNs.
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);
    EXPECT_FALSE(publisher.ceilingCutawayActive());
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Auto);
    EXPECT_FALSE(publisher.ceilingCutawayActive());

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const auto means = depth_node->point_cloud->means.cpu().contiguous();
    for (size_t i = 0; i < kTotal * 3; ++i)
        EXPECT_TRUE(std::isfinite(means.ptr<float>()[i])) << "unexpected NaN after post-finalization toggle at " << i;
}

TEST(SlamScenePublisherTest, IncrementalAppendRecordsDirtyTailAndOrdersDepthBeforeTrajectory) {
    // 1. Verify PointCloud dirty-tail ring history tracks consecutive mutations cleanly.
    lfs::core::PointCloud pc;
    pc.recordRenderDirtyRange(2, 0);
    EXPECT_FALSE(pc.dirtyBeginSince(1).has_value());
    pc.recordRenderDirtyRange(3, 100);
    pc.recordRenderDirtyRange(4, 120);
    const auto min_since_2 = pc.dirtyBeginSince(2);
    ASSERT_TRUE(min_since_2.has_value());
    EXPECT_EQ(*min_since_2, 100u);
    const auto min_since_3 = pc.dirtyBeginSince(3);
    ASSERT_TRUE(min_since_3.has_value());
    EXPECT_EQ(*min_since_3, 120u);

    // 2. Verify SlamScenePublisher records a partial dirty-tail on incremental Depth appends
    // and adds Depth ahead of Trajectory so Trajectory growth never shifts Depth in merge order.
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LidarHeight);

    constexpr size_t kCap = 2000;
    std::vector<float> host_pts(kCap * 3, 0.0f);
    for (size_t i = 0; i < kCap; ++i) {
        host_pts[3 * i + 0] = float(i % 50) * 0.1f;
        host_pts[3 * i + 1] = float(i / 50) * 0.1f;
        host_pts[3 * i + 2] = 2.0f;
    }
    const auto gpu_storage = lfs::core::Tensor::from_vector(host_pts, {kCap, 3}, lfs::core::Device::CUDA);

    auto makeTraj = [](size_t count) {
        std::vector<lfs::slam::CameraSample> traj;
        for (size_t i = 0; i < count; ++i) {
            lfs::slam::CameraSample c;
            c.id = static_cast<uint32_t>(i);
            c.center = glm::dvec3(double(i) * 0.1, 0.0, 0.0);
            traj.push_back(c);
        }
        return traj;
    };

    auto s1 = makeSnapshot(1, 1, makeNativeDensePrefix(gpu_storage, 500), 500);
    s1->trajectory = makeTraj(2);
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    const auto* traj_node = scene.getNode("Camera Tracking Trajectory");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(traj_node, nullptr);
    EXPECT_LT(depth_node->id, traj_node->id);
    const uint64_t rev1 = depth_node->point_cloud->render_cache_revision;
    ASSERT_GT(rev1, 0u);

    auto s2 = makeSnapshot(2, 2, makeNativeDensePrefix(gpu_storage, 600), 600);
    s2->trajectory = makeTraj(3);
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    const auto dirty_after_append = depth_node->point_cloud->dirtyBeginSince(rev1);
    ASSERT_TRUE(dirty_after_append.has_value());
    EXPECT_EQ(*dirty_after_append, 500u);
    EXPECT_EQ(depth_node->point_cloud->render_cache_revision, rev1 + 1u);
}

TEST(SlamScenePublisherTest, ColorModeSwitchingMarksFullDirtyAndUpdatesHeightVsRgbCleanly) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    constexpr size_t kN = 128;
    std::vector<float> pts(kN * 3, 0.0f);
    std::vector<float> cols(kN * 3, 0.0f);
    std::vector<float> nrms(kN * 3, 0.0f);
    for (size_t i = 0; i < kN; ++i) {
        pts[3 * i + 0] = float(i % 16) * 0.2f;
        pts[3 * i + 1] = float(i) * 0.1f - 6.0f; // wide elevation span for distinct Turbo height colors
        pts[3 * i + 2] = 3.0f;
        cols[3 * i + 0] = 0.65f;
        cols[3 * i + 1] = 0.55f;
        cols[3 * i + 2] = 0.40f;
        nrms[3 * i + 1] = -1.0f;
    }

    auto s = makeSnapshot(1, 1, lfs::core::Tensor::from_vector(pts, {kN, 3}, lfs::core::Device::CUDA), kN);
    s->running = true;
    s->depth_colors = lfs::core::Tensor::from_vector(cols, {kN, 3}, lfs::core::Device::CUDA);
    s->depth_normals = lfs::core::Tensor::from_vector(nrms, {kN, 3}, lfs::core::Device::CUDA);
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));

    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    const uint64_t rev_live = depth_node->point_cloud->render_cache_revision;

    // Switch LiveRgb -> LidarHeight: must bump revision, clear partial dirty tail (full upload), and emit Turbo height ramp.
    publisher.setColorMode(lfs::vis::SlamColorMode::LidarHeight);
    const uint64_t rev_height = depth_node->point_cloud->render_cache_revision;
    EXPECT_GT(rev_height, rev_live);
    EXPECT_FALSE(depth_node->point_cloud->dirtyBeginSince(rev_live).has_value());
    const auto cols_h = depth_node->point_cloud->colors.cpu().contiguous();
    // Lowest vs highest elevation point must differ significantly in Turbo color (unlike flat warm RGB).
    const float diff_height =
        std::abs(cols_h.ptr<float>()[0] - cols_h.ptr<float>()[(kN - 1) * 3 + 0]) +
        std::abs(cols_h.ptr<float>()[2] - cols_h.ptr<float>()[(kN - 1) * 3 + 2]);
    EXPECT_GT(diff_height, 0.35f);

    // Switch LidarHeight -> RawRgb: must clear partial dirty tail (full upload) and match source RGB identically.
    publisher.setColorMode(lfs::vis::SlamColorMode::RawRgb);
    const uint64_t rev_raw = depth_node->point_cloud->render_cache_revision;
    EXPECT_GT(rev_raw, rev_height);
    EXPECT_FALSE(depth_node->point_cloud->dirtyBeginSince(rev_height).has_value());
    const auto cols_r = depth_node->point_cloud->colors.cpu().contiguous();
    EXPECT_NEAR(cols_r.ptr<float>()[0], 0.65f, 1e-4f);
    EXPECT_NEAR(cols_r.ptr<float>()[1], 0.55f, 1e-4f);
    EXPECT_NEAR(cols_r.ptr<float>()[2], 0.40f, 1e-4f);

    // Switch RawRgb -> LiveRgb: must clear partial dirty tail (full upload) and NOT leave cyan birth-time flashes.
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    const uint64_t rev_live2 = depth_node->point_cloud->render_cache_revision;
    EXPECT_GT(rev_live2, rev_raw);
    EXPECT_FALSE(depth_node->point_cloud->dirtyBeginSince(rev_raw).has_value());
    const auto cols_l2 = depth_node->point_cloud->colors.cpu().contiguous();
    // Warm source RGB (0.65, 0.55, 0.40) must remain warm (R > B) without cyan flash artifact.
    EXPECT_GT(cols_l2.ptr<float>()[0], cols_l2.ptr<float>()[2] + 0.10f);
}

TEST(SlamScenePublisherTest, SyncProposedCamerasLiveUpdatesStandardColmapFrustums) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    constexpr size_t kN = 32;
    std::vector<float> pts(kN * 3, 1.0f);
    auto s = makeSnapshot(1, 1, lfs::core::Tensor::from_vector(pts, {kN, 3}, lfs::core::Device::CUDA), kN);
    s->running = false;
    s->image_width = 640;
    s->image_height = 480;
    s->fx = 500.0;
    s->fy = 500.0;
    s->cx = 320.0;
    s->cy = 240.0;

    // Include one live camera (UINT32_MAX) and 4 dataset keyframe cameras (ids 10..13).
    lfs::slam::CameraSample live_cam;
    live_cam.id = UINT32_MAX;
    live_cam.center = glm::dvec3(0.0, 0.0, 0.0);
    s->cameras.push_back(live_cam);
    for (uint32_t id = 10; id < 14; ++id) {
        lfs::slam::CameraSample cam;
        cam.id = id;
        cam.lens_index = id % 2;
        cam.center = glm::dvec3(double(id - 10) * 1.5, 0.0, 0.0);
        cam.image_width = 640;
        cam.image_height = 480;
        cam.fx = 500.0;
        cam.fy = 500.0;
        cam.cx = 320.0;
        cam.cy = 240.0;
        s->cameras.push_back(cam);
    }

    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));

    // 1. Sync a subset {10, 12}: only those 2 dataset frustums are visible & training-enabled.
    const std::vector<uint32_t> subset1 = {10u, 12u};
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, subset1), 2u);
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), 2u);
    const auto* live_node = scene.getNode("Live camera lens 1");
    ASSERT_NE(live_node, nullptr);
    EXPECT_FALSE(live_node->visible);

    // 2. Tweaking sliders to {11, 12, 13} live-updates visibility without recreating nodes.
    const std::vector<uint32_t> subset2 = {11u, 12u, 13u};
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, subset2), 3u);
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), 3u);

    // 3. Clearing filter (std::nullopt) shows all 4 dataset frustums.
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, std::nullopt), 4u);
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), 4u);
}

TEST(SlamScenePublisherTest, ExplicitCutawayOnSlicesOutdoorAndFinalizedCloudsAndRestoresCleanly) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LidarHeight);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    // Outdoor scene with NO normals and NO indoor ceiling: ground below camera (y = +1.0)
    // and tall structures / canopy well above camera (y = -2.0).
    constexpr size_t kGround = 200;
    constexpr size_t kAbove = 200;
    constexpr size_t kTotal = kGround + kAbove;
    std::vector<float> pts(kTotal * 3);
    std::vector<float> cols(kTotal * 3, 0.5f);
    for (size_t i = 0; i < kGround; ++i) {
        pts[3 * i + 0] = float(i % 20) * 0.2f - 2.0f;
        pts[3 * i + 1] = 1.0f; // 1.0m below camera (+Y is down in dataset frame)
        pts[3 * i + 2] = float(i / 20) * 0.2f - 1.0f;
    }
    for (size_t i = 0; i < kAbove; ++i) {
        const size_t idx = kGround + i;
        pts[3 * idx + 0] = float(i % 20) * 0.2f - 2.0f;
        pts[3 * idx + 1] = -2.0f; // 2.0m above camera (-Y is up)
        pts[3 * idx + 2] = float(i / 20) * 0.2f - 1.0f;
    }
    const auto pts_gpu = lfs::core::Tensor::from_vector(pts, {kTotal, 3}, lfs::core::Device::CUDA);
    const auto cols_gpu = lfs::core::Tensor::from_vector(cols, {kTotal, 3}, lfs::core::Device::CUDA);

    // Publish finalized (!running) snapshot with cutaway Off -> all points finite.
    auto s = makeSnapshot(1, 1, pts_gpu, kTotal);
    s->depth_colors = cols_gpu;
    s->running = false;
    lfs::slam::CameraSample cam;
    cam.id = 0;
    cam.center = {0.0, 0.0, 0.0};
    s->trajectory = {cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));
    EXPECT_FALSE(publisher.ceilingCutawayActive());

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);

    // Explicitly turning Cutaway On after finalization MUST slice overhead points cleanly
    // even on outdoor / normal-less clouds.
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::On);
    EXPECT_TRUE(publisher.ceilingCutawayActive());
    {
        const auto disp = depth_node->point_cloud->means.cpu().contiguous();
        const float* p = disp.ptr<float>();
        size_t finite_ground = 0, culled_above = 0;
        for (size_t i = 0; i < kGround; ++i) {
            if (std::isfinite(p[3 * i]) && std::isfinite(p[3 * i + 1]) && std::isfinite(p[3 * i + 2]))
                ++finite_ground;
        }
        for (size_t i = kGround; i < kTotal; ++i) {
            if (!std::isfinite(p[3 * i]))
                ++culled_above;
        }
        EXPECT_EQ(finite_ground, kGround);
        EXPECT_EQ(culled_above, kAbove);
    }

    // Turning Cutaway Off restores every point cleanly with zero NaNs.
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);
    EXPECT_FALSE(publisher.ceilingCutawayActive());
    {
        const auto disp = depth_node->point_cloud->means.cpu().contiguous();
        const float* p = disp.ptr<float>();
        for (size_t i = 0; i < kTotal * 3; ++i) {
            EXPECT_TRUE(std::isfinite(p[i])) << "unexpected NaN after cutaway Off at " << i;
        }
    }
}

TEST(SlamScenePublisherTest, WarpEpochRescaleHidesStalePreWarpDepthAndRestoresPostWarpSurface) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::RawRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    auto make_cloud = [](float scale, size_t n) {
        std::vector<float> pts(n * 3);
        std::vector<float> cols(n * 3, 0.6f);
        for (size_t i = 0; i < n; ++i) {
            pts[3 * i + 0] = scale * (float(i % 8) * 0.1f);
            pts[3 * i + 1] = scale * (float((i / 8) % 8) * 0.1f);
            pts[3 * i + 2] = scale * (float(i / 64) * 0.1f);
        }
        return std::pair{
            lfs::core::Tensor::from_vector(pts, {n, 3}, lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector(cols, {n, 3}, lfs::core::Device::CPU),
        };
    };

    // 1. Live tracking at warp epoch 0 publishes compatible sparse + depth clouds.
    auto [sparse_small, sparse_cols] = make_cloud(1.0f, 64);
    auto [depth_small, depth_cols] = make_cloud(1.0f, 128);
    auto s1 = makeSnapshot(1, 1, depth_small, 128);
    s1->running = true;
    s1->points = sparse_small;
    s1->colors = sparse_cols;
    s1->depth_colors = depth_cols;
    s1->map_version = 10;
    s1->depth_map_version = 10;
    s1->map_warp_epoch = 0;
    s1->depth_warp_epoch = 0;
    s1->depth_surface_stale = false;
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    EXPECT_TRUE(depth_node->visible);

    // 2. Normal incremental map_version tick (same warp epoch, still running) must NOT flicker/hide depth.
    auto s2 = makeSnapshot(2, 1, depth_small, 128);
    s2->running = true;
    s2->points = sparse_small;
    s2->colors = sparse_cols;
    s2->depth_colors = depth_cols;
    s2->map_version = 11;
    s2->depth_map_version = 10;
    s2->map_warp_epoch = 0;
    s2->depth_warp_epoch = 0;
    s2->depth_surface_stale = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_TRUE(scene.getNode("Camera Tracking Depth")->visible);

    // 3. Global metric rescaling advances map_warp_epoch to 1 while deferred drain retains epoch-0 depth.
    //    The tiny pre-rescale depth node must be hidden immediately and full rescaled sparse points shown.
    auto [sparse_rescaled, sparse_rescaled_cols] = make_cloud(10.0f, 64);
    auto s3 = makeSnapshot(3, 2, depth_small, 128);
    s3->running = true;
    s3->points = sparse_rescaled;
    s3->colors = sparse_rescaled_cols;
    s3->depth_colors = depth_cols;
    s3->map_version = 20;
    s3->depth_map_version = 10;
    s3->map_warp_epoch = 1;
    s3->depth_warp_epoch = 0;
    s3->depth_surface_stale = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s3, scene, true));
    EXPECT_FALSE(scene.getNode("Camera Tracking Depth")->visible);
    const auto* sparse_node = scene.getNode("Camera Tracking Points");
    ASSERT_NE(sparse_node, nullptr);
    EXPECT_TRUE(sparse_node->visible);
    EXPECT_EQ(sparse_node->gaussian_count, 64u);

    // 4. Fresh post-rescale depth arrives at warp epoch 1 -> Camera Tracking Depth automatically reappears.
    auto [depth_rescaled, depth_rescaled_cols] = make_cloud(10.0f, 160);
    auto s4 = makeSnapshot(4, 3, depth_rescaled, 160);
    s4->running = true;
    s4->points = sparse_rescaled;
    s4->colors = sparse_rescaled_cols;
    s4->depth_colors = depth_rescaled_cols;
    s4->map_version = 20;
    s4->depth_map_version = 20;
    s4->map_warp_epoch = 1;
    s4->depth_warp_epoch = 1;
    s4->depth_surface_stale = false;
    ASSERT_NO_THROW(publisher.publishSnapshot(s4, scene, true));
    EXPECT_TRUE(scene.getNode("Camera Tracking Depth")->visible);
    EXPECT_EQ(scene.getNode("Camera Tracking Depth")->gaussian_count, 160u);

    // 5. Finishing (!running) with a stale depth surface hides the stale depth node.
    auto s5 = makeSnapshot(5, 3, depth_rescaled, 160);
    s5->running = false;
    s5->points = sparse_rescaled;
    s5->colors = sparse_rescaled_cols;
    s5->depth_colors = depth_rescaled_cols;
    s5->map_version = 25;
    s5->depth_map_version = 20;
    s5->map_warp_epoch = 1;
    s5->depth_warp_epoch = 1;
    s5->depth_surface_stale = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s5, scene, true));
    EXPECT_FALSE(scene.getNode("Camera Tracking Depth")->visible);
}

namespace {
    struct SceneChangedSubscriptionGuard {
        lfs::event::HandlerId id = 0;

        SceneChangedSubscriptionGuard() = default;
        explicit SceneChangedSubscriptionGuard(lfs::event::HandlerId handler_id) : id(handler_id) {}
        SceneChangedSubscriptionGuard(const SceneChangedSubscriptionGuard&) = delete;
        SceneChangedSubscriptionGuard& operator=(const SceneChangedSubscriptionGuard&) = delete;
        ~SceneChangedSubscriptionGuard() {
            if (id != 0) {
                lfs::event::EventBridge::instance().unsubscribe(
                    typeid(lfs::core::events::state::SceneChanged), id);
            }
        }
    };
} // namespace

TEST(SlamScenePublisherTest, TransientModeMarksSubtreeAndEmitsNoDocumentChange) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setTransient(true);
    EXPECT_TRUE(publisher.transient());

    int document_changes = 0;
    const SceneChangedSubscriptionGuard sub(lfs::core::events::state::SceneChanged::when(
        [&](const lfs::core::events::state::SceneChanged& event) {
            if (event.document_changed) {
                ++document_changes;
            }
        }));

    const auto dense_pts = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 2.f, 1.f, 0.f, 2.f, 0.f, 1.f, 2.f, 1.f, 1.f, 2.f},
        {4, 3}, lfs::core::Device::CPU);
    auto snap = makeSnapshot(1, 1, dense_pts, 4);
    lfs::slam::CameraSample live_cam{};
    live_cam.id = UINT32_MAX;
    live_cam.lens_index = 0;
    live_cam.rotation = glm::dmat3(1.0);
    live_cam.center = glm::dvec3(0.0, 0.0, 0.0);
    live_cam.image_width = 640;
    live_cam.image_height = 480;
    live_cam.fx = 500.0;
    live_cam.fy = 500.0;
    live_cam.cx = 319.5;
    live_cam.cy = 239.5;
    lfs::slam::CameraSample kf_cam = live_cam;
    kf_cam.id = 1;
    kf_cam.center = glm::dvec3(1.0, 0.0, 0.0);
    snap->cameras = {live_cam, kf_cam};

    ASSERT_NO_THROW(publisher.publishSnapshot(snap, scene, true));
    EXPECT_GT(publisher.syncProposedCameras(snap, scene), 0u);

    const auto* root = scene.getNode("Camera Tracking");
    ASSERT_NE(root, nullptr);
    EXPECT_TRUE(root->transient);
    for (const auto* node : scene.getNodes()) {
        ASSERT_NE(node, nullptr);
        EXPECT_TRUE(node->transient) << "Node '" << node->name << "' must be transient";
    }

    // Mutating transform/visibility or removing the transient subtree must not dirty the document.
    scene.setNodeTransform(root->id, glm::mat4(1.0f));
    scene.setNodeVisibility(root->id, false);
    scene.removeNode("Camera Tracking");
    EXPECT_EQ(scene.getNodeCount(), 0u);
    EXPECT_EQ(document_changes, 0);
}

TEST(SlamScenePublisherTest, TransientModePreservesPersistentNodesWithSameName) {
    lfs::core::Scene scene;
    const auto persistent_id = scene.addGroup("Camera Tracking");
    ASSERT_NE(persistent_id, lfs::core::NULL_NODE);
    const auto persistent_uuid = scene.getNodeById(persistent_id)->uuid;

    int document_changes = 0;
    const SceneChangedSubscriptionGuard sub(lfs::core::events::state::SceneChanged::when(
        [&](const lfs::core::events::state::SceneChanged& event) {
            if (event.document_changed) {
                ++document_changes;
            }
        }));

    lfs::vis::SlamScenePublisher publisher;
    publisher.setTransient(true);
    const auto dense_pts = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 2.f, 1.f, 0.f, 2.f, 0.f, 1.f, 2.f, 1.f, 1.f, 2.f},
        {4, 3}, lfs::core::Device::CPU);
    auto snap = makeSnapshot(1, 1, dense_pts, 4);

    ASSERT_NO_THROW(publisher.publishSnapshot(snap, scene, true));
    EXPECT_EQ(document_changes, 0);

    // The pre-existing persistent node must remain intact.
    const auto* existing = scene.getNodeByUuid(persistent_uuid);
    ASSERT_NE(existing, nullptr);
    EXPECT_FALSE(existing->transient);
    EXPECT_EQ(existing->name, "Camera Tracking");

    // Transient preview published under a non-colliding transient name.
    EXPECT_NE(publisher.name(), "Camera Tracking");
    const auto* preview_root = scene.getNode(publisher.name());
    ASSERT_NE(preview_root, nullptr);
    EXPECT_TRUE(preview_root->transient);
}

TEST(SlamScenePublisherTest, SetTransientToggleAfterPublishNotifiesDocumentChange) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setTransient(true);

    int document_changes = 0;
    const SceneChangedSubscriptionGuard sub(lfs::core::events::state::SceneChanged::when(
        [&](const lfs::core::events::state::SceneChanged& event) {
            if (event.document_changed) {
                ++document_changes;
            }
        }));

    const auto dense_pts = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 2.f, 1.f, 0.f, 2.f, 0.f, 1.f, 2.f, 1.f, 1.f, 2.f},
        {4, 3}, lfs::core::Device::CPU);
    auto snap = makeSnapshot(1, 1, dense_pts, 4);
    ASSERT_NO_THROW(publisher.publishSnapshot(snap, scene, true));
    EXPECT_EQ(document_changes, 0);

    // Idempotent call emits no document change.
    publisher.setTransient(true);
    EXPECT_EQ(document_changes, 0);

    // Promoting transient nodes to persistent dirties the document.
    publisher.setTransient(false);
    EXPECT_EQ(document_changes, 1);
    const auto* root = scene.getNode(publisher.name());
    ASSERT_NE(root, nullptr);
    EXPECT_FALSE(root->transient);

    // Demoting persistent nodes back to transient also dirties the document.
    publisher.setTransient(true);
    EXPECT_EQ(document_changes, 2);
    EXPECT_TRUE(root->transient);
}

TEST(SlamScenePublisherTest, MergeTransitionRemovesObsoleteLiveCameraNode) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    const auto pts = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 2.f, 1.f, 0.f, 2.f, 0.f, 1.f, 2.f, 1.f, 1.f, 2.f},
        {4, 3}, lfs::core::Device::CPU);

    // 1. Live followed parallel submap snapshot carries a live camera (UINT32_MAX).
    auto live_snap = makeSnapshot(1, 1, pts, 4);
    live_snap->running = true;
    live_snap->parallel_submap_active = true;
    lfs::slam::CameraSample live_cam;
    live_cam.id = UINT32_MAX;
    live_cam.lens_index = 0;
    live_cam.center = glm::dvec3(0.25, 0.0, 0.0);
    live_snap->cameras.push_back(live_cam);
    ASSERT_NO_THROW(publisher.publishSnapshot(live_snap, scene, false));
    ASSERT_NE(scene.getNode("Live camera lens 1"), nullptr);

    // 2. Merged unified snapshot removes the live camera sample -> obsolete live camera node MUST be removed.
    auto merged_snap = makeSnapshot(2, 2, pts, 4);
    merged_snap->running = false;
    merged_snap->parallel_submap_active = false;
    merged_snap->map_warp_epoch = 2;
    lfs::slam::CameraSample kf_cam;
    kf_cam.id = 1;
    kf_cam.is_slam_keyframe = true;
    kf_cam.center = glm::dvec3(0.0, 0.0, 0.0);
    merged_snap->cameras.push_back(kf_cam);
    ASSERT_NO_THROW(publisher.publishSnapshot(merged_snap, scene, false));
    EXPECT_EQ(scene.getNode("Live camera lens 1"), nullptr);
}

TEST(SlamScenePublisherTest, CornerPreservingTrajectoryDecimationPreservesEndpointsAndTurnsWithinBudget) {
    // Construct a 2000-vertex path with two long straight legs meeting at a sharp 90-degree corner
    // at index 1000, plus a forced segment break at index 1500.
    constexpr size_t kCount = 2000;
    constexpr size_t kCornerIdx = 1000;
    constexpr size_t kBreakIdx = 1500;
    constexpr size_t kBudget = 900;

    std::vector<glm::vec3> pts(kCount);
    std::vector<uint8_t> forced(kCount, 0);
    for (size_t i = 0; i <= kCornerIdx; ++i)
        pts[i] = {static_cast<float>(i) * 0.05f, 0.0f, 0.0f};
    for (size_t i = kCornerIdx + 1; i < kCount; ++i)
        pts[i] = {static_cast<float>(kCornerIdx) * 0.05f, 0.0f, static_cast<float>(i - kCornerIdx) * 0.05f};
    forced[kBreakIdx - 1] = 1;
    forced[kBreakIdx] = 1;

    const auto kept = lfs::vis::decimateSlamTrajectoryIndices(pts, forced, kBudget);
    ASSERT_FALSE(kept.empty());
    EXPECT_LE(kept.size(), kBudget);
    EXPECT_EQ(kept.front(), 0u);
    EXPECT_EQ(kept.back(), kCount - 1);
    EXPECT_TRUE(std::is_sorted(kept.begin(), kept.end()));
    EXPECT_NE(std::find(kept.begin(), kept.end(), kCornerIdx), kept.end());
    EXPECT_NE(std::find(kept.begin(), kept.end(), kBreakIdx - 1), kept.end());
    EXPECT_NE(std::find(kept.begin(), kept.end(), kBreakIdx), kept.end());
}

TEST(SlamScenePublisherTest, SparseSupportWeightingModulatesWeakPointsAndFallsBackCleanly) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);

    auto s1 = makeSnapshot(1, 0, {}, 0);
    s1->map_points = 2;
    s1->points = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 1.f, 1.f, 0.f, 1.f}, {2, 3}, lfs::core::Device::CPU);
    s1->colors = lfs::core::Tensor::from_vector(
        std::vector<float>{1.f, 1.f, 1.f, 1.f, 1.f, 1.f}, {2, 3}, lfs::core::Device::CPU);
    // Point 0: weakly supported (2 tracks, 0.5 deg parallax); Point 1: strongly supported (10 tracks, 12 deg parallax).
    s1->point_track_lengths = lfs::core::Tensor::from_vector(
        std::vector<int32_t>{2, 10}, {2}, lfs::core::Device::CPU);
    s1->point_parallax_deg = lfs::core::Tensor::from_vector(
        std::vector<float>{0.5f, 12.0f}, {2}, lfs::core::Device::CPU);

    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, false));
    const auto* pts_node = scene.getNode("Camera Tracking Points");
    ASSERT_NE(pts_node, nullptr);
    ASSERT_NE(pts_node->point_cloud, nullptr);
    const auto cols = pts_node->point_cloud->colors.cpu().contiguous();
    const float* c = cols.ptr<float>();
    EXPECT_LT(c[0], 0.55f); // Weakly supported point is faint
    EXPECT_GT(c[3], 0.95f); // Strongly supported point is solid
    EXPECT_LT(c[0], c[3]);

    // Mismatched / absent support arrays fall back cleanly to full brightness.
    auto s2 = makeSnapshot(2, 0, {}, 0);
    s2->map_points = 2;
    s2->points = lfs::core::Tensor::from_vector(
        std::vector<float>{0.f, 0.f, 2.f, 1.f, 0.f, 2.f}, {2, 3}, lfs::core::Device::CPU);
    s2->colors = lfs::core::Tensor::from_vector(
        std::vector<float>{0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f}, {2, 3}, lfs::core::Device::CPU);
    s2->point_track_lengths = lfs::core::Tensor::from_vector(
        std::vector<int32_t>{2}, {1}, lfs::core::Device::CPU); // Intentional length mismatch
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, false));
    const auto cols2 = pts_node->point_cloud->colors.cpu().contiguous();
    EXPECT_NEAR(cols2.ptr<float>()[0], 0.8f, 1e-4f);
    EXPECT_NEAR(cols2.ptr<float>()[3], 0.8f, 1e-4f);
}

TEST(SlamScenePublisherTest, LoopClosureDimsDenseCloudWhileRunningAndHidesWhenFinalized) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::RawRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    auto make_vivid_cloud = [](size_t n) {
        std::vector<float> pts(n * 3);
        std::vector<float> cols(n * 3);
        for (size_t i = 0; i < n; ++i) {
            pts[3 * i + 0] = float(i % 8) * 0.2f;
            pts[3 * i + 1] = float((i / 8) % 8) * 0.2f;
            pts[3 * i + 2] = float(i / 64) * 0.2f;
            cols[3 * i + 0] = 0.90f;
            cols[3 * i + 1] = 0.20f;
            cols[3 * i + 2] = 0.10f;
        }
        return std::pair{
            lfs::core::Tensor::from_vector(pts, {n, 3}, lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector(cols, {n, 3}, lfs::core::Device::CPU),
        };
    };

    auto [sparse_pts, sparse_cols] = make_vivid_cloud(64);
    auto [depth_pts, depth_cols] = make_vivid_cloud(128);
    auto s1 = makeSnapshot(1, 1, depth_pts, 128);
    s1->running = true;
    s1->points = sparse_pts;
    s1->colors = sparse_cols;
    s1->depth_colors = depth_cols;
    s1->map_warp_epoch = 0;
    s1->depth_warp_epoch = 0;
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));

    const auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    EXPECT_TRUE(depth_node->visible);

    // Loop closure warps the map at compatible scale while running -> MUST stay visible and dim/desaturate in one shot!
    auto s2 = makeSnapshot(2, 1, depth_pts, 128);
    s2->running = true;
    s2->points = sparse_pts;
    s2->colors = sparse_cols;
    s2->depth_colors = depth_cols;
    s2->map_warp_epoch = 1;
    s2->depth_warp_epoch = 0;
    s2->depth_surface_stale = true;
    s2->loop_closures = 1;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    EXPECT_TRUE(depth_node->visible);
    const auto dimmed_cols = depth_node->point_cloud->colors.cpu().contiguous();
    const float* dc = dimmed_cols.ptr<float>();
    // Saturated red (0.90, 0.20, 0.10) becomes desaturated and dimmed (r - b shrinks sharply, r drops).
    EXPECT_LT(dc[0], 0.70f);
    EXPECT_LT(dc[0] - dc[2], 0.35f);
    const uint64_t rev_after_one_shot = depth_node->point_cloud->render_cache_revision;

    // Subsequent snapshot at same warp epoch must NOT re-run a dim pass / re-upload the cloud.
    auto s2b = makeSnapshot(3, 1, depth_pts, 128);
    s2b->running = true;
    s2b->points = sparse_pts;
    s2b->colors = sparse_cols;
    s2b->depth_colors = depth_cols;
    s2b->map_warp_epoch = 1;
    s2b->depth_warp_epoch = 0;
    s2b->depth_surface_stale = true;
    s2b->loop_closures = 1;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2b, scene, true));
    EXPECT_EQ(depth_node->point_cloud->render_cache_revision, rev_after_one_shot);

    // Final completion (!running) with stale depth still hides the stale depth node.
    auto s3 = makeSnapshot(4, 1, depth_pts, 128);
    s3->running = false;
    s3->points = sparse_pts;
    s3->colors = sparse_cols;
    s3->depth_colors = depth_cols;
    s3->map_warp_epoch = 1;
    s3->depth_warp_epoch = 0;
    s3->depth_surface_stale = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s3, scene, true));
    EXPECT_FALSE(depth_node->visible);
}

TEST(SlamScenePublisherTest, PairedLoopClosureEndpointsResolveCoalesceBurstsAndReplayOnTimelineHover) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_pose = [](uint32_t id, double t, double x) {
        lfs::slam::CameraSample c;
        c.id = id;
        c.timestamp = t;
        c.center = {x, 0.0, 0.0};
        return c;
    };

    auto s1 = makeSnapshot(1, 0, {}, 0);
    s1->running = true;
    s1->trajectory = {
        make_pose(1, 0.0, 0.0),
        make_pose(2, 2.0, 2.0),
        make_pose(3, 4.0, 4.0),
        make_pose(4, 6.0, 6.0),
    };
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, false));
    EXPECT_TRUE(lfs::vis::getSlamLiveOverlayData(scene).loop_cues.empty());

    // Emit a burst of 4 verified loop arcs -> must resolve paired endpoints and coalesce within cap (<= 3).
    auto s2 = makeSnapshot(2, 0, {}, 0);
    s2->running = true;
    s2->trajectory = s1->trajectory;
    s2->loop_closures = 4;
    s2->loop_arcs = {{0.0, 6.0}, {0.1, 6.0}, {1.0, 5.0}, {2.0, 4.0}};
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, false));

    const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_FALSE(ov.loop_cues.empty());
    EXPECT_LE(ov.loop_cues.size(), 3u);
    EXPECT_TRUE(ov.loop_cues.front().has_paired_endpoints);
    EXPECT_GT(glm::length(ov.loop_cues.front().current_pos - ov.loop_cues.front().earlier_pos), 0.5f);

    // Timeline hover on a loop arc adds a persistent hover cue; clearing removes it.
    publisher.setHoveredLoopArc(std::pair<double, double>{0.0, 4.0});
    const auto ov_hover = lfs::vis::getSlamLiveOverlayData(scene);
    const bool has_persistent = std::ranges::any_of(ov_hover.loop_cues, [](const auto& cue) {
        return cue.persistent_hover && cue.has_paired_endpoints;
    });
    EXPECT_TRUE(has_persistent);

    publisher.setHoveredLoopArc(std::nullopt);
    const auto ov_cleared = lfs::vis::getSlamLiveOverlayData(scene);
    const bool still_persistent = std::ranges::any_of(ov_cleared.loop_cues, [](const auto& cue) {
        return cue.persistent_hover;
    });
    EXPECT_FALSE(still_persistent);
}

TEST(SlamScenePublisherTest, EvidenceDrivenLandmarksAndRaysPreferTrackedAssociationsAndCapCount) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto s = makeSnapshot(1, 0, {}, 0);
    s->running = true;
    lfs::slam::CameraSample live_cam;
    live_cam.id = UINT32_MAX;
    live_cam.lens_index = 0;
    live_cam.center = {0.0, 0.0, 0.0};
    live_cam.rotation = glm::dmat3(1.0);
    s->cameras = {live_cam};

    // Provide 40 real tracked associations spread around the optical axis with varying support.
    for (uint32_t i = 0; i < 40; ++i) {
        const float ang = static_cast<float>(i) * 0.157f;
        s->active_tracked_landmarks.push_back({
            .id = 100 + i,
            .position = {std::cos(ang) * 0.8f, std::sin(ang) * 0.5f, 3.0f},
            .lens_index = 0,
            .track_length = static_cast<uint16_t>(2 + (i % 8)),
            .parallax_deg = 0.5f + static_cast<float>(i % 10),
        });
    }
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, false));

    const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_EQ(ov.active_landmarks.size(), 40u);
    // Sighting rays must be reduced to 8-12 (10) stable rays backed by tracked associations.
    EXPECT_GE(ov.sighting_rays.size(), 8u);
    EXPECT_LE(ov.sighting_rays.size(), 12u);
    for (const auto& ray : ov.sighting_rays) {
        EXPECT_TRUE(ray.tracked_association);
        EXPECT_GE(ray.support, 0.0f);
        EXPECT_LE(ray.support, 1.0f);
    }
}

TEST(SlamScenePublisherTest, ParallelFollowedStateGhostCameraPoseEaseResetAndTroubleMemory) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_parallel_snap = [&](uint64_t rev, int submap_idx, const std::string& followed_state,
                                  bool ghost, double cam_x, double reproj_px) {
        auto s = makeSnapshot(rev, 0, {}, 0);
        s->running = true;
        s->state = "Tracking"; // Overall session stays Tracking
        s->parallel_submap_active = true;
        s->followed_submap_index = submap_idx;
        s->followed_submap_state = followed_state;
        s->live_camera_is_ghost = ghost;
        s->reprojection_median_px = reproj_px;

        lfs::slam::CameraSample live_cam;
        live_cam.id = UINT32_MAX;
        live_cam.lens_index = 0;
        live_cam.center = {cam_x, 0.0, 0.0};
        live_cam.rotation = glm::dmat3(1.0);
        s->cameras = {live_cam};

        lfs::slam::CameraSample p0, p1;
        p0.id = 1;
        p0.timestamp = 0.0;
        p0.center = {cam_x - 1.0, 0.0, 0.0};
        p0.source_video_index = static_cast<uint32_t>(std::max(0, submap_idx));
        p1.id = 2;
        p1.timestamp = 1.0;
        p1.center = {cam_x, 0.0, 0.0};
        p1.source_video_index = static_cast<uint32_t>(std::max(0, submap_idx));
        s->trajectory = {p0, p1};
        return s;
    };

    // 1. Submap 0 healthy at x = 1.0 -> camera snaps to x = 1.0, no trouble flags.
    ASSERT_NO_THROW(publisher.publishSnapshot(make_parallel_snap(1, 0, "Tracking", false, 1.0, 0.9), scene, false));
    auto ov1 = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_FALSE(ov1.tracking_lost);
    EXPECT_FALSE(ov1.live_camera_ghost);
    ASSERT_EQ(ov1.trajectory_vertex_trouble.size(), 1u);
    EXPECT_EQ(ov1.trajectory_vertex_trouble[0][0], 0u);

    // 2. Same submap 0 temporarily loses tracking with ghost pose + high reproj -> ghost flag & trouble memory activate.
    auto s2 = make_parallel_snap(2, 0, "Lost", true, 2.0, 3.5);
    lfs::slam::CameraSample p2;
    p2.id = 3;
    p2.timestamp = 2.0;
    p2.center = {2.0, 0.0, 0.0};
    p2.source_video_index = 0;
    s2->trajectory.push_back(p2);
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, false));
    auto ov2 = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(ov2.tracking_lost);
    EXPECT_TRUE(ov2.live_camera_ghost);
    // Pose easing stays anchored at old x=1.0 on arrival (before tickVisuals eases it toward 2.0).
    const auto* cam_node = scene.getNode("Live camera lens 1");
    ASSERT_NE(cam_node, nullptr);
    EXPECT_NEAR(scene.getWorldTransform(cam_node->id)[3][0], 1.0f, 0.1f);
    // Newly tracked pose under high fit error remembers trouble while earlier healthy poses stay calm.
    bool saw_trouble = false;
    for (const auto& seg_flags : ov2.trajectory_vertex_trouble) {
        for (const uint8_t f : seg_flags)
            saw_trouble = saw_trouble || (f != 0);
    }
    EXPECT_TRUE(saw_trouble);

    // 3. Switching to independent submap 1 at x = 50.0 MUST reset pose easing immediately (snap to 50.0, no fly-through!).
    ASSERT_NO_THROW(publisher.publishSnapshot(make_parallel_snap(3, 1, "Tracking", false, 50.0, 0.8), scene, false));
    EXPECT_NEAR(scene.getWorldTransform(cam_node->id)[3][0], 50.0f, 1e-3f);
    auto ov3 = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_FALSE(ov3.tracking_lost);
    EXPECT_FALSE(ov3.live_camera_ghost);
}

TEST(CameraFrustumStyleTest, StylesOutliveTheSweepsOfExpiredCameras) {
    const auto make_camera = [](const int uid) {
        return std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU), lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            500.0f, 500.0f, 320.0f, 240.0f, lfs::core::Tensor::empty({0}, lfs::core::Device::CPU),
            lfs::core::Tensor::empty({0}, lfs::core::Device::CPU), lfs::core::CameraModelType::PINHOLE,
            "camera.jpg", std::filesystem::path{}, std::filesystem::path{}, 640, 480, uid);
    };
    // Enough cameras to sweep the style table several times; every other one is already gone by then.
    constexpr int kCameras = 600;
    std::vector<std::shared_ptr<lfs::core::Camera>> live;
    for (int i = 0; i < kCameras; ++i) {
        auto camera = make_camera(i);
        lfs::vis::setCameraFrustumStyle(camera, {.scale = 1.0f + static_cast<float>(i)});
        if (i % 2 == 0)
            live.push_back(std::move(camera));
    }
    for (size_t i = 0; i < live.size(); ++i)
        EXPECT_FLOAT_EQ(lfs::vis::cameraFrustumStyle(*live[i]).scale, 1.0f + static_cast<float>(2 * i));

    // An entry whose camera has expired is ignored until a sweep drops it.
    const auto camera = make_camera(0);
    lfs::vis::setCameraFrustumStyle(
        std::shared_ptr<lfs::core::Camera>(camera.get(), [](lfs::core::Camera*) {}), {.scale = 5.0f});
    EXPECT_FLOAT_EQ(lfs::vis::cameraFrustumStyle(*camera).scale, lfs::vis::CameraFrustumStyle{}.scale);
}

TEST(SlamScenePublisherTest, TimelineHoverAndLegendBucketHoverUpdateOverlayAndFrustumStyles) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setCameraColorMode(lfs::vis::SlamCameraColorMode::ByClip);

    auto s = makeSnapshot(1, 0, {}, 0);
    s->running = false;
    lfs::slam::CameraSample c0, c1;
    c0.id = 10;
    c0.timestamp = 0.0;
    c0.center = {0.0, 0.0, 0.0};
    c0.source_video_index = 0;
    c1.id = 11;
    c1.timestamp = 2.0;
    c1.center = {4.0, 0.0, 0.0};
    c1.source_video_index = 1;
    s->cameras = {c0, c1};
    s->trajectory = {c0, c1};
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, false));
    ASSERT_EQ(publisher.syncProposedCameras(s, scene), 2u);

    // Timeline hover at t = 1.0 resolves a marker point on the trajectory.
    publisher.setTimelineHoverTime(1.0);
    const auto ov_t = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(ov_t.timeline_hover_point.has_value());
    publisher.setTimelineHoverTime(std::nullopt);
    EXPECT_FALSE(lfs::vis::getSlamLiveOverlayData(scene).timeline_hover_point.has_value());

    // Legend hover on clip 0 emphasizes clip 0 frustum and dims clip 1 frustum.
    publisher.setHoveredLegendBucket(0);
    EXPECT_EQ(lfs::vis::getSlamLiveOverlayData(scene).hovered_legend_bucket, std::optional<int>{0});
    const auto* cam0_node = scene.getNode("Dataset camera 000010 lens 1");
    const auto* cam1_node = scene.getNode("Dataset camera 000011 lens 1");
    ASSERT_NE(cam0_node, nullptr);
    ASSERT_NE(cam1_node, nullptr);
    const auto st0 = lfs::vis::cameraFrustumStyle(*cam0_node->camera);
    const auto st1 = lfs::vis::cameraFrustumStyle(*cam1_node->camera);
    ASSERT_TRUE(st0.color.has_value());
    ASSERT_TRUE(st1.color.has_value());
    EXPECT_GT(st0.scale, st1.scale);
    EXPECT_GT(st0.color->a, st1.color->a);

    publisher.setHoveredLegendBucket(std::nullopt);
    EXPECT_FLOAT_EQ(lfs::vis::cameraFrustumStyle(*cam1_node->camera).color->a, 1.0f);
}

TEST(SlamScenePublisherTest, TrajectoryDecimationCacheReusedAcrossTicksAndHover) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto s = makeSnapshot(1, 0, {}, 0);
    s->running = true;
    s->trajectory.reserve(1200);
    for (uint32_t i = 0; i < 1200; ++i) {
        lfs::slam::CameraSample p;
        p.id = i + 1;
        p.timestamp = static_cast<double>(i) * 0.05;
        p.center = {static_cast<double>(i) * 0.02, 0.0, std::sin(static_cast<double>(i) * 0.05)};
        s->trajectory.push_back(p);
    }
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, false));
    const uint64_t builds_after_publish = publisher.renderCacheStats().trajectory_decimation_builds;
    EXPECT_EQ(builds_after_publish, 1u);

    // Interactive hover updates and visual ticks must reuse the cached decimation with zero rebuilds.
    publisher.setTimelineHoverTime(12.3);
    publisher.setHoveredLoopArc(std::pair<double, double>{1.0, 20.0});
    publisher.setHoveredLegendBucket(0);
    publisher.tickVisuals();
    publisher.setTimelineHoverTime(std::nullopt);
    publisher.setHoveredLoopArc(std::nullopt);
    publisher.setHoveredLegendBucket(std::nullopt);
    EXPECT_EQ(publisher.renderCacheStats().trajectory_decimation_builds, builds_after_publish);
}

TEST(SlamScenePublisherTest, HiddenDepthSuspendsWaveWithZeroIdleRedrawsAndNonNativeSkipsWaveLoop) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    // 1. Non-native full replacement computes display buffers once synchronously without a 30 Hz wave loop.
    std::vector<float> pts(120 * 3, 0.0f);
    std::vector<float> cols(120 * 3, 0.6f);
    for (size_t i = 0; i < 120; ++i)
        pts[3 * i + 2] = 1.0f + static_cast<float>(i) * 0.02f;
    auto non_native_pts = lfs::core::Tensor::from_vector(pts, {120, 3}, lfs::core::Device::CPU);
    auto non_native_cols = lfs::core::Tensor::from_vector(cols, {120, 3}, lfs::core::Device::CPU);
    auto s_non_native = makeSnapshot(1, 1, non_native_pts, 120);
    s_non_native->depth_colors = non_native_cols;
    s_non_native->running = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s_non_native, scene, true));
    EXPECT_FALSE(publisher.tickVisuals());

    // 2. Native dense cloud activates bounded color-only wave; hiding depth suspends with zero idle redraws.
    auto storage = lfs::core::Tensor::from_vector(pts, {120, 3}, lfs::core::Device::CUDA);
    auto col_storage = lfs::core::Tensor::from_vector(cols, {120, 3}, lfs::core::Device::CUDA);
    auto native_pts = makeNativeDensePrefix(storage, 120);
    auto native_cols = makeNativeDensePrefix(col_storage, 120);
    auto s_native = makeSnapshot(2, 2, native_pts, 120);
    s_native->depth_revision = 2;
    s_native->depth_colors = native_cols;
    s_native->running = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s_native, scene, true));
    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    const uint64_t pos_rev_before = depth_node->point_cloud->effectivePositionsRevision();
    EXPECT_TRUE(publisher.tickVisuals());
    EXPECT_EQ(depth_node->point_cloud->effectivePositionsRevision(), pos_rev_before);

    // Hiding depth must expire/suspend the wave immediately (returning false -> zero idle redraws).
    scene.setNodeVisibility(depth_node->name, false);
    EXPECT_FALSE(publisher.tickVisuals());
    EXPECT_FALSE(publisher.tickVisuals());

    // Showing depth again settles in ONE color-only pass without touching positions_revision or spinning.
    scene.setNodeVisibility(depth_node->name, true);
    EXPECT_FALSE(publisher.tickVisuals());
    EXPECT_EQ(depth_node->point_cloud->effectivePositionsRevision(), pos_rev_before);
}

TEST(SlamScenePublisherTest, LoopClosurePrefixGlideSurvivesPoseAppend) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_pose = [](uint32_t id, double t, double x) {
        lfs::slam::CameraSample c;
        c.id = id;
        c.timestamp = t;
        c.center = {x, 0.0, 0.0};
        return c;
    };

    auto s1 = makeSnapshot(1, 0, {}, 0);
    s1->running = true;
    s1->trajectory = {make_pose(1, 0.0, 0.0), make_pose(2, 1.0, 1.0), make_pose(3, 2.0, 2.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, false));

    // Loop closure shifts poses 1..3 by +1.0 m -> starts 0.65 s glide from old positions.
    auto s2 = makeSnapshot(2, 0, {}, 0);
    s2->running = true;
    s2->trajectory = {make_pose(1, 0.0, 1.0), make_pose(2, 1.0, 2.0), make_pose(3, 2.0, 3.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, false));
    EXPECT_TRUE(publisher.tickVisuals());

    // Appending pose 4 during the glide must NOT snap prefix poses 1..3 directly to final targets.
    auto s3 = makeSnapshot(3, 0, {}, 0);
    s3->running = true;
    s3->trajectory = {
        make_pose(1, 0.0, 1.0), make_pose(2, 1.0, 2.0), make_pose(3, 2.0, 3.0), make_pose(4, 3.0, 4.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(s3, scene, false));
    const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_FALSE(ov.trajectory_segments.empty());
    ASSERT_GE(ov.trajectory_segments.front().size(), 4u);
    EXPECT_LT(ov.trajectory_segments.front()[0].x, 0.95f);         // Prefix still gliding from 0.0 -> 1.0
    EXPECT_NEAR(ov.trajectory_segments.front()[3].x, 4.0f, 1e-3f); // Newly appended tail sits at 4.0
}

TEST(SlamScenePublisherTest, PerWorkerTroubleMemoryIsFrontierOnlyAndPreservedAcrossSwitches) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_pose = [](uint32_t id, uint32_t vid, double t, double x) {
        lfs::slam::CameraSample c;
        c.id = id;
        c.source_video_index = vid;
        c.timestamp = t;
        c.center = {x, 0.0, 0.0};
        return c;
    };

    // 1. Worker 0 tracks poses 1 & 2 healthy, then appends pose 3 with NaN reproj + high RMSE (3.2 px).
    auto w0_a = makeSnapshot(1, 0, {}, 0);
    w0_a->running = true;
    w0_a->parallel_submap_active = true;
    w0_a->followed_submap_index = 0;
    w0_a->followed_submap_state = "Tracking";
    w0_a->trajectory = {make_pose(1, 0, 0.0, 0.0), make_pose(2, 0, 1.0, 1.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(w0_a, scene, false));

    auto w0_b = makeSnapshot(2, 0, {}, 0);
    w0_b->running = true;
    w0_b->parallel_submap_active = true;
    w0_b->followed_submap_index = 0;
    w0_b->followed_submap_state = "Tracking";
    w0_b->reprojection_median_px = std::numeric_limits<double>::quiet_NaN();
    w0_b->rmse = 3.2;
    w0_b->trajectory = {make_pose(1, 0, 0.0, 0.0), make_pose(2, 0, 1.0, 1.0), make_pose(3, 0, 2.0, 2.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(w0_b, scene, false));
    auto ov0 = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_FALSE(ov0.trajectory_vertex_trouble.empty());
    EXPECT_EQ(ov0.trajectory_vertex_trouble.front().front(), 0u);
    EXPECT_EQ(ov0.trajectory_vertex_trouble.back().back(), 1u);

    // 2. Switch to Worker 1 during a Lost frame -> unseen historical poses MUST stay neutral (never painted amber).
    auto w1 = makeSnapshot(3, 0, {}, 0);
    w1->running = true;
    w1->parallel_submap_active = true;
    w1->followed_submap_index = 1;
    w1->followed_submap_state = "Lost";
    w1->live_camera_is_ghost = true;
    w1->trajectory = {
        make_pose(10, 1, 0.0, 10.0), make_pose(11, 1, 1.0, 11.0), make_pose(12, 1, 2.0, 12.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(w1, scene, false));
    auto ov1 = lfs::vis::getSlamLiveOverlayData(scene);
    for (const auto& seg_flags : ov1.trajectory_vertex_trouble) {
        for (const uint8_t f : seg_flags)
            EXPECT_EQ(f, 0u);
    }

    // 3. Switch back to Worker 0 while healthy -> pose 3's genuine historical trouble MUST be preserved!
    auto w0_c = makeSnapshot(4, 0, {}, 0);
    w0_c->running = true;
    w0_c->parallel_submap_active = true;
    w0_c->followed_submap_index = 0;
    w0_c->followed_submap_state = "Tracking";
    w0_c->reprojection_median_px = 0.8;
    w0_c->trajectory = w0_b->trajectory;
    ASSERT_NO_THROW(publisher.publishSnapshot(w0_c, scene, false));
    auto ov0_back = lfs::vis::getSlamLiveOverlayData(scene);
    bool preserved = false;
    for (const auto& seg_flags : ov0_back.trajectory_vertex_trouble) {
        for (const uint8_t f : seg_flags)
            preserved = preserved || (f != 0);
    }
    EXPECT_TRUE(preserved);
}

TEST(SlamScenePublisherTest, MismatchedDenseColorIsRejectedAndEmptyReplacementClearsDenseSurface) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    const auto pts8 = lfs::core::Tensor::from_vector(
        std::vector<float>(24, 1.0f), {8, 3}, lfs::core::Device::CPU);
    const auto cols8 = lfs::core::Tensor::from_vector(
        std::vector<float>(24, 0.5f), {8, 3}, lfs::core::Device::CPU);
    auto s1 = makeSnapshot(1, 1, pts8, 8);
    s1->depth_colors = cols8;
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    EXPECT_EQ(depth_node->gaussian_count, 8u);
    EXPECT_TRUE(depth_node->visible);

    // Snapshot with shorter color tensor (2 rows vs 8 point rows) must be rejected safely without corrupting depth.
    auto s_bad = makeSnapshot(2, 2, pts8, 8);
    s_bad->depth_revision = 2;
    s_bad->depth_colors = lfs::core::Tensor::from_vector(
        std::vector<float>(6, 0.2f), {2, 3}, lfs::core::Device::CPU);
    ASSERT_NO_THROW(publisher.publishSnapshot(s_bad, scene, true));
    EXPECT_EQ(depth_node->gaussian_count, 8u);

    // Empty replacement snapshot must clear dense surface and hover state cleanly.
    publisher.setTimelineHoverTime(1.0);
    auto s_empty = makeSnapshot(3, 3, {}, 0);
    s_empty->points = {};
    s_empty->colors = {};
    s_empty->map_points = 0;
    ASSERT_NO_THROW(publisher.publishSnapshot(s_empty, scene, true));
    EXPECT_EQ(depth_node->gaussian_count, 0u);
    EXPECT_FALSE(depth_node->visible);
    EXPECT_FALSE(lfs::vis::getSlamLiveOverlayData(scene).timeline_hover_point.has_value());
}

TEST(SlamScenePublisherTest, WavefrontOverflowDirtyRangeCoversSettledPrefixAndLinearStreamingTracksRunState) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setColorMode(lfs::vis::SlamColorMode::LiveRgb);
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    constexpr size_t kCap = 112000;
    constexpr size_t kFirst = 100000;
    constexpr size_t kSecond = 110000;
    constexpr size_t kExpectedSettledBegin = kFirst - 65536; // 34464
    auto pts_storage = lfs::core::Tensor::zeros({kCap, 3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
    auto cols_storage = lfs::core::Tensor::zeros({kCap, 3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
    cols_storage.fill_(0.5f);

    // 1. First native publication (100,000 points) caps animated tail to [34464, 100000) and prefers linear streaming.
    auto s1 = makeSnapshot(1, 1, makeNativeDensePrefix(pts_storage, kFirst), kFirst);
    s1->depth_revision = 1;
    s1->depth_colors = makeNativeDensePrefix(cols_storage, kFirst);
    s1->running = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    auto* depth_node = scene.getNode("Camera Tracking Depth");
    ASSERT_NE(depth_node, nullptr);
    ASSERT_NE(depth_node->point_cloud, nullptr);
    EXPECT_TRUE(depth_node->point_cloud->prefer_linear_streaming);
    const uint64_t rev_after_first = depth_node->point_cloud->render_cache_revision;

    // 2. Appending to 110,000 points overflows the 65,536-point wave cap: [34464, 44464) settles and MUST be
    //    included in the published dirty range (dirtyBeginSince == 34464, NOT 44464).
    auto s2 = makeSnapshot(2, 2, makeNativeDensePrefix(pts_storage, kSecond), kSecond);
    s2->depth_revision = 1;
    s2->depth_colors = makeNativeDensePrefix(cols_storage, kSecond);
    s2->running = true;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, true));
    const auto dirty_begin = depth_node->point_cloud->dirtyBeginSince(rev_after_first);
    ASSERT_TRUE(dirty_begin.has_value());
    EXPECT_EQ(*dirty_begin, kExpectedSettledBegin);
    EXPECT_TRUE(depth_node->point_cloud->prefer_linear_streaming);

    // 3. Finalizing (!running) clears prefer_linear_streaming so static clouds can spatially chunk.
    auto s3 = makeSnapshot(3, 2, makeNativeDensePrefix(pts_storage, kSecond), kSecond);
    s3->depth_revision = 1;
    s3->depth_colors = makeNativeDensePrefix(cols_storage, kSecond);
    s3->running = false;
    ASSERT_NO_THROW(publisher.publishSnapshot(s3, scene, true));
    EXPECT_FALSE(depth_node->point_cloud->prefer_linear_streaming);
}

TEST(SlamScenePublisherTest, SplitRecordingMergePreservesDistinctWorkerTroubleFlags) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_split_pose = [](uint32_t chunk_idx, uint32_t local_id, double t, double x) {
        lfs::slam::CameraSample c;
        c.id = local_id;
        c.source_video_index = 0; // Same single recording split across workers!
        c.source_frame_uid = (static_cast<uint64_t>(chunk_idx) << 32) | static_cast<uint64_t>(local_id);
        c.timestamp = t;
        c.center = {x, 0.0, 0.0};
        return c;
    };

    // 1. Worker 0 tracks frame 41 healthy, then frame 42 under high reprojection error -> trouble recorded on (chunk 0, 42).
    auto w0_a = makeSnapshot(1, 0, {}, 0);
    w0_a->running = true;
    w0_a->parallel_submap_active = true;
    w0_a->followed_submap_index = 0;
    w0_a->followed_submap_state = "Tracking";
    w0_a->trajectory = {make_split_pose(0, 41, 1.0, 1.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(w0_a, scene, false));

    auto w0_b = makeSnapshot(2, 0, {}, 0);
    w0_b->running = true;
    w0_b->parallel_submap_active = true;
    w0_b->followed_submap_index = 0;
    w0_b->followed_submap_state = "Tracking";
    w0_b->reprojection_median_px = 3.5;
    w0_b->trajectory = {make_split_pose(0, 41, 1.0, 1.0), make_split_pose(0, 42, 2.0, 2.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(w0_b, scene, false));

    // 2. Worker 1 (same recording, video_index 0!) tracks its own frame 41 & 42 healthy.
    auto w1 = makeSnapshot(3, 0, {}, 0);
    w1->running = true;
    w1->parallel_submap_active = true;
    w1->followed_submap_index = 1;
    w1->followed_submap_state = "Tracking";
    w1->reprojection_median_px = 0.7;
    w1->trajectory = {make_split_pose(1, 41, 10.0, 10.0), make_split_pose(1, 42, 11.0, 11.0)};
    ASSERT_NO_THROW(publisher.publishSnapshot(w1, scene, false));

    // 3. Merged global snapshot combines both chunks -> ONLY chunk 0's frame 42 is troubled; chunk 1's frame 42 stays 0!
    auto merged = makeSnapshot(4, 0, {}, 0);
    merged->running = false;
    merged->parallel_submap_active = false;
    merged->trajectory = {
        make_split_pose(0, 41, 1.0, 1.0),
        make_split_pose(0, 42, 2.0, 2.0),
        make_split_pose(1, 41, 10.0, 10.0),
        make_split_pose(1, 42, 11.0, 11.0),
    };
    ASSERT_NO_THROW(publisher.publishSnapshot(merged, scene, false));
    const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(ov.trajectory_vertex_trouble.size(), 1u);
    ASSERT_EQ(ov.trajectory_vertex_trouble[0].size(), 4u);
    EXPECT_EQ(ov.trajectory_vertex_trouble[0][0], 0u);
    EXPECT_EQ(ov.trajectory_vertex_trouble[0][1], 1u); // Worker 0 frame 42
    EXPECT_EQ(ov.trajectory_vertex_trouble[0][2], 0u);
    EXPECT_EQ(ov.trajectory_vertex_trouble[0][3], 0u); // Worker 1 frame 42 MUST NOT collide!
}

TEST(SlamScenePublisherTest, RankZeroDepthTensorDoesNotThrowOrAdvanceDepthGeneration) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setCutawayMode(lfs::vis::SlamCutawayMode::Off);

    const auto pts = lfs::core::Tensor::from_vector(std::vector<float>(12, 1.0f), {4, 3}, lfs::core::Device::CPU);
    const auto cols = lfs::core::Tensor::from_vector(std::vector<float>(12, 0.5f), {4, 3}, lfs::core::Device::CPU);
    auto s1 = makeSnapshot(1, 1, pts, 4);
    s1->depth_revision = 1;
    s1->depth_colors = cols;
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, true));
    EXPECT_EQ(publisher.renderCacheStats().depth_generation, 1u);
    EXPECT_EQ(publisher.renderCacheStats().depth_sequence, 1u);

    // Rank-0 depth_points tensor must not throw std::out_of_range or advance depth_generation/sequence.
    auto s_rank0 = makeSnapshot(2, 9, lfs::core::Tensor::zeros({}, lfs::core::Device::CPU, lfs::core::DataType::Float32), 0);
    s_rank0->depth_revision = 7;
    s_rank0->depth_colors = cols;
    ASSERT_NO_THROW(publisher.publishSnapshot(s_rank0, scene, true));
    EXPECT_EQ(publisher.renderCacheStats().depth_generation, 1u);
    EXPECT_EQ(publisher.renderCacheStats().depth_sequence, 1u);

    // Mismatched color count must also leave depth_generation/sequence at last valid surface.
    auto s_bad_col = makeSnapshot(3, 10, pts, 4);
    s_bad_col->depth_revision = 8;
    s_bad_col->depth_colors = lfs::core::Tensor::from_vector(std::vector<float>(6, 0.5f), {2, 3}, lfs::core::Device::CPU);
    ASSERT_NO_THROW(publisher.publishSnapshot(s_bad_col, scene, true));
    EXPECT_EQ(publisher.renderCacheStats().depth_generation, 1u);
    EXPECT_EQ(publisher.renderCacheStats().depth_sequence, 1u);
}

TEST(SlamScenePublisherTest, TrajectoryDecimationPreservesSmoothOrbitsDespiteStationaryJitter) {
    // Reproduces issue #4753: >12,000 poses combining 3 smooth circular orbits with a dense
    // 1,500-pose stationary/slow jitter cluster. Smooth arcs must never starve into chords.
    constexpr size_t kOrbitPoints = 3000;
    constexpr size_t kNumOrbits = 3;
    constexpr size_t kJitterPoints = 1500;
    constexpr size_t kLowerLoopPoints = 1800;
    constexpr size_t kBudget = 900;
    constexpr double kPi = 3.14159265358979323846;

    std::vector<glm::vec3> pts;
    pts.reserve(kNumOrbits * kOrbitPoints + kJitterPoints + kLowerLoopPoints);

    // 1. Stationary / slow millimeter-to-centimeter jitter cluster with frequent direction reversals.
    for (size_t i = 0; i < kJitterPoints; ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        const float dx = sign * (0.002f + 0.003f * static_cast<float>(i % 5));
        const float dy = ((i % 3 == 0) ? 1.0f : -1.0f) * 0.0015f;
        const float dz = ((i % 4 < 2) ? 1.0f : -1.0f) * 0.0025f;
        pts.push_back({10.0f + dx, 0.5f + dy, dz});
    }

    // 2. Three smooth circular orbits (radius 10 m) at different heights.
    const size_t orbits_begin = pts.size();
    for (size_t o = 0; o < kNumOrbits; ++o) {
        const float y = 1.0f + static_cast<float>(o) * 1.5f;
        for (size_t i = 0; i < kOrbitPoints; ++i) {
            const double angle = (2.0 * kPi * static_cast<double>(i)) / static_cast<double>(kOrbitPoints);
            pts.push_back({static_cast<float>(10.0 * std::cos(angle)),
                           y,
                           static_cast<float>(10.0 * std::sin(angle))});
        }
    }

    // 3. Smooth lower loop (radius 6 m, offset center).
    const size_t lower_begin = pts.size();
    for (size_t i = 0; i < kLowerLoopPoints; ++i) {
        const double angle = (2.0 * kPi * static_cast<double>(i)) / static_cast<double>(kLowerLoopPoints);
        pts.push_back({static_cast<float>(4.0 + 6.0 * std::cos(angle)),
                       -2.0f,
                       static_cast<float>(-14.0 + 6.0 * std::sin(angle))});
    }

    const std::vector<uint8_t> forced(pts.size(), 0);
    const auto kept = lfs::vis::decimateSlamTrajectoryIndices(pts, forced, kBudget);

    ASSERT_FALSE(kept.empty());
    EXPECT_LE(kept.size(), kBudget);
    EXPECT_EQ(kept.front(), 0u);
    EXPECT_EQ(kept.back(), pts.size() - 1);
    EXPECT_TRUE(std::is_sorted(kept.begin(), kept.end()));
    EXPECT_EQ(std::adjacent_find(kept.begin(), kept.end()), kept.end());

    // Helper: maximum distance from any original point in [lo, hi) to the decimated polyline.
    auto max_chord_error = [&](const size_t lo, const size_t hi) -> double {
        double max_err = 0.0;
        size_t k = 0;
        while (k + 1 < kept.size() && kept[k + 1] <= lo)
            ++k;
        for (size_t i = lo; i < hi; ++i) {
            while (k + 1 < kept.size() && kept[k + 1] < i)
                ++k;
            const glm::dvec3 a(pts[kept[k]]);
            const glm::dvec3 b(pts[kept[std::min(k + 1, kept.size() - 1)]]);
            const glm::dvec3 p(pts[i]);
            const glm::dvec3 ab = b - a;
            const double ab2 = glm::dot(ab, ab);
            const double t = ab2 > 1e-18 ? std::clamp(glm::dot(p - a, ab) / ab2, 0.0, 1.0) : 0.0;
            const double err = glm::length(p - (a + t * ab));
            max_err = std::max(max_err, err);
        }
        return max_err;
    };

    size_t jitter_kept = 0;
    std::array<size_t, kNumOrbits> orbit_kept{};
    size_t lower_kept = 0;
    for (const size_t idx : kept) {
        if (idx < kJitterPoints) {
            ++jitter_kept;
        } else if (idx < lower_begin) {
            ++orbit_kept[(idx - orbits_begin) / kOrbitPoints];
        } else {
            ++lower_kept;
        }
    }

    // Jitter cluster must collapse heavily rather than stealing the budget.
    EXPECT_LT(jitter_kept, 50u);
    // Every smooth orbit and the lower loop must retain dense, uniform coverage with tiny chord error.
    for (size_t o = 0; o < kNumOrbits; ++o) {
        EXPECT_GE(orbit_kept[o], 100u) << "Orbit " << o << " starved";
        const size_t o_lo = orbits_begin + o * kOrbitPoints;
        EXPECT_LT(max_chord_error(o_lo, o_lo + kOrbitPoints), 0.05) << "Orbit " << o << " collapsed into chords";
    }
    EXPECT_GE(lower_kept, 80u);
    EXPECT_LT(max_chord_error(lower_begin, pts.size()), 0.05);
}

TEST(SlamScenePublisherTest, TrajectoryDecimationPreservesTurnaroundAndMultiScaleDetail) {
    // Combines a 50 m 180-degree out-and-back hallway turnaround (chord ~ 0 at apex),
    // a 500 m straight transit leg, and a tight 2 m radius circular orbit.
    constexpr double kPi = 3.14159265358979323846;
    std::vector<glm::vec3> pts;
    pts.reserve(4000);

    // 1. Out-and-back 50 m hallway along +X and back to 0.
    for (size_t i = 0; i <= 500; ++i)
        pts.push_back({static_cast<float>(i) * 0.1f, 0.0f, 0.0f});
    const size_t apex_idx = 500;
    for (size_t i = 1; i <= 500; ++i)
        pts.push_back({50.0f - static_cast<float>(i) * 0.1f, 0.0f, 0.0f});

    // 2. Straight 500 m transit leg along +Z.
    for (size_t i = 1; i <= 1500; ++i)
        pts.push_back({0.0f, 0.0f, static_cast<float>(i) * (500.0f / 1500.0f)});

    // 3. Tight 2 m radius orbit at Z = 500 m.
    const size_t small_orbit_begin = pts.size();
    for (size_t i = 0; i < 1500; ++i) {
        const double a = (2.0 * kPi * static_cast<double>(i)) / 1500.0;
        pts.push_back({static_cast<float>(2.0 * std::cos(a) - 2.0),
                       0.0f,
                       static_cast<float>(500.0 + 2.0 * std::sin(a))});
    }

    const std::vector<uint8_t> forced(pts.size(), 0);
    const auto kept = lfs::vis::decimateSlamTrajectoryIndices(pts, forced, 900);
    ASSERT_FALSE(kept.empty());
    ASSERT_LE(kept.size(), 900u);
    EXPECT_NE(std::find(kept.begin(), kept.end(), apex_idx), kept.end());

    // Verify tight 2 m orbit retains tight geometric fidelity despite the 500 m straight leg.
    double max_small_err = 0.0;
    size_t k = 0;
    while (k + 1 < kept.size() && kept[k + 1] <= small_orbit_begin)
        ++k;
    for (size_t i = small_orbit_begin; i < pts.size(); ++i) {
        while (k + 1 < kept.size() && kept[k + 1] < i)
            ++k;
        const glm::dvec3 a(pts[kept[k]]);
        const glm::dvec3 b(pts[kept[std::min(k + 1, kept.size() - 1)]]);
        const glm::dvec3 p(pts[i]);
        const glm::dvec3 ab = b - a;
        const double ab2 = glm::dot(ab, ab);
        const double t = ab2 > 1e-18 ? std::clamp(glm::dot(p - a, ab) / ab2, 0.0, 1.0) : 0.0;
        max_small_err = std::max(max_small_err, glm::length(p - (a + t * ab)));
    }
    EXPECT_LT(max_small_err, 0.02);
}

TEST(SlamScenePublisherTest, TrajectoryOverlayCachePreservesOrbitUnderStructuralAndTroubleOverflow) {
    // Reproduces both P1 edge cases:
    // 1. 420 fragmented 5-pose segments with intermittent trouble + a 2,600-pose smooth 270-deg orbit.
    //    Soft trouble pins must never displace structural boundaries or starve the orbit; hard-pin
    //    overflow degrades by complete segments with zero false solid connections across gaps and
    //    zero wrongly extended gap bridges.
    // 2. Non-finite pose carrying starts_segment=true must transfer the break to the next finite pose.
    constexpr double kPi = 3.14159265358979323846;
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_pose = [](uint32_t id, uint32_t clip, double t, glm::dvec3 c, bool starts_seg = false) {
        lfs::slam::CameraSample p;
        p.id = id;
        p.source_video_index = clip;
        p.timestamp = t;
        p.center = c;
        p.starts_segment = starts_seg;
        return p;
    };

    std::vector<lfs::slam::CameraSample> traj;
    traj.reserve(420 * 5 + 2600 + 3);
    uint32_t next_id = 1;
    uint64_t next_seq = 1;
    double next_t = 0.0;

    // 420 short 5-pose tracking-gap-separated segments in clip 0 (840 hard pins > 800 cap),
    // with isolated single-pose trouble recorded cleanly on seg < 80, j == 2.
    for (size_t seg = 0; seg < 420; ++seg) {
        const double x0 = -50.0 + static_cast<double>(seg) * 0.25;
        for (size_t j = 0; j < 5; ++j) {
            if (seg < 80 && j == 2) {
                auto healthy_snap = makeSnapshot(next_seq++, 0, {}, 0);
                healthy_snap->running = true;
                healthy_snap->reprojection_median_px = 0.6;
                healthy_snap->trajectory = traj;
                ASSERT_NO_THROW(publisher.publishSnapshot(healthy_snap, scene, false));
            }
            traj.push_back(make_pose(next_id++, 0u, next_t, {x0 + static_cast<double>(j) * 0.02, 0.0, 0.0},
                                     seg > 0 && j == 0));
            next_t += 0.01;
            if (seg < 80 && j == 2) {
                auto trouble_snap = makeSnapshot(next_seq++, 0, {}, 0);
                trouble_snap->running = true;
                trouble_snap->reprojection_median_px = 4.5; // Marks ONLY pose (seg, j=2)
                trouble_snap->trajectory = traj;
                ASSERT_NO_THROW(publisher.publishSnapshot(trouble_snap, scene, false));
            }
        }
    }

    // Insert a non-finite pose carrying starts_segment=true right before a final 2-pose clip-0 tail.
    const double tail_x = 80.0;
    traj.push_back(make_pose(next_id++, 0u, next_t,
                             {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}, true));
    next_t += 0.01;
    traj.push_back(make_pose(next_id++, 0u, next_t, {tail_x, 0.0, 0.0}, false));
    next_t += 0.01;
    traj.push_back(make_pose(next_id++, 0u, next_t, {tail_x + 1.0, 0.0, 0.0}, false));
    next_t += 0.01;

    // Clip 1: smooth 2,600-pose 270-degree circular orbit (radius 10 m, y = 5.0 in map space -> -5.0 in visualizer space).
    for (size_t i = 0; i < 2600; ++i) {
        const double angle = (1.5 * kPi * static_cast<double>(i)) / 2599.0;
        traj.push_back(make_pose(next_id++, 1u, next_t,
                                 {10.0 * std::cos(angle), 5.0, 10.0 * std::sin(angle)}, false));
        next_t += 0.01;
    }

    auto final_snap = makeSnapshot(next_seq++, 0, {}, 0);
    final_snap->running = false;
    final_snap->reprojection_median_px = 0.7;
    final_snap->trajectory = traj;
    ASSERT_NO_THROW(publisher.publishSnapshot(final_snap, scene, false));

    const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(ov.trajectory_segments.size(), ov.trajectory_segment_meta.size());
    ASSERT_EQ(ov.trajectory_segments.size(), ov.trajectory_vertex_trouble.size());
    ASSERT_EQ(ov.trajectory_segments.size(), ov.trajectory_edge_trouble.size());

    // Verify exact segment and gap-bridge endpoints (visualizer world flips Y/Z, preserves X).
    size_t orbit_verts = 0;
    bool orbit_had_trouble = false;
    bool saw_clip0_trouble = false;
    bool saw_tail_segment = false;
    for (size_t s = 0; s < ov.trajectory_segments.size(); ++s) {
        const auto& pts = ov.trajectory_segments[s];
        const auto& meta = ov.trajectory_segment_meta[s];
        const auto& vtr = ov.trajectory_vertex_trouble[s];
        const auto& etr = ov.trajectory_edge_trouble[s];
        ASSERT_EQ(vtr.size(), pts.size());
        ASSERT_EQ(etr.size() + 1, pts.size());

        if (meta.is_gap_bridge) {
            const float dx = pts.back().x - pts.front().x;
            // Every adjacent short clip-0 gap is exactly 0.25 - 0.08 = 0.17 m; only the tail jump reaches tail_x.
            const bool is_adjacent_short_gap = std::abs(dx - 0.17f) < 1e-3f;
            const bool is_tail_gap = std::abs(pts.back().x - static_cast<float>(tail_x)) < 1e-3f;
            EXPECT_TRUE(is_adjacent_short_gap || is_tail_gap)
                << "Unexpected gap bridge from x=" << pts.front().x << " to x=" << pts.back().x;
            continue;
        }

        const bool is_orbit = std::abs(std::abs(pts.front().y) - 5.0f) < 1e-3f;
        if (is_orbit) {
            orbit_verts += pts.size();
            for (const uint8_t e : etr)
                orbit_had_trouble = orbit_had_trouble || (e != 0);
        } else if (std::abs(pts.front().x - static_cast<float>(tail_x)) < 1e-3f) {
            saw_tail_segment = true;
            // Non-finite starts_segment=true must keep the tail isolated from prior clip-0 segments.
            EXPECT_NEAR(pts.back().x, static_cast<float>(tail_x + 1.0), 1e-3f);
        } else {
            // Solid short clip-0 segments span exactly 0.08 m (4 steps of 0.02 m); any fused gap would be >= 0.17 m.
            const float seg_dx = pts.back().x - pts.front().x;
            EXPECT_NEAR(seg_dx, 0.08f, 1e-3f) << "False solid connection across tracking gap";
            for (const uint8_t e : etr)
                saw_clip0_trouble = saw_clip0_trouble || (e != 0);
        }
    }

    EXPECT_GE(orbit_verts, 90u) << "Smooth orbit starved under structural + trouble pressure";
    EXPECT_FALSE(orbit_had_trouble) << "Clip 0 trouble bled into healthy Clip 1 orbit";
    EXPECT_TRUE(saw_clip0_trouble);
    EXPECT_TRUE(saw_tail_segment) << "Tail segment after non-finite starts_segment=true missing or fused";
}

TEST(SlamScenePublisherTest, TrajectoryEdgeTroubleDoesNotBleedIntoAdjacentHealthyEdges) {
    // 10,000-pose straight trajectory with isolated single-frame trouble strictly at i = 100, 200, ..., 9900
    // (99 isolated troubled poses -> 198 transitions > soft pin cap, so many collapse inside spans).
    // Per-edge trouble must ONLY highlight edges whose own inclusive index interval contains a troubled pose,
    // never bleeding into adjacent healthy edges.
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    constexpr uint32_t kN = 10000;
    std::vector<lfs::slam::CameraSample> traj;
    traj.reserve(kN);
    uint64_t next_seq = 1;

    for (uint32_t i = 0; i < kN; ++i) {
        if (i > 0 && i % 100 == 0) {
            // Publish healthy prefix [0 .. i-1] first so the subsequent troubled publish marks ONLY pose i.
            auto healthy_snap = makeSnapshot(next_seq++, 0, {}, 0);
            healthy_snap->running = true;
            healthy_snap->reprojection_median_px = 0.6;
            healthy_snap->trajectory = traj;
            ASSERT_NO_THROW(publisher.publishSnapshot(healthy_snap, scene, false));
        }
        lfs::slam::CameraSample p;
        p.id = i + 1;
        p.source_video_index = 0;
        p.timestamp = static_cast<double>(i) * 0.01;
        p.center = {static_cast<double>(i) * 0.01, 0.0, 0.0};
        traj.push_back(p);
        if (i > 0 && i % 100 == 0) {
            auto trouble_snap = makeSnapshot(next_seq++, 0, {}, 0);
            trouble_snap->running = true;
            trouble_snap->reprojection_median_px = 4.5; // Marks ONLY single newly appended frontier pose i
            trouble_snap->trajectory = traj;
            ASSERT_NO_THROW(publisher.publishSnapshot(trouble_snap, scene, false));
        }
    }

    auto final_snap = makeSnapshot(next_seq++, 0, {}, 0);
    final_snap->running = false;
    final_snap->reprojection_median_px = 0.6;
    final_snap->trajectory = traj;
    ASSERT_NO_THROW(publisher.publishSnapshot(final_snap, scene, false));

    const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    ASSERT_EQ(ov.trajectory_segments.size(), 1u);
    ASSERT_EQ(ov.trajectory_edge_trouble.size(), 1u);
    const auto& pts = ov.trajectory_segments.front();
    const auto& etr = ov.trajectory_edge_trouble.front();
    ASSERT_EQ(etr.size() + 1, pts.size());

    size_t false_trouble_edges = 0;
    size_t missed_trouble_edges = 0;
    for (size_t e = 0; e < etr.size(); ++e) {
        const uint32_t lo_idx = static_cast<uint32_t>(std::llround(pts[e].x / 0.01f));
        const uint32_t hi_idx = static_cast<uint32_t>(std::llround(pts[e + 1].x / 0.01f));
        bool expected = false;
        for (uint32_t idx = lo_idx; idx <= hi_idx; ++idx) {
            if (idx > 0 && idx % 100 == 0) {
                expected = true;
                break;
            }
        }
        if (etr[e] != 0 && !expected)
            ++false_trouble_edges;
        if (etr[e] == 0 && expected)
            ++missed_trouble_edges;
    }

    EXPECT_EQ(false_trouble_edges, 0u) << "Collapsed trouble bled into adjacent healthy edges";
    EXPECT_EQ(missed_trouble_edges, 0u) << "Troubled interval lost during decimation";
}

TEST(SlamScenePublisherTest, StationaryDuplicatePoseTroubleRespectsInclusiveEdgeIntervalContract) {
    // Verifies exact edge-trouble attribution when duplicate positions collapse:
    // Case 1..4: positions [0, 1, 1, 2] -> emitted vertices [0, 1, 3] (2 edges):
    //   trouble at 0 -> [1, 0], at 1 -> [1, 1], at 2 -> [0, 1], at 3 -> [0, 1].
    // Case 5: trailing duplicate [0, 1, 1] -> emitted [0, 1] (1 edge):
    //   trouble at 2 -> [1] (trailing stationary trouble preserved on the final edge).
    auto run_case = [](const std::vector<double>& xs, const size_t troubled_pose) -> std::vector<uint8_t> {
        lfs::core::Scene scene;
        lfs::vis::SlamScenePublisher publisher;
        std::vector<lfs::slam::CameraSample> traj;
        uint64_t seq = 1;
        for (size_t i = 0; i < xs.size(); ++i) {
            lfs::slam::CameraSample p;
            p.id = static_cast<uint32_t>(i + 1);
            p.source_video_index = 0;
            p.timestamp = static_cast<double>(i) * 0.1;
            p.center = {xs[i], 0.0, 0.0};
            traj.push_back(p);
            auto snap = makeSnapshot(seq++, 0, {}, 0);
            snap->running = true;
            snap->reprojection_median_px = (i == troubled_pose) ? 4.5 : 0.6;
            snap->trajectory = traj;
            publisher.publishSnapshot(snap, scene, false);
        }
        auto fin = makeSnapshot(seq++, 0, {}, 0);
        fin->running = false;
        fin->reprojection_median_px = 0.6;
        fin->trajectory = traj;
        publisher.publishSnapshot(fin, scene, false);

        const auto ov = lfs::vis::getSlamLiveOverlayData(scene);
        EXPECT_EQ(ov.trajectory_edge_trouble.size(), 1u);
        return ov.trajectory_edge_trouble.empty() ? std::vector<uint8_t>{} : ov.trajectory_edge_trouble.front();
    };

    // Note: pose 0 on initial snapshot has prev_pose_count == 0, so test frontier trouble on poses 1, 2, 3
    // plus a 5-pose prefix [-1, 0, 1, 1, 2] to exercise pose 0 (at index 1) cleanly too!
    EXPECT_EQ(run_case({-1.0, 0.0, 1.0, 1.0, 2.0}, 1), (std::vector<uint8_t>{1u, 1u, 0u}));
    EXPECT_EQ(run_case({0.0, 1.0, 1.0, 2.0}, 1), (std::vector<uint8_t>{1u, 1u}));
    EXPECT_EQ(run_case({0.0, 1.0, 1.0, 2.0}, 2), (std::vector<uint8_t>{0u, 1u}));
    EXPECT_EQ(run_case({0.0, 1.0, 1.0, 2.0}, 3), (std::vector<uint8_t>{0u, 1u}));
    EXPECT_EQ(run_case({0.0, 1.0, 1.0}, 2), (std::vector<uint8_t>{1u}));
}

TEST(SlamScenePublisherTest, TrackingLostOrGhostSuppressesActiveLandmarksAndSightingRays) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    auto make_tracked = [&](uint64_t seq, bool running, const std::string& state, bool ghost) {
        auto s = makeSnapshot(seq, 0, {}, 0);
        s->running = running;
        s->state = state;
        s->live_camera_is_ghost = ghost;
        lfs::slam::CameraSample cam;
        cam.id = UINT32_MAX;
        cam.lens_index = 0;
        cam.center = {0.0, 0.0, 0.0};
        cam.rotation = glm::dmat3(1.0);
        s->cameras = {cam};
        for (uint32_t i = 0; i < 16; ++i) {
            const float ang = static_cast<float>(i) * 0.39f;
            s->active_tracked_landmarks.push_back({
                .id = 500 + i,
                .position = {std::cos(ang) * 0.5f, std::sin(ang) * 0.4f, 3.0f},
                .lens_index = 0,
                .track_length = 6,
                .parallax_deg = 4.0f,
            });
        }
        return s;
    };

    ASSERT_NO_THROW(publisher.publishSnapshot(make_tracked(1, true, "Tracking", false), scene, false));
    auto ov = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_FALSE(ov.active_landmarks.empty());
    EXPECT_FALSE(ov.sighting_rays.empty());

    // Lost tracking MUST suppress landmarks and sighting rays so stale rays never radiate from ghost poses.
    ASSERT_NO_THROW(publisher.publishSnapshot(make_tracked(2, true, "Lost", false), scene, false));
    ov = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(ov.active_landmarks.empty());
    EXPECT_TRUE(ov.sighting_rays.empty());

    // Ghost pose MUST also suppress landmarks and sighting rays.
    ASSERT_NO_THROW(publisher.publishSnapshot(make_tracked(3, true, "Tracking", true), scene, false));
    ov = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(ov.active_landmarks.empty());
    EXPECT_TRUE(ov.sighting_rays.empty());

    // Finished (!running) MUST also suppress live sighting rays.
    ASSERT_NO_THROW(publisher.publishSnapshot(make_tracked(4, false, "Finished", false), scene, false));
    ov = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_TRUE(ov.active_landmarks.empty());
    EXPECT_TRUE(ov.sighting_rays.empty());
}

TEST(SlamScenePublisherTest, DualLensSightingRaysInterleaveLensesAndFallbackWhenTrackedOutOfFov) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    // 1. Opposed dual-lens rig: lens 0 faces +Z, lens 1 faces -Z.
    //    Both lenses supply 16 in-FOV tracked landmarks -> round-robin MUST serve BOTH lenses.
    auto s1 = makeSnapshot(1, 0, {}, 0);
    s1->running = true;
    lfs::slam::CameraSample cam0;
    cam0.id = UINT32_MAX;
    cam0.lens_index = 0;
    cam0.center = {0.0, 0.0, 0.0};
    cam0.rotation = glm::dmat3(1.0);
    lfs::slam::CameraSample cam1 = cam0;
    cam1.id = UINT32_MAX - 1;
    cam1.lens_index = 1;
    // Rotate 180 deg about Y so lens 1 optical axis (+Z col) points along -Z.
    cam1.rotation = glm::dmat3(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0);
    s1->lens_count = 2;
    s1->cameras = {cam0, cam1};
    for (uint32_t i = 0; i < 16; ++i) {
        const float ang = static_cast<float>(i) * 0.39f;
        s1->active_tracked_landmarks.push_back({
            .id = 100 + i,
            .position = {std::cos(ang) * 0.6f, std::sin(ang) * 0.4f, 3.0f},
            .lens_index = 0,
            .track_length = 8,
            .parallax_deg = 5.0f,
        });
        s1->active_tracked_landmarks.push_back({
            .id = 200 + i,
            .position = {std::cos(ang) * 0.6f, std::sin(ang) * 0.4f, -3.0f},
            .lens_index = 1,
            .track_length = 8,
            .parallax_deg = 5.0f,
        });
    }
    ASSERT_NO_THROW(publisher.publishSnapshot(s1, scene, false));
    const auto ov1 = lfs::vis::getSlamLiveOverlayData(scene);
    size_t lens0_rays = 0;
    size_t lens1_rays = 0;
    for (const auto& r : ov1.sighting_rays) {
        if (r.lens_index == 0)
            ++lens0_rays;
        else if (r.lens_index == 1)
            ++lens1_rays;
    }
    EXPECT_GT(lens0_rays, 0u);
    EXPECT_GT(lens1_rays, 0u);

    // 2. Single lens facing +Z with tracked associations behind the camera (-Z) and valid sparse points in +Z:
    //    out-of-FOV tracked landmarks must be rejected and fallback sparse points must produce sighting rays.
    auto s2 = makeSnapshot(2, 0, {}, 0);
    s2->running = true;
    s2->cameras = {cam0};
    for (uint32_t i = 0; i < 8; ++i) {
        s2->active_tracked_landmarks.push_back({
            .id = 300 + i,
            .position = {0.1f * static_cast<float>(i), 0.0f, -4.0f}, // behind +Z camera
            .lens_index = 0,
            .track_length = 6,
            .parallax_deg = 4.0f,
        });
    }
    std::vector<float> sparse_xyz;
    for (int i = 0; i < 12; ++i) {
        const float ang = static_cast<float>(i) * 0.52f;
        sparse_xyz.push_back(std::cos(ang) * 0.8f);
        sparse_xyz.push_back(std::sin(ang) * 0.6f);
        sparse_xyz.push_back(3.5f);
    }
    s2->points = lfs::core::Tensor::from_vector(sparse_xyz, {12, 3}, lfs::core::Device::CPU);
    s2->map_points = 12;
    ASSERT_NO_THROW(publisher.publishSnapshot(s2, scene, false));
    const auto ov2 = lfs::vis::getSlamLiveOverlayData(scene);
    EXPECT_FALSE(ov2.sighting_rays.empty());
    for (const auto& r : ov2.sighting_rays) {
        EXPECT_FALSE(r.tracked_association);
        // Dataset +Z maps to visualizer -Z under the default dataset-to-visualizer transform.
        EXPECT_LT(r.target.z, 0.0f);
    }
}

TEST(SlamScenePublisherTest, SyncProposedCamerasDefersWhenCameraFrustumsDisabledAndMaterializesOnToggle) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;

    constexpr size_t kN = 32;
    constexpr uint32_t kCandidateCount = 200;
    std::vector<float> pts(kN * 3, 1.0f);
    auto s = makeSnapshot(1, 1, lfs::core::Tensor::from_vector(pts, {kN, 3}, lfs::core::Device::CUDA), kN);
    s->running = false;
    s->image_width = 640;
    s->image_height = 480;
    s->fx = 500.0;
    s->fy = 500.0;
    s->cx = 320.0;
    s->cy = 240.0;

    lfs::slam::CameraSample live_cam;
    live_cam.id = UINT32_MAX;
    live_cam.center = glm::dvec3(0.0, 0.0, 0.0);
    s->cameras.push_back(live_cam);
    s->cameras.reserve(kCandidateCount + 1);
    for (uint32_t id = 0; id < kCandidateCount; ++id) {
        lfs::slam::CameraSample cam;
        cam.id = id;
        cam.lens_index = 0;
        cam.center = glm::dvec3(double(id) * 0.25, 0.0, 0.0);
        cam.image_width = 640;
        cam.image_height = 480;
        cam.fx = 500.0;
        cam.fy = 500.0;
        cam.cx = 320.0;
        cam.cy = 240.0;
        s->cameras.push_back(cam);
    }

    auto opts = publisher.visualOptions();
    opts.show_camera_frustum = false;
    publisher.setVisualOptions(opts);
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));

    // Only the live camera exists before proposed sync.
    ASSERT_EQ(scene.getAllCameras().size(), 1u);

    // 1. With Show cameras disabled, syncProposedCameras returns the proposed count without creating SceneNodes.
    const std::vector<uint32_t> subset1 = {5u, 10u, 20u, 40u, 80u};
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, subset1), subset1.size());
    EXPECT_EQ(scene.getAllCameras().size(), 1u);
    const auto* live_node = scene.getNode("Live camera lens 1");
    ASSERT_NE(live_node, nullptr);
    EXPECT_FALSE(live_node->visible);

    // 2. Updating the subset while still disabled keeps materialization deferred.
    const std::vector<uint32_t> subset2 = {10u, 15u, 30u};
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, subset2), subset2.size());
    EXPECT_EQ(scene.getAllCameras().size(), 1u);

    // 3. Re-enabling Show cameras materializes only the deferred subset on demand (not all 200 candidates).
    opts.show_camera_frustum = true;
    publisher.setVisualOptions(opts);
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), subset2.size());
    EXPECT_EQ(scene.getAllCameras().size(), 1u + subset2.size());

    // 4. Selecting additional IDs materializes only newly requested candidates; unselected ones remain uncreated.
    const std::vector<uint32_t> subset3 = {15u, 50u, 99u, 150u};
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, subset3), subset3.size());
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), subset3.size());
    EXPECT_EQ(scene.getAllCameras().size(), 1u + 6u); // {10, 15, 30, 50, 99, 150}

    // 5. Clearing the filter materializes all eligible candidates.
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, std::nullopt), kCandidateCount);
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), kCandidateCount);
    EXPECT_EQ(scene.getAllCameras().size(), 1u + kCandidateCount);
}

TEST(SlamScenePublisherTest, SyncProposedCamerasScalesLinearlyWithLargeCandidatePool) {
    lfs::core::Scene scene;
    lfs::vis::SlamScenePublisher publisher;
    publisher.setTransient(true);

    constexpr size_t kN = 32;
    constexpr uint32_t kCandidateCount = 20000;
    std::vector<float> pts(kN * 3, 1.0f);
    auto s = makeSnapshot(1, 1, lfs::core::Tensor::from_vector(pts, {kN, 3}, lfs::core::Device::CUDA), kN);
    s->running = false;
    s->image_width = 640;
    s->image_height = 480;
    s->fx = 500.0;
    s->fy = 500.0;
    s->cx = 320.0;
    s->cy = 240.0;

    lfs::slam::CameraSample live_cam;
    live_cam.id = UINT32_MAX;
    s->cameras.reserve(kCandidateCount + 1);
    s->cameras.push_back(live_cam);
    for (uint32_t id = 0; id < kCandidateCount; ++id) {
        lfs::slam::CameraSample cam;
        cam.id = id;
        cam.lens_index = 0;
        cam.center = glm::dvec3(double(id) * 0.05, 0.0, 0.0);
        cam.image_width = 640;
        cam.image_height = 480;
        cam.fx = 500.0;
        cam.fy = 500.0;
        cam.cx = 320.0;
        cam.cy = 240.0;
        s->cameras.push_back(cam);
    }

    auto opts = publisher.visualOptions();
    opts.show_camera_frustum = false;
    publisher.setVisualOptions(opts);
    ASSERT_NO_THROW(publisher.publishSnapshot(s, scene, true));

    // 1. Deferred sync over 20k candidates creates 0 proposed SceneNodes and returns quickly.
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(publisher.syncProposedCameras(s, scene, std::nullopt), kCandidateCount);
    const auto deferred_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_EQ(scene.getAllCameras().size(), 1u);
    EXPECT_LT(deferred_ms, 2000) << "Deferred sync over 20k candidates took " << deferred_ms << " ms";

    // 2. Enabling frustums and syncing all 20k candidates completes in O(N) without O(N^2) stalls.
    const auto t1 = std::chrono::steady_clock::now();
    opts.show_camera_frustum = true;
    publisher.setVisualOptions(opts);
    const auto materialized_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
    EXPECT_EQ(scene.getVisibleCamerasCached()->size(), kCandidateCount);
    EXPECT_LT(materialized_ms, 10000) << "Materializing 20k proposed cameras took " << materialized_ms << " ms";
    EXPECT_NE(scene.getCameraByUid(static_cast<int>(kCandidateCount)), nullptr);
}
