/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "slam/session.hpp"
#include "visualizer/scene/slam_scene_publisher.hpp"

#include <gtest/gtest.h>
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
            1.0f, 1.0f, 0.0f,  // covered by region A
            2.0f, 2.0f, 0.0f,  // covered by region A
            5.0f, 2.0f, 0.0f,  // covered by region A
            8.0f, 3.0f, 0.0f,  // covered by region A
            50.0f, 0.0f, 0.0f, // uncovered region B
            51.0f, 0.0f, 0.0f, // uncovered region B
            52.0f, 0.0f, 0.0f, // uncovered region B
            53.0f, 0.0f, 0.0f, // uncovered region B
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
