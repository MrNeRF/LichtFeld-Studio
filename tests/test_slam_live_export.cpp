/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../src/slam/colmap_export.hpp"
#include "../src/slam/depth.hpp"
#include "../src/slam/preview.hpp"
#include "../src/slam/rig_depth_schedule.hpp"
#include "../src/slam/sparse_point_buffer.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/glm.hpp>
#include <gtest/gtest.h>
#include <iostream>
#include <nlohmann/json.hpp>
#include <slam/session.hpp>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

TEST(SlamPublication, RetainedRowsSurviveUpdatesRemovalsAndMaterialization) {
    lfs::slam::RevisionedBuffer<uint64_t> original;
    for (uint64_t i = 0; i < 12000; ++i)
        original.upsert(i, 2 * i, 1);
    auto changed = original;
    changed.upsert(0, 7, 2);
    changed.erase(6000, 2);
    changed.upsert(12000, 24000, 2);
    std::vector<uint64_t> keys, removals;
    changed.changesSince(1, [&](uint64_t key, const uint64_t* value, uint64_t revision) {
        EXPECT_EQ(revision, 2u);
        (value ? keys : removals).push_back(key);
    });
    EXPECT_EQ(keys, (std::vector<uint64_t>{0, 12000}));
    EXPECT_EQ(removals, (std::vector<uint64_t>{6000}));
    EXPECT_EQ(changed.size(), 12000u);
    EXPECT_EQ(original.size(), 12000u);
    EXPECT_EQ(*original.find(0), 0u);
    EXPECT_EQ(*original.find(6000), 12000u);
    EXPECT_EQ(changed.find(6000), nullptr);
    EXPECT_EQ(changed.materialized().front(), 7u);
    EXPECT_EQ(changed.back(), 24000u);
    size_t visited = 0;
    changed.changesSince(2, [&](uint64_t, const uint64_t*, uint64_t) { ++visited; });
    EXPECT_EQ(visited, 0u);
    changed.from(11999, [&](uint64_t, const uint64_t*, uint64_t) { ++visited; });
    EXPECT_EQ(visited, 2u);
    changed.upsert(6000, 9, 3);
    EXPECT_EQ(changed.size(), 12001u);
    EXPECT_EQ(*changed.find(6000), 9u);
    EXPECT_EQ(original.materialized().at(6000), 12000u);
}

TEST(SlamPublication, SamplePoseMetadataAndEvictionHaveIndependentRevisions) {
    lfs::slam::Snapshot state;
    lfs::slam::CameraSample sample;
    sample.pair_index = 20;
    sample.image_path = "sample.jpg";
    sample.image_rgb = lfs::core::Tensor::empty({4, 4, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    lfs::slam::patchKeyframeSamples(state, {sample});
    const auto retained = state.keyframe_samples;
    const auto pose_revision = state.pose_revision;
    sample.nearest_slam_pair_index = 18;
    lfs::slam::patchKeyframeSamples(state, {sample});
    EXPECT_EQ(state.pose_revision, pose_revision);
    EXPECT_EQ(state.keyframe_samples->revision, 2u);
    sample.image_rgb = {};
    lfs::slam::patchKeyframeSamples(state, {sample});
    EXPECT_EQ(state.keyframe_samples->revision, 2u);
    EXPECT_FALSE(state.keyframe_samples->samples.find(40)->image_rgb.is_valid());
    EXPECT_TRUE(retained->samples.find(40)->image_rgb.is_valid());
    sample.center.x = 1;
    lfs::slam::patchKeyframeSamples(state, {sample});
    EXPECT_EQ(state.pose_revision, pose_revision + 1);
    EXPECT_EQ(retained->samples.find(40)->center.x, 0);
}

TEST(SlamPublication, GraphPatchesPreserveUnchangedRowsAndRecordRemovals) {
    lfs::slam::Snapshot state;
    lfs::slam::CovisibilityKeyframe first{10, 1.0, 2, {{20, 4}}};
    lfs::slam::CovisibilityKeyframe second{20, 2.0, 3, {{10, 4}}};
    lfs::slam::patchCovisibility(state, {first, second}, {});
    const auto retained = state.covisibility;
    lfs::slam::patchCovisibility(state, {first}, {});
    EXPECT_EQ(state.covisibility_revision, 1u);
    first.neighbours.clear();
    lfs::slam::patchCovisibility(state, {first}, {20});
    EXPECT_EQ(state.covisibility_revision, 2u);
    EXPECT_EQ(state.covisibility->size(), 1u);
    EXPECT_EQ(retained->size(), 2u);
    EXPECT_EQ(retained->find(10)->neighbours.size(), 1u);
    std::vector<uint64_t> removed;
    state.covisibility->changesSince(1, [&](uint64_t pair, const auto* row, uint64_t) {
        if (!row)
            removed.push_back(pair);
    });
    EXPECT_EQ(removed, (std::vector<uint64_t>{20}));
}

TEST(SlamPublication, EdgeChangesShareUnchangedNeighboursAndKeepOldSnapshots) {
    using namespace lfs::slam;
    Snapshot state;
    CovisibilityEdgeChanges initial{10, 1.0, 2};
    for (uint64_t pair = 20; pair < 1020; ++pair)
        initial.neighbours.push_back({pair, unsigned(pair)});
    patchCovisibilityEdges(state, {initial}, {});
    const auto retained = state.covisibility;
    const auto* unchanged = retained->find(10)->neighbours.find(900);
    patchCovisibilityEdges(state, {{10, 1.0, 2, {{20, 8}, {21, 0}, {2000, 5}}}}, {});
    const auto* updated = state.covisibility->find(10);
    ASSERT_NE(updated, nullptr);
    EXPECT_EQ(updated->neighbours.find(900), unchanged);
    EXPECT_EQ(updated->neighbours.size(), 1000u);
    EXPECT_EQ(updated->neighbours.find(21), nullptr);
    EXPECT_EQ(retained->find(10)->neighbours.find(21)->shared_landmarks, 21u);
    EXPECT_EQ(retained->find(10)->neighbours.find(2000), nullptr);
    EXPECT_EQ(updated->materialized().neighbours.front().pair_index, 1019u);
    const auto revision = state.covisibility_revision;
    patchCovisibilityEdges(state, {{10, 1.0, 2, {{20, 8}, {21, 0}}}}, {});
    EXPECT_EQ(state.covisibility_revision, revision);
    patchCovisibilityEdges(state, {{10, 1.0, 2, {{20, 4}}, true}}, {});
    EXPECT_EQ(state.covisibility->find(10)->neighbours.size(), 1u);
    EXPECT_EQ(retained->find(10)->neighbours.size(), 1000u);
}

TEST(SlamPublication, PointBatchHandlesRemovalReinsertionAndRetainedTensors) {
    using namespace lfs::slam;
    rig::SparsePointBuffer buffer;
    std::vector<rig::MapPoint> points;
    for (uint64_t id = 0; id < 12000; ++id)
        points.push_back({id, Eigen::Vector3d(double(id), 2, 3), {0.1f, 0.2f, 0.3f}});
    lfs::core::Tensor xyz, rgb;
    ASSERT_TRUE(buffer.apply(points, {}, true));
    buffer.publish(xyz, rgb);
    const auto retained_xyz = xyz;
    const auto retained_rgb = rgb;
    std::vector<rig::MapPoint> changes{{6000, Eigen::Vector3d(-1, -2, -3), {0.9f, 0.8f, 0.7f}},
                                       {12000, Eigen::Vector3d(4, 5, 6), {0.4f, 0.5f, 0.6f}}};
    ASSERT_TRUE(buffer.apply(changes, {0, 6000, 11999, 99999}, false));
    buffer.publish(xyz, rgb);
    ASSERT_EQ(buffer.points().size(), 11999u);
    ASSERT_EQ(xyz.shape()[0], buffer.points().size());
    std::unordered_map<uint64_t, size_t> slots;
    for (size_t i = 0; i < buffer.points().size(); ++i) {
        const auto& point = buffer.points()[i];
        EXPECT_TRUE(slots.emplace(point.id, i).second);
        for (int axis = 0; axis < 3; ++axis) {
            EXPECT_FLOAT_EQ(xyz.ptr<float>()[3 * i + axis], float(point.position[axis]));
            EXPECT_FLOAT_EQ(rgb.ptr<float>()[3 * i + axis], point.color[axis]);
        }
    }
    EXPECT_FALSE(slots.contains(0));
    EXPECT_FALSE(slots.contains(11999));
    EXPECT_FLOAT_EQ(xyz.ptr<float>()[3 * slots.at(6000)], -1);
    EXPECT_FLOAT_EQ(retained_xyz.ptr<float>()[3 * 6000], 6000);
    EXPECT_FLOAT_EQ(retained_rgb.ptr<float>()[3 * 6000], 0.1f);
    EXPECT_FALSE(buffer.apply({}, {}, false));
    EXPECT_TRUE(buffer.apply({}, {}, true));
    buffer.publish(xyz, rgb);
    EXPECT_FALSE(xyz.is_valid());
    EXPECT_FALSE(rgb.is_valid());
    EXPECT_EQ(retained_xyz.shape()[0], 12000u);
}

namespace {
    bool cuda_ready() {
        int device = 0;
        return cudaGetDevice(&device) == cudaSuccess && cudaFree(nullptr) == cudaSuccess;
    }

    std::filesystem::path envPath(const char* name) {
        const char* value = std::getenv(name);
        return value ? std::filesystem::path(value) : std::filesystem::path{};
    }
    const std::filesystem::path k_video = envPath("LFS_SLAM_TEST_VIDEO");

    std::shared_ptr<const lfs::slam::Snapshot> wait_for_frames(lfs::slam::Session& session, size_t frames, int polls) {
        std::shared_ptr<const lfs::slam::Snapshot> snap;
        for (int i = 0; i < polls; ++i) {
            snap = session.snapshot();
            if (!snap->error.empty() || snap->frames >= frames || (!snap->running && snap->frames > 0))
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!snap)
            snap = session.snapshot();
        return snap;
    }
} // namespace

TEST(KeyframeSamples, CameraToWorldMatchesCameraSampleMathAndPublisher) {
    // CameraSample construction: rig_session.cpp cameraSample (pose.rotation is world-to-rig).
    const Eigen::Matrix3d world_to_rig = Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d rig_center(0.40, -0.15, 1.25);
    const Eigen::Matrix3d R_sr = Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const Eigen::Vector3d t_sr(0.055, 0.002, -0.010);
    const Eigen::Matrix3d camera_to_world = world_to_rig.transpose() * R_sr.transpose();
    const Eigen::Vector3d center = rig_center - camera_to_world * t_sr;

    lfs::slam::CameraSample sample;
    for (int row = 0; row < 3; ++row) {
        sample.center[row] = center[row];
        for (int col = 0; col < 3; ++col)
            sample.rotation[col][row] = camera_to_world(row, col);
    }

    const auto c2w = lfs::slam::cameraToWorldRowMajor(sample);
    for (int row = 0; row < 3; ++row) {
        EXPECT_DOUBLE_EQ(c2w[row * 4 + 3], center[row]);
        for (int col = 0; col < 3; ++col)
            EXPECT_DOUBLE_EQ(c2w[row * 4 + col], camera_to_world(row, col));
    }
    EXPECT_DOUBLE_EQ(c2w[15], 1.0);
    EXPECT_DOUBLE_EQ(c2w[12], 0.0);
    EXPECT_DOUBLE_EQ(c2w[13], 0.0);
    EXPECT_DOUBLE_EQ(c2w[14], 0.0);

    // ScenePublisher node.world_transform: py_slam_scene.cpp glm::mat4 write.
    glm::mat4 world(1.f);
    for (int j = 0; j < 3; ++j) {
        world[3][j] = static_cast<float>(sample.center[j]);
        for (int i = 0; i < 3; ++i)
            world[i][j] = static_cast<float>(sample.rotation[i][j]);
    }
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            EXPECT_NEAR(c2w[row * 4 + col], double(world[col][row]), 1e-6);
}

TEST(SlamLiveExport, CovisibilityAndKeyframeSamplesOnTrackingFixture) {
    if (!cuda_ready())
        GTEST_SKIP() << "CUDA is required for GPU SIFT";
    if (!std::filesystem::is_regular_file(k_video))
        GTEST_SKIP() << "Recording fixture is missing (set LFS_SLAM_TEST_VIDEO)";

    const auto image_dir = std::filesystem::temp_directory_path() / "lfs_live_export_images";
    std::filesystem::remove_all(image_dir);
    lfs::slam::Options options;
    options.video = k_video;
    options.processing_width = 1920;
    options.target_fps = 30;
    options.realtime = false;
    options.decoder = "nvdec";
    options.color_matrix = "legacy";
    options.no_dense = true;
    options.save_camera_images = true;
    options.camera_image_directory = image_dir;
    options.maximum_frames = 500;
    options.final_sparse_ba_budget_seconds = 0;

    lfs::slam::Session session;
    session.start(options);
    auto mid = wait_for_frames(session, 200, 4000);
    const auto mid_samples = session.keyframeSamples();
    const auto mid_revision = session.poseRevision();
    const auto mid_sample_changes = session.keyframeSampleChanges(0);
    const auto mid_graph_changes = session.covisibilityChanges(0);
    // Wait through EOF and the worker drain, rather than stopping at frame 500.
    auto final_snap = wait_for_frames(session, 501, 4000);
    session.stop();
    final_snap = session.snapshot();
    ASSERT_TRUE(final_snap->error.empty()) << final_snap->error;
    ASSERT_EQ(final_snap->frames, 500u);
    ASSERT_FALSE(final_snap->running);

    const auto samples = session.keyframeSamples();
    EXPECT_GT(samples.size(), mid_samples.size());
    EXPECT_GT(session.poseRevision(), mid_revision);
    ASSERT_FALSE(samples.empty());
    EXPECT_EQ(final_snap->jpeg_failures, 0u);
    EXPECT_EQ(final_snap->camera_images_written, samples.size());
    EXPECT_EQ(final_snap->jpeg_encodes, samples.size());
    const auto inclusive = session.keyframeSamples(samples.front().pair_index);
    EXPECT_EQ(inclusive.size(), samples.size());
    const auto later = session.keyframeSamples(samples.front().pair_index + 1);
    EXPECT_LT(later.size(), samples.size());
    for (const auto& sample : later)
        EXPECT_GT(sample.pair_index, samples.front().pair_index);

    const auto covis = session.covisibility();
    ASSERT_FALSE(covis.empty());
    size_t refined_samples = 0;
    double maximum_pose_change = 0;
    nlohmann::json exported_samples = nlohmann::json::array();
    for (const auto& sample : samples) {
        EXPECT_EQ(sample.image_width, 1920);
        EXPECT_EQ(sample.image_height, 1920);
        const auto c2w = lfs::slam::cameraToWorldRowMajor(sample);
        glm::mat4 world(1.f);
        for (int j = 0; j < 3; ++j) {
            world[3][j] = static_cast<float>(sample.center[j]);
            for (int i = 0; i < 3; ++i)
                world[i][j] = static_cast<float>(sample.rotation[i][j]);
        }
        for (int row = 0; row < 4; ++row)
            for (int col = 0; col < 4; ++col)
                EXPECT_NEAR(c2w[row * 4 + col], double(world[col][row]), 1e-5);
        EXPECT_TRUE(std::filesystem::is_regular_file(sample.image_path));
        ASSERT_TRUE(sample.nearest_slam_pair_index.has_value());
        const auto nearest = std::min_element(covis.begin(), covis.end(), [&](const auto& a, const auto& b) {
            const auto da = std::abs(a.timestamp - sample.timestamp);
            const auto db = std::abs(b.timestamp - sample.timestamp);
            return da != db ? da < db : a.timestamp < b.timestamp;
        });
        EXPECT_EQ(*sample.nearest_slam_pair_index, nearest->pair_index);
        const auto previous = std::find_if(mid_samples.begin(), mid_samples.end(), [&](const auto& old) {
            return old.pair_index == sample.pair_index && old.lens_index == sample.lens_index;
        });
        if (previous != mid_samples.end()) {
            const auto old_c2w = lfs::slam::cameraToWorldRowMajor(*previous);
            double change = 0;
            for (size_t i = 0; i < c2w.size(); ++i)
                change = std::max(change, std::abs(c2w[i] - old_c2w[i]));
            refined_samples += change > 1e-10;
            maximum_pose_change = std::max(maximum_pose_change, change);
        }
        exported_samples.push_back({{"pair_index", sample.pair_index}, {"timestamp_s", sample.timestamp}, {"lens", sample.lens_index}, {"width", sample.image_width}, {"height", sample.image_height}, {"c2w", c2w}, {"is_slam_keyframe", sample.is_slam_keyframe}, {"nearest_slam_pair_index", *sample.nearest_slam_pair_index}});
    }
    EXPECT_GT(refined_samples, 0u);
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, unsigned>> weights;
    for (const auto& row : covis) {
        unsigned previous = UINT32_MAX;
        for (const auto& neighbour : row.neighbours) {
            EXPECT_GT(neighbour.shared_landmarks, 0u);
            EXPECT_LE(neighbour.shared_landmarks, previous);
            previous = neighbour.shared_landmarks;
            weights[row.pair_index][neighbour.pair_index] = neighbour.shared_landmarks;
        }
    }
    size_t symmetric = 0, checked = 0;
    for (const auto& [pair, neighbours] : weights) {
        for (const auto& [other, count] : neighbours) {
            ++checked;
            const auto found = weights.find(other);
            if (found != weights.end() && found->second.contains(pair) && found->second.at(pair) == count)
                ++symmetric;
        }
    }
    EXPECT_GT(checked, 0u);
    EXPECT_EQ(symmetric, checked);
    std::unordered_map<uint64_t, lfs::slam::CameraSample> sample_replay;
    for (const auto& sample : mid_sample_changes.samples)
        sample_replay[sample.pair_index * 2 + sample.lens_index] = sample;
    const auto changed_samples = session.keyframeSampleChanges(mid_sample_changes.revision);
    for (const auto& sample : changed_samples.samples)
        sample_replay[sample.pair_index * 2 + sample.lens_index] = sample;
    ASSERT_EQ(sample_replay.size(), samples.size());
    for (const auto& sample : samples) {
        const auto& replayed = sample_replay.at(sample.pair_index * 2 + sample.lens_index);
        EXPECT_EQ(lfs::slam::cameraToWorldRowMajor(replayed), lfs::slam::cameraToWorldRowMajor(sample));
        EXPECT_EQ(replayed.nearest_slam_pair_index, sample.nearest_slam_pair_index);
        EXPECT_EQ(replayed.sample_revision, sample.sample_revision);
    }
    std::unordered_map<uint64_t, lfs::slam::CovisibilityKeyframe> graph_replay;
    for (const auto& row : mid_graph_changes.keyframes)
        graph_replay[row.pair_index] = row;
    const auto changed_graph = session.covisibilityChanges(mid_graph_changes.revision);
    for (const auto pair : changed_graph.removed_pair_indices)
        graph_replay.erase(pair);
    for (const auto& row : changed_graph.keyframes)
        graph_replay[row.pair_index] = row;
    ASSERT_EQ(graph_replay.size(), covis.size());
    for (const auto& row : covis)
        EXPECT_EQ(graph_replay.at(row.pair_index), row);
    const auto history = final_snap->trajectorySamples();
    EXPECT_EQ(history.size(), final_snap->tracked_frames);
    for (size_t i = 1; i < history.size(); ++i) {
        EXPECT_LT(history[i - 1].id, history[i].id);
        EXPECT_EQ(history[i].starts_segment, history[i - 1].id + 1 != history[i].id);
    }
    size_t retained_previews = 0;
    for (const auto& sample : final_snap->displayCameras())
        retained_previews += sample.image_rgb.is_valid();
    EXPECT_LE(retained_previews, 16u);
    const auto timings = session.frameTimings();
    ASSERT_EQ(timings.size(), 500u);
    bool saw_map_lock = false, saw_snapshot = false, saw_point_publication = false;
    for (const auto& timing : timings) {
        saw_map_lock |= timing.rig_map_lock_wait_ms >= 0;
        saw_snapshot |= timing.rig_snapshot_ms > 0;
        EXPECT_TRUE(std::isfinite(timing.rig_point_publication_ms));
        EXPECT_GE(timing.rig_point_publication_ms, 0);
        saw_point_publication |= timing.rig_point_publication_ms > 0;
    }
    EXPECT_TRUE(saw_map_lock);
    EXPECT_TRUE(saw_snapshot);
    EXPECT_TRUE(saw_point_publication);
    const auto from_zero = session.keyframeSampleChanges(0);
    EXPECT_EQ(from_zero.samples.size(), samples.size());
    const auto empty_tail = session.keyframeSampleChanges(from_zero.revision);
    EXPECT_TRUE(empty_tail.samples.empty());
    const nlohmann::json proof{{"frames", final_snap->frames}, {"mid_frames", mid->frames}, {"mid_samples", mid_samples.size()}, {"samples", samples.size()}, {"mid_pose_revision", mid_revision}, {"pose_revision", session.poseRevision()}, {"refined_samples", refined_samples}, {"maximum_pose_change", maximum_pose_change}, {"camera_images_written", final_snap->camera_images_written}, {"jpeg_failures", final_snap->jpeg_failures}, {"edges", checked}, {"symmetric_edges", symmetric}, {"keyframe_samples", exported_samples}};
    if (const char* path = std::getenv("LFS_SLAM_EXPORT_PROOF"))
        std::ofstream(path) << proof.dump(2) << '\n';
    std::cout << "LIVE_EXPORT_PROOF " << proof.dump() << '\n';
    std::filesystem::remove_all(image_dir);
}

TEST(SlamLiveExport, FailedJpegWritesAreCountedAfterDrain) {
    if (!cuda_ready() || !std::filesystem::is_regular_file(k_video))
        GTEST_SKIP() << "Recording and CUDA are required";
    const auto image_dir = std::filesystem::temp_directory_path() / "lfs_live_export_failures";
    std::filesystem::remove_all(image_dir);
    // A directory at each output filename makes every attempted JPEG write fail.
    for (size_t pair = 0; pair < 80; ++pair)
        for (unsigned lens = 1; lens <= 2; ++lens)
            std::filesystem::create_directories(image_dir / std::format("rig_{:012}_lens{}.jpg", pair, lens));
    lfs::slam::Options options;
    options.video = k_video;
    options.processing_width = 1920;
    options.realtime = false;
    options.decoder = "nvdec";
    options.no_dense = true;
    options.save_camera_images = true;
    options.camera_image_directory = image_dir;
    options.maximum_frames = 80;
    options.final_sparse_ba_budget_seconds = 0;
    lfs::slam::Session session;
    session.start(options);
    wait_for_frames(session, 81, 4000);
    session.stop();
    const auto snapshot = session.snapshot();
    ASSERT_TRUE(snapshot->error.empty()) << snapshot->error;
    ASSERT_EQ(snapshot->frames, 80u);
    EXPECT_GT(snapshot->jpeg_failures, 0u);
    EXPECT_EQ(snapshot->jpeg_failures, snapshot->jpeg_encodes);
    EXPECT_EQ(snapshot->jpeg_failures, session.keyframeSamples().size());
    EXPECT_EQ(snapshot->camera_images_written, 0u);
    std::cout << "JPEG_FAILURE_PROOF attempts=" << snapshot->jpeg_encodes
              << " failures=" << snapshot->jpeg_failures
              << " written=" << snapshot->camera_images_written << '\n';
    std::filesystem::remove_all(image_dir);
}

TEST(SlamDepthGate, PermissiveAcceptsAccurateLowVarianceViews) {
    lfs::slam::DepthScaleFit fit{true, 1.5f, 0.f, 0.50f, 80};
    EXPECT_TRUE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.08f, 0.25f));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.13f, 0.25f));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.08f, 0.31f));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("median", fit, 16, 0.08f, 0.25f));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("strict", fit, 16, 0.08f, 0.25f));

    fit.corr = 0.44f;
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.05f, 0.10f));
    EXPECT_TRUE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.05f, 0.10f, /*scale_only=*/true));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.13f, 0.25f, /*scale_only=*/true));

    fit.corr = 0.80f;
    EXPECT_TRUE(lfs::slam::depthViewGateAccepts("permissive", fit, 16, 0.20f, 0.50f));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("permissive", fit, 15, 0.05f, 0.10f));
    EXPECT_FALSE(lfs::slam::depthViewGateAccepts("strict", fit, 16, 0.10f, 0.35f));
    EXPECT_TRUE(lfs::slam::depthViewGateAccepts("median", fit, 16, 0.10f, 0.35f));
    EXPECT_TRUE(lfs::slam::depthViewGateAccepts("strict", fit, 16, 0.10f, 0.25f));
}

TEST(SlamColmapExport, WritesLeveledBinaryCamerasImagesAndSubsampledPoints) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_slam_colmap_export_test";
    fs::remove_all(root);
    const auto src_images = root / "src_images";
    const auto out_mono = root / "out_mono";
    const auto out_rig = root / "out_rig";
    fs::create_directories(src_images);

    auto touch_image = [&](const std::string& name) {
        const auto path = src_images / name;
        std::ofstream(path, std::ios::binary) << "fake-jpeg-bytes";
        return path;
    };

    const auto img0 = touch_image("frame_000001.jpg");
    const auto img1 = touch_image("frame_000002.jpg");
    const auto img_live = touch_image("frame_live.jpg");

    lfs::slam::Snapshot state;
    state.lens_count = 1;
    state.image_width = 1920;
    state.image_height = 1080;
    state.fx = 1000.0;
    state.fy = 1002.0;
    state.cx = 959.5;
    state.cy = 539.5;
    state.fisheye = true;
    state.radial_distortion = {0.01, -0.02, 0.003, -0.001};
    state.gravity_leveling = true;
    state.gravity_alignment.available = true;
    state.gravity_alignment.down_map = glm::normalize(glm::dvec3(0.0, 0.0, 1.0)); // Rotates +Z to +Y

    lfs::slam::CameraSample cam0;
    cam0.id = 0;
    cam0.image_path = img0;
    cam0.image_width = 960;
    cam0.image_height = 540;
    cam0.rotation = glm::dmat3(1.0);
    cam0.center = glm::dvec3(1.0, 2.0, 3.0);

    lfs::slam::CameraSample cam1;
    cam1.id = 1;
    cam1.image_path = img1;
    cam1.image_width = 960;
    cam1.image_height = 540;
    cam1.rotation = glm::mat3_cast(glm::angleAxis(0.3, glm::dvec3(0.0, 1.0, 0.0)));
    cam1.center = glm::dvec3(-0.5, 1.0, 4.0);

    lfs::slam::CameraSample live;
    live.id = UINT32_MAX;
    live.image_path = img_live;
    live.image_width = 960;
    live.image_height = 540;

    state.cameras = {cam0, cam1, live};

    constexpr size_t kDepthCount = 1500;
    state.depth_points = lfs::core::Tensor::empty({kDepthCount, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    state.depth_colors = lfs::core::Tensor::empty({kDepthCount, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    for (size_t i = 0; i < kDepthCount; ++i) {
        state.depth_points.ptr<float>()[3 * i + 0] = float(i) * 0.01f;
        state.depth_points.ptr<float>()[3 * i + 1] = 1.0f;
        state.depth_points.ptr<float>()[3 * i + 2] = 2.0f;
        state.depth_colors.ptr<float>()[3 * i + 0] = 1.0f;
        state.depth_colors.ptr<float>()[3 * i + 1] = 0.5f;
        state.depth_colors.ptr<float>()[3 * i + 2] = 0.0f;
    }

    lfs::slam::exportColmapDataset(state, out_mono, 500);
    EXPECT_TRUE(fs::is_regular_file(out_mono / "images" / "frame_000001.jpg"));
    EXPECT_TRUE(fs::is_regular_file(out_mono / "images" / "frame_000002.jpg"));
    EXPECT_FALSE(fs::exists(out_mono / "images" / "frame_live.jpg"));

    auto read_pod = []<typename T>(std::ifstream& in) {
        T v{};
        in.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    };

    // Verify cameras.bin: shared OPENCV_FISHEYE (model_id=5) with scaled intrinsics.
    {
        std::ifstream in(out_mono / "sparse" / "0" / "cameras.bin", std::ios::binary);
        ASSERT_TRUE(in.good());
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1u);
        EXPECT_EQ(read_pod.operator()<uint32_t>(in), 1u);
        EXPECT_EQ(read_pod.operator()<int32_t>(in), 5);
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 960u);
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 540u);
        EXPECT_NEAR(read_pod.operator()<double>(in), 500.0, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 501.0, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 480.0, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 270.0, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 0.01, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), -0.02, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 0.003, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), -0.001, 1e-9);
        EXPECT_EQ(in.peek(), std::char_traits<char>::eof());
    }

    // Verify images.bin: 2 images with gravity-leveled w2c poses and 0 points2D.
    {
        const glm::dmat3 R_align = state.outputAlignment();
        std::ifstream in(out_mono / "sparse" / "0" / "images.bin", std::ios::binary);
        ASSERT_TRUE(in.good());
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 2u);
        for (size_t idx = 0; idx < 2; ++idx) {
            const auto& sample = state.cameras[idx];
            EXPECT_EQ(read_pod.operator()<uint32_t>(in), uint32_t(idx + 1));
            const double qw = read_pod.operator()<double>(in);
            const double qx = read_pod.operator()<double>(in);
            const double qy = read_pod.operator()<double>(in);
            const double qz = read_pod.operator()<double>(in);
            const double tx = read_pod.operator()<double>(in);
            const double ty = read_pod.operator()<double>(in);
            const double tz = read_pod.operator()<double>(in);
            EXPECT_EQ(read_pod.operator()<uint32_t>(in), 1u);
            std::string name;
            std::getline(in, name, '\0');
            EXPECT_EQ(name, sample.image_path.filename().string());
            EXPECT_EQ(read_pod.operator()<uint64_t>(in), 0u);
            const glm::dmat3 R_w2c = glm::mat3_cast(glm::dquat(qw, qx, qy, qz));
            const glm::dvec3 recovered_center = -(glm::transpose(R_w2c) * glm::dvec3(tx, ty, tz));
            const glm::dvec3 expected_center = R_align * sample.center;
            EXPECT_NEAR(glm::length(recovered_center - expected_center), 0.0, 1e-9);
        }
        EXPECT_EQ(in.peek(), std::char_traits<char>::eof());
    }

    // Verify points3D.bin: stride-subsampled to 500 leveled points with RGB.
    {
        std::ifstream in(out_mono / "sparse" / "0" / "points3D.bin", std::ios::binary);
        ASSERT_TRUE(in.good());
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 500u);
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1u);
        const double x = read_pod.operator()<double>(in);
        const double y = read_pod.operator()<double>(in);
        const double z = read_pod.operator()<double>(in);
        const glm::dvec3 expected = state.outputAlignment() * glm::dvec3(0.0, 1.0, 2.0);
        EXPECT_NEAR(x, expected.x, 1e-5);
        EXPECT_NEAR(y, expected.y, 1e-5);
        EXPECT_NEAR(z, expected.z, 1e-5);
        EXPECT_EQ(read_pod.operator()<uint8_t>(in), 255u);
        EXPECT_EQ(read_pod.operator()<uint8_t>(in), 128u);
        EXPECT_EQ(read_pod.operator()<uint8_t>(in), 0u);
        EXPECT_DOUBLE_EQ(read_pod.operator()<double>(in), 0.0);
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 0u);
    }

    // Dual-lens rig prefers depth_rectified PINHOLE faces over raw cameras
    // and exports eroded masks/ PNGs for faces with out-of-FOV pixels.
    lfs::slam::Snapshot rig_state;
    rig_state.lens_count = 2;
    const auto face0 = touch_image("rig_depth_000000000000_lens1_face0.jpg");
    const auto face1 = touch_image("rig_depth_000000000001_lens1_face0.jpg");
    auto shared_mask = lfs::core::Tensor::zeros({64, 64}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 64; ++x)
            shared_mask.ptr<uint8_t>()[y * 64 + x] = 1;
    for (int i = 0; i < 2; ++i) {
        lfs::slam::CameraSample face;
        face.id = uint32_t(i);
        face.depth_rectified = true;
        face.image_path = i == 0 ? face0 : face1;
        face.image_width = 64;
        face.image_height = 64;
        face.fx = 214.8;
        face.fy = 214.8;
        face.cx = 31.5;
        face.cy = 31.5;
        face.center = glm::dvec3(double(i), 0.0, 0.0);
        face.depth_valid_mask = shared_mask;
        rig_state.depth_cameras.push_back(face);
    }
    lfs::slam::exportColmapDataset(rig_state, out_rig, 100);
    EXPECT_TRUE(fs::is_regular_file(out_rig / "masks" / "rig_depth_000000000000_lens1_face0.png"));
    EXPECT_TRUE(fs::is_regular_file(out_rig / "masks" / "rig_depth_000000000001_lens1_face0.png"));
    {
        std::ifstream in(out_rig / "sparse" / "0" / "cameras.bin", std::ios::binary);
        ASSERT_TRUE(in.good());
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1u);
        EXPECT_EQ(read_pod.operator()<uint32_t>(in), 1u);
        EXPECT_EQ(read_pod.operator()<int32_t>(in), 1); // PINHOLE
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 64u);
        EXPECT_EQ(read_pod.operator()<uint64_t>(in), 64u);
        EXPECT_NEAR(read_pod.operator()<double>(in), 214.8, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 214.8, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 32.0, 1e-9);
        EXPECT_NEAR(read_pod.operator()<double>(in), 32.0, 1e-9);
    }

    // Dual-lens native fisheye export prefers native full-res OPENCV_FISHEYE / THIN_PRISM_FISHEYE
    // lens cameras over rectified depth faces and preserves native masks without fake cubemap downscaling.
    {
        const auto out_native_rig = root / "out_native_rig";
        lfs::slam::Snapshot native_rig;
        native_rig.lens_count = 2;
        native_rig.fisheye = true;
        const auto raw0 = touch_image("raw_cam0_0001.jpg");
        const auto raw1 = touch_image("raw_cam1_0001.jpg");
        const auto mask0_file = touch_image("raw_cam0_0001.png");
        auto native_mask1 = lfs::core::Tensor::zeros({1920, 1920}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        for (int y = 200; y < 1720; ++y)
            for (int x = 200; x < 1720; ++x)
                native_mask1.ptr<uint8_t>()[size_t(y) * 1920 + size_t(x)] = 255;

        lfs::slam::CameraSample lens0;
        lens0.id = 0;
        lens0.pair_index = 1;
        lens0.lens_index = 0;
        lens0.source_image_path = raw0;
        lens0.source_mask_path = mask0_file;
        lens0.colmap_model_id = 5; // OPENCV_FISHEYE
        lens0.colmap_width = 1920;
        lens0.colmap_height = 1920;
        lens0.colmap_params = {560.0, 560.0, 960.5, 960.5, 0.01, -0.02, 0.001, -0.0005};
        lens0.center = glm::dvec3(0.0, 0.0, 0.0);

        lfs::slam::CameraSample lens1;
        lens1.id = 1;
        lens1.pair_index = 1;
        lens1.lens_index = 1;
        lens1.source_image_path = raw1;
        lens1.native_valid_mask = native_mask1;
        lens1.colmap_model_id = 10; // THIN_PRISM_FISHEYE
        lens1.colmap_width = 1920;
        lens1.colmap_height = 1920;
        lens1.colmap_params = {555.0, 555.0, 958.5, 962.5, 0.02, -0.01, 1e-4, -1e-4, 0.002, -0.001, 1e-5, -1e-5};
        lens1.center = glm::dvec3(0.0, 0.0, 0.0);
        lens1.rotation = glm::dmat3(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0);

        native_rig.cameras = {lens0, lens1};
        // Even if depth_cameras also exist, native fisheye lens cameras take priority.
        native_rig.depth_cameras = rig_state.depth_cameras;

        lfs::slam::exportColmapDataset(native_rig, out_native_rig, 100);
        EXPECT_TRUE(fs::is_regular_file(out_native_rig / "images" / "rig_000000000001_lens1.jpg"));
        EXPECT_TRUE(fs::is_regular_file(out_native_rig / "images" / "rig_000000000001_lens2.jpg"));
        EXPECT_TRUE(fs::is_regular_file(out_native_rig / "masks" / "rig_000000000001_lens1.png"));
        EXPECT_TRUE(fs::is_regular_file(out_native_rig / "masks" / "rig_000000000001_lens2.png"));
        {
            std::ifstream in(out_native_rig / "sparse" / "0" / "cameras.bin", std::ios::binary);
            ASSERT_TRUE(in.good());
            EXPECT_EQ(read_pod.operator()<uint64_t>(in), 2u);
            // Camera 1: OPENCV_FISHEYE (5) 1920x1920
            EXPECT_EQ(read_pod.operator()<uint32_t>(in), 1u);
            EXPECT_EQ(read_pod.operator()<int32_t>(in), 5);
            EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1920u);
            EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1920u);
            EXPECT_NEAR(read_pod.operator()<double>(in), 560.0, 1e-9);
            for (int i = 0; i < 7; ++i)
                (void)read_pod.operator()<double>(in);
            // Camera 2: THIN_PRISM_FISHEYE (10) 1920x1920
            EXPECT_EQ(read_pod.operator()<uint32_t>(in), 2u);
            EXPECT_EQ(read_pod.operator()<int32_t>(in), 10);
            EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1920u);
            EXPECT_EQ(read_pod.operator()<uint64_t>(in), 1920u);
            EXPECT_NEAR(read_pod.operator()<double>(in), 555.0, 1e-9);
            for (int i = 0; i < 11; ++i)
                (void)read_pod.operator()<double>(in);
            EXPECT_EQ(in.peek(), std::char_traits<char>::eof());
        }
    }

    // Fewer than 2 valid images throws std::runtime_error.
    lfs::slam::Snapshot single;
    single.cameras = {cam0};
    EXPECT_THROW(lfs::slam::exportColmapDataset(single, root / "out_fail"), std::runtime_error);

    fs::remove_all(root);
}

TEST(SlamRigDepthSchedule, ProvenancePickDoesNotOrphanPeriodicAndFillsWidestHole) {
    using namespace lfs::slam;
    std::vector<RigDepthAdmissionCamera> cameras;
    // One face (depth_view_index=0) sampled every 1 s from t=0..30 s.
    for (uint32_t i = 0; i <= 30; ++i) {
        RigDepthAdmissionCamera c;
        c.id = i * 12;
        c.timestamp = double(i);
        c.depth_view_index = 0;
        c.depth_rectified = true;
        c.has_anchors = true;
        c.has_image = true;
        c.periodic_depth_sample = true;
        c.gate_supply = true;
        cameras.push_back(c);
    }
    // Simulate a late provenance admission at t=28 s (id = 28*12) without advancing periodic spacing.
    std::set<uint32_t> admitted;
    std::map<unsigned, double> rig_last_time;
    const std::vector<RigDepthAdmissionLink> links = {
        {28 * 12, 29 * 12, /*sequential=*/true, /*loop=*/false, 1.0f}};
    const auto prov = rigSelectDepthAdmission(cameras, admitted, links, UINT32_MAX, UINT32_MAX,
                                              /*gap=*/3.0, -1.0, rig_last_time, /*prefer_provenance=*/true);
    ASSERT_EQ(prov.kind, RigDepthAdmissionKind::ActualProvenanceEndpoint);
    EXPECT_FALSE(prov.updates_periodic_spacing);
    admitted.insert(prov.id);

    // Next temporal pick must NOT be orphaned by t=28; it must pick the widest hole (t=0, hole=28 s).
    const auto p1 = rigSelectDepthAdmission(cameras, admitted, {}, UINT32_MAX, UINT32_MAX,
                                            /*gap=*/3.0, -1.0, rig_last_time, /*prefer_provenance=*/false);
    ASSERT_EQ(p1.kind, RigDepthAdmissionKind::TemporalSpacing);
    EXPECT_EQ(p1.id, 0u);
    admitted.insert(p1.id);

    // With t=0 and t=28 admitted, widest remaining hole is the midpoint t=14 (hole=14 s).
    const auto p2 = rigSelectDepthAdmission(cameras, admitted, {}, UINT32_MAX, UINT32_MAX,
                                            /*gap=*/3.0, -1.0, rig_last_time, /*prefer_provenance=*/false);
    ASSERT_EQ(p2.kind, RigDepthAdmissionKind::TemporalSpacing);
    EXPECT_EQ(p2.id, 14u * 12u);

    // A camera lacking gate_supply and sibling_calibrated must not be admitted.
    RigDepthAdmissionCamera weak = cameras[5];
    weak.gate_supply = false;
    weak.sibling_calibrated = false;
    EXPECT_FALSE(rigDepthAdmissionEligible(weak, admitted));
    weak.sibling_calibrated = true;
    EXPECT_TRUE(rigDepthAdmissionEligible(weak, admitted));
}

TEST(SlamColmapExport, DefaultAndHardPointCapIsFourMillion) {
    EXPECT_EQ(lfs::slam::kDefaultColmapExportMaxPoints, 4'000'000u);
    EXPECT_EQ(lfs::slam::kHardColmapExportMaxPoints, 4'000'000u);
}

TEST(SlamPreview, PlaybackKeepsTensorFormatsItCannotRotate) {
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    for (const auto& frame : {Tensor::empty({2, 4, 3}, Device::CPU, DataType::Float32),
                              Tensor::empty({2, 4, 4}, Device::CPU, DataType::UInt8)}) {
        for (const int rotation : {0, 90, 180, 270}) {
            const auto preview = lfs::slam::orientPlaybackPreview(frame, rotation);
            ASSERT_TRUE(preview.is_valid());
            EXPECT_EQ(preview.shape(), frame.shape());
            EXPECT_EQ(preview.dtype(), frame.dtype());
        }
    }
}

TEST(SlamPreview, PortraitOverlaysRemainOnTheirSensorPixelsInBothPanes) {
    using namespace lfs::slam;
    const auto rgb = lfs::core::Tensor::zeros({270, 480, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    Snapshot state;
    state.image_width = 480;
    state.image_height = 270;
    state.display_rotation = 90;
    MatchPreviewInput pair;
    pair.ref_rgb = rgb;
    pair.ref_width = 480;
    pair.ref_height = 270;
    pair.matches.push_back({{40, 100}, {400, 180}});
    const auto result = renderSideBySideMatchPreview(rgb, {{{320, 120}, true}}, pair, state);
    ASSERT_EQ(result.shape()[0], 480u);
    ASSERT_EQ(result.shape()[1], 544u);
    const auto lit = [&](int x, int y) {
        const auto* pixel = result.ptr<uint8_t>() + (y * 544 + x) * 3;
        return std::max({pixel[0], pixel[1], pixel[2]}) > 50;
    };
    EXPECT_TRUE(lit(169, 40));
    EXPECT_TRUE(lit(274 + 89, 400));
    EXPECT_TRUE(lit(274 + 149, 320));
    EXPECT_FALSE(lit(40, 100));
}
