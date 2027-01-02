/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../src/io/formats/colmap.hpp"
#include "../src/io/video/video_encoder.hpp"
#include "../src/slam/colmap_export.hpp"
#include "../src/slam/depth.hpp"
#include "../src/slam/depth_orientation.hpp"
#include "../src/slam/engine/map.hpp"
#include "../src/slam/preview.hpp"
#include "../src/slam/recording_metadata.hpp"
#include "../src/slam/rig_depth_schedule.hpp"
#include "../src/slam/sparse_point_buffer.hpp"
#include "../src/slam/submap_merge.hpp"
#include "../src/slam/tracker.hpp"
#include "../src/slam/video.hpp"
#include "licht_test_support.hpp"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/frame.h>
}
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <core/camera.hpp>
#include <core/camera_views.hpp>
#include <core/image_io.hpp>
#include <core/point_cloud.hpp>
#include <core/progress.hpp>
#include <core/slam_capture_path.hpp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <gtest/gtest.h>
#include <io/include/io/video/cube_lut.cuh>
#include <io/include/io/video/log_luts.hpp>
#include <io/include/io/video/video_extensions.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <slam/session.hpp>
#include <sstream>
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

TEST(SlamDepthGate, FinalSpacingFollowsClipTimeInsteadOfSubmapMergeOrder) {
    using namespace lfs::slam;
    Snapshot state;
    state.duration = 1945.1; // About 30 seconds between depth views.
    const auto rgb = lfs::core::Tensor::zeros({2, 2, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    auto add = [&](uint32_t clip, uint32_t id, double timestamp) {
        auto& camera = state.cameras.emplace_back();
        camera.source_video_index = clip;
        camera.timestamp = timestamp;
        camera.id = id;
        camera.image_rgb = rgb;
    };
    add(0, 1, 0.0);
    add(0, 10, std::numeric_limits<double>::quiet_NaN());
    add(0, 2, 430.0);
    add(2, 11, -std::numeric_limits<double>::infinity());
    add(2, 7, 866.0);
    add(2, 8, 900.0);
    add(1, 5, 470.0);
    add(1, 3, 432.0);
    add(1, 4, 450.0);
    add(1, 6, 470.0);
    add(3, 9, 1405.0);
    add(3, 12, std::numeric_limits<double>::infinity());

    DepthProcessor processor({});
    DepthStepRequest request;
    // With no inference budget the diagnostics identify exactly the views
    // admitted by spacing, without requiring weights or running the model.
    request.max_new_inferences = 0;
    request.drain = true;
    const auto admitted = [&] {
        const auto diag = processor.process(state, request, {}, {});
        std::vector<uint32_t> ids;
        for (const auto& view : diag.views)
            if (view.reason == "step_inference_cap")
                ids.push_back(view.keyframe_id);
        return ids;
    };
    EXPECT_EQ(admitted(), (std::vector<uint32_t>{1, 2, 3, 5, 7, 8, 9}));
    request.inference_view_ids = std::unordered_set<uint32_t>{2, 4, 5, 7, 10, 11, 12};
    EXPECT_EQ(admitted(), (std::vector<uint32_t>{2, 4, 7}));
    request.views_preselected = true;
    EXPECT_EQ(admitted(), (std::vector<uint32_t>{2, 7, 5, 4}));
    EXPECT_FALSE(processor.model_loaded());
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

TEST(SlamCapturePath, AcceptsQuickTimeAndM4vExtensions) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_slam_capture_path_qt_test";
    fs::remove_all(root);
    fs::create_directories(root);
    const auto qt_file = root / "statua.M4V.qt";
    const auto qt_upper = root / "CLIP.QT";
    const auto m4v_file = root / "clip.m4v";
    const auto m4v_upper = root / "CLIP.M4V";
    for (const auto& p : {qt_file, qt_upper, m4v_file, m4v_upper}) {
        std::ofstream(p, std::ios::binary) << "ftypqt  ";
        EXPECT_TRUE(lfs::core::is_slam_capture_file_extension(lfs::core::path_to_utf8(p.extension())));
        const auto resolved = lfs::core::resolve_slam_capture_path(p);
        ASSERT_TRUE(resolved.has_value());
        EXPECT_EQ(*resolved, p);
    }
    EXPECT_TRUE(lfs::io::video::is_supported_video_extension(".qt"));
    EXPECT_TRUE(lfs::io::video::is_supported_video_extension(".QT"));
    EXPECT_TRUE(lfs::io::video::is_supported_video_extension(".m4v"));
    EXPECT_TRUE(lfs::io::video::is_supported_video_extension(".M4V"));
    fs::remove_all(root);
}

TEST(DepthOrientation, RectangularQuarterTurnsAndDisplayRotationMatchRotatedIntrinsics) {
    using namespace lfs::slam;
    EXPECT_EQ(depthQuarterTurnsForDisplayRotation(0), 0u);
    EXPECT_EQ(depthQuarterTurnsForDisplayRotation(90), 3u);
    EXPECT_EQ(depthQuarterTurnsForDisplayRotation(180), 2u);
    EXPECT_EQ(depthQuarterTurnsForDisplayRotation(270), 1u);
    EXPECT_EQ(depthQuarterTurnsForDisplayRotation(-90), 1u);

    constexpr int kW = 96;
    constexpr int kH = 64;
    constexpr double kFx = 82.0;
    constexpr double kFy = 80.0;
    constexpr double kCx = 49.5;
    constexpr double kCy = 30.25;

    for (const int display_rot : {0, 90, 180, 270}) {
        const unsigned quarter = depthQuarterTurnsForDisplayRotation(display_rot);
        const glm::ivec2 rot_size = depthRotatedSize(kW, kH, quarter);
        const DisplayOrientation orient(display_rot);
        EXPECT_EQ(rot_size, orient.size(kW, kH));
        const auto rot_k = depthRotatedIntrinsics(kFx, kFy, kCx, kCy, kW, kH, quarter);

        // Check pixel bijection, vector basis inverse, and rotated intrinsics consistency.
        std::vector<uint8_t> seen(size_t(kW) * size_t(kH), 0);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t rot_idx = depthRotatedPixel(x, y, kW, kH, quarter);
                ASSERT_LT(rot_idx, seen.size());
                seen[rot_idx] = 1;
                const glm::vec2 dp = orient.point(float(x), float(y), kW, kH);
                const size_t expected_idx = size_t(std::lround(dp.y)) * size_t(rot_size.x) + size_t(std::lround(dp.x));
                EXPECT_EQ(rot_idx, expected_idx);

                const int rx_px = int(rot_idx % size_t(rot_size.x));
                const int ry_px = int(rot_idx / size_t(rot_size.x));
                float ray_x = static_cast<float>((double(rx_px) + 0.5 - rot_k.cx) / rot_k.fx);
                float ray_y = static_cast<float>((double(ry_px) + 0.5 - rot_k.cy) / rot_k.fy);
                depthOriginalVectorBasis(ray_x, ray_y, quarter);
                const float orig_ray_x = static_cast<float>((double(x) + 0.5 - kCx) / kFx);
                const float orig_ray_y = static_cast<float>((double(y) + 0.5 - kCy) / kFy);
                EXPECT_NEAR(ray_x, orig_ray_x, 1e-4f);
                EXPECT_NEAR(ray_y, orig_ray_y, 1e-4f);
            }
        }
        EXPECT_EQ(std::count(seen.begin(), seen.end(), uint8_t{1}), std::ptrdiff_t(kW * kH));
    }
}

TEST(SlamColmapExport, WideFisheyeViewsMatchTrainingPosesAndMasks) {
    namespace fs = std::filesystem;
    using namespace lfs;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        GTEST_SKIP() << "CUDA device unavailable";
    const test::licht::TemporaryDirectory temporary("slam-wide-views");
    const auto& root = temporary.path;
    constexpr int size = 128;
    const auto rgb = core::Tensor::full({size, size, 3}, 160, core::Device::CPU, core::DataType::UInt8);
    slam::Snapshot state;
    state.fisheye = true;
    state.rolling_shutter_readout_s = 0.012;
    state.image_width = state.image_height = size;
    for (int i = 0; i < 3; ++i) {
        slam::CameraSample c;
        c.id = i + 1;
        c.source_image_path = root / std::format("photo{}.png", i);
        core::save_image_u8(c.source_image_path, rgb, 90);
        c.image_width = c.image_height = c.colmap_width = c.colmap_height = size;
        c.colmap_model_id = i == 1 ? 10 : 5;
        const double focal = i == 2 ? 110 : 36;
        c.colmap_params = {focal, focal, 64, 64, 0.001, 0, 0, 0};
        if (i == 1)
            c.colmap_params = {focal, focal, 64, 64, 0.001, 0, 0.0003, -0.0001, 0, 0, 0.0002, -0.0001};
        c.center = glm::dvec3(i + 1, 0.3, 0.2);
        c.native_valid_mask = slam::buildFisheyeCircleMask(size, size, 64, 64, 0.4);
        state.cameras.push_back(c);
    }
    const auto raw = root / "raw";
    slam::exportColmapDataset(state, raw, 100);
    const auto original = io::read_colmap_cameras_and_images(raw);
    ASSERT_TRUE(original) << original.error().message;
    const auto& sources = std::get<0>(original->value);
    ASSERT_EQ(sources.size(), 3u);
    for (const bool binary : {true, false}) {
        const auto out = root / (binary ? "binary" : "text");
        std::vector<core::param::CameraMaskSpec> masks;
        slam::exportColmapDataset(state, out, 100, {}, nullptr, {.binary = binary, .undistort = true}, &masks);
        const auto loaded = binary ? io::read_colmap_cameras_and_images(out) : io::read_colmap_cameras_and_images_text(out);
        ASSERT_TRUE(loaded) << loaded.error().message;
        const auto& cameras = std::get<0>(loaded->value);
        EXPECT_EQ(io::discover_colmap_camera_masks(out), masks);
        EXPECT_EQ(masks.size(), cameras.size());
        size_t expected = 0;
        for (const auto& source : sources) {
            const auto plan = core::plan_camera_views_default(*source);
            if (source->focal_x() > 100) {
                EXPECT_TRUE(plan.empty());
                const auto narrow = std::find_if(cameras.begin(), cameras.end(), [&](const auto& c) { return c->image_name() == source->image_name(); });
                ASSERT_NE(narrow, cameras.end());
                EXPECT_TRUE((*narrow)->has_rolling_shutter());
                EXPECT_TRUE(fs::exists(out / "images" / source->image_name()));
                ++expected;
                continue;
            }
            ASSERT_GT(plan.size(), 1u);
            EXPECT_FALSE(fs::exists(out / "images" / source->image_name()));
            const auto views = core::make_camera_views(*source, plan, 0);
            expected += views.size();
            for (const auto& view : views) {
                const auto it = std::find_if(cameras.begin(), cameras.end(), [&](const auto& c) { return c->image_name() == view->image_name(); });
                ASSERT_NE(it, cameras.end()) << view->image_name();
                const auto& actual = **it;
                EXPECT_FALSE(actual.has_rolling_shutter());
                EXPECT_EQ(actual.camera_model_type(), core::CameraModelType::PINHOLE);
                EXPECT_NEAR(actual.focal_x(), view->focal_x(), 1e-4);
                EXPECT_NEAR(actual.center_x(), view->center_x(), 1e-4);
                EXPECT_NEAR(actual.center_y(), view->center_y(), 1e-4);
                const auto rotation = actual.R().cpu().to_vector();
                const auto reference = view->R().cpu().to_vector();
                for (int k = 0; k < 9; ++k)
                    EXPECT_NEAR(rotation[k], reference[k], 1e-5);
                const auto translation = actual.T().cpu().to_vector();
                const auto expected_t = view->T().cpu().to_vector();
                for (int k = 0; k < 3; ++k)
                    EXPECT_NEAR(translation[k], expected_t[k], 1e-5);
                const auto name = core::utf8_to_path(actual.image_name());
                EXPECT_EQ(core::get_image_info(out / "images" / name), std::make_tuple(view->camera_width(), view->camera_height(), 3));
                const auto mask = out / "masks" / name.stem().concat(".png");
                EXPECT_EQ(core::get_image_info(mask), std::make_tuple(view->camera_width(), view->camera_height(), 1));
                const auto spec = std::find_if(masks.begin(), masks.end(), [&](const auto& m) { return m.camera == std::to_string(actual.camera_id()); });
                ASSERT_NE(spec, masks.end());
                EXPECT_EQ(core::get_image_info(spec->file), core::get_image_info(mask));
            }
        }
        EXPECT_EQ(cameras.size(), expected);
    }

    // Replacing a mixed rig with only virtual views must not leave the old sensor timing behind.
    const auto out = root / "binary";
    const auto sidecar = out / "sparse" / "0" / "rolling-shutter.json";
    ASSERT_TRUE(fs::is_regular_file(sidecar));
    state.cameras.pop_back();
    slam::exportColmapDataset(state, out, 100, {}, nullptr, {.undistort = true});
    EXPECT_FALSE(fs::exists(sidecar));
    const auto wide = io::read_colmap_cameras_and_images(out);
    ASSERT_TRUE(wide) << wide.error().message;
    const auto& views = std::get<0>(wide->value);
    ASSERT_GT(views.size(), state.cameras.size());
    for (const auto& view : views)
        EXPECT_FALSE(view->has_rolling_shutter());
}

TEST(SlamColmapExport, TextExportUndistortsImagesAndMasksWithoutChangingOriginals) {
    namespace fs = std::filesystem;
    using namespace lfs;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA device unavailable";

    const test::licht::TemporaryDirectory temporary("lfs-slam-rectified-export");
    const auto& root = temporary.path;
    const auto original = root / "frame.png";
    const auto second = root / "frame2.png";
    const auto mask = root / "mask.png";
    const auto proxy_mask = root / "proxy.png";
    constexpr int width = 80;
    constexpr int height = 60;
    const std::vector<uint8_t> rgb(width * height * 3, 80);
    std::vector<uint8_t> alpha(width * height, 255);
    std::fill_n(alpha.begin(), width * 10, 0);
    ASSERT_TRUE(core::save_png(original, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(second, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(mask, alpha.data(), width, height, 1, 8, 1));

    std::vector<uint8_t> proxy_alpha((width / 2) * (height / 2), 255);
    std::fill_n(proxy_alpha.begin(), (width / 2) * 5, 0);
    ASSERT_TRUE(core::save_png(proxy_mask, proxy_alpha.data(), width / 2, height / 2, 1, 8, 1));

    slam::Snapshot state;
    state.image_width = width;
    state.image_height = height;
    state.fx = 72.0;
    state.fy = 75.0;
    state.cx = 43.2;
    state.cy = 27.6;
    state.radial_distortion = {0.06, -0.08, 0.0, 0.0};
    state.tangential_distortion = {0.004, -0.003};
    slam::CameraSample camera;
    camera.id = 1;
    camera.source_image_path = original;
    camera.source_mask_path = mask;
    camera.image_width = width;
    camera.image_height = height;
    camera.rotation = glm::dmat3(1.0);
    auto second_camera = camera;
    second_camera.id = 2;
    second_camera.source_image_path = second;
    second_camera.source_mask_path = proxy_mask;
    second_camera.center = glm::dvec3(0.1, 0.0, 0.0);
    state.cameras = {camera, second_camera};

    const auto out = root / "out";
    ASSERT_NO_THROW(slam::exportColmapDataset(state, out, 100, {}, nullptr, {.binary = false, .undistort = true}));
    const auto sparse = out / "sparse" / "0";
    EXPECT_FALSE(fs::exists(sparse / "cameras.bin"));
    EXPECT_TRUE(fs::is_regular_file(sparse / "images.txt"));
    EXPECT_TRUE(fs::is_regular_file(sparse / "points3D.txt"));
    const auto binary = root / "binary";
    ASSERT_NO_THROW(slam::exportColmapDataset(state, binary, 100, {}, nullptr, {.undistort = true}));
    auto text_cameras = io::read_colmap_cameras_only(sparse);
    auto binary_cameras = io::read_colmap_cameras_only(binary / "sparse" / "0");
    ASSERT_TRUE(text_cameras);
    ASSERT_TRUE(binary_cameras);
    const auto& text_views = std::get<0>(*text_cameras);
    const auto& binary_views = std::get<0>(*binary_cameras);
    ASSERT_EQ(text_views.size(), 2u);
    ASSERT_EQ(text_views.size(), binary_views.size());
    for (size_t i = 0; i < text_views.size(); ++i) {
        const auto& text = *text_views[i];
        const auto& bin = *binary_views[i];
        EXPECT_EQ(text.camera_model_type(), core::CameraModelType::PINHOLE);
        EXPECT_EQ(text.camera_width(), bin.camera_width());
        EXPECT_EQ(text.camera_height(), bin.camera_height());
        EXPECT_FLOAT_EQ(text.focal_x(), bin.focal_x());
        EXPECT_FLOAT_EQ(text.focal_y(), bin.focal_y());
        EXPECT_FLOAT_EQ(text.center_x(), bin.center_x());
        EXPECT_FLOAT_EQ(text.center_y(), bin.center_y());
        EXPECT_EQ(text.world_view_transform().cpu().to_vector(), bin.world_view_transform().cpu().to_vector());
    }

    const auto rectified = out / "images" / "frame.png";
    const auto rectified_mask = out / "masks" / "frame.png";
    const auto [image_w, image_h, image_channels] = core::get_image_info(rectified);
    const auto [mask_w, mask_h, mask_channels] = core::get_image_info(rectified_mask);
    EXPECT_EQ(image_w, text_views.front()->camera_width());
    EXPECT_EQ(image_h, text_views.front()->camera_height());
    EXPECT_EQ(image_channels, 3);
    EXPECT_EQ(mask_w, image_w);
    EXPECT_EQ(mask_h, image_h);
    EXPECT_EQ(mask_channels, 1);
    EXPECT_FALSE(fs::equivalent(original, rectified));
    EXPECT_FALSE(fs::equivalent(mask, rectified_mask));
    const auto rectified_proxy = out / "masks" / "frame2.png";
    EXPECT_EQ(core::get_image_info(rectified_proxy), core::get_image_info(rectified_mask));
    {
        std::ifstream native_out(rectified_mask, std::ios::binary);
        std::ifstream proxy_out(rectified_proxy, std::ios::binary);
        ASSERT_TRUE(native_out && proxy_out);
        EXPECT_TRUE(std::equal(std::istreambuf_iterator<char>(native_out), std::istreambuf_iterator<char>(),
                               std::istreambuf_iterator<char>(proxy_out), std::istreambuf_iterator<char>()));
    }
    EXPECT_FALSE(fs::equivalent(proxy_mask, rectified_proxy));
    EXPECT_EQ(core::get_image_info(proxy_mask), std::make_tuple(width / 2, height / 2, 1));

    state.cameras.front().colmap_model_id = 7; // FOV
    state.cameras.front().colmap_width = width;
    state.cameras.front().colmap_height = height;
    state.cameras.front().colmap_params = {72.0, 75.0, 43.2, 27.6, 0.1};
    const auto rejected = root / "rejected";
    EXPECT_THROW(slam::exportColmapDataset(state, rejected, 100, {}, nullptr, {.undistort = true}), std::runtime_error);
    EXPECT_FALSE(fs::exists(rejected));
}

TEST(SlamColmapExport, DisplayRotationExportsUprightImagesPosesAndExactReprojection) {
    namespace fs = std::filesystem;
    using namespace lfs::slam;
    const auto root = fs::temp_directory_path() / "lfs_slam_colmap_display_rot_test";
    fs::remove_all(root);
    const auto src_dir = root / "src";
    fs::create_directories(src_dir);

    constexpr int kW = 80;
    constexpr int kH = 60;
    constexpr int kMarkerX = 17;
    constexpr int kMarkerY = 11;
    auto img_t = lfs::core::Tensor::zeros({size_t(kH), size_t(kW), size_t{3}},
                                          lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    uint8_t* px = img_t.ptr<uint8_t>();
    px[(kMarkerY * kW + kMarkerX) * 3 + 0] = 250;
    px[(kMarkerY * kW + kMarkerX) * 3 + 1] = 20;
    px[(kMarkerY * kW + kMarkerX) * 3 + 2] = 10;
    const auto img0_path = src_dir / "frame_000001.png";
    const auto img1_path = src_dir / "frame_000002.png";
    lfs::core::save_image_u8(img0_path, img_t);
    lfs::core::save_image_u8(img1_path, img_t);

    std::vector<uint8_t> mask_buf(size_t(kW) * size_t(kH), 255);
    mask_buf[kMarkerY * kW + kMarkerX] = 0;
    const auto mask0_path = src_dir / "mask_000001.png";
    ASSERT_TRUE(lfs::core::save_png(mask0_path, mask_buf.data(), kW, kH, 1, 8, 1));

    const auto project_opencv = [](const glm::dvec3& p_cam, double fx, double fy, double cx, double cy,
                                   double k1, double k2, double p1, double p2) {
        const double x = p_cam.x / p_cam.z;
        const double y = p_cam.y / p_cam.z;
        const double r2 = x * x + y * y;
        const double radial = 1.0 + k1 * r2 + k2 * r2 * r2;
        const double xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        const double yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        return glm::dvec2(fx * xd + cx, fy * yd + cy);
    };

    const double kFx = 72.0, kFy = 75.0, kCx = 43.2, kCy = 27.6;
    const double k1 = 0.06, k2 = -0.08, p1 = 0.004, p2 = -0.003;

    // Portrait camera rotated so sensor +X points along world +Y (down), sensor +Y points along world -X (left).
    glm::dmat3 R_portrait_90(0.0);
    R_portrait_90[0] = glm::dvec3(0.0, 1.0, 0.0);
    R_portrait_90[1] = glm::dvec3(-1.0, 0.0, 0.0);
    R_portrait_90[2] = glm::dvec3(0.0, 0.0, 1.0);

    const glm::dvec3 test_world_pt(0.35, -0.22, 3.4);

    for (const int display_rot : {90, 180, 270}) {
        const auto out_dir = root / std::format("out_{}", display_rot);
        Snapshot state;
        state.image_width = kW;
        state.image_height = kH;
        state.fx = kFx;
        state.fy = kFy;
        state.cx = kCx;
        state.cy = kCy;
        state.radial_distortion = {k1, k2, 0.0, 0.0};
        state.tangential_distortion = {p1, p2};
        state.display_rotation = display_rot;

        CameraSample c0;
        c0.id = 1;
        c0.image_path = img0_path;
        c0.source_image_path = img0_path;
        c0.source_mask_path = mask0_path;
        c0.image_width = kW;
        c0.image_height = kH;
        c0.center = glm::dvec3(0.1, -0.05, 0.2);
        c0.rotation = (display_rot == 90)
                          ? R_portrait_90
                          : glm::mat3_cast(glm::normalize(glm::dquat(0.92, 0.14, -0.25, 0.26)));

        CameraSample c1 = c0;
        c1.id = 2;
        c1.image_path = img1_path;
        c1.source_image_path = img1_path;
        c1.source_mask_path.clear();
        c1.center = glm::dvec3(0.5, 0.1, 0.3);

        state.cameras = {c0, c1};
        exportColmapDataset(state, out_dir, 100);

        const DisplayOrientation orient(display_rot);
        const glm::ivec2 expected_size = orient.size(kW, kH);

        // 1. Check exported PNG dimensions and exact marker pixel coordinate.
        auto [out_data, ow, oh, oc] = lfs::core::load_image(out_dir / "images" / "frame_000001.png");
        ASSERT_NE(out_data, nullptr);
        EXPECT_EQ(ow, expected_size.x);
        EXPECT_EQ(oh, expected_size.y);
        EXPECT_EQ(oc, 3);
        const glm::vec2 exp_marker = orient.point(float(kMarkerX), float(kMarkerY), kW, kH);
        const int ex = int(std::lround(exp_marker.x));
        const int ey = int(std::lround(exp_marker.y));
        const size_t moff = (size_t(ey) * size_t(ow) + size_t(ex)) * 3;
        EXPECT_EQ(out_data[moff + 0], 250);
        EXPECT_EQ(out_data[moff + 1], 20);
        EXPECT_EQ(out_data[moff + 2], 10);
        lfs::core::free_image(out_data);

        // 2. Check exported mask rotation matches image rotation.
        auto [mdata, mw, mh, mc] = lfs::core::load_image(out_dir / "masks" / "frame_000001.png");
        ASSERT_NE(mdata, nullptr);
        EXPECT_EQ(mw, expected_size.x);
        EXPECT_EQ(mh, expected_size.y);
        EXPECT_EQ(mdata[(size_t(ey) * size_t(mw) + size_t(ex)) * size_t(mc)], 0);
        lfs::core::free_image(mdata);

        // 3. Parse cameras.bin & images.bin and check exact OPENCV reprojection + upright pose.
        std::ifstream cams_in(out_dir / "sparse" / "0" / "cameras.bin", std::ios::binary);
        ASSERT_TRUE(cams_in.is_open());
        uint64_t num_cams = 0, cam_w = 0, cam_h = 0;
        uint32_t cam_id = 0;
        int32_t model_id = 0;
        double params[8]{};
        cams_in.read(reinterpret_cast<char*>(&num_cams), sizeof(num_cams));
        cams_in.read(reinterpret_cast<char*>(&cam_id), sizeof(cam_id));
        cams_in.read(reinterpret_cast<char*>(&model_id), sizeof(model_id));
        cams_in.read(reinterpret_cast<char*>(&cam_w), sizeof(cam_w));
        cams_in.read(reinterpret_cast<char*>(&cam_h), sizeof(cam_h));
        cams_in.read(reinterpret_cast<char*>(params), sizeof(params));
        EXPECT_EQ(num_cams, 1u);
        EXPECT_EQ(model_id, 4); // OPENCV
        EXPECT_EQ(int(cam_w), expected_size.x);
        EXPECT_EQ(int(cam_h), expected_size.y);

        std::ifstream imgs_in(out_dir / "sparse" / "0" / "images.bin", std::ios::binary);
        ASSERT_TRUE(imgs_in.is_open());
        uint64_t num_imgs = 0;
        uint32_t img_id = 0, img_cam_id = 0;
        double qvec[4]{}, tvec[3]{};
        imgs_in.read(reinterpret_cast<char*>(&num_imgs), sizeof(num_imgs));
        imgs_in.read(reinterpret_cast<char*>(&img_id), sizeof(img_id));
        imgs_in.read(reinterpret_cast<char*>(qvec), sizeof(qvec));
        imgs_in.read(reinterpret_cast<char*>(tvec), sizeof(tvec));
        imgs_in.read(reinterpret_cast<char*>(&img_cam_id), sizeof(img_cam_id));
        EXPECT_EQ(num_imgs, 2u);

        const glm::dquat q_w2c(qvec[0], qvec[1], qvec[2], qvec[3]);
        const glm::dmat3 R_w2c_out = glm::mat3_cast(q_w2c);
        const glm::dvec3 t_w2c_out(tvec[0], tvec[1], tvec[2]);
        const glm::dmat3 R_c2w_out = glm::transpose(R_w2c_out);

        if (display_rot == 90) {
            // Upright camera must have camera +Y pointing along world +Y (down).
            const glm::dvec3 cam_down_world = R_c2w_out * glm::dvec3(0.0, 1.0, 0.0);
            EXPECT_NEAR(cam_down_world.x, 0.0, 1e-9);
            EXPECT_NEAR(cam_down_world.y, 1.0, 1e-9);
            EXPECT_NEAR(cam_down_world.z, 0.0, 1e-9);
        }

        // Project test_world_pt in sensor camera (COLMAP corner coordinates) and rotate pixel CW.
        const glm::dvec3 p_sens = glm::transpose(c0.rotation) * (test_world_pt - c0.center);
        const glm::dvec2 uv_sens_colmap =
            project_opencv(p_sens, kFx, kFy, kCx + 0.5, kCy + 0.5, k1, k2, p1, p2);
        glm::dvec2 uv_expected = uv_sens_colmap;
        double cur_w = double(kW), cur_h = double(kH);
        for (int t = 0; t < display_rot / 90; ++t) {
            uv_expected = glm::dvec2(cur_h - uv_expected.y, uv_expected.x);
            std::swap(cur_w, cur_h);
        }

        // Project test_world_pt in exported display COLMAP camera.
        const glm::dvec3 p_disp = R_w2c_out * test_world_pt + t_w2c_out;
        const glm::dvec2 uv_exported = project_opencv(
            p_disp, params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7]);
        EXPECT_NEAR(uv_exported.x, uv_expected.x, 1e-9) << "display_rot=" << display_rot;
        EXPECT_NEAR(uv_exported.y, uv_expected.y, 1e-9) << "display_rot=" << display_rot;
    }

    fs::remove_all(root);
}

TEST(SlamCapturePath, DiscoversFlatAndSubdirAndWrapperMultiVideoFolders) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_slam_multi_video_discover_test";
    fs::remove_all(root);

    // 1. Flat folder of 5 videos: natural sort order (1, 2, 3, 4, 10) & resolve returns folder.
    const auto flat = root / "flat";
    fs::create_directories(flat);
    for (const char* name : {"clip_10.mp4", "clip_2.mp4", "clip_1.mp4", "clip_3.mp4", "clip_4.mp4", ".hidden.mp4"})
        std::ofstream(flat / name, std::ios::binary) << "ftypmp42";
    const auto flat_found = lfs::core::discover_slam_video_files(flat);
    ASSERT_EQ(flat_found.size(), 5u);
    EXPECT_EQ(flat_found[0].filename(), "clip_1.mp4");
    EXPECT_EQ(flat_found[1].filename(), "clip_2.mp4");
    EXPECT_EQ(flat_found[2].filename(), "clip_3.mp4");
    EXPECT_EQ(flat_found[3].filename(), "clip_4.mp4");
    EXPECT_EQ(flat_found[4].filename(), "clip_10.mp4");
    const auto flat_resolved = lfs::core::resolve_slam_capture_path(flat);
    ASSERT_TRUE(flat_resolved.has_value());
    EXPECT_EQ(*flat_resolved, flat);

    // 2. Immediate camera/clip subdirectories (video_0..4/*.MP4) + ignored auxiliary output dir.
    const auto sub = root / "cave_videos";
    for (int i = 0; i < 5; ++i) {
        const auto d = sub / std::format("video_{}", i);
        fs::create_directories(d);
        std::ofstream(d / std::format("DJI_{:04d}.MP4", i + 1), std::ios::binary) << "ftypmp42";
    }
    fs::create_directories(sub / "output");
    std::ofstream(sub / "output" / "preview.mp4", std::ios::binary) << "ftypmp42";
    const auto sub_found = lfs::core::discover_slam_video_files(sub);
    ASSERT_EQ(sub_found.size(), 5u);
    for (int i = 0; i < 5; ++i)
        EXPECT_EQ(sub_found[i].filename(), std::format("DJI_{:04d}.MP4", i + 1));
    const auto sub_resolved = lfs::core::resolve_slam_capture_path(sub);
    ASSERT_TRUE(sub_resolved.has_value());
    EXPECT_EQ(*sub_resolved, sub);

    // 3. Wrapper folder (wrapper/videos/video_0..4/*.MP4) with sibling images/ and splat_out/flythrough.mp4.
    const auto wrapper = root / "cave_wrapper";
    for (int i = 0; i < 5; ++i) {
        const auto d = wrapper / "videos" / std::format("video_{}", i);
        fs::create_directories(d);
        std::ofstream(d / std::format("DJI_{:04d}.MP4", i + 1), std::ios::binary) << "ftypmp42";
    }
    fs::create_directories(wrapper / "splat_out");
    std::ofstream(wrapper / "splat_out" / "flythrough.mp4", std::ios::binary) << "ftypmp42";
    fs::create_directories(wrapper / "images");
    std::ofstream(wrapper / "images" / "0001.jpg", std::ios::binary) << "\xFF\xD8";
    std::ofstream(wrapper / "images" / "0002.jpg", std::ios::binary) << "\xFF\xD8";
    const auto wrap_found = lfs::core::discover_slam_video_files(wrapper);
    ASSERT_EQ(wrap_found.size(), 5u);
    const auto wrap_resolved = lfs::core::resolve_slam_capture_path(wrapper);
    ASSERT_TRUE(wrap_resolved.has_value());
    EXPECT_EQ(*wrap_resolved, wrapper);

    // 4. Rig .insv files take priority over .mp4 proxy files in the same folder.
    const auto rig = root / "rig_mixed";
    fs::create_directories(rig);
    std::ofstream(rig / "VID_2.insv", std::ios::binary) << "ftypmp42";
    std::ofstream(rig / "VID_1.insv", std::ios::binary) << "ftypmp42";
    std::ofstream(rig / "proxy_1.mp4", std::ios::binary) << "ftypmp42";
    const auto rig_found = lfs::core::discover_slam_video_files(rig);
    ASSERT_EQ(rig_found.size(), 2u);
    EXPECT_EQ(rig_found[0].filename(), "VID_1.insv");
    EXPECT_EQ(rig_found[1].filename(), "VID_2.insv");

    // 5. Training datasets (COLMAP / transforms) and MCAP folders are never claimed.
    const auto colmap = root / "colmap_with_videos";
    fs::create_directories(colmap / "sparse" / "0");
    std::ofstream(colmap / "sparse" / "0" / "cameras.bin", std::ios::binary) << "x";
    std::ofstream(colmap / "a.mp4", std::ios::binary) << "x";
    std::ofstream(colmap / "b.mp4", std::ios::binary) << "x";
    EXPECT_TRUE(lfs::core::discover_slam_video_files(colmap).empty());
    EXPECT_FALSE(lfs::core::resolve_slam_capture_path(colmap).has_value());

    const auto mcap = root / "mcap_with_videos";
    fs::create_directories(mcap / "data");
    std::ofstream(mcap / "data" / "scan.mcap", std::ios::binary) << "x";
    std::ofstream(mcap / "a.mp4", std::ios::binary) << "x";
    EXPECT_TRUE(lfs::core::discover_slam_video_files(mcap).empty());

    // 6. Dual image-sequence directory with a stray video in a subfolder is NOT hijacked as a video capture.
    const auto img_seq = root / "dual_img_seq";
    fs::create_directories(img_seq / "left");
    fs::create_directories(img_seq / "right");
    fs::create_directories(img_seq / "misc");
    std::ofstream(img_seq / "left" / "0001.jpg", std::ios::binary) << "\xFF\xD8";
    std::ofstream(img_seq / "left" / "0002.jpg", std::ios::binary) << "\xFF\xD8";
    std::ofstream(img_seq / "right" / "0001.jpg", std::ios::binary) << "\xFF\xD8";
    std::ofstream(img_seq / "right" / "0002.jpg", std::ios::binary) << "\xFF\xD8";
    std::ofstream(img_seq / "misc" / "preview.mp4", std::ios::binary) << "ftypmp42";
    EXPECT_TRUE(lfs::core::discover_slam_video_files(img_seq).empty());
    const auto seq_resolved = lfs::core::resolve_slam_capture_path(img_seq);
    ASSERT_TRUE(seq_resolved.has_value());
    EXPECT_EQ(*seq_resolved, img_seq);

    fs::remove_all(root);
}

TEST(SlamCapturePath, PlainVideoOnlyBundleClassification) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_slam_plain_video_bundle_test";
    std::error_code ec;
    fs::remove_all(root, ec);

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } cleanup{root};

    // 1. Folder with a single plain video -> plain-video-only bundle.
    const auto single_dir = root / "single";
    fs::create_directories(single_dir);
    std::ofstream(single_dir / "clip_1.mp4", std::ios::binary) << "ftypmp42";
    const auto single_bundle = lfs::core::classify_slam_capture_drop({single_dir});
    EXPECT_TRUE(single_bundle.is_plain_video_only());
    ASSERT_EQ(single_bundle.videos.size(), 1u);

    // 2. Folder with multiple plain videos -> plain-video-only bundle in natural order.
    const auto multi_dir = root / "multi";
    fs::create_directories(multi_dir);
    std::ofstream(multi_dir / "clip_10.MOV", std::ios::binary) << "ftypqt  ";
    std::ofstream(multi_dir / "clip_2.mp4", std::ios::binary) << "ftypmp42";
    const auto multi_bundle = lfs::core::classify_slam_capture_drop({multi_dir});
    EXPECT_TRUE(multi_bundle.is_plain_video_only());
    ASSERT_EQ(multi_bundle.videos.size(), 2u);
    EXPECT_EQ(multi_bundle.videos[0].filename(), "clip_2.mp4");
    EXPECT_EQ(multi_bundle.videos[1].filename(), "clip_10.MOV");

    // 3. Rig videos (.insv/.osv) are never plain-video-only.
    const auto rig_dir = root / "rig";
    fs::create_directories(rig_dir);
    std::ofstream(rig_dir / "VID_1.insv", std::ios::binary) << "ftypmp42";
    EXPECT_FALSE(lfs::core::classify_slam_capture_drop({rig_dir}).is_plain_video_only());

    // 4. Plain videos + auxiliary calibration JSON or masks/ are not plain-video-only.
    const auto cal_dir = root / "with_cal";
    fs::create_directories(cal_dir);
    std::ofstream(cal_dir / "clip.mp4", std::ios::binary) << "ftypmp42";
    std::ofstream(cal_dir / "calibration.json") << R"({"projection_model":"OPENCV","width":1920,"height":1080,"fx":1000})";
    EXPECT_FALSE(lfs::core::classify_slam_capture_drop({cal_dir}).is_plain_video_only());

    const auto mask_dir = root / "with_masks";
    fs::create_directories(mask_dir / "masks");
    std::ofstream(mask_dir / "clip.mp4", std::ios::binary) << "ftypmp42";
    std::ofstream(mask_dir / "masks" / "mask_0001.png", std::ios::binary) << "\x89PNG";
    EXPECT_FALSE(lfs::core::classify_slam_capture_drop({mask_dir}).is_plain_video_only());

    // 5. Mixed drop with unhandled non-SLAM item is not plain-video-only.
    const auto splat = root / "scene.ply";
    std::ofstream(splat) << "ply\n";
    EXPECT_FALSE(lfs::core::classify_slam_capture_drop({multi_dir, splat}).is_plain_video_only());
}

TEST(SlamColmapExport, MultiVideoPerSampleSourcesAndDistinctCameras) {
    namespace fs = std::filesystem;
    using namespace lfs::slam;
    const auto root = fs::temp_directory_path() / "lfs_slam_colmap_multi_video_test";
    fs::remove_all(root);
    const auto src_dir = root / "src";
    const auto out_dir = root / "out";
    fs::create_directories(src_dir);

    auto img0 = lfs::core::Tensor::zeros({60, 80, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    img0.ptr<uint8_t>()[0] = 200;
    auto img1 = lfs::core::Tensor::zeros({60, 100, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    img1.ptr<uint8_t>()[1] = 220;
    fs::create_directories(src_dir / "c0");
    fs::create_directories(src_dir / "c1");
    // Deliberately use identical basenames across clips to verify clipXX_ disambiguation.
    const auto img0_path = src_dir / "c0" / "frame_000001.png";
    const auto img1_path = src_dir / "c1" / "frame_000001.png";
    lfs::core::save_image_u8(img0_path, img0);
    lfs::core::save_image_u8(img1_path, img1);

    Snapshot state;
    state.video_count = 2;
    state.source_video_paths = {src_dir / "clip0.mp4", src_dir / "clip1.mp4"};
    state.image_width = 80;
    state.image_height = 60;
    state.fx = 70.0;
    state.fy = 70.0;
    state.cx = 40.0;
    state.cy = 30.0;
    state.display_rotation = 0;

    CameraSample c0;
    c0.id = 1;
    c0.source_video_index = 0;
    c0.source_video_path = src_dir / "clip0.mp4";
    c0.source_display_rotation = 0;
    c0.image_width = 80;
    c0.image_height = 60;
    c0.image_path = img0_path;
    c0.source_image_path = img0_path;
    c0.colmap_width = 80;
    c0.colmap_height = 60;
    c0.colmap_model_id = 4; // OPENCV
    c0.colmap_params = {70.0, 72.0, 41.0, 29.0, 0.02, -0.01, 0.001, -0.002};
    c0.center = glm::dvec3(0.0, 0.0, 0.0);
    c0.rotation = glm::dmat3(1.0);

    CameraSample c1;
    c1.id = 2;
    c1.source_video_index = 1;
    c1.source_video_path = src_dir / "clip1.mp4";
    c1.source_display_rotation = 90; // 100x60 sensor rotated 90 CW -> 60x100 upright!
    c1.image_width = 100;
    c1.image_height = 60;
    c1.image_path = img1_path;
    c1.source_image_path = img1_path;
    c1.colmap_width = 100;
    c1.colmap_height = 60;
    c1.colmap_model_id = 5; // OPENCV_FISHEYE
    c1.colmap_params = {58.0, 60.0, 51.0, 28.0, -0.04, 0.015, -0.002, 0.0005};
    c1.center = glm::dvec3(0.6, -0.1, 0.2);
    c1.rotation = glm::mat3_cast(glm::normalize(glm::dquat(0.95, 0.08, -0.18, 0.22)));

    // Clip 2: single-focal SIMPLE_RADIAL (model_id=2, [f, cx, cy, k]) rotated 90 CW must preserve f and k!
    CameraSample c2 = c1;
    c2.id = 3;
    c2.source_video_index = 2;
    c2.source_video_path = src_dir / "clip2.mp4";
    c2.colmap_model_id = 2; // SIMPLE_RADIAL: [f, cx, cy, k]
    c2.colmap_params = {64.0, 51.0, 28.0, -0.025};
    c2.center = glm::dvec3(1.1, 0.05, -0.15);

    state.video_count = 3;
    state.source_video_paths = {src_dir / "clip0.mp4", src_dir / "clip1.mp4", src_dir / "clip2.mp4"};
    state.cameras = {c0, c1, c2};
    exportColmapDataset(state, out_dir, 100);

    ASSERT_TRUE(fs::is_regular_file(out_dir / "images" / "clip00_frame_000001.png"));
    ASSERT_TRUE(fs::is_regular_file(out_dir / "images" / "clip01_frame_000001.png"));
    ASSERT_TRUE(fs::is_regular_file(out_dir / "images" / "clip02_frame_000001.png"));

    auto [d0, w0, h0, ch0] = lfs::core::load_image(out_dir / "images" / "clip00_frame_000001.png");
    ASSERT_NE(d0, nullptr);
    EXPECT_EQ(w0, 80);
    EXPECT_EQ(h0, 60);
    lfs::core::free_image(d0);

    auto [d1, w1, h1, ch1] = lfs::core::load_image(out_dir / "images" / "clip01_frame_000001.png");
    ASSERT_NE(d1, nullptr);
    EXPECT_EQ(w1, 60); // rotated 90 CW from 100x60
    EXPECT_EQ(h1, 100);
    lfs::core::free_image(d1);

    auto read_pod = []<typename T>(std::istream& in) {
        T v{};
        in.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    };

    std::ifstream cams_in(out_dir / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ASSERT_TRUE(cams_in.is_open());
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 3u);
    // Camera 1: OPENCV 80x60
    EXPECT_EQ(read_pod.operator()<uint32_t>(cams_in), 1u);
    EXPECT_EQ(read_pod.operator()<int32_t>(cams_in), 4);
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 80u);
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 60u);
    double p0[8]{};
    cams_in.read(reinterpret_cast<char*>(p0), sizeof(p0));
    EXPECT_NEAR(p0[0], 70.0, 1e-9);
    // Camera 2: OPENCV_FISHEYE 60x100 (rotated 90 CW -> fx/fy swapped, cx'=H-cy, cy'=cx)
    EXPECT_EQ(read_pod.operator()<uint32_t>(cams_in), 2u);
    EXPECT_EQ(read_pod.operator()<int32_t>(cams_in), 5);
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 60u);
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 100u);
    double p1[8]{};
    cams_in.read(reinterpret_cast<char*>(p1), sizeof(p1));
    EXPECT_NEAR(p1[0], 60.0, 1e-9);
    EXPECT_NEAR(p1[1], 58.0, 1e-9);
    EXPECT_NEAR(p1[2], 60.0 - 28.0, 1e-9);
    EXPECT_NEAR(p1[3], 51.0, 1e-9);
    // Camera 3: SIMPLE_RADIAL 60x100 (rotated 90 CW -> f untouched, cx'=H-cy, cy'=cx, k untouched)
    EXPECT_EQ(read_pod.operator()<uint32_t>(cams_in), 3u);
    EXPECT_EQ(read_pod.operator()<int32_t>(cams_in), 2);
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 60u);
    EXPECT_EQ(read_pod.operator()<uint64_t>(cams_in), 100u);
    double p2[4]{};
    cams_in.read(reinterpret_cast<char*>(p2), sizeof(p2));
    EXPECT_NEAR(p2[0], 64.0, 1e-9);
    EXPECT_NEAR(p2[1], 60.0 - 28.0, 1e-9);
    EXPECT_NEAR(p2[2], 51.0, 1e-9);
    EXPECT_NEAR(p2[3], -0.025, 1e-9);
    EXPECT_EQ(cams_in.peek(), std::char_traits<char>::eof());

    std::ifstream imgs_in(out_dir / "sparse" / "0" / "images.bin", std::ios::binary);
    ASSERT_TRUE(imgs_in.is_open());
    EXPECT_EQ(read_pod.operator()<uint64_t>(imgs_in), 3u);
    std::vector<std::pair<uint32_t, std::string>> exported_images;
    for (int i = 0; i < 3; ++i) {
        (void)read_pod.operator()<uint32_t>(imgs_in); // image_id
        double q[4]{}, t[3]{};
        imgs_in.read(reinterpret_cast<char*>(q), sizeof(q));
        imgs_in.read(reinterpret_cast<char*>(t), sizeof(t));
        const uint32_t cam_id = read_pod.operator()<uint32_t>(imgs_in);
        std::string name;
        char ch = 0;
        while (imgs_in.get(ch) && ch != '\0')
            name.push_back(ch);
        const uint64_t n2d = read_pod.operator()<uint64_t>(imgs_in);
        imgs_in.seekg(static_cast<std::streamoff>(n2d * (2 * sizeof(double) + sizeof(uint64_t))), std::ios::cur);
        exported_images.emplace_back(cam_id, name);
    }
    EXPECT_EQ(exported_images[0], std::make_pair(1u, std::string("clip00_frame_000001.png")));
    EXPECT_EQ(exported_images[1], std::make_pair(2u, std::string("clip01_frame_000001.png")));
    EXPECT_EQ(exported_images[2], std::make_pair(3u, std::string("clip02_frame_000001.png")));

    imgs_in.close();
    cams_in.close();
    fs::remove_all(root);
}

TEST(SlamColmapExport, SparseBackgroundSupplementFiltersSkyInteriorAndEmitsRotatedNormals) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_sparse_bg_supplement";
    fs::remove_all(root);
    fs::create_directories(root / "src");
    const auto img0 = root / "src" / "f0.png";
    const auto img1 = root / "src" / "f1.png";
    {
        auto rgb = lfs::core::Tensor::full({32, 32, 3}, 100.f, lfs::core::Device::CPU, lfs::core::DataType::Float32)
                       .to(lfs::core::DataType::UInt8);
        lfs::core::save_image(img0, rgb);
        lfs::core::save_image(img1, rgb);
    }

    lfs::slam::Snapshot state;
    state.image_width = 32;
    state.image_height = 32;
    state.fx = 25.0;
    state.fy = 25.0;
    state.cx = 16.0;
    state.cy = 16.0;
    state.gravity_leveling = true;
    state.gravity_alignment.available = true;
    // 90 deg rotation around Z so normal rotation by R_align is non-trivial.
    state.gravity_alignment.rotation = glm::dmat3(0.0, 1.0, 0.0,
                                                  -1.0, 0.0, 0.0,
                                                  0.0, 0.0, 1.0);
    // Cameras span 2.0 along X in world space -> cam_span = 2.0, min_interior_dist = 1.1.
    for (int i = 0; i < 2; ++i) {
        lfs::slam::CameraSample c;
        c.id = uint32_t(i + 1);
        c.image_path = i == 0 ? img0 : img1;
        c.image_width = 32;
        c.image_height = 32;
        c.center = glm::dvec3(i == 0 ? -1.0 : 1.0, 0.0, 0.0);
        state.cameras.push_back(c);
    }

    // Dense foreground cluster near (0, 0, 2.0) (>= 1000 points so COLMAP export selects dense depth cloud).
    constexpr size_t kDense = 1024;
    std::vector<float> d_pts, d_nrm, d_col;
    d_pts.reserve(kDense * 3);
    d_nrm.reserve(kDense * 3);
    d_col.reserve(kDense * 3);
    for (size_t i = 0; i < kDense; ++i) {
        d_pts.insert(d_pts.end(), {float(i % 32) * 0.01f, float(i / 32) * 0.01f, 2.0f});
        d_nrm.insert(d_nrm.end(), {0.0f, 0.0f, -1.0f});
        d_col.insert(d_col.end(), {0.3f, 0.5f, 0.2f});
    }
    state.depth_points = lfs::core::Tensor::from_vector(d_pts, {kDense, 3}, lfs::core::Device::CPU);
    state.depth_normals = lfs::core::Tensor::from_vector(d_nrm, {kDense, 3}, lfs::core::Device::CPU);
    state.depth_colors = lfs::core::Tensor::from_vector(d_col, {kDense, 3}, lfs::core::Device::CPU);

    // Sparse landmarks (positions in raw world space before R_align):
    // Remember R_align maps (x, y, z) -> (-y, x, z) (col-major glm::dmat3), so in output coords:
    //   out_y = raw_x. Therefore negative out_y (high elevation up) corresponds to negative raw_x!
    std::vector<float> s_pts, s_nrm, s_col, s_par;
    std::vector<int32_t> s_trk;
    auto push_sparse = [&](float x, float y, float z, float nx, float ny, float nz,
                           float r, float g, float b, int32_t trk, float par) {
        s_pts.insert(s_pts.end(), {x, y, z});
        s_nrm.insert(s_nrm.end(), {nx, ny, nz});
        s_col.insert(s_col.end(), {r, g, b});
        s_trk.push_back(trk);
        s_par.push_back(par);
    };
    // 1) Good clustered far background tree (4 points in one cluster cell, track >= 4, parallax >= 1.5, green):
    for (int i = 0; i < 4; ++i)
        push_sparse(0.0f, 0.0f, 4.0f + float(i) * 0.02f, 1.0f, 0.0f, 0.0f, 0.20f, 0.45f, 0.15f, 6, 4.0f);
    // 2) Low-track cluster (track = 2 < 4) -> must be rejected:
    for (int i = 0; i < 4; ++i)
        push_sparse(0.0f, 2.5f, 4.0f + float(i) * 0.02f, 0.0f, 0.0f, -1.0f, 0.25f, 0.45f, 0.20f, 2, 4.0f);
    // 3) Low-parallax cluster (parallax = 0.5 < 1.5) -> must be rejected:
    for (int i = 0; i < 4; ++i)
        push_sparse(0.0f, -2.5f, 4.0f + float(i) * 0.02f, 0.0f, 0.0f, -1.0f, 0.25f, 0.45f, 0.20f, 8, 0.5f);
    // 4) Interior cluster inside 0.55 * cam_span (dist = 0.3 < 1.1) -> must be rejected:
    for (int i = 0; i < 4; ++i)
        push_sparse(0.0f, 0.0f, 0.3f + float(i) * 0.01f, 0.0f, 0.0f, -1.0f, 0.35f, 0.35f, 0.35f, 8, 5.0f);
    // 5) High-elevation bright overcast sky cluster (out_y = raw_x = -3.0 -> sin_elev = 0.75 > 0.22) -> must be rejected:
    for (int i = 0; i < 4; ++i)
        push_sparse(-3.0f, 0.0f, 2.5f + float(i) * 0.02f, 0.0f, 0.0f, -1.0f, 0.90f, 0.92f, 0.94f, 12, 6.0f);

    const size_t sn = s_trk.size();
    state.points = lfs::core::Tensor::from_vector(s_pts, {sn, 3}, lfs::core::Device::CPU);
    state.point_normals = lfs::core::Tensor::from_vector(s_nrm, {sn, 3}, lfs::core::Device::CPU);
    state.colors = lfs::core::Tensor::from_vector(s_col, {sn, 3}, lfs::core::Device::CPU);
    state.point_track_lengths = lfs::core::Tensor::from_vector(s_trk, {sn}, lfs::core::Device::CPU);
    state.point_parallax_deg = lfs::core::Tensor::from_vector(s_par, {sn}, lfs::core::Device::CPU);

    const auto out_dir = root / "out";
    lfs::slam::exportColmapDataset(state, out_dir, 10000);

    // Read exported PLY and verify ONLY the kDense dense points + 4 good far green points were exported,
    // and that every point has a valid non-zero unit normal rotated by R_align.
    std::ifstream ply(out_dir / "sparse" / "0" / "points3D.ply", std::ios::binary);
    ASSERT_TRUE(ply.is_open());
    std::string line;
    size_t vertex_count = 0;
    size_t stride = 0;
    std::map<std::string, size_t> prop_offset;
    while (std::getline(ply, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.rfind("element vertex ", 0) == 0) {
            vertex_count = std::stoull(line.substr(15));
        } else if (line.rfind("property ", 0) == 0) {
            std::istringstream iss(line);
            std::string kw, type, name;
            iss >> kw >> type >> name;
            prop_offset[name] = stride;
            stride += (type == "uchar" || type == "uint8") ? 1u : (type == "double" ? 8u : 4u);
        } else if (line == "end_header") {
            break;
        }
    }
    ASSERT_TRUE(prop_offset.contains("nx") && prop_offset.contains("ny") && prop_offset.contains("nz"));
    ASSERT_TRUE(prop_offset.contains("red") && prop_offset.contains("green"));
    EXPECT_EQ(vertex_count, kDense + 4u);

    // Verify rotated normals of the 4 appended sparse points: R_align * (1, 0, 0) = (0, 1, 0).
    std::vector<uint8_t> raw(vertex_count * stride);
    ply.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    ASSERT_TRUE(ply.good());
    for (size_t i = kDense; i < vertex_count; ++i) {
        const uint8_t* vptr = raw.data() + i * stride;
        float nx = 0.f, ny = 0.f, nz = 0.f;
        std::memcpy(&nx, vptr + prop_offset["nx"], sizeof(float));
        std::memcpy(&ny, vptr + prop_offset["ny"], sizeof(float));
        std::memcpy(&nz, vptr + prop_offset["nz"], sizeof(float));
        const uint8_t r = vptr[prop_offset["red"]];
        const uint8_t g = vptr[prop_offset["green"]];
        EXPECT_NEAR(nx, 0.0f, 1e-4f);
        EXPECT_NEAR(ny, 1.0f, 1e-4f);
        EXPECT_NEAR(nz, 0.0f, 1e-4f);
        EXPECT_GT(g, r);
    }

    // LiDAR mode (state.visual_points valid) must skip the sparse supplement completely.
    state.visual_points = state.points;
    const auto out_lidar = root / "out_lidar";
    lfs::slam::exportColmapDataset(state, out_lidar, 10000);
    std::ifstream ply_l(out_lidar / "sparse" / "0" / "points3D.ply", std::ios::binary);
    size_t lidar_count = 0;
    while (std::getline(ply_l, line)) {
        if (line.rfind("element vertex ", 0) == 0)
            lidar_count = std::stoull(line.substr(15));
        if (line == "end_header")
            break;
    }
    EXPECT_EQ(lidar_count, kDense);

    // Large world-coordinate offset (e.g. georeferenced coordinates where raw x / occ_cell >> 2^20):
    // centroid-relative voxel hashing must preserve the exact same 4 far sparse points.
    state.visual_points = {};
    constexpr double kOffsetX = 500000.0;
    for (auto& c : state.cameras)
        c.center.x += kOffsetX;
    for (size_t i = 0; i < kDense; ++i)
        d_pts[3 * i + 0] += float(kOffsetX);
    for (size_t i = 0; i < sn; ++i)
        s_pts[3 * i + 0] += float(kOffsetX);
    state.depth_points = lfs::core::Tensor::from_vector(d_pts, {kDense, 3}, lfs::core::Device::CPU);
    state.points = lfs::core::Tensor::from_vector(s_pts, {sn, 3}, lfs::core::Device::CPU);
    const auto out_shifted = root / "out_shifted";
    lfs::slam::exportColmapDataset(state, out_shifted, 10000);
    std::ifstream ply_s(out_shifted / "sparse" / "0" / "points3D.ply", std::ios::binary);
    size_t shifted_count = 0;
    while (std::getline(ply_s, line)) {
        if (line.rfind("element vertex ", 0) == 0)
            shifted_count = std::stoull(line.substr(15));
        if (line == "end_header")
            break;
    }
    EXPECT_EQ(shifted_count, kDense + 4u);

    ply_s.close();
    ply_l.close();
    ply.close();
    fs::remove_all(root);
}

namespace {
    constexpr size_t kSparseSupplementDensePoints = 1000;

    struct SparseSupplementLandmark {
        std::array<float, 3> p, c;
        int32_t trk = 8;
        float par = 5.0f;
    };

    std::vector<SparseSupplementLandmark> makePairs(std::initializer_list<SparseSupplementLandmark> items) {
        std::vector<SparseSupplementLandmark> out;
        for (const auto& lm : items) {
            out.push_back(lm);
            out.push_back({{lm.p[0], lm.p[1], lm.p[2] + 0.02f}, lm.c, lm.trk, lm.par});
        }
        return out;
    }

    lfs::slam::Snapshot makeSparseSupplementSnapshot(const std::filesystem::path& root, const bool gravity) {
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root / "images");
        const auto img = lfs::core::Tensor::full({48, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        lfs::slam::Snapshot state;
        state.image_width = 64;
        state.image_height = 48;
        state.fx = state.fy = 50.0;
        state.cx = 31.5;
        state.cy = 23.5;
        state.gravity_alignment.available = gravity;
        for (uint32_t i = 0; i < 3; ++i) {
            const auto path = root / "images" / std::format("frame_{}.jpg", i);
            lfs::core::save_image_u8(path, img, 90);
            state.cameras.push_back({.center = {static_cast<double>(i) - 1.0, 0.0, 0.0}, .id = i + 1, .is_slam_keyframe = true, .image_path = path, .source_image_path = path, .image_width = 64, .image_height = 48});
        }
        std::vector<float> pts, cols, nrms;
        for (size_t i = 0; i < kSparseSupplementDensePoints; ++i) {
            pts.insert(pts.end(), {0.02f * static_cast<float>(i % 20) - 0.2f, 0.02f * static_cast<float>((i / 20) % 20) - 0.2f, 2.0f + 0.02f * static_cast<float>(i / 400)});
            cols.insert(cols.end(), {0.3f, 0.4f, 0.2f});
            nrms.insert(nrms.end(), {0.0f, 0.0f, -1.0f});
        }
        state.depth_points = lfs::core::Tensor::from_vector(pts, {kSparseSupplementDensePoints, 3}, lfs::core::Device::CPU);
        state.depth_colors = lfs::core::Tensor::from_vector(cols, {kSparseSupplementDensePoints, 3}, lfs::core::Device::CPU);
        state.depth_normals = lfs::core::Tensor::from_vector(nrms, {kSparseSupplementDensePoints, 3}, lfs::core::Device::CPU);
        return state;
    }

    std::expected<lfs::core::PointCloud, std::string> exportSparseSupplement(
        lfs::slam::Snapshot& state, const std::vector<SparseSupplementLandmark>& lms,
        const std::filesystem::path& out, const size_t budget = 2000) {
        std::vector<float> pts, cols, par;
        std::vector<int32_t> trk;
        for (const auto& lm : lms) {
            pts.insert(pts.end(), lm.p.begin(), lm.p.end());
            cols.insert(cols.end(), lm.c.begin(), lm.c.end());
            trk.push_back(lm.trk);
            par.push_back(lm.par);
        }
        state.points = lfs::core::Tensor::from_vector(pts, {lms.size(), 3}, lfs::core::Device::CPU);
        state.colors = lfs::core::Tensor::from_vector(cols, {lms.size(), 3}, lfs::core::Device::CPU);
        state.point_track_lengths = lfs::core::Tensor::from_vector(trk, {lms.size()}, lfs::core::Device::CPU);
        state.point_parallax_deg = lfs::core::Tensor::from_vector(par, {lms.size()}, lfs::core::Device::CPU);
        lfs::slam::exportColmapDataset(state, out, budget);
        return lfs::io::load_ply_point_cloud(out / "sparse" / "0" / "points3D.ply");
    }
} // namespace

TEST(SlamColmapExport, SparseSupplementFiltersSkyCloudsByGravityColorAndStrength) {
    const auto root = std::filesystem::temp_directory_path() / "lfs_test_sparse_sky_filters";
    auto state = makeSparseSupplementSnapshot(root, true);
    constexpr std::array<float, 3> kGrey{0.60f, 0.58f, 0.56f};
    const auto cloud = exportSparseSupplement(state, makePairs({
                                                         {{0, -2, 5.5f}, kGrey, 3, 1.0f},                                // rejected weak cloud
                                                         {{2, -5, 9.0f}, kGrey, 3, 1.0f},                                // rejected high weak cloud
                                                         {{0, 2, 5.5f}, kGrey},                                          // kept below-horizon mountain
                                                         {{0, -4, 30.0f}, kGrey, 8, 5.0f},                               // kept strong elevated ridge
                                                         {{-2, -5, 9.0f}, lfs::slam::engine::Landmark{}.color, 3, 1.0f}, // kept unmeasured placeholder grey
                                                     }),
                                              root / "gravity");
    ASSERT_TRUE(cloud.has_value());
    ASSERT_EQ(cloud->means.shape()[0], kSparseSupplementDensePoints + 6u);
    int mountain = 0, ridge = 0, unmeasured = 0;
    for (size_t i = kSparseSupplementDensePoints; i < cloud->means.shape()[0]; ++i) {
        const float* p = cloud->means.ptr<float>() + 3 * i;
        mountain += (p[1] > 1.5f);
        ridge += (std::abs(p[1] + 4.0f) < 1e-4f && p[2] > 25.0f);
        unmeasured += (std::abs(p[1] + 5.0f) < 1e-4f && p[0] < -1.5f);
    }
    EXPECT_EQ((std::array{mountain, ridge, unmeasured}), (std::array{2, 2, 2}));

    // Without gravity leveling, the weak far grey cloud above the horizon is kept.
    state.gravity_alignment.available = false;
    const auto no_grav = exportSparseSupplement(state, makePairs({{{0, -2, 5.5f}, kGrey, 3, 1.0f}}), root / "no_gravity");
    ASSERT_TRUE(no_grav.has_value());
    ASSERT_EQ(no_grav->means.shape()[0], kSparseSupplementDensePoints + 2u);
    for (size_t i = kSparseSupplementDensePoints; i < no_grav->means.shape()[0]; ++i)
        EXPECT_LT(no_grav->means.ptr<float>()[3 * i + 1], 0.0f);
    std::filesystem::remove_all(root);
}

TEST(SlamColmapExport, SparseSupplementDiskAndInMemoryParityUnderMatchedAndBindingBudgets) {
    const auto root = std::filesystem::temp_directory_path() / "lfs_test_sparse_supplement_parity";
    auto state = makeSparseSupplementSnapshot(root, true);
    const auto expect_parity = [&](const std::string& tag, const std::vector<SparseSupplementLandmark>& lms,
                                   const size_t budget, const size_t total, const size_t sparse) {
        const auto disk = exportSparseSupplement(state, lms, root / (tag + "_d"), budget);
        ASSERT_TRUE(disk.has_value());
        const auto handoff = lfs::slam::buildLoadedSceneFromSnapshot(state, root / (tag + "_m"), {.target_max_points = budget});
        ASSERT_TRUE(std::holds_alternative<lfs::io::LoadedScene>(handoff.load_result.data));
        const auto& mem = std::get<lfs::io::LoadedScene>(handoff.load_result.data).point_cloud;
        ASSERT_NE(mem, nullptr);
        ASSERT_EQ((std::pair{disk->means.shape()[0], mem->means.shape()[0]}), (std::pair{total, total}));
        ASSERT_TRUE(disk->means.dtype() == lfs::core::DataType::Float32 && mem->means.dtype() == lfs::core::DataType::Float32);
        ASSERT_TRUE(disk->colors.dtype() == lfs::core::DataType::UInt8 && mem->colors.dtype() == lfs::core::DataType::UInt8);
        const float *dp = disk->means.ptr<float>(), *mp = mem->means.ptr<float>();
        const uint8_t *dc = disk->colors.ptr<uint8_t>(), *mc = mem->colors.ptr<uint8_t>();
        size_t ds = 0, ms = 0;
        for (size_t i = 0; i < total; ++i) {
            ds += dp[3 * i + 2] > 4.0f;
            ms += mp[3 * i + 2] > 4.0f;
            for (int c = 0; c < 3; ++c) {
                EXPECT_FLOAT_EQ(dp[3 * i + c], mp[3 * i + c]);
                EXPECT_EQ(dc[3 * i + c], mc[3 * i + c]);
            }
        }
        EXPECT_EQ((std::pair{ds, ms}), (std::pair{sparse, sparse}));
    };
    expect_parity("matched", makePairs({{{0, 0, 4.5f}, {0.20f, 0.70f, 0.20f}}, {{0, 2, 5.5f}, {0.60f, 0.58f, 0.56f}}, {{0, -2, 5.5f}, {0.60f, 0.58f, 0.56f}, 3, 1.0f}, {{2, 0, 4.5f}, {0.20f, 0.70f, 0.20f}, 2}}),
                  2000, kSparseSupplementDensePoints + 4u, 4u);

    std::vector<SparseSupplementLandmark> wall;
    for (int r = 0; r < 10; ++r)
        for (int c = 0; c < 70; ++c)
            wall.push_back({{-1.05f + 0.03f * static_cast<float>(c), 0.03f * static_cast<float>(r), 4.5f}, {0.20f, 0.70f, 0.20f}});
    expect_parity("binding", wall, 1100, 1100u, 550u);
    std::filesystem::remove_all(root);
}

TEST(SlamRigDepthSchedule, MonoAdmissionFillsEarlierUncoveredHoles) {
    using namespace lfs::slam;
    std::vector<RigDepthAdmissionCamera> cameras;
    for (uint32_t i = 0; i < 6; ++i) {
        RigDepthAdmissionCamera c;
        c.id = i + 1;
        c.timestamp = double(i) * 2.0; // 0, 2, 4, 6, 8, 10
        c.depth_rectified = false;
        c.has_anchors = true;
        c.has_image = true;
        c.periodic_depth_sample = true;
        c.gate_supply = true;
        cameras.push_back(c);
    }
    // Simulate tracker racing ahead so t=0 and t=10 are already admitted (last_admitted_time = 10.0).
    // Earlier uncovered keyframes at t=2, 4, 6, 8 must NOT be orphaned.
    const std::set<uint32_t> admitted = {1u, 6u};
    const auto pick = rigSelectDepthAdmission(cameras, admitted, {}, UINT32_MAX, UINT32_MAX,
                                              /*gap=*/0.4, /*last_admitted_time=*/10.0, {}, false);
    EXPECT_EQ(pick.kind, RigDepthAdmissionKind::TemporalSpacing);
    EXPECT_EQ(pick.id, 2u);
}

namespace {
    lfs::slam::rig::RigFrontendOptions makeSyntheticRigOptions() {
        lfs::slam::rig::RigFrontendOptions opts;
        opts.processing_width_per_camera = 640;
        opts.processing_height_per_camera = 640;
        for (unsigned lens = 0; lens < 2; ++lens) {
            auto& cam = opts.cameras[lens];
            cam.calibration.width = 640;
            cam.calibration.height = 640;
            cam.calibration.camera_matrix = Eigen::Matrix3d::Identity();
            cam.calibration.camera_matrix(0, 0) = 220.0;
            cam.calibration.camera_matrix(1, 1) = 220.0;
            cam.calibration.camera_matrix(0, 2) = 320.0;
            cam.calibration.camera_matrix(1, 2) = 320.0;
            cam.calibration.model = lfs::slam::rig::LensModel::ThetaPolynomial4;
            cam.calibration.theta_max = 1.65;
            cam.image.output_width = 640;
            cam.image.output_height = 640;
            cam.inverse_branch = lfs::slam::rig::InverseBranch::PlusRoot;
            cam.provenance = "synthetic_test";
            cam.R_sr = lens == 0 ? Eigen::Matrix3d::Identity()
                                 : Eigen::DiagonalMatrix<double, 3>(-1.0, 1.0, -1.0).toDenseMatrix();
            cam.t_sr = Eigen::Vector3d::Zero();
        }
        return opts;
    }

    lfs::slam::Calibration makeSyntheticMonoCalib() {
        lfs::slam::Calibration cal;
        cal.model = lfs::slam::Calibration::Model::Pinhole;
        cal.width = 640;
        cal.height = 480;
        cal.fx = 500.0;
        cal.fy = 500.0;
        cal.cx = 320.0;
        cal.cy = 240.0;
        return cal;
    }

    void populateSyntheticMap(lfs::slam::engine::SlamMap& map,
                              const size_t target_kfs,
                              const size_t landmarks_per_kf,
                              const size_t poses_per_kf,
                              const size_t prov_per_kf) {
        using namespace lfs::slam::engine;
        std::lock_guard lock(map.mutex);
        const size_t start_kf = map.keyframe_order.size();
        uint64_t next_frame_id = map.trajectory.empty() ? 0 : (map.trajectory.back().frame_id + 1);
        for (size_t k = start_kf; k < target_kfs; ++k) {
            auto kf = std::make_shared<Keyframe>();
            kf->frame_id = next_frame_id;
            kf->timestamp = double(next_frame_id) / 30.0;
            kf->pose_cw.R = Eigen::Matrix3d::Identity();
            kf->pose_cw.t = Eigen::Vector3d(-0.25 * double(k), 0.0, 0.0);
            const size_t obs_count = landmarks_per_kf + 20;
            kf->observations.resize(obs_count);
            kf->descriptors.assign(obs_count * lfs::slam::kRootSiftDim, 1);
            kf->landmark_ids.assign(obs_count, 0);
            for (size_t o = 0; o < obs_count; ++o) {
                kf->observations[o].pixel = Eigen::Vector2d(320.0 + double(o % 40) - 20.0,
                                                            240.0 + double((o / 40) % 20) - 10.0);
                kf->observations[o].bearing_sensor = Eigen::Vector3d(0.0, 0.0, 1.0);
                kf->observations[o].sensor = 0;
                kf->observations[o].physical_group = uint32_t(o);
            }
            auto added = map.addKeyframe(kf);
            const uint32_t kf_id = added->id;

            // Share 20 landmarks with previous keyframe so covisibility edges are dense & realistic.
            if (k > 0) {
                const uint32_t prev_id = map.keyframe_order[k - 1];
                if (const auto prev_kf = map.getKeyframe(prev_id)) {
                    size_t shared = 0;
                    for (size_t i = 0; i < prev_kf->landmark_ids.size() && shared < 20; ++i) {
                        const uint32_t lm_id = prev_kf->landmark_ids[i];
                        if (lm_id == 0)
                            continue;
                        map.addObservation(kf_id, uint32_t(shared), lm_id);
                        ++shared;
                    }
                    for (size_t p = 0; p < std::min(prov_per_kf, shared); ++p) {
                        map.recordProvenance(prev_id, uint32_t(p), kf_id, uint32_t(p),
                                             LinkOrigin::Sequential, 1.0f, 1.0f);
                    }
                }
            }
            for (size_t j = 0; j < landmarks_per_kf; ++j) {
                const uint32_t obs_idx = uint32_t(20 + j);
                auto lm = map.createLandmark(
                    Eigen::Vector3d(0.25 * double(k) + 0.01 * double(j % 20), 0.01 * double(j / 20), 4.0),
                    kf_id, {0.4f, 0.5f, 0.6f});
                map.addObservation(kf_id, obs_idx, lm->id);
            }
            map.updateCovisibility(kf_id);
            for (size_t f = 0; f < poses_per_kf; ++f) {
                SE3 pose = added->pose_cw;
                pose.t.x() -= 0.01 * double(f);
                map.recordTrackedPose(next_frame_id, double(next_frame_id) / 30.0, kf_id, pose, f == 0 && k == 0);
                ++next_frame_id;
            }
        }
        map.bumpGeometryVersion();
    }
} // namespace

TEST(SlamPublication, RigMapIncrementalExportsOnlyDeltasAndScalesFlat) {
    using namespace lfs::slam;
    std::stop_source stop_src;
    Options opts;
    opts.no_dense = true;
    opts.bulk_publish_interval = 0.0;
    RecordingMetadata meta;
    Tracker tracker(makeSyntheticRigOptions(), opts, stop_src.get_token(), meta);
    auto& map = tracker.map();

    // 1. Small map baseline (50 KFs, 4k landmarks, 1000 poses, 1k provenance).
    populateSyntheticMap(map, 50, 80, 20, 20);
    const auto initial = tracker.rigMap(/*bulk=*/true, /*include_depth_provenance=*/false, /*incremental=*/true);
    EXPECT_TRUE(initial.poses_complete);
    EXPECT_TRUE(initial.points_complete);
    EXPECT_TRUE(initial.graph_complete);
    EXPECT_TRUE(initial.covisibility_changed);
    EXPECT_EQ(initial.poses.size(), 1000u);
    EXPECT_EQ(initial.points.size(), 4000u);
    EXPECT_TRUE(initial.observation_links.empty());
    EXPECT_TRUE(initial.keyframe_depth_observations.empty());
    EXPECT_TRUE(initial.depth_covisibility_neighbour_pairs.empty());

    Snapshot covis_state;
    patchCovisibilityEdges(covis_state, initial.graph_changes, initial.removed_graph_pairs);

    // Measure live incremental tick on small map: 6 new trajectory frames, 1 dirty KF pose, 40 dirty landmarks.
    auto measure_live_tick_ms = [&](size_t iterations) -> double {
        std::vector<double> samples;
        samples.reserve(iterations);
        for (size_t it = 0; it < iterations; ++it) {
            {
                std::lock_guard lock(map.mutex);
                const uint32_t last_kf_id = map.keyframe_order.back();
                const auto last_kf = map.getKeyframe(last_kf_id);
                EXPECT_NE(last_kf, nullptr);
                if (!last_kf)
                    return -1.0;
                last_kf->pose_cw.t.y() += 1e-3;
                map.markKeyframePoseDirty(last_kf_id);
                uint64_t fid = map.trajectory.back().frame_id + 1;
                for (size_t f = 0; f < 6; ++f) {
                    engine::SE3 pose = last_kf->pose_cw;
                    pose.t.x() -= 0.01 * double(f + 1);
                    map.recordTrackedPose(fid, double(fid) / 30.0, last_kf_id, pose, false);
                    ++fid;
                }
                size_t dirtied = 0;
                for (size_t i = 0; i < last_kf->landmark_ids.size() && dirtied < 40; ++i) {
                    const uint32_t lm_id = last_kf->landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    if (auto lm = map.getLandmark(lm_id)) {
                        lm->position.z() += 1e-3;
                        map.dirty_landmarks.insert(lm_id);
                        ++dirtied;
                    }
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            const auto delta = tracker.rigMap(/*bulk=*/true, /*include_depth_provenance=*/false, /*incremental=*/true);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            samples.push_back(ms);

            EXPECT_FALSE(delta.poses_complete);
            EXPECT_FALSE(delta.points_complete);
            EXPECT_FALSE(delta.graph_complete);
            EXPECT_FALSE(delta.covisibility_changed);
            EXPECT_TRUE(delta.graph_changes.empty());
            EXPECT_TRUE(delta.observation_links.empty());
            EXPECT_TRUE(delta.depth_covisibility_neighbour_pairs.empty());
            EXPECT_LE(delta.poses.size(), 100u);
            EXPECT_EQ(delta.points.size(), 40u);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const double small_ms = measure_live_tick_ms(5);

    // 2. Grow map 10x (500 KFs, 40k landmarks, >10k poses, 10k provenance links).
    populateSyntheticMap(map, 500, 80, 20, 20);
    // Drain growth batch incrementally, verify incremental covisibility syncs cleanly.
    const auto growth = tracker.rigMap(/*bulk=*/true, /*include_depth_provenance=*/false, /*incremental=*/true);
    EXPECT_FALSE(growth.poses_complete);
    EXPECT_FALSE(growth.points_complete);
    EXPECT_FALSE(growth.graph_complete);
    EXPECT_TRUE(growth.covisibility_changed);
    patchCovisibilityEdges(covis_state, growth.graph_changes, growth.removed_graph_pairs);
    EXPECT_EQ(covis_state.covisibility->size(), 500u);

    const double large_ms = measure_live_tick_ms(5);
    // Incremental live tick must stay flat (< 10 ms even on 500 KFs / 40k pts / 10k poses).
    EXPECT_LT(large_ms, 10.0) << "small_ms=" << small_ms << " large_ms=" << large_ms;
    EXPECT_LT(large_ms, std::max(5.0, small_ms * 4.0)) << "small_ms=" << small_ms << " large_ms=" << large_ms;

    // 3. Keyframe erasure emits removed_graph_pairs incrementally.
    uint64_t erased_pair = 0;
    {
        std::lock_guard lock(map.mutex);
        const uint32_t victim_id = map.keyframe_order[250];
        const auto victim = map.getKeyframe(victim_id);
        ASSERT_NE(victim, nullptr);
        erased_pair = victim->frame_id;
        map.eraseKeyframe(victim_id);
    }
    const auto after_erase = tracker.rigMap(/*bulk=*/true, /*include_depth_provenance=*/false, /*incremental=*/true);
    EXPECT_TRUE(after_erase.covisibility_changed);
    EXPECT_FALSE(after_erase.graph_complete);
    EXPECT_NE(std::find(after_erase.removed_graph_pairs.begin(), after_erase.removed_graph_pairs.end(), erased_pair),
              after_erase.removed_graph_pairs.end());
    patchCovisibilityEdges(covis_state, after_erase.graph_changes, after_erase.removed_graph_pairs);
    EXPECT_EQ(covis_state.covisibility->size(), 499u);
    EXPECT_EQ(covis_state.covisibility->find(erased_pair), nullptr);

    // 4. Loop-closure warp_epoch bump triggers a complete resync.
    {
        std::lock_guard lock(map.mutex);
        ++map.warp_epoch;
    }
    const auto warped = tracker.rigMap(/*bulk=*/true, /*include_depth_provenance=*/false, /*incremental=*/true);
    EXPECT_TRUE(warped.poses_complete);
    EXPECT_TRUE(warped.points_complete);
    EXPECT_TRUE(warped.graph_complete);
    EXPECT_EQ(warped.poses.size(), map.trajectory.size());

    // 5. Requesting depth provenance populates depth covisibility & keyframe depth observations.
    const auto with_prov = tracker.rigMap(/*bulk=*/true, /*include_depth_provenance=*/true, /*incremental=*/true);
    EXPECT_FALSE(with_prov.depth_covisibility_neighbour_pairs.empty());
    EXPECT_FALSE(with_prov.keyframe_depth_observations.empty());
}

TEST(SlamPublication, MonoSnapshotIncrementalExportsDeltasAndScalesFlat) {
    using namespace lfs::slam;
    std::stop_source stop_src;
    Options opts;
    opts.no_dense = true;
    opts.bulk_publish_interval = 0.0;
    Tracker tracker(makeSyntheticMonoCalib(), opts, stop_src.get_token());
    auto& map = tracker.map();

    Snapshot state;
    populateSyntheticMap(map, 40, 80, 20, 15);
    tracker.publishSnapshot(state, /*force_bulk=*/false);
    EXPECT_EQ(state.keyframes, 40u);
    EXPECT_EQ(state.map_points, 3200u);
    EXPECT_EQ(state.trajectorySamples().size(), 800u);
    EXPECT_FALSE(state.observation_links.empty());
    EXPECT_TRUE(state.trajectory.empty());
    EXPECT_NE(state.trajectory_history, nullptr);

    auto measure_mono_tick_ms = [&](size_t iterations) -> double {
        std::vector<double> samples;
        samples.reserve(iterations);
        for (size_t it = 0; it < iterations; ++it) {
            {
                std::lock_guard lock(map.mutex);
                const uint32_t last_kf_id = map.keyframe_order.back();
                const auto last_kf = map.getKeyframe(last_kf_id);
                EXPECT_NE(last_kf, nullptr);
                if (!last_kf)
                    return -1.0;
                last_kf->pose_cw.t.y() += 1e-3;
                map.markKeyframePoseDirty(last_kf_id);
                uint64_t fid = map.trajectory.back().frame_id + 1;
                for (size_t f = 0; f < 6; ++f) {
                    engine::SE3 pose = last_kf->pose_cw;
                    pose.t.x() -= 0.01 * double(f + 1);
                    map.recordTrackedPose(fid, double(fid) / 30.0, last_kf_id, pose, false);
                    ++fid;
                }
                size_t dirtied = 0;
                for (size_t i = 0; i < last_kf->landmark_ids.size() && dirtied < 40; ++i) {
                    const uint32_t lm_id = last_kf->landmark_ids[i];
                    if (lm_id == 0)
                        continue;
                    if (auto lm = map.getLandmark(lm_id)) {
                        lm->position.z() += 1e-3;
                        map.dirty_landmarks.insert(lm_id);
                        ++dirtied;
                    }
                }
            }
            const auto t0 = std::chrono::steady_clock::now();
            tracker.publishSnapshot(state, /*force_bulk=*/false);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            samples.push_back(ms);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    const double small_ms = measure_mono_tick_ms(5);

    // Grow map 10x (400 KFs, 32k landmarks, >8k poses, ~6k provenance links).
    populateSyntheticMap(map, 400, 80, 20, 15);
    tracker.publishSnapshot(state, /*force_bulk=*/false);
    EXPECT_EQ(state.keyframes, 400u);
    EXPECT_EQ(state.map_points, 32000u);

    const double large_ms = measure_mono_tick_ms(5);
    EXPECT_LT(large_ms, 15.0) << "small_ms=" << small_ms << " large_ms=" << large_ms;

    // Incremental snapshot must match forced full publication counts.
    const size_t inc_kfs = state.keyframes;
    const size_t inc_pts = state.map_points;
    const size_t inc_traj = state.trajectorySamples().size();
    const size_t inc_links = state.observation_links.size();
    tracker.publishSnapshot(state, /*force_bulk=*/true);
    EXPECT_EQ(state.keyframes, inc_kfs);
    EXPECT_EQ(state.map_points, inc_pts);
    EXPECT_EQ(state.trajectorySamples().size(), inc_traj);
    EXPECT_EQ(state.observation_links.size(), inc_links);
}

TEST(SlamPublication, MonoGravityUsesEachClipsDisplayRotation) {
    using namespace lfs::slam;
    std::stop_source stop;
    Options opts;
    opts.no_dense = true;
    Tracker tracker(makeSyntheticMonoCalib(), opts, stop.get_token());
    auto& map = tracker.map();
    populateSyntheticMap(map, 1, 0, 20, 0);
    {
        std::lock_guard lock(map.mutex);
        // The second clip is portrait but both clips show the same level scene.
        engine::TrackedPoseMeta meta;
        meta.display_rotation = 90;
        engine::SE3 pose;
        pose.R = Eigen::AngleAxisd(-std::numbers::pi / 2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        for (uint64_t i = 20; i < 30; ++i) {
            pose.t = pose.R * Eigen::Vector3d(-0.01 * double(i), 0.0, 0.0);
            map.recordTrackedPose(i, double(i) / 30.0, map.keyframe_order.front(), pose, false, 1, 0, &meta);
        }
    }
    Snapshot state;
    tracker.publishSnapshot(state, /*force_bulk=*/true);
    ASSERT_EQ(state.gravity_alignment.source, GravitySource::VisualTrajectory);
    EXPECT_EQ(state.gravity_alignment.samples, 30u);
    EXPECT_NEAR(state.gravity_alignment.down_map.y, 1.0, 1e-8);
}

TEST(SlamPublication, MonoFinalGravityUsesRetainedPosesWithoutOverridingConflictingDirections) {
    using namespace lfs::slam;
    for (const double tilt : {0.3, 0.9}) {
        SCOPED_TRACE(tilt);
        std::stop_source stop;
        Options opts;
        opts.no_dense = true;
        opts.bulk_publish_interval = 0.0;
        Tracker tracker(makeSyntheticMonoCalib(), opts, stop.get_token());
        auto& map = tracker.map();
        populateSyntheticMap(map, 1, 0, 20, 0);
        {
            std::lock_guard lock(map.mutex);
            engine::SE3 pose;
            pose.R = Eigen::AngleAxisd(tilt, Eigen::Vector3d::UnitX()).toRotationMatrix();
            for (uint64_t i = 20; i < 60; ++i) {
                pose.t = Eigen::Vector3d(-0.01 * double(i), 0.0, 0.0);
                map.recordTrackedPose(i, double(i) / 30.0, map.keyframe_order.front(), pose, false);
            }
        }
        Snapshot state;
        tracker.publishSnapshot(state);
        const auto live = state.gravity_alignment;
        ASSERT_EQ(live.source, GravitySource::VisualTrajectory);
        ASSERT_EQ(live.samples, 60u);
        ASSERT_GT(std::abs(live.down_map.z), 0.1);
        {
            std::lock_guard lock(map.mutex);
            map.truncateTrajectory(20);
        }
        tracker.publishSnapshot(state);
        ASSERT_EQ(state.trajectorySamples().size(), 20u);
        EXPECT_EQ(state.gravity_alignment.samples, live.samples);
        tracker.publishSnapshot(state, /*force_bulk=*/true);
        if (tilt == 0.3) {
            EXPECT_EQ(state.gravity_alignment.samples, 20u);
            EXPECT_NEAR(state.gravity_alignment.down_map.y, 1.0, 1e-8);
        } else {
            EXPECT_EQ(state.gravity_alignment.samples, live.samples);
            EXPECT_EQ(state.gravity_alignment.down_map, live.down_map);
        }
    }
}

TEST(SlamQualityPolish, AutoStaticOperatorTripodMaskDetectsBottomOccluderAndIgnoresStationaryCamera) {
    using namespace lfs::slam;
    constexpr int kW = 320;
    constexpr int kH = 180;

    auto make_textured_frame = [&](const int shift_x, const bool with_tripod) {
        auto img = lfs::core::Tensor::empty({kH, kW, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* ptr = img.ptr<uint8_t>();
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const int sx = x + shift_x;
                const uint8_t v = static_cast<uint8_t>(
                    128 + 90.0 * std::sin(double(sx) * 0.17) * std::cos(double(y) * 0.13));
                const size_t idx = 3 * (size_t(y) * kW + size_t(x));
                ptr[idx] = v;
                ptr[idx + 1] = static_cast<uint8_t>((v * 7) % 251);
                ptr[idx + 2] = static_cast<uint8_t>(255 - v);
            }
        }
        if (with_tripod) {
            // Camera-attached dark selfie-stick / tripod silhouette anchored at bottom center.
            for (int y = 125; y < kH; ++y) {
                for (int x = 132; x < 188; ++x) {
                    const size_t idx = 3 * (size_t(y) * kW + size_t(x));
                    ptr[idx] = ptr[idx + 1] = ptr[idx + 2] = 18;
                }
            }
        }
        return img;
    };

    std::vector<lfs::core::Tensor> moving_frames;
    moving_frames.reserve(10);
    for (int f = 0; f < 10; ++f)
        moving_frames.push_back(make_textured_frame(f * 11, true));

    AutoMaskOptions opts;
    opts.work_width = 160;
    opts.work_height = 90;
    const auto mask = detectStaticOperatorTripodMask(moving_frames, opts);
    ASSERT_TRUE(mask.is_valid());
    ASSERT_EQ(mask.shape()[0], 90u);
    ASSERT_EQ(mask.shape()[1], 160u);
    const uint8_t* mp = mask.ptr<uint8_t>();

    // Pixels inside the bottom-center tripod must be masked (0).
    EXPECT_EQ(mp[80 * 160 + 80], 0u);
    EXPECT_EQ(mp[72 * 160 + 80], 0u);

    // Upper/mid moving scene must remain valid (255).
    size_t upper_valid = 0;
    const size_t upper_total = 45u * 160u;
    for (size_t y = 0; y < 45; ++y)
        for (size_t x = 0; x < 160; ++x)
            if (mp[y * 160 + x] == 255)
                ++upper_valid;
    EXPECT_GT(double(upper_valid) / double(upper_total), 0.95);

    // Stationary camera edge case: 10 identical frames must NOT mask the scene.
    std::vector<lfs::core::Tensor> static_frames(10, make_textured_frame(0, true));
    const auto static_mask = detectStaticOperatorTripodMask(static_frames, opts);
    EXPECT_FALSE(static_mask.is_valid());
}

TEST(SlamQualityPolish, AutoDynamicMotionMaskIsolatesMovingObjectUnderCameraPan) {
    using namespace lfs::slam;
    constexpr int kW = 320;
    constexpr int kH = 180;

    auto make_scene = [&](const int pan_x, const bool with_mover, const int mover_x) {
        auto img = lfs::core::Tensor::empty({kH, kW, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* ptr = img.ptr<uint8_t>();
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const int bx = x - pan_x;
                const double wave = 0.5 + 0.45 * std::sin(double(bx) * 0.09) * std::cos(double(y) * 0.08);
                const uint8_t v = static_cast<uint8_t>(std::clamp(wave * 255.0, 20.0, 235.0));
                const size_t idx = 3 * (size_t(y) * kW + size_t(x));
                ptr[idx] = ptr[idx + 1] = ptr[idx + 2] = v;
            }
        }
        if (with_mover) {
            for (int y = 56; y < 124; ++y) {
                for (int x = mover_x; x < mover_x + 52; ++x) {
                    if (x < 0 || x >= kW)
                        continue;
                    const size_t idx = 3 * (size_t(y) * kW + size_t(x));
                    ptr[idx] = 250;
                    ptr[idx + 1] = 240;
                    ptr[idx + 2] = 230;
                }
            }
        }
        return img;
    };

    AutoMaskOptions opts;
    opts.work_width = 160;
    opts.work_height = 90;

    // 1. Pure camera pan (+4 px at full res = +2 px at half res) with NO moving object -> no false positives.
    const auto pan_prev = make_scene(0, false, 0);
    const auto pan_curr = make_scene(4, false, 0);
    EXPECT_FALSE(detectDynamicMotionMask(pan_prev, pan_curr, opts).is_valid());

    // 2. Same camera pan PLUS moving foreground object translating opposite to the camera pan.
    const auto dyn_prev = make_scene(0, true, 160);
    const auto dyn_curr = make_scene(4, true, 110);
    const auto dyn_mask = detectDynamicMotionMask(dyn_prev, dyn_curr, opts);
    ASSERT_TRUE(dyn_mask.is_valid());
    const uint8_t* mp = dyn_mask.ptr<uint8_t>();

    // Center of moving object in curr frame (x in [110..162] -> half-res [55..81], y in [56..124] -> [28..62]) must be masked.
    EXPECT_EQ(mp[45 * 160 + 68], 0u);
    // Static background corner far from mover must remain valid (255).
    EXPECT_EQ(mp[10 * 160 + 15], 255u);
    EXPECT_EQ(mp[80 * 160 + 145], 255u);

    // 3. Online AutoDynamicMasker composes cleanly with an existing user mask at native resolution.
    auto user_mask = lfs::core::Tensor::full({kH, kW}, 255, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    user_mask.ptr<uint8_t>()[5 * kW + 5] = 0;
    AutoDynamicMasker masker(opts);
    (void)masker.processFrame(0, dyn_prev, user_mask);
    lfs::core::Tensor automatic_only;
    const auto composed = masker.processFrame(0, dyn_curr, user_mask, &automatic_only);
    ASSERT_TRUE(automatic_only.is_valid());
    CaptureMaskSpec export_masks;
    export_masks.static_lens_valid_mask[0] = automatic_only;
    const auto reprojected = export_masks.composeNativeValidMask(0, 0, kW, kH, {});
    ASSERT_TRUE(reprojected.is_valid());
    EXPECT_EQ(reprojected.ptr<uint8_t>()[5 * kW + 5], 255u);
    EXPECT_EQ(reprojected.ptr<uint8_t>()[90 * kW + 136], 0u);
    const auto exported = export_masks.composeNativeValidMask(0, 0, kW, kH, user_mask);
    ASSERT_TRUE(exported.is_valid());
    EXPECT_EQ(exported.ptr<uint8_t>()[5 * kW + 5], 0u);
    EXPECT_EQ(exported.ptr<uint8_t>()[90 * kW + 136], 0u);
    ASSERT_TRUE(composed.is_valid());
    ASSERT_EQ(composed.shape()[0], size_t(kH));
    ASSERT_EQ(composed.shape()[1], size_t(kW));
    EXPECT_EQ(composed.ptr<uint8_t>()[5 * kW + 5], 0u);     // User mask preserved
    EXPECT_EQ(composed.ptr<uint8_t>()[90 * kW + 136], 0u);  // Dynamic blob masked
    EXPECT_EQ(composed.ptr<uint8_t>()[20 * kW + 30], 255u); // Static background kept

    // 4. Buffer-reuse + multi-lens isolation: mutating the caller's RGB buffer in place
    // between calls must NOT corrupt prev_gray or cross-talk between lens 0 and lens 1.
    auto reused_buf = dyn_prev.clone();
    AutoDynamicMasker multi_masker(opts);
    (void)multi_masker.processFrame(1, reused_buf);
    std::memcpy(reused_buf.ptr<uint8_t>(), dyn_curr.ptr<uint8_t>(), reused_buf.numel());
    const auto lens1_mask = multi_masker.processFrame(1, reused_buf);
    ASSERT_TRUE(lens1_mask.is_valid());
    EXPECT_EQ(lens1_mask.ptr<uint8_t>()[90 * kW + 136], 0u);
    EXPECT_EQ(lens1_mask.ptr<uint8_t>()[20 * kW + 30], 255u);
    // Lens 0 has not seen a previous frame yet -> must remain unaffected by lens 1.
    EXPECT_FALSE(multi_masker.processFrame(0, reused_buf).is_valid());
}

TEST(SlamQualityPolish, GeometryConfidenceAwarePruningReducesFlatPlaneAndPreservesCorners) {
    using namespace lfs::slam;
    constexpr size_t kFlatCount = 4000;
    constexpr size_t kCornerCount = 400;
    const size_t total = kFlatCount + kCornerCount;

    auto pts = lfs::core::Tensor::empty({total, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    auto cols = lfs::core::Tensor::empty({total, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    auto nrms = lfs::core::Tensor::empty({total, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    auto tracks = lfs::core::Tensor::empty({total}, lfs::core::Device::CPU, lfs::core::DataType::Int32);
    auto parallax = lfs::core::Tensor::empty({total}, lfs::core::Device::CPU, lfs::core::DataType::Float32);

    float* p = pts.ptr<float>();
    uint8_t* c = cols.ptr<uint8_t>();
    float* n = nrms.ptr<float>();
    int32_t* t = tracks.ptr<int32_t>();
    float* pa = parallax.ptr<float>();

    // Region A: 4000 densely oversampled points on a uniform flat wall (x in [0,1], y in [0,1], z = 5.0).
    for (size_t i = 0; i < kFlatCount; ++i) {
        const size_t gx = i % 80;
        const size_t gy = i / 80;
        p[3 * i + 0] = float(gx) / 80.0f;
        p[3 * i + 1] = float(gy) / 50.0f;
        p[3 * i + 2] = 5.0f;
        c[3 * i + 0] = c[3 * i + 1] = c[3 * i + 2] = 128;
        n[3 * i + 0] = 0.0f;
        n[3 * i + 1] = 0.0f;
        n[3 * i + 2] = -1.0f;
        t[i] = 2;
        pa[i] = 2.0f;
    }

    // Region B: 400 distinct high-curvature, high-contrast, high-parallax corner landmarks at x in [3, 6].
    for (size_t j = 0; j < kCornerCount; ++j) {
        const size_t idx = kFlatCount + j;
        const float u = float(j % 20) * 0.15f;
        const float v = float(j / 20) * 0.15f;
        p[3 * idx + 0] = 3.0f + u;
        p[3 * idx + 1] = v;
        p[3 * idx + 2] = 5.0f + 0.05f * float((j % 2) ? 1 : -1);
        c[3 * idx + 0] = (j % 2) ? 240 : 20;
        c[3 * idx + 1] = (j % 3 == 0) ? 220 : 40;
        c[3 * idx + 2] = 180;
        // Sharp alternating normals representing a 90-degree folded edge.
        n[3 * idx + 0] = (j % 2) ? 0.7071f : -0.7071f;
        n[3 * idx + 1] = 0.0f;
        n[3 * idx + 2] = -0.7071f;
        t[idx] = 14;
        pa[idx] = 18.0f;
    }

    // 1. Uncapped geometry-driven pruning (target_max_points = 0): collapses redundant flat wall while keeping corners!
    PointCloudPruneOptions uncapped_opts;
    uncapped_opts.target_max_points = 0;
    uncapped_opts.flat_redundancy_voxel_ratio = 0.03;
    uncapped_opts.detail_voxel_ratio = 0.004;
    const auto uncapped = prunePointCloudGeometryAware(pts, cols, nrms, tracks, parallax, uncapped_opts);
    EXPECT_GT(uncapped.flat_points_pruned, 2000u);
    EXPECT_LT(uncapped.output_points, total / 2);

    size_t corners_kept_uncapped = 0;
    const float* up = uncapped.means.ptr<float>();
    for (size_t k = 0; k < uncapped.output_points; ++k) {
        if (up[3 * k + 0] >= 2.5f)
            ++corners_kept_uncapped;
    }
    EXPECT_GE(corners_kept_uncapped, size_t(0.85 * double(kCornerCount)));

    // 2. Budget-constrained pruning (target_max_points = 500): prioritizes corners & high-confidence points over flat wall!
    PointCloudPruneOptions budgeted_opts = uncapped_opts;
    budgeted_opts.target_max_points = 500;
    const auto budgeted = prunePointCloudGeometryAware(pts, cols, nrms, tracks, parallax, budgeted_opts);
    EXPECT_LE(budgeted.output_points, 500u);
    size_t corners_kept_budgeted = 0;
    const float* bp = budgeted.means.ptr<float>();
    for (size_t k = 0; k < budgeted.output_points; ++k) {
        if (bp[3 * k + 0] >= 2.5f)
            ++corners_kept_budgeted;
    }
    EXPECT_GE(corners_kept_budgeted, size_t(0.90 * double(kCornerCount)));
}

TEST(SlamQualityPolish, GeometryAwarePruningPreservesTier1FlatSurfaceFloorUnderTightBudget) {
    using namespace lfs::slam;
    constexpr size_t kFlatCount = 2500;
    constexpr size_t kDetailCount = 1200;
    const size_t total = kFlatCount + kDetailCount;

    auto pts = lfs::core::Tensor::empty({total, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    auto cols = lfs::core::Tensor::empty({total, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    auto nrms = lfs::core::Tensor::empty({total, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    auto tracks = lfs::core::Tensor::empty({total}, lfs::core::Device::CPU, lfs::core::DataType::Int32);
    auto parallax = lfs::core::Tensor::empty({total}, lfs::core::Device::CPU, lfs::core::DataType::Float32);

    float* p = pts.ptr<float>();
    uint8_t* c = cols.ptr<uint8_t>();
    float* n = nrms.ptr<float>();
    int32_t* t = tracks.ptr<int32_t>();
    float* pa = parallax.ptr<float>();

    // Region A: broad uniform flat wall across x in [0, 2], y in [0, 2], z = 5.0 (tier-1 flat reps).
    for (size_t i = 0; i < kFlatCount; ++i) {
        p[3 * i + 0] = 2.0f * float(i % 50) / 49.0f;
        p[3 * i + 1] = 2.0f * float(i / 50) / 49.0f;
        p[3 * i + 2] = 5.0f;
        c[3 * i + 0] = c[3 * i + 1] = c[3 * i + 2] = 140;
        n[3 * i + 0] = 0.0f;
        n[3 * i + 1] = 0.0f;
        n[3 * i + 2] = -1.0f;
        t[i] = 2;
        pa[i] = 2.5f;
    }

    // Region B: 1200 high-curvature detail points across x in [4, 7] (exceeds target_max_points = 500).
    for (size_t j = 0; j < kDetailCount; ++j) {
        const size_t idx = kFlatCount + j;
        p[3 * idx + 0] = 4.0f + 3.0f * float(j % 40) / 39.0f;
        p[3 * idx + 1] = 2.0f * float(j / 40) / 29.0f;
        p[3 * idx + 2] = 5.0f + 0.04f * float((j % 2) ? 1 : -1);
        c[3 * idx + 0] = (j % 2) ? 235 : 25;
        c[3 * idx + 1] = (j % 3 == 0) ? 210 : 45;
        c[3 * idx + 2] = 175;
        n[3 * idx + 0] = (j % 2) ? 0.7071f : -0.7071f;
        n[3 * idx + 1] = 0.0f;
        n[3 * idx + 2] = -0.7071f;
        t[idx] = 12;
        pa[idx] = 16.0f;
    }

    PointCloudPruneOptions opts;
    opts.target_max_points = 500;
    opts.flat_redundancy_voxel_ratio = 0.015;
    opts.detail_voxel_ratio = 0.002;
    const auto pruned = prunePointCloudGeometryAware(pts, cols, nrms, tracks, parallax, opts);
    EXPECT_LE(pruned.output_points, 500u);
    EXPECT_GE(pruned.output_points, 450u);

    size_t flat_kept = 0;
    size_t detail_kept = 0;
    const float* bp = pruned.means.ptr<float>();
    for (size_t k = 0; k < pruned.output_points; ++k) {
        if (bp[3 * k + 0] < 2.5f)
            ++flat_kept;
        else if (bp[3 * k + 0] > 3.5f)
            ++detail_kept;
    }
    // Tier-1 structural floor must preserve at least ~20% of the budget for broad flat surfaces
    // even when high-detail tier-2 points exceed target_max_points.
    EXPECT_GE(flat_kept, 80u);
    EXPECT_GE(detail_kept, 350u);
}

TEST(SlamQualityPolish, ZeroCopyInMemoryHandoffMatchesExportWithoutWritingColmapFiles) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_zerocopy_handoff";
    std::error_code ec;
    fs::remove_all(root, ec);
    const auto img_dir = root / "persisted_jpegs";
    const auto cache_dir = root / "handoff_cache";
    fs::create_directories(img_dir);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    // Write 4 persisted keyframe JPEGs (simulating SLAM's live async JPEG persistence).
    auto dummy_rgb = lfs::core::Tensor::full({64, 96, 3}, 140, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    auto dummy_mask = lfs::core::Tensor::full({64, 96}, 255, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    dummy_mask.ptr<uint8_t>()[0] = 0;

    Snapshot snap;
    snap.image_width = 96;
    snap.image_height = 64;
    snap.fx = 80.0;
    snap.fy = 80.0;
    snap.cx = 47.5;
    snap.cy = 31.5;
    snap.gravity_leveling = true;
    snap.gravity_alignment.available = true;
    snap.gravity_alignment.rotation = glm::mat3_cast(glm::angleAxis(0.25, glm::dvec3(0.0, 0.0, 1.0)));

    for (uint32_t i = 0; i < 4; ++i) {
        const auto p = img_dir / std::format("frame_{:04}.jpg", i);
        lfs::core::save_image_u8(p, dummy_rgb, 90);
        CameraSample c;
        c.id = i + 1;
        c.timestamp = double(i) * 0.5;
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i) * 0.5, 0.1, 0.0);
        c.image_path = p;
        c.image_width = 96;
        c.image_height = 64;
        c.depth_valid_mask = dummy_mask;
        snap.cameras.push_back(std::move(c));
    }

    constexpr size_t kPts = 120;
    snap.points = lfs::core::Tensor::empty({kPts, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    snap.colors = lfs::core::Tensor::empty({kPts, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    snap.point_normals = lfs::core::Tensor::empty({kPts, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    for (size_t i = 0; i < kPts; ++i) {
        snap.points.ptr<float>()[3 * i + 0] = float(i % 10) * 0.2f;
        snap.points.ptr<float>()[3 * i + 1] = float(i / 10) * 0.2f;
        snap.points.ptr<float>()[3 * i + 2] = 4.0f;
        snap.colors.ptr<float>()[3 * i + 0] = 0.25f;
        snap.colors.ptr<float>()[3 * i + 1] = 0.50f;
        snap.colors.ptr<float>()[3 * i + 2] = 0.75f;
        snap.point_normals.ptr<float>()[3 * i + 0] = 0.0f;
        snap.point_normals.ptr<float>()[3 * i + 1] = 0.0f;
        snap.point_normals.ptr<float>()[3 * i + 2] = -1.0f;
    }

    const auto handoff = buildLoadedSceneFromSnapshot(snap, cache_dir);
    EXPECT_EQ(handoff.camera_count, 4u);
    EXPECT_EQ(handoff.point_count, kPts);
    EXPECT_EQ(handoff.mask_count, 4u);
    EXPECT_EQ(handoff.load_result.loader_used, "slam_in_memory");

    // Zero COLMAP binary / PLY files must be written to disk!
    EXPECT_FALSE(fs::exists(cache_dir / "sparse"));
    EXPECT_FALSE(fs::exists(cache_dir / "sparse" / "0" / "cameras.bin"));
    EXPECT_FALSE(fs::exists(cache_dir / "sparse" / "0" / "images.bin"));
    EXPECT_FALSE(fs::exists(cache_dir / "sparse" / "0" / "points3D.bin"));
    EXPECT_FALSE(fs::exists(cache_dir / "sparse" / "0" / "points3D.ply"));

    ASSERT_TRUE(std::holds_alternative<lfs::io::LoadedScene>(handoff.load_result.data));
    const auto& loaded = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
    ASSERT_EQ(loaded.cameras.size(), 4u);
    ASSERT_NE(loaded.point_cloud, nullptr);
    EXPECT_EQ(static_cast<size_t>(loaded.point_cloud->size()), kPts);
    EXPECT_TRUE(loaded.point_cloud->normals.is_valid());
    EXPECT_TRUE(handoff.load_result.scene_center.is_valid());
    EXPECT_EQ(handoff.load_result.scene_center.numel(), 3u);

    // Persisted images are referenced directly without copying into cache_dir/images.
    EXPECT_EQ(loaded.cameras[0]->image_path(), img_dir / "frame_0000.jpg");
    EXPECT_FALSE(loaded.cameras[0]->mask_path().empty());
    EXPECT_TRUE(fs::exists(loaded.cameras[0]->mask_path()));
}

TEST(SlamQualityPolish, ZeroCopyInMemoryHandoffEnforcesImageMaskCameraDimensionParity) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_zerocopy_dim_parity";
    std::error_code ec;
    fs::remove_all(root, ec);
    const auto thumb_dir = root / "thumbs";
    const auto mask_dir = root / "src_masks";
    const auto cache_dir = root / "cache";
    fs::create_directories(thumb_dir);
    fs::create_directories(mask_dir);
    struct Cleanup {
        std::vector<fs::path> dirs;
        ~Cleanup() {
            for (const auto& d : dirs) {
                std::error_code e;
                fs::remove_all(d, e);
            }
        }
    } cleanup{{root}};

    // Simulate portrait 90-deg video where staged thumbnail is low-res (64x48 raw -> 48x64 rotated),
    // while camera intrinsics and AutoDynamicMasker native_valid_mask are 3x higher (192x144 raw -> 144x192 rotated).
    auto low_res_rgb = lfs::core::Tensor::full({48, 64, 3}, 120, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    auto hi_res_mask = lfs::core::Tensor::full({144, 192}, 255, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    for (int y = 0; y < 24; ++y)
        for (int x = 0; x < 32; ++x)
            hi_res_mask.ptr<uint8_t>()[y * 192 + x] = 0;

    // Also save an external PNG mask at full raw sensor resolution (192x144) to verify rotation + resize.
    const auto src_mask_path = mask_dir / "ext_mask.png";
    ASSERT_TRUE(lfs::core::save_png(src_mask_path, hi_res_mask.ptr<uint8_t>(), 192, 144, 1, 8, 1));

    Snapshot snap;
    snap.image_width = 192;
    snap.image_height = 144;
    snap.source_image_width = 192;
    snap.source_image_height = 144;
    snap.display_rotation = 90;
    snap.fx = 180.0;
    snap.fy = 180.0;
    snap.cx = 95.5;
    snap.cy = 71.5;

    for (uint32_t i = 0; i < 3; ++i) {
        const auto p = thumb_dir / std::format("thumb_{:02}.jpg", i);
        lfs::core::save_image_u8(p, low_res_rgb, 90);
        CameraSample c;
        c.id = i + 1;
        c.timestamp = double(i) * 0.5;
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i) * 0.4, 0.0, 0.0);
        c.image_path = p;
        c.image_width = 192;
        c.image_height = 144;
        if (i == 0)
            c.native_valid_mask = hi_res_mask;
        else if (i == 1)
            c.source_mask_path = src_mask_path;
        snap.cameras.push_back(std::move(c));
    }

    const auto handoff = buildLoadedSceneFromSnapshot(snap, cache_dir);
    ASSERT_EQ(handoff.camera_count, 3u);
    EXPECT_EQ(handoff.mask_count, 2u);

    const auto& loaded = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
    ASSERT_EQ(loaded.cameras.size(), 3u);
    for (size_t i = 0; i < loaded.cameras.size(); ++i) {
        const auto& cam = *loaded.cameras[i];
        const auto [iw, ih, ic] = lfs::core::get_image_info(cam.image_path());
        (void)ic;
        // Rotated 90 deg CW from 64x48 -> 48x64 portrait!
        EXPECT_EQ(iw, 48);
        EXPECT_EQ(ih, 64);
        EXPECT_EQ(cam.image_width(), iw);
        EXPECT_EQ(cam.image_height(), ih);
        // Intrinsics scaled proportionally by 1/3 (180 -> 60).
        EXPECT_NEAR(cam.focal_x(), 60.0, 1e-3);
        EXPECT_NEAR(cam.focal_y(), 60.0, 1e-3);
        if (!cam.mask_path().empty()) {
            const auto [mw, mh, mc] = lfs::core::get_image_info(cam.mask_path());
            (void)mc;
            EXPECT_EQ(mw, iw) << "camera " << i;
            EXPECT_EQ(mh, ih) << "camera " << i;
        }
    }

    // Empty image_cache_dir must allocate unique per-handoff directories (no cross-session collision).
    const auto h1 = buildLoadedSceneFromSnapshot(snap);
    const auto h2 = buildLoadedSceneFromSnapshot(snap);
    cleanup.dirs.push_back(h1.staging_root);
    cleanup.dirs.push_back(h2.staging_root);
    EXPECT_NE(h1.staging_root, h2.staging_root);
}

TEST(SlamQualityPolish, AutoDynamicMaskerHandlesCircularFisheyeVignetteAndStationaryStart) {
    using namespace lfs::slam;
    constexpr int kW = 240;
    constexpr int kH = 240;

    // 1. Circular fisheye frames: black corners outside lens circle, moving interior scene,
    //    and a static nadir tripod stick anchored at bottom-center inside the circle.
    auto make_fisheye_frame = [&](const int shift_x, const bool with_tripod) {
        auto img = lfs::core::Tensor::empty({kH, kW, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* p = img.ptr<uint8_t>();
        const double cx = 0.5 * double(kW);
        const double cy = 0.5 * double(kH);
        const double r_max = 0.45 * double(kW);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const double dx = double(x) - cx;
                const double dy = double(y) - cy;
                const size_t idx = 3 * (size_t(y) * kW + size_t(x));
                if (dx * dx + dy * dy > r_max * r_max) {
                    p[idx] = p[idx + 1] = p[idx + 2] = 0; // Black outer circular fisheye vignette.
                    continue;
                }
                const int sx = x + shift_x;
                const int bg = 95 + int(70.0 * std::sin(double(sx) * 0.14) * std::cos(double(y) * 0.11));
                const uint8_t v = static_cast<uint8_t>(std::clamp(bg, 15, 240));
                p[idx] = p[idx + 1] = p[idx + 2] = v;
                if (with_tripod && y >= int(0.72 * kH) && std::abs(x - kW / 2) <= 18) {
                    p[idx] = 35;
                    p[idx + 1] = 35;
                    p[idx + 2] = 35;
                }
            }
        }
        return img;
    };

    const auto circle_mask = buildFisheyeCircleMask(kW, kH, 0.5 * kW, 0.5 * kH, 0.45);
    AutoMaskOptions opts;
    opts.static_warmup_frames = 6;
    opts.enable_dynamic_motion = false;
    AutoDynamicMasker fisheye_masker(opts);

    lfs::core::Tensor last_mask;
    for (int f = 0; f < 8; ++f) {
        last_mask = fisheye_masker.processFrame(0, make_fisheye_frame(f * 14, true), circle_mask);
    }
    ASSERT_TRUE(last_mask.is_valid());
    const uint8_t* mp = last_mask.ptr<uint8_t>();
    // Bottom-center nadir tripod inside circle MUST be masked (0).
    EXPECT_EQ(mp[size_t(0.84 * kH) * kW + size_t(kW / 2)], 0u);
    // Valid side scene inside the lower-half circle (away from bottom-center tripod) MUST NOT be falsely masked!
    EXPECT_EQ(mp[size_t(0.65 * kH) * kW + size_t(0.22 * kW)], 255u);
    EXPECT_EQ(mp[size_t(0.65 * kH) * kW + size_t(0.78 * kW)], 255u);
    // Upper-half scene inside the circle remains valid.
    EXPECT_EQ(mp[size_t(0.25 * kH) * kW + size_t(kW / 2)], 255u);

    // 2. Stationary-start recording: camera stays still for the first 10 frames (> static_warmup_frames),
    //    then begins panning. Must NOT falsely mask during stationary frames AND must still detect
    //    the static nadir tripod once camera motion begins (no permanent lockout).
    AutoMaskOptions retry_opts;
    retry_opts.static_warmup_frames = 6;
    retry_opts.enable_dynamic_motion = false;
    AutoDynamicMasker retry_masker(retry_opts);
    auto stationary_frame = make_fisheye_frame(0, true);
    for (int f = 0; f < 10; ++f) {
        const auto m = retry_masker.processFrame(0, stationary_frame, circle_mask);
        // During stationary start, no extra pixels inside the circle should be masked.
        const uint8_t* sp = m.ptr<uint8_t>();
        EXPECT_EQ(sp[size_t(0.84 * kH) * kW + size_t(kW / 2)], 255u);
    }
    lfs::core::Tensor moving_mask;
    for (int f = 1; f <= 8; ++f) {
        moving_mask = retry_masker.processFrame(0, make_fisheye_frame(f * 14, true), circle_mask);
    }
    ASSERT_TRUE(moving_mask.is_valid());
    const uint8_t* mmp = moving_mask.ptr<uint8_t>();
    EXPECT_EQ(mmp[size_t(0.84 * kH) * kW + size_t(kW / 2)], 0u);
    EXPECT_EQ(mmp[size_t(0.25 * kH) * kW + size_t(kW / 2)], 255u);
}

TEST(SlamQualityPolish, ZeroCopyInMemoryHandoffUpgradesTrackingResolutionToNativeSourceResolution) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_zerocopy_native_upgrade";
    std::error_code ec;
    fs::remove_all(root, ec);
    const auto src_dir = root / "native";
    const auto thumb_dir = root / "thumbs";
    const auto cache_dir = root / "cache";
    fs::create_directories(src_dir);
    fs::create_directories(thumb_dir);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    // Simulate portrait 90-deg capture where SLAM tracked at 64x48 (fx=50, cx=31.5, cy=23.5)
    // while native source frames are 3x higher resolution (192x144 raw -> 144x192 rotated).
    auto native_rgb = lfs::core::Tensor::full({144, 192, 3}, 140, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    auto thumb_rgb = lfs::core::Tensor::full({48, 64, 3}, 120, lfs::core::Device::CPU, lfs::core::DataType::UInt8);

    Snapshot snap;
    snap.image_width = 64;
    snap.image_height = 48;
    snap.source_image_width = 192;
    snap.source_image_height = 144;
    snap.display_rotation = 90;
    snap.fx = 50.0;
    snap.fy = 50.0;
    snap.cx = 31.5;
    snap.cy = 23.5;

    for (uint32_t i = 0; i < 3; ++i) {
        const auto np = src_dir / std::format("native_{:02}.jpg", i);
        const auto tp = thumb_dir / std::format("thumb_{:02}.jpg", i);
        lfs::core::save_image_u8(np, native_rgb, 92);
        lfs::core::save_image_u8(tp, thumb_rgb, 90);
        CameraSample c;
        c.id = i + 1;
        c.timestamp = double(i) * 0.5;
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i) * 0.3, 0.0, 0.0);
        c.image_path = tp;
        c.source_image_path = np;
        c.image_width = 64;
        c.image_height = 48;
        c.source_image_width = 192;
        c.source_image_height = 144;
        snap.cameras.push_back(std::move(c));
    }

    const auto handoff = buildLoadedSceneFromSnapshot(snap, cache_dir);
    ASSERT_EQ(handoff.camera_count, 3u);
    const auto& loaded = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
    ASSERT_EQ(loaded.cameras.size(), 3u);
    for (const auto& cam : loaded.cameras) {
        const auto [iw, ih, ic] = lfs::core::get_image_info(cam->image_path());
        (void)ic;
        // Native 192x144 rotated 90 deg CW -> 144x192 portrait (NOT 48x64 thumbnail!).
        EXPECT_EQ(iw, 144);
        EXPECT_EQ(ih, 192);
        EXPECT_EQ(cam->image_width(), 144);
        EXPECT_EQ(cam->image_height(), 192);
        // Intrinsics scaled 3x from tracking resolution (50 -> 150).
        EXPECT_NEAR(cam->focal_x(), 150.0, 1e-3);
        EXPECT_NEAR(cam->focal_y(), 150.0, 1e-3);
    }
}

TEST(SlamQualityPolish, ProposeDatasetKeyframesRejectsBlurryAndSelectsSpatiallyDistinctSharpest) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_propose_keyframes";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    auto make_checker = [](int w, int h, int block, uint8_t lo, uint8_t hi) {
        auto t = lfs::core::Tensor::empty({size_t(h), size_t(w), 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* p = t.ptr<uint8_t>();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const uint8_t v = (((x / block) + (y / block)) & 1) ? hi : lo;
                const size_t idx = (size_t(y) * size_t(w) + size_t(x)) * 3;
                p[idx + 0] = v;
                p[idx + 1] = v;
                p[idx + 2] = v;
            }
        }
        return t;
    };

    const auto crisp_high = make_checker(96, 72, 2, 10, 245);   // very high edge ratio
    const auto crisp_med = make_checker(96, 72, 6, 30, 220);    // moderate-sharp edge ratio
    const auto blurry_img = make_checker(96, 72, 24, 120, 130); // near-zero edge ratio

    Snapshot snap;
    snap.image_width = 96;
    snap.image_height = 72;
    snap.fx = 80.0;
    snap.fy = 80.0;
    snap.cx = 47.5;
    snap.cy = 35.5;

    auto add_cam = [&](uint32_t id, glm::dvec3 center, glm::dvec3 look_at, const lfs::core::Tensor& rgb) {
        const auto p = root / std::format("kf_{:03}.jpg", id);
        lfs::core::save_image_u8(p, rgb, 95);
        CameraSample c;
        c.id = id;
        c.timestamp = double(id) * 0.25;
        const glm::dvec3 fwd = glm::normalize(look_at - center);
        const glm::dvec3 up_ref = std::abs(fwd.y) < 0.9 ? glm::dvec3(0, -1, 0) : glm::dvec3(1, 0, 0);
        const glm::dvec3 right = glm::normalize(glm::cross(fwd, up_ref));
        const glm::dvec3 down = glm::normalize(glm::cross(fwd, right));
        c.rotation = glm::dmat3(right, down, fwd);
        c.center = center;
        c.image_path = p;
        c.image_width = 96;
        c.image_height = 72;
        c.image_rgb = rgb;
        snap.cameras.push_back(std::move(c));
    };

    // 8 spatially distributed viewpoints around a 2m circle looking at origin:
    // - id 1 (angle 0) is medium-sharp, id 2 (nearly identical pose) is VERY sharp -> spatial must pick id 2!
    // - id 3 (angle 90) is blurry -> sharp_only must reject id 3!
    // - ids 4..8 are sharp around the remaining angles.
    const double R = 2.0;
    add_cam(1, {R, 0.0, 0.0}, {0, 0, 0}, crisp_med);
    add_cam(2, {R + 0.01, 0.01, 0.0}, {0, 0, 0}, crisp_high);
    add_cam(3, {0.0, 0.0, R}, {0, 0, 0}, blurry_img);
    add_cam(4, {-R, 0.0, 0.0}, {0, 0, 0}, crisp_high);
    add_cam(5, {0.0, 0.0, -R}, {0, 0, 0}, crisp_high);
    add_cam(6, {R * 0.707, 0.0, R * 0.707}, {0, 0, 0}, crisp_high);
    add_cam(7, {-R * 0.707, 0.0, R * 0.707}, {0, 0, 0}, crisp_high);
    add_cam(8, {-R * 0.707, 0.0, -R * 0.707}, {0, 0, 0}, crisp_high);

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = true;
    opts.min_sharpness_ratio = 0.50f;
    opts.spatial_select = true;
    opts.max_overlap_pct = 75.0f;

    std::unordered_map<uint32_t, float> cache;
    const auto prop = proposeDatasetKeyframes(snap, opts, &cache);
    EXPECT_EQ(prop.total_keyframes, 8u);
    EXPECT_EQ(cache.size(), 8u);
    EXPECT_GE(prop.blurry_rejected, 1u);
    EXPECT_GT(prop.median_sharpness, 0.0f);

    const std::unordered_set<uint32_t> kept(prop.selected_camera_ids.begin(), prop.selected_camera_ids.end());
    EXPECT_FALSE(kept.contains(3u)); // blurry frame rejected
    EXPECT_TRUE(kept.contains(2u));  // sharper of the overlapping pair wins
    EXPECT_FALSE(kept.contains(1u)); // less-sharp duplicate at same pose skipped

    // Verify target_max_frames = 4 selects exactly 4 well-spread cameras and honors buildLoadedSceneFromSnapshot().
    opts.target_max_frames = 4;
    const auto prop4 = proposeDatasetKeyframes(snap, opts, &cache);
    EXPECT_EQ(prop4.proposed_keyframes, 4u);
    EXPECT_EQ(prop4.selected_camera_ids.size(), 4u);

    const auto handoff = buildLoadedSceneFromSnapshot(snap, root / "handoff", {}, opts, &cache);
    EXPECT_EQ(handoff.camera_count, 4u);
}

TEST(SlamQualityPolish, ProposeDatasetKeyframesGroupsDualLensRigPairsAtomically) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_propose_rig_pairs";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    auto make_tex = [](bool sharp) {
        auto t = lfs::core::Tensor::empty({64, 64, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* p = t.ptr<uint8_t>();
        for (int y = 0; y < 64; ++y) {
            for (int x = 0; x < 64; ++x) {
                const uint8_t v = sharp ? ((((x / 2) + (y / 2)) & 1) ? 240 : 15) : 128;
                const size_t idx = (size_t(y) * 64 + size_t(x)) * 3;
                p[idx] = p[idx + 1] = p[idx + 2] = v;
            }
        }
        return t;
    };
    const auto sharp_rgb = make_tex(true);
    const auto flat_rgb = make_tex(false);

    Snapshot snap;
    snap.lens_count = 2;
    snap.image_width = 64;
    snap.image_height = 64;
    for (uint64_t pair = 0; pair < 4; ++pair) {
        const bool is_blurry_pair = (pair == 1);
        for (unsigned lens = 0; lens < 2; ++lens) {
            const uint32_t id = static_cast<uint32_t>(pair * 2 + lens + 1);
            const auto p = root / std::format("rig_{}_{}.jpg", pair, lens);
            lfs::core::save_image_u8(p, is_blurry_pair ? flat_rgb : sharp_rgb, 95);
            CameraSample c;
            c.id = id;
            c.pair_index = pair;
            c.lens_index = lens;
            c.rotation = glm::dmat3(1.0);
            c.center = glm::dvec3(double(pair) * 2.0, 0.0, 0.0);
            c.image_path = p;
            c.image_width = 64;
            c.image_height = 64;
            c.colmap_model_id = 5;
            c.colmap_width = 64;
            c.colmap_height = 64;
            c.colmap_params = {30.0, 30.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
            c.image_rgb = is_blurry_pair ? flat_rgb : sharp_rgb;
            snap.cameras.push_back(std::move(c));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = true;
    opts.min_sharpness_ratio = 0.50f;
    opts.spatial_select = false;
    const auto prop = proposeDatasetKeyframes(snap, opts);
    EXPECT_EQ(prop.total_keyframes, 4u);
    EXPECT_EQ(prop.blurry_rejected, 1u);
    EXPECT_EQ(prop.proposed_keyframes, 3u);
    EXPECT_EQ(prop.selected_camera_ids.size(), 6u); // 3 pairs * 2 lenses
    const std::unordered_set<uint32_t> kept(prop.selected_camera_ids.begin(), prop.selected_camera_ids.end());
    EXPECT_FALSE(kept.contains(3u));
    EXPECT_FALSE(kept.contains(4u));
}

TEST(SlamQualityPolish, ZeroCopyInMemoryHandoffSupplementsSparseBackgroundLandmarks) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_zerocopy_sparse_bg";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    auto rgb = lfs::core::Tensor::full({48, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    Snapshot snap;
    snap.image_width = 64;
    snap.image_height = 48;
    snap.fx = 50.0;
    snap.fy = 50.0;
    snap.cx = 31.5;
    snap.cy = 23.5;
    for (uint32_t i = 0; i < 3; ++i) {
        const auto p = root / std::format("c_{}.jpg", i);
        lfs::core::save_image_u8(p, rgb, 90);
        CameraSample c;
        c.id = i + 1;
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i) * 0.5, 0.0, 0.0);
        c.image_path = p;
        c.image_width = 64;
        c.image_height = 48;
        snap.cameras.push_back(std::move(c));
    }

    constexpr size_t kDense = 1000;
    std::vector<float> d_pts(kDense * 3), d_col(kDense * 3, 0.5f), d_nrm(kDense * 3, 0.0f);
    for (size_t i = 0; i < kDense; ++i) {
        d_pts[3 * i + 0] = float(i % 20) * 0.05f;
        d_pts[3 * i + 1] = float((i / 20) % 20) * 0.05f;
        d_pts[3 * i + 2] = 1.5f + float(i / 400) * 0.05f;
        d_nrm[3 * i + 2] = -1.0f;
    }
    snap.depth_points = lfs::core::Tensor::from_vector(d_pts, {kDense, 3}, lfs::core::Device::CPU);
    snap.depth_colors = lfs::core::Tensor::from_vector(d_col, {kDense, 3}, lfs::core::Device::CPU);
    snap.depth_normals = lfs::core::Tensor::from_vector(d_nrm, {kDense, 3}, lfs::core::Device::CPU);

    // 4 well-triangulated far-background sparse landmarks beyond dense depth range (z = 4.0)
    std::vector<float> s_pts, s_col, s_par;
    std::vector<int32_t> s_trk;
    for (int i = 0; i < 4; ++i) {
        s_pts.insert(s_pts.end(), {0.5f + float(i) * 0.02f, 0.0f, 4.0f});
        s_col.insert(s_col.end(), {0.2f, 0.8f, 0.2f});
        s_trk.push_back(8);
        s_par.push_back(5.0f);
    }
    snap.points = lfs::core::Tensor::from_vector(s_pts, {4, 3}, lfs::core::Device::CPU);
    snap.colors = lfs::core::Tensor::from_vector(s_col, {4, 3}, lfs::core::Device::CPU);
    snap.point_track_lengths = lfs::core::Tensor::from_vector(s_trk, {4}, lfs::core::Device::CPU);
    snap.point_parallax_deg = lfs::core::Tensor::from_vector(s_par, {4}, lfs::core::Device::CPU);

    PointCloudPruneOptions prune_opts;
    prune_opts.enable_geometry_pruning = false;
    const auto handoff = buildLoadedSceneFromSnapshot(snap, root / "cache", prune_opts);
    EXPECT_EQ(handoff.point_count, kDense + 4u);
}

TEST(SlamQualityPolish, InMemoryHandoffAttachesTrackedSfmCloudForVisualDepthOnly) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_inmem_tracked_sfm_cloud";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    auto rgb = lfs::core::Tensor::full({48, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    auto make_base_snap = [&]() {
        Snapshot snap;
        snap.image_width = 64;
        snap.image_height = 48;
        snap.fx = 50.0;
        snap.fy = 50.0;
        snap.cx = 31.5;
        snap.cy = 23.5;

        // 4 multi-view landmarks (observed by all 3 cameras, ids 101..104) + 1 single-view landmark (id 105).
        std::vector<float> s_pts, s_col, s_par;
        std::vector<int32_t> s_trk;
        auto lm_ids = std::make_shared<std::vector<uint64_t>>();
        const std::array<glm::dvec3, 5> world_lms = {
            glm::dvec3{0.2, -0.1, 3.0},
            glm::dvec3{0.4, 0.1, 3.2},
            glm::dvec3{0.6, -0.2, 3.4},
            glm::dvec3{0.8, 0.2, 3.6},
            glm::dvec3{0.5, 0.0, 3.8},
        };
        for (size_t k = 0; k < world_lms.size(); ++k) {
            s_pts.insert(s_pts.end(), {float(world_lms[k].x), float(world_lms[k].y), float(world_lms[k].z)});
            s_col.insert(s_col.end(), {0.2f, 0.8f, 0.2f});
            s_trk.push_back(k < 4 ? 3 : 1);
            s_par.push_back(5.0f);
            lm_ids->push_back(101u + k);
        }
        snap.points = lfs::core::Tensor::from_vector(s_pts, {5, 3}, lfs::core::Device::CPU);
        snap.colors = lfs::core::Tensor::from_vector(s_col, {5, 3}, lfs::core::Device::CPU);
        snap.point_track_lengths = lfs::core::Tensor::from_vector(s_trk, {5}, lfs::core::Device::CPU);
        snap.point_parallax_deg = lfs::core::Tensor::from_vector(s_par, {5}, lfs::core::Device::CPU);
        snap.point_ids = lm_ids;

        for (uint32_t i = 0; i < 3; ++i) {
            const auto p = root / std::format("c_{}.jpg", i);
            if (!fs::exists(p))
                lfs::core::save_image_u8(p, rgb, 90);
            CameraSample c;
            c.id = i + 1;
            c.rotation = glm::dmat3(1.0);
            c.center = glm::dvec3(double(i) * 0.4, 0.0, 0.0);
            c.image_path = p;
            c.image_width = 64;
            c.image_height = 48;
            auto obs = std::make_shared<SparseFeatureObservations>();
            obs->width = 64;
            obs->height = 48;
            for (size_t k = 0; k < world_lms.size(); ++k) {
                if (k == 4 && i > 0)
                    continue; // single-view landmark observed only by cam 0
                const glm::dvec3 pc = world_lms[k] - c.center;
                const double u = snap.fx * (pc.x / pc.z) + snap.cx;
                const double v = snap.fy * (pc.y / pc.z) + snap.cy;
                obs->observations.push_back(SparseFeatureObservation{u, v, 101u + k});
            }
            c.sparse_observations = obs;
            snap.cameras.push_back(std::move(c));
        }
        return snap;
    };

    PointCloudPruneOptions prune_opts;
    prune_opts.enable_geometry_pruning = false;

    // 1. Visual depth + sparse supplement: tracked_sfm_cloud contains ONLY the 4 multi-view landmarks (obs >= 2).
    {
        auto snap = make_base_snap();
        constexpr size_t kDense = 1000;
        std::vector<float> d_pts(kDense * 3), d_col(kDense * 3, 0.5f), d_nrm(kDense * 3, 0.0f);
        for (size_t i = 0; i < kDense; ++i) {
            d_pts[3 * i + 0] = float(i % 20) * 0.05f;
            d_pts[3 * i + 1] = float((i / 20) % 20) * 0.05f;
            d_pts[3 * i + 2] = 1.5f + float(i / 400) * 0.05f;
            d_nrm[3 * i + 2] = -1.0f;
        }
        snap.depth_points = lfs::core::Tensor::from_vector(d_pts, {kDense, 3}, lfs::core::Device::CPU);
        snap.depth_colors = lfs::core::Tensor::from_vector(d_col, {kDense, 3}, lfs::core::Device::CPU);
        snap.depth_normals = lfs::core::Tensor::from_vector(d_nrm, {kDense, 3}, lfs::core::Device::CPU);

        const auto handoff = buildLoadedSceneFromSnapshot(snap, root / "visual_depth", prune_opts);
        const auto& scene = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
        ASSERT_NE(scene.point_cloud, nullptr);
        ASSERT_NE(scene.point_cloud->tracked_sfm_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->tracked_sfm_cloud->size(), 4u);
    }

    // 2. Metric LiDAR cloud: tracked_sfm_cloud stays nullptr (LiDAR stays isolated from DA3 TSDF seeding).
    {
        auto snap = make_base_snap();
        snap.lidar_rmse_m = 0.025;
        constexpr size_t kDense = 1000;
        std::vector<float> d_pts(kDense * 3, 2.0f), d_nrm(kDense * 3, 0.0f);
        for (size_t i = 0; i < kDense; ++i) {
            d_pts[3 * i + 0] = float(i % 20) * 0.05f;
            d_pts[3 * i + 1] = float((i / 20) % 20) * 0.05f;
            d_pts[3 * i + 2] = 1.5f + float(i / 400) * 0.05f;
            d_nrm[3 * i + 2] = -1.0f;
        }
        snap.depth_points = lfs::core::Tensor::from_vector(d_pts, {kDense, 3}, lfs::core::Device::CPU);
        snap.depth_colors = lfs::core::Tensor::full({kDense, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        snap.depth_normals = lfs::core::Tensor::from_vector(d_nrm, {kDense, 3}, lfs::core::Device::CPU);

        const auto handoff = buildLoadedSceneFromSnapshot(snap, root / "lidar_depth", prune_opts);
        const auto& scene = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->tracked_sfm_cloud, nullptr);
    }

    // 3. Sparse-only visual handoff (no depth cloud): tracked_sfm_cloud stays nullptr.
    {
        auto snap = make_base_snap();
        const auto handoff = buildLoadedSceneFromSnapshot(snap, root / "sparse_only", prune_opts);
        const auto& scene = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
        ASSERT_NE(scene.point_cloud, nullptr);
        EXPECT_EQ(scene.point_cloud->tracked_sfm_cloud, nullptr);
    }
}

namespace {
    // Frames selected from a drive of 100 s sampled at 6 fps, with an automatic target of 201 frames.
    std::vector<double> selectDriveTimes(const std::string& name, const std::function<glm::dvec3(double)>& position) {
        using namespace lfs::slam;
        namespace fs = std::filesystem;
        const auto root = fs::temp_directory_path() / name;
        std::error_code ec;
        fs::remove_all(root, ec);
        fs::create_directories(root);
        const auto image = root / "frame.jpg";
        lfs::core::save_image_u8(image, lfs::core::Tensor::full({48, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8), 90);
        const auto video = root / "clip.mp4";
        std::ofstream(video, std::ios::binary) << "placeholder";

        Snapshot snap;
        snap.source_video_path = video;
        snap.image_width = 64;
        snap.image_height = 48;
        snap.fx = snap.fy = 32.0;
        snap.cx = 31.5;
        snap.cy = 23.5;
        glm::dvec3 forward(0.0, 0.0, 1.0);
        for (size_t i = 0; i <= 600; ++i) {
            const double t = double(i) / 6.0;
            CameraSample sample;
            sample.id = uint32_t(i);
            sample.timestamp = sample.source_local_timestamp = t;
            sample.source_pts = int64_t(i) * 1000;
            sample.center = position(t);
            const glm::dvec3 motion = position(t + 0.01) - sample.center;
            if (glm::length(motion) > 1e-9)
                forward = glm::normalize(motion);
            const glm::dvec3 right = glm::normalize(glm::cross(glm::dvec3(0.0, 1.0, 0.0), forward));
            sample.rotation = glm::dmat3(right, glm::cross(forward, right), forward);
            sample.source_image_path = image;
            sample.image_width = 64;
            sample.image_height = 48;
            sample.sharpness = 80.0f;
            snap.trajectory.push_back(sample);
            if (i % 12 == 0) {
                sample.id = uint32_t(snap.cameras.size() + 1);
                sample.is_slam_keyframe = true;
                sample.image_path = image;
                snap.cameras.push_back(sample);
            }
        }
        DatasetFrameSelectionOptions options;
        options.enabled = true;
        options.sharp_only = true;
        options.spatial_select = true;
        options.target_max_frames = 0;
        options.default_export_fps = 2.0f;
        const auto proposal = proposeDatasetKeyframes(snap, options);
        const std::unordered_set<uint32_t> selected(proposal.selected_camera_ids.begin(), proposal.selected_camera_ids.end());
        std::vector<double> times;
        for (const auto& camera : collectDatasetCandidateCameras(snap))
            if (selected.contains(camera.id))
                times.push_back(camera.timestamp);
        std::ranges::sort(times);
        fs::remove_all(root, ec);
        return times;
    }
} // namespace

TEST(SlamQualityPolish, RepeatedLapsShareTheWholeFrameBudget) {
    // Four laps over the same ground. Later laps see what the first one saw, which must not leave
    // half of the frame budget unused.
    const auto times = selectDriveTimes("lfs_test_select_laps", [](const double t) {
        const double phi = 2.0 * std::numbers::pi * t / 25.0;
        return glm::dvec3(60.0 * std::sin(phi) + 0.01 * t, 0.0, 25.0 * (1.0 - std::cos(phi)));
    });
    EXPECT_GE(times.size(), 185u);
    EXPECT_LE(times.size(), 201u);
    // Every eighth of the oval gets its share, whichever lap the frames come from.
    for (int part = 0; part < 8; ++part) {
        const auto in_part = std::ranges::count_if(times, [&](const double t) { return int(std::fmod(t, 25.0) / 3.125) == part; });
        EXPECT_GE(in_part, 12) << "part " << part;
    }
    for (int lap = 0; lap < 4; ++lap)
        RecordProperty("lap" + std::to_string(lap), int(std::ranges::count_if(times, [&](const double t) { return int(t / 25.0) == lap; })));
}

TEST(SlamQualityPolish, OneWayDriveSpreadsFramesByDistance) {
    // Half the time standing still: those views add nothing and must not take part of the budget.
    const auto times = selectDriveTimes("lfs_test_select_pause", [](const double t) {
        return glm::dvec3(0.0, 0.0, 4.0 * (std::min(t, 25.0) + std::max(0.0, t - 75.0)));
    });
    EXPECT_GE(times.size(), 90u);
    EXPECT_LE(times.size(), 201u);
    EXPECT_LE(std::ranges::count_if(times, [](const double t) { return t > 26.0 && t < 74.0; }), 5);
}

TEST(SlamColmapExport, OverlappingSubmapsOfferEachVideoExposureOnce) {
    using namespace lfs::slam;
    lfs::test::licht::TemporaryDirectory dir;
    Snapshot snap;
    snap.source_video_path = dir.path / "clip.mp4";
    std::ofstream(snap.source_video_path).put('x');
    CameraSample frame;
    frame.source_pts = 100;
    frame.video_stream_index = 0;
    frame.id = 1;
    frame.starts_segment = true;
    snap.cameras.push_back(frame);
    frame.id = 2;
    frame.starts_segment = false;
    frame.is_slam_keyframe = true;
    snap.cameras.push_back(frame);
    frame.id = 3;
    frame.video_stream_index = 1;
    snap.cameras.push_back(frame);
    frame.id = 4;
    frame.source_video_index = 1;
    frame.source_video_path = snap.source_video_path;
    snap.cameras.push_back(frame);

    ASSERT_EQ(collectDatasetCandidateCameras(snap).size(), 4u);
    snap.submap_merge_summary.valid = true;
    snap.submap_merge_summary.submaps_merged = 2;
    const auto cameras = collectDatasetCandidateCameras(snap);
    ASSERT_EQ(cameras.size(), 3u);
    EXPECT_EQ(cameras[0].id, 2u);
    EXPECT_TRUE(cameras[0].starts_segment);
    EXPECT_EQ(cameras[1].id, 3u);
    EXPECT_EQ(cameras[2].id, 4u);
    EXPECT_FALSE(snap.cameras[1].starts_segment);

    snap.cameras = {cameras.front()};
    frame = snap.cameras.front();
    frame.is_slam_keyframe = false;
    frame.video_stream_index = -1; // Tracked poses inherit the stream from the clip keyframe.
    snap.trajectory = {frame, frame};
    frame.source_pts = 200;
    frame.timestamp = 1.0;
    snap.trajectory.push_back(frame);
    snap.trajectory.push_back(frame);
    const auto tracked = collectDatasetCandidateCameras(snap);
    ASSERT_EQ(tracked.size(), 2u);
    EXPECT_TRUE(tracked[0].is_slam_keyframe);
    EXPECT_EQ(tracked[0].id, 2u);
    EXPECT_EQ(tracked[1].source_pts, 200);
    EXPECT_EQ(snap.trajectory.size(), 4u);
}

TEST(SlamQualityPolish, PostHocTrajectorySelectionMatchesLsfmDefaultAndCustomTarget) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_posthoc_traj_select";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    auto rgb = lfs::core::Tensor::full({48, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    // Create a placeholder source video file path so video-capture Auto ~2 fps budgeting activates,
    // while each tracked sample points to a real source image file for zero-ffmpeg verification.
    const auto fake_video = root / "clip.mp4";
    {
        std::ofstream ofs(fake_video, std::ios::binary);
        ofs << "placeholder";
    }

    Snapshot snap;
    snap.source_video_path = fake_video;
    snap.image_width = 64;
    snap.image_height = 48;
    snap.fx = 50.0;
    snap.fy = 50.0;
    snap.cx = 31.5;
    snap.cy = 23.5;

    // 60 tracked trajectory samples spanning 10.0 s (6 fps) along a 360-deg orbit,
    // with only 4 SLAM keyframes (1 of which is blurry) and 5 blurry trajectory frames.
    constexpr size_t kTracked = 60;
    for (size_t i = 0; i < kTracked; ++i) {
        const auto img_path = root / std::format("trk_{:03}.jpg", i);
        lfs::core::save_image_u8(img_path, rgb, 90);
        const double t = (double(i) / double(kTracked - 1)) * 10.0;
        const double ang = (double(i) / double(kTracked)) * 2.0 * 3.141592653589793;
        const glm::dvec3 center(2.0 * std::cos(ang), 0.0, 2.0 * std::sin(ang));
        const glm::dvec3 fwd = glm::normalize(-center);
        const glm::dvec3 up(0.0, -1.0, 0.0);
        const glm::dvec3 right = glm::normalize(glm::cross(up, fwd));
        const glm::dvec3 down = glm::cross(fwd, right);
        glm::dmat3 rot(1.0);
        rot[0] = right;
        rot[1] = down;
        rot[2] = fwd;

        const bool is_blurry = (i == 0 || i == 10 || i == 20 || i == 30 || i == 40);
        CameraSample tr;
        tr.id = static_cast<uint32_t>(i);
        tr.timestamp = t;
        tr.source_local_timestamp = t;
        tr.source_pts = static_cast<int64_t>(i * 1000);
        tr.rotation = rot;
        tr.center = center;
        tr.source_image_path = img_path;
        tr.image_width = 64;
        tr.image_height = 48;
        tr.sharpness = is_blurry ? 20.0f : 80.0f;
        snap.trajectory.push_back(tr);

        if (i == 0 || i == 15 || i == 30 || i == 45) {
            CameraSample kf = tr;
            kf.id = static_cast<uint32_t>(snap.cameras.size() + 1);
            kf.is_slam_keyframe = true;
            kf.image_path = img_path;
            snap.cameras.push_back(std::move(kf));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = true;
    opts.min_sharpness_ratio = 0.70f;
    opts.spatial_select = true;
    opts.max_overlap_pct = 85.0f;
    opts.target_max_frames = 0; // Auto (~2 fps * 10 s = 20 frames)
    opts.default_export_fps = 2.0f;

    const auto prop_auto = proposeDatasetKeyframes(snap, opts);
    EXPECT_EQ(prop_auto.total_keyframes, kTracked);
    EXPECT_EQ(prop_auto.total_tracked_frames, kTracked);
    EXPECT_EQ(prop_auto.auto_target_frames, 20u);
    EXPECT_EQ(prop_auto.blurry_rejected, 5u);
    EXPECT_GE(prop_auto.proposed_keyframes, 12u);
    EXPECT_LE(prop_auto.proposed_keyframes, 20u);
    // Blurry keyframe id=1 (i=0) must be rejected even though it is a SLAM keyframe.
    const std::unordered_set<uint32_t> auto_kept(
        prop_auto.selected_camera_ids.begin(), prop_auto.selected_camera_ids.end());
    EXPECT_FALSE(auto_kept.contains(1u));

    // User-specified post-hoc count = 35 (> 4 SLAM keyframes!) must return exactly 35 sharp frames.
    opts.target_max_frames = 35;
    const auto prop_35 = proposeDatasetKeyframes(snap, opts);
    EXPECT_EQ(prop_35.proposed_keyframes, 35u);
    EXPECT_EQ(prop_35.selected_camera_ids.size(), 35u);

    // Every tracked frame is masked by its own capture frame, not by its clip's first keyframe.
    const auto masks = std::make_shared<CaptureMaskSpec>();
    snap.source_clocks = {{.start_frame = 100, .fps = 30.0}};
    snap.capture_masks = masks;
    std::unordered_map<std::string, size_t> masked_column;
    for (size_t i = 0; i < snap.trajectory.size(); ++i) {
        auto& sample = snap.trajectory[i];
        sample.source_image_width = 64;
        sample.source_image_height = 48;
        auto valid = lfs::core::Tensor::full({48, 64}, 255, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        for (size_t y = 0; y < 48; ++y)
            valid.ptr<uint8_t>()[y * 64 + i] = 0;
        masks->frame_valid_masks[0][snap.source_clocks[0].at(sample.source_local_timestamp)].valid = valid;
        if (i % 15 != 0)
            masked_column[lfs::core::path_to_utf8(sample.source_image_path)] = i;
    }
    const auto handoff = buildLoadedSceneFromSnapshot(snap, root / "handoff_35", {}, opts);
    EXPECT_EQ(handoff.camera_count, 35u);
    const auto& cameras = std::get<lfs::io::LoadedScene>(handoff.load_result.data).cameras;
    size_t checked = 0;
    for (const auto& camera : cameras) {
        const auto column = masked_column.find(lfs::core::path_to_utf8(camera->image_path()));
        if (column == masked_column.end())
            continue;
        ++checked;
        const auto [data, w, h, c] = lfs::core::load_image(camera->mask_path());
        ASSERT_NE(data, nullptr);
        ASSERT_EQ(w, 64);
        const size_t x = column->second;
        EXPECT_EQ(data[(24 * 64 + x) * size_t(c)], 0);
        EXPECT_EQ(data[(24 * 64 + (x + 32) % 64) * size_t(c)], 255);
        lfs::core::free_image(data);
    }
    EXPECT_GE(checked, 30u);

    // The tracker can mark a restart on the trajectory while publishing
    // the refined pose for that exposure separately as a keyframe.
    snap.trajectory[15].starts_segment = true;
    snap.trajectory[30].starts_segment = true;
    snap.trajectory[30].source_pts = INT64_MIN; // Match this image by timestamp.
    snap.cameras[3].starts_segment = true;
    const auto candidates = collectDatasetCandidateCameras(snap);
    ASSERT_EQ(candidates.size(), kTracked);
    for (size_t i : {15u, 30u, 45u}) {
        EXPECT_EQ(candidates[i].id, snap.cameras[i / 15].id);
        EXPECT_TRUE(candidates[i].starts_segment);
        EXPECT_FALSE(candidates[i - 1].starts_segment);
    }
    EXPECT_FALSE(snap.cameras[1].starts_segment);
    EXPECT_FALSE(snap.trajectory[45].starts_segment);
}

TEST(SlamColmapExport, RollingShutterMotionStopsAtOmittedTrajectoryRestarts) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory dir("lfs-motion-restart");
    Snapshot snap;
    snap.image_width = 64;
    snap.image_height = 48;
    snap.fx = snap.fy = 50.0;
    snap.cx = 31.5;
    snap.cy = 23.5;
    snap.rolling_shutter_readout_s = 0.012;
    const auto rgb = lfs::core::Tensor::full({48, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    // Each segment moves at 0.1 units/s. The jump at frame 4 is not camera motion.
    for (uint32_t i = 0; i < 10; ++i) {
        CameraSample sample;
        sample.id = i;
        sample.timestamp = i * 0.1;
        sample.center.x = 0.1 * sample.timestamp + (i >= 4 ? 10.0 : 0.0);
        sample.starts_segment = i == 4 || i == 9;
        sample.sharpness = (i == 4 || i == 5) ? 1.0f : 80.0f;
        sample.source_image_path = dir.path / std::format("{}.jpg", i);
        sample.image_width = 64;
        sample.image_height = 48;
        lfs::core::save_image_u8(sample.source_image_path, rgb, 90);
        if (i == 6) {
            sample.has_velocity_camera = true;
            sample.velocity_camera.x = 1.25;
        }
        snap.trajectory.push_back(sample);
        if (i != 4 && i != 5) {
            sample.is_slam_keyframe = true;
            sample.starts_segment = false;
            snap.cameras.push_back(sample);
        }
    }

    // Reject the first two frames of the second segment. Keep measured velocity
    // on the next exposure and leave the final, isolated pose without an estimate.
    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.spatial_select = false;
    opts.target_max_frames = 10;
    const auto selected = proposeDatasetKeyframes(snap, opts);
    ASSERT_EQ(selected.proposed_keyframes, 8u);
    EXPECT_EQ(selected.blurry_rejected, 2u);
    const std::array<double, 8> expected{0.1, 0.1, 0.1, 0.1, 1.25, 0.1, 0.1, 0.0};
    const auto rs = buildLoadedSceneFromSnapshot(snap, dir.path / "handoff", {}, opts);
    const auto& views = std::get<lfs::io::LoadedScene>(rs.load_result.data).cameras;
    ASSERT_EQ(views.size(), expected.size());
    for (size_t i = 0; i < views.size(); ++i)
        EXPECT_NEAR(views[i]->rolling_shutter().velocity_camera[0], expected[i], 1e-5) << i;

    // Keyframe-only export reads the tracker's shared history. The last restart
    // belongs to the final keyframe despite a 1 ms timestamp difference.
    auto history = std::make_shared<RevisionedBuffer<TrackedCameraPose>>();
    for (const auto& frame : snap.trajectory) {
        TrackedCameraPose pose;
        pose.timestamp = frame.timestamp + 0.001;
        pose.starts_segment = frame.starts_segment;
        history->upsert(frame.id, pose, 1);
    }
    snap.trajectory.clear();
    snap.trajectory_history = history;
    const auto disk = dir.path / "export";
    exportColmapDataset(snap, disk);
    std::ifstream input(lfs::core::native_fs::native_path(disk / "sparse" / "0" / "rolling-shutter.json"));
    ASSERT_TRUE(input);
    const auto doc = nlohmann::json::parse(input);
    const auto& exported = doc.at("views");
    ASSERT_EQ(exported.size(), expected.size());
    for (size_t i = 0; i < exported.size(); ++i)
        EXPECT_NEAR(exported[i].at("velocity_camera")[0].get<double>(), expected[i], 1e-5) << i;
}

TEST(SlamQualityPolish, RigSeedMatchesSingleLensDensityAndKeepsNearLandmarks) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory root("lfs-rig-seed-parity");
    const auto image = root.path / "view.jpg";
    lfs::core::save_image_u8(image, lfs::core::Tensor::full({64, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8), 90);

    Snapshot snap;
    snap.image_width = snap.image_height = 64;
    snap.fx = snap.fy = 30.0;
    snap.cx = snap.cy = 32.0;
    for (uint32_t i = 0; i < 4; ++i) {
        CameraSample c;
        c.id = i;
        c.pair_index = i / 2;
        c.lens_index = i % 2;
        c.center = {double(i / 2), 0.0, 0.0};
        c.source_image_path = image;
        c.image_width = c.image_height = c.colmap_width = c.colmap_height = 64;
        c.colmap_model_id = 5;
        c.colmap_params = {30.0, 30.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
        snap.cameras.push_back(c);
    }
    // Exceeds the 360k dense pruning budget so both flat-ratio pruning and near-landmark retention run.
    constexpr size_t kSide = 650;
    std::vector<float> points, normals, near_points, tracks_parallax;
    points.reserve(kSide * kSide * 3);
    normals.reserve(kSide * kSide * 3);
    for (size_t i = 0; i < kSide * kSide; ++i) {
        points.insert(points.end(), {float(i % kSide) * 0.004f - 1.3f, float(i / kSide) * 0.004f - 1.3f, 2.0f});
        normals.insert(normals.end(), {0.0f, 0.0f, -1.0f});
    }
    snap.depth_points = lfs::core::Tensor::from_vector(points, {kSide * kSide, 3}, lfs::core::Device::CPU);
    snap.depth_normals = lfs::core::Tensor::from_vector(normals, {kSide * kSide, 3}, lfs::core::Device::CPU);
    snap.depth_colors = lfs::core::Tensor::full({kSide * kSide, 3}, 0.5f, lfs::core::Device::CPU);
    // A well-triangulated object next to the path, inside the range the plain supplement drops.
    constexpr size_t kNear = 600;
    for (size_t i = 0; i < kNear; ++i) {
        near_points.insert(near_points.end(), {0.5f + float(i % 20) * 0.015f, float(i / 20) * 0.015f - 0.2f, 0.4f});
        tracks_parallax.push_back(8.0f);
    }
    snap.points = lfs::core::Tensor::from_vector(near_points, {kNear, 3}, lfs::core::Device::CPU);
    snap.colors = lfs::core::Tensor::full({kNear, 3}, 0.5f, lfs::core::Device::CPU);
    snap.point_track_lengths = lfs::core::Tensor::full({kNear}, 8, lfs::core::Device::CPU, lfs::core::DataType::Int32);
    snap.point_parallax_deg = lfs::core::Tensor::from_vector(tracks_parallax, {kNear}, lfs::core::Device::CPU);

    snap.lens_count = 1;
    const auto single = buildLoadedSceneFromSnapshot(snap, root.path / "single");
    snap.lens_count = 2;
    const auto rig = buildLoadedSceneFromSnapshot(snap, root.path / "rig");
    EXPECT_EQ(rig.point_count, single.point_count);

    auto without_near = snap;
    without_near.points = {};
    const auto dense_only = buildLoadedSceneFromSnapshot(without_near, root.path / "dense");
    EXPECT_LT(dense_only.point_count, kSide * kSide);
    EXPECT_GT(dense_only.point_count, 10000u);
    EXPECT_GT(rig.point_count, dense_only.point_count + 100u);
}

TEST(SlamColmapExport, RigWritesEachFramesOwnOperatorMask) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory root("lfs-rig-frame-masks");
    const auto image = root.path / "view.jpg";
    lfs::core::save_image_u8(image, lfs::core::Tensor::full({64, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8), 90);

    // Frame 0 hides the top half of lens 2 and frame 30 the bottom half. Lens 1 has no operator.
    const auto masks = std::make_shared<CaptureMaskSpec>();
    constexpr size_t kHalf = CaptureMaskSpec::kAutomaticWords / 2;
    for (const uint64_t frame : {uint64_t{0}, uint64_t{30}}) {
        std::vector<uint64_t> words(CaptureMaskSpec::kAutomaticWords);
        std::fill_n(words.begin() + ptrdiff_t(frame ? kHalf : 0), kHalf, ~uint64_t{0});
        masks->automatic_masks[1].push_back({frame, std::move(words)});
    }
    Snapshot snap;
    snap.lens_count = 2;
    snap.fisheye = true;
    for (uint32_t i = 0; i < 4; ++i) {
        CameraSample c;
        c.id = i;
        c.pair_index = i / 2;
        c.lens_index = i % 2;
        c.center = {double(i / 2), 0.0, 0.0};
        c.source_image_path = image;
        c.source_frame_index = 30 * uint64_t(i / 2);
        c.source_image_width = c.source_image_height = c.colmap_width = c.colmap_height = 64;
        c.colmap_model_id = 5;
        c.colmap_params = {30.0, 30.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
        if (c.lens_index == 1)
            c.capture_masks = masks;
        snap.cameras.push_back(c);
    }
    exportColmapDataset(snap, root.path / "out", 100);
    const auto pixel = [&](const std::string& name, const size_t y) {
        const auto [data, w, h, c] = lfs::core::load_image(root.path / "out" / "masks" / name);
        EXPECT_NE(data, nullptr) << name;
        const int value = data ? data[(y * 64 + 32) * size_t(c)] : -1;
        lfs::core::free_image(data);
        return value;
    };
    EXPECT_EQ(pixel("rig_000000000000_lens2.png", 10), 0);
    EXPECT_EQ(pixel("rig_000000000000_lens2.png", 50), 255);
    EXPECT_EQ(pixel("rig_000000000001_lens2.png", 10), 255);
    EXPECT_EQ(pixel("rig_000000000001_lens2.png", 50), 0);
    EXPECT_EQ(pixel("rig_000000000001_lens1.png", 10), 255);

    // Also verify composition when source_mask_path already exists on disk (masks a left strip).
    const auto src_mask = root.path / "src_mask.png";
    auto src_img = lfs::core::Tensor::full({64, 64, 3}, 255, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    uint8_t* sp = src_img.ptr<uint8_t>();
    for (int y = 0; y < 64; ++y)
        for (int x = 0; x < 16; ++x)
            sp[(y * 64 + x) * 3] = sp[(y * 64 + x) * 3 + 1] = sp[(y * 64 + x) * 3 + 2] = 0;
    lfs::core::save_image_u8(src_mask, src_img);
    for (auto& c : snap.cameras)
        c.source_mask_path = src_mask;
    exportColmapDataset(snap, root.path / "out_composed", 100);
    const auto composed_px = [&](const std::string& name, const size_t x, const size_t y) {
        const auto [data, w, h, c] = lfs::core::load_image(root.path / "out_composed" / "masks" / name);
        EXPECT_NE(data, nullptr) << name;
        const int value = data ? data[(y * 64 + x) * size_t(c)] : -1;
        lfs::core::free_image(data);
        return value;
    };
    // Frame 0 lens 2: top half masked by automatic mask AND left strip masked by source_mask_path; bottom-right valid.
    EXPECT_EQ(composed_px("rig_000000000000_lens2.png", 40, 10), 0);
    EXPECT_EQ(composed_px("rig_000000000000_lens2.png", 8, 50), 0);
    EXPECT_EQ(composed_px("rig_000000000000_lens2.png", 40, 50), 255);

    // Corrupt source_mask_path must NOT silently discard the capture mask layer, and progress
    // callbacks must stay monotonic with completion reported only after white-mask backfill.
    const auto corrupt_mask = root.path / "corrupt_mask.png";
    {
        std::ofstream bad(lfs::core::native_fs::native_path(corrupt_mask), std::ios::binary);
        bad << "not-a-valid-png";
    }
    Snapshot fallback_snap = snap;
    for (auto& c : fallback_snap.cameras) {
        if (c.lens_index == 1) {
            c.source_mask_path = corrupt_mask; // Lens 2: corrupt source mask must fall back to capture mask layer.
        } else {
            c.source_mask_path.clear();
            c.capture_masks.reset(); // Lens 1: tests white-mask backfill completion before done == total.
        }
    }
    const auto out_fallback = root.path / "out_fallback";
    size_t prev_done = 0;
    bool saw_complete = false;
    bool backfill_complete_when_done = false;
    DatasetExportOptions exp_opts;
    exp_opts.progress = [&](const DatasetExportPhase phase, const size_t done, const size_t total) {
        if (phase != DatasetExportPhase::Masks)
            return;
        EXPECT_GE(done, prev_done);
        prev_done = done;
        if (total > 0 && done == total) {
            saw_complete = true;
            std::error_code ec;
            backfill_complete_when_done =
                lfs::core::native_fs::exists(out_fallback / "masks" / "rig_000000000000_lens1.png", ec) &&
                lfs::core::native_fs::exists(out_fallback / "masks" / "rig_000000000001_lens1.png", ec);
        }
    };
    exportColmapDataset(fallback_snap, out_fallback, 100, {}, nullptr, exp_opts);
    EXPECT_TRUE(saw_complete);
    EXPECT_TRUE(backfill_complete_when_done);
    const auto fb_px = [&](const std::string& name, const size_t y) {
        const auto [data, w, h, c] = lfs::core::load_image(out_fallback / "masks" / name);
        EXPECT_NE(data, nullptr) << name;
        const int value = data ? data[(y * 64 + 32) * size_t(c)] : -1;
        lfs::core::free_image(data);
        return value;
    };
    // Capture automatic mask must still be preserved despite corrupt source_mask_path.
    EXPECT_EQ(fb_px("rig_000000000000_lens2.png", 10), 0);
    EXPECT_EQ(fb_px("rig_000000000000_lens2.png", 50), 255);
    EXPECT_EQ(fb_px("rig_000000000001_lens2.png", 10), 255);
    EXPECT_EQ(fb_px("rig_000000000001_lens2.png", 50), 0);
    EXPECT_EQ(fb_px("rig_000000000000_lens1.png", 10), 255);
}

TEST(SlamQualityPolish, ProposeDatasetKeyframesPreservesDarkCorridorAcrossLightingTransitions) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_propose_corridor";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    Snapshot snap;
    snap.lens_count = 2;
    snap.image_width = 64;
    snap.image_height = 64;

    // 200 dual-lens rig pairs along a 70m walk (0.35m step):
    // - Pairs 0..59:   dark shaded corridor (sharpness ~8.0), with single blur dips at 15 and 40 (2.8)
    // - Pairs 60..149: bright sunlit courtyard (sharpness ~24.0), with single blur dips at 90 and 120 (8.0)
    // - Pairs 150..199: return dark shaded corridor (sharpness ~7.5), with single blur dip at 175 (2.8)
    constexpr size_t kPairs = 200;
    const auto dummy_rgb = lfs::core::Tensor::full({64, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const auto img_path = root / "dummy.jpg";
    lfs::core::save_image_u8(img_path, dummy_rgb, 90);
    const std::unordered_set<size_t> blur_pairs{15, 40, 90, 120, 175};
    for (size_t p = 0; p < kPairs; ++p) {
        float sharp = (p < 60) ? 8.0f : (p < 150 ? 24.0f : 7.5f);
        if (blur_pairs.contains(p))
            sharp = (p < 60 || p >= 150) ? 2.8f : 8.0f;
        for (unsigned lens = 0; lens < 2; ++lens) {
            CameraSample c;
            c.id = static_cast<uint32_t>(p * 2 + lens + 1);
            c.pair_index = p;
            c.lens_index = lens;
            c.timestamp = double(p) * 0.5;
            c.rotation = glm::dmat3(1.0);
            c.center = glm::dvec3(double(p) * 0.35, 0.0, 0.0);
            c.image_path = img_path;
            c.image_width = 64;
            c.image_height = 64;
            c.image_rgb = dummy_rgb;
            c.colmap_model_id = 5;
            c.colmap_width = 64;
            c.colmap_height = 64;
            c.colmap_params = {30.0, 30.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0};
            c.sharpness = sharp;
            snap.cameras.push_back(std::move(c));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = true;
    opts.min_sharpness_ratio = 0.80f;
    opts.spatial_select = true;
    opts.max_overlap_pct = 70.0f;

    const auto prop = proposeDatasetKeyframes(snap, opts);
    EXPECT_EQ(prop.total_keyframes, kPairs);
    ASSERT_EQ(prop.proposed_by_clip.size(), 1u);
    EXPECT_EQ(prop.proposed_by_clip.front(), prop.proposed_keyframes);
    EXPECT_EQ(prop.blurry_rejected, blur_pairs.size());

    std::vector<size_t> kept_pairs;
    for (const uint32_t id : prop.selected_camera_ids) {
        if ((id - 1) % 2 == 0)
            kept_pairs.push_back((id - 1) / 2);
    }
    std::sort(kept_pairs.begin(), kept_pairs.end());
    ASSERT_GE(kept_pairs.size(), 150u);

    // Every single blur dip must be rejected while both dark corridor sections remain well covered.
    const std::unordered_set<size_t> kept_set(kept_pairs.begin(), kept_pairs.end());
    for (const size_t bp : blur_pairs)
        EXPECT_FALSE(kept_set.contains(bp)) << "Blurry pair " << bp << " should have been rejected";

    size_t corridor1_kept = 0, corridor2_kept = 0;
    for (const size_t p : kept_pairs) {
        if (p < 60)
            ++corridor1_kept;
        else if (p >= 150)
            ++corridor2_kept;
    }
    EXPECT_GE(corridor1_kept, 50u);
    EXPECT_GE(corridor2_kept, 42u);

    // No multi-meter trajectory gap anywhere along the walk (including start/end).
    EXPECT_LE(kept_pairs.front(), 3u);
    EXPECT_GE(kept_pairs.back(), kPairs - 4u);
    for (size_t i = 1; i < kept_pairs.size(); ++i) {
        const double gap_m = double(kept_pairs[i] - kept_pairs[i - 1]) * 0.35;
        EXPECT_LE(gap_m, 1.5) << "Spatial gap between pairs " << kept_pairs[i - 1] << " and " << kept_pairs[i];
    }
}

TEST(SlamQualityPolish, ProposeDatasetKeyframesBridgesExtendedBlurGapsToPreserveTrajectoryCoverage) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_propose_gap_bridge";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    Snapshot snap;
    snap.lens_count = 1;
    snap.image_width = 64;
    snap.image_height = 64;

    // 80 frames along a 28m walk (0.35m step); frames 20..55 suffer an extended soft stretch
    // (sharpness oscillates between 2.0 and 5.0 against 20.0 outdoors) AND slider is high (1.15).
    constexpr size_t kFrames = 80;
    const auto dummy_rgb = lfs::core::Tensor::full({64, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const auto img_path = root / "dummy.jpg";
    lfs::core::save_image_u8(img_path, dummy_rgb, 90);
    for (size_t i = 0; i < kFrames; ++i) {
        CameraSample c;
        c.id = static_cast<uint32_t>(i + 1);
        c.timestamp = double(i) * 0.5;
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i) * 0.35, 0.0, 0.0);
        c.image_path = img_path;
        c.image_width = 64;
        c.image_height = 64;
        c.image_rgb = dummy_rgb;
        c.sharpness = (i >= 20 && i <= 55) ? (2.0f + float(i % 4)) : 20.0f;
        snap.cameras.push_back(std::move(c));
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = true;
    opts.min_sharpness_ratio = 1.15f; // Rejects almost everything in Step 1!
    opts.spatial_select = false;

    const auto prop = proposeDatasetKeyframes(snap, opts);
    ASSERT_GE(prop.selected_camera_ids.size(), 10u);
    std::vector<size_t> kept;
    for (const uint32_t id : prop.selected_camera_ids)
        kept.push_back(id - 1);
    std::sort(kept.begin(), kept.end());

    // Coverage guard must bridge the entire 28m walk including start, middle, and end.
    EXPECT_LE(double(kept.front()) * 0.35, 2.5);
    EXPECT_LE(double(kFrames - 1 - kept.back()) * 0.35, 2.5);
    for (size_t i = 1; i < kept.size(); ++i) {
        const double gap_m = double(kept[i] - kept[i - 1]) * 0.35;
        EXPECT_LE(gap_m, 3.0) << "Uncovered gap between frames " << kept[i - 1] << " and " << kept[i];
    }
}

TEST(SlamColmapExport, SynchronizedMultiVideoRigGroupsLensesPerInstantAndUsesTrackedPool) {
    namespace fs = std::filesystem;
    using namespace lfs::slam;
    const auto root = fs::temp_directory_path() / "lfs_test_synced_rig_export_pool";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    const auto dummy_rgb = lfs::core::Tensor::full({64, 64, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const auto img_path = root / "dummy.jpg";
    lfs::core::save_image_u8(img_path, dummy_rgb, 90);

    Snapshot snap;
    snap.lens_count = 3;
    snap.video_count = 3;
    snap.source_video_paths = {"left.mp4", "center.mp4", "right.mp4"};
    snap.image_width = 64;
    snap.image_height = 64;
    snap.fx = 50.0;
    snap.fy = 50.0;
    snap.cx = 32.0;
    snap.cy = 32.0;

    auto make_sample = [&](uint32_t id, uint64_t instant, unsigned lens, bool is_kf) {
        CameraSample cs;
        cs.id = id;
        cs.pair_index = instant;
        cs.lens_index = lens;
        cs.source_video_index = lens;
        cs.timestamp = double(instant) / 30.0;
        cs.sharpness = 25.0f;
        cs.is_slam_keyframe = is_kf;
        cs.rotation = glm::dmat3(1.0);
        cs.center = glm::dvec3(double(instant) * 0.15, double(lens) * 0.4, 0.0);
        cs.image_width = 64;
        cs.image_height = 64;
        cs.image_path = img_path;
        cs.image_rgb = dummy_rgb;
        return cs;
    };

    // 10 sparse keyframes in snap.cameras vs 30 synchronized instants in snap.tracked_rig_cameras.
    for (uint64_t f = 0; f < 30; ++f) {
        const bool is_kf = (f % 3 == 0);
        for (unsigned s = 0; s < 3; ++s) {
            const uint32_t sid = is_kf ? uint32_t(f * 3 + s + 1) : (0x80000000u | uint32_t(f * 3 + s));
            CameraSample cs = make_sample(sid, f, s, is_kf);
            if (is_kf)
                snap.cameras.push_back(cs);
            snap.tracked_rig_cameras.push_back(std::move(cs));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.use_tracked_trajectory = true;
    opts.sharp_only = true;
    opts.spatial_select = true;
    opts.target_max_frames = 15;

    const auto prop = proposeDatasetKeyframes(snap, opts);
    EXPECT_EQ(prop.total_keyframes, 30u);
    ASSERT_EQ(prop.selected_camera_ids.size(), 45u); // 15 instants * 3 lenses
    EXPECT_EQ(prop.proposed_keyframes, 15u);
    EXPECT_EQ(prop.proposed_by_clip, (std::vector<size_t>{15, 15, 15}));

    // Every selected instant must include all 3 synchronized lenses, and frame 0 must be preserved.
    std::unordered_map<uint64_t, uint8_t> instant_mask;
    size_t non_kf_count = 0;
    for (const uint32_t id : prop.selected_camera_ids) {
        const auto it = std::find_if(snap.tracked_rig_cameras.begin(), snap.tracked_rig_cameras.end(),
                                     [id](const CameraSample& c) { return c.id == id; });
        ASSERT_NE(it, snap.tracked_rig_cameras.end());
        instant_mask[it->pair_index] |= uint8_t(1u << it->lens_index);
        if (!it->is_slam_keyframe)
            ++non_kf_count;
    }
    EXPECT_EQ(instant_mask.size(), 15u);
    EXPECT_EQ(instant_mask[0], 0b111u);
    for (const auto& [inst, mask] : instant_mask)
        EXPECT_EQ(mask, 0b111u) << "instant " << inst;
    EXPECT_GT(non_kf_count, 0u);
    fs::remove_all(root, ec);
}

TEST(SlamQualityPolish, AutoDynamicMaskDisabledByDefault) {
    const lfs::slam::Options defaults;
    EXPECT_FALSE(defaults.auto_dynamic_mask);
}

TEST(SlamQualityPolish, ExportRefusesToOverwriteSourceImagesInOutputDir) {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_export_overlap_guard";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root / "images");

    const fs::path img0 = root / "images" / "frame_000001.jpg";
    const fs::path img1 = root / "images" / "frame_000002.jpg";
    {
        std::ofstream(img0, std::ios::binary) << "SOURCE_IMAGE_0";
        std::ofstream(img1, std::ios::binary) << "SOURCE_IMAGE_1";
    }

    lfs::slam::Snapshot state;
    state.lens_count = 1;
    state.image_width = 640;
    state.image_height = 480;
    state.fx = 500.0;
    state.fy = 500.0;
    state.cx = 320.0;
    state.cy = 240.0;

    lfs::slam::CameraSample cam0;
    cam0.id = 1;
    cam0.is_slam_keyframe = true;
    cam0.source_image_path = img0;
    cam0.image_path = img0;
    cam0.image_width = 640;
    cam0.image_height = 480;
    cam0.rotation = glm::dmat3(1.0);
    cam0.center = glm::dvec3(0.0, 0.0, 0.0);

    lfs::slam::CameraSample cam1 = cam0;
    cam1.id = 2;
    cam1.source_image_path = img1;
    cam1.image_path = img1;
    cam1.center = glm::dvec3(1.0, 0.0, 0.0);

    state.cameras = {cam0, cam1};

    EXPECT_THROW(lfs::slam::exportColmapDataset(state, root, 100), std::runtime_error);
    EXPECT_TRUE(fs::is_regular_file(img0));
    EXPECT_TRUE(fs::is_regular_file(img1));

    fs::remove_all(root, ec);
}

TEST(SlamQualityPolish, InMemoryHandoffPreservesDenseMetricLidarCloudAndVisualSidecar) {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_lidar_in_memory_handoff";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    // Write two tiny valid JPEG images so buildLoadedSceneFromSnapshot can inspect dimensions.
    auto dummy_rgb = lfs::core::Tensor::empty({24, 32, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(dummy_rgb.ptr<uint8_t>(), 128, 32 * 24 * 3);
    const fs::path img0 = root / "cam0.jpg";
    const fs::path img1 = root / "cam1.jpg";
    lfs::core::save_image_u8(img0, dummy_rgb, 90);
    lfs::core::save_image_u8(img1, dummy_rgb, 90);

    lfs::slam::Snapshot snap;
    snap.lens_count = 1;
    snap.lidar_rmse_m = 0.025;
    snap.image_width = 32;
    snap.image_height = 24;
    snap.fx = 24.0;
    snap.fy = 24.0;
    snap.cx = 16.0;
    snap.cy = 12.0;

    // 180m linear trajectory span (like a long castle-wall walk) where relative-span 0.012*R = 2.16m
    // would otherwise destroy >95% of flat ground points if geometry pruning were applied.
    lfs::slam::CameraSample cam0;
    cam0.id = 1;
    cam0.timestamp = 0.0;
    cam0.is_slam_keyframe = true;
    cam0.source_image_path = img0;
    cam0.image_path = img0;
    cam0.image_width = 32;
    cam0.image_height = 24;
    cam0.rotation = glm::dmat3(1.0);
    cam0.center = glm::dvec3(0.0, 0.0, 0.0);

    lfs::slam::CameraSample cam1 = cam0;
    cam1.id = 2;
    cam1.timestamp = 1.0;
    cam1.source_image_path = img1;
    cam1.image_path = img1;
    cam1.center = glm::dvec3(180.0, 0.0, 0.0);
    snap.cameras = {cam0, cam1};

    // 2,500 flat uniform-color ground surfels at 0.08m spacing with identical upward normals.
    constexpr size_t kN = 2500;
    std::vector<float> pts(kN * 3);
    std::vector<float> nrms(kN * 3);
    std::vector<uint8_t> cols(kN * 3, 90);
    for (size_t i = 0; i < kN; ++i) {
        const size_t ix = i % 50;
        const size_t iz = i / 50;
        pts[i * 3 + 0] = static_cast<float>(ix) * 0.08f;
        pts[i * 3 + 1] = 1.5f;
        pts[i * 3 + 2] = static_cast<float>(iz) * 0.08f;
        nrms[i * 3 + 0] = 0.0f;
        nrms[i * 3 + 1] = -1.0f;
        nrms[i * 3 + 2] = 0.0f;
    }
    snap.depth_points = lfs::core::Tensor::from_vector(pts, {kN, 3}, lfs::core::Device::CPU);
    snap.depth_normals = lfs::core::Tensor::from_vector(nrms, {kN, 3}, lfs::core::Device::CPU);
    snap.depth_colors = lfs::core::Tensor::empty({kN, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memcpy(snap.depth_colors.ptr<uint8_t>(), cols.data(), cols.size());

    // Far-field visual landmarks (Zone-B sidecar): 1 overlapping with LiDAR + 2 far tower landmarks.
    snap.visual_points = lfs::core::Tensor::from_vector(
        {0.08f, 1.5f, 0.08f, 50.0f, -18.0f, 30.0f, 95.0f, -22.0f, 45.0f}, {3, 3}, lfs::core::Device::CPU);
    const std::array<uint8_t, 9> vis_cols = {100, 100, 100, 180, 170, 150, 190, 180, 160};
    snap.visual_colors = lfs::core::Tensor::empty({3, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memcpy(snap.visual_colors.ptr<uint8_t>(), vis_cols.data(), vis_cols.size());

    const auto handoff = lfs::slam::buildLoadedSceneFromSnapshot(snap, root / "cache");
    // All 2,500 flat metric LiDAR surfels must survive intact (not collapsed to 2m voxels!).
    EXPECT_EQ(handoff.point_count, kN);
    const auto vis_ply = handoff.staging_root / "sparse" / "0" / "points3D_visual.ply";
    ASSERT_TRUE(fs::is_regular_file(vis_ply));
    auto loaded_vis = lfs::io::load_ply_point_cloud(vis_ply);
    ASSERT_TRUE(loaded_vis.has_value());
    EXPECT_EQ(loaded_vis->means.shape()[0], 2u);

    const auto staging = root / "persistent";
    fs::create_directory(staging);
    const auto persisted = lfs::slam::buildLoadedSceneFromSnapshot(snap, staging, {}, {}, nullptr, {}, true);
    EXPECT_EQ(persisted.point_count, handoff.point_count);
    for (const auto* name : {"cameras.bin", "images.bin", "points3D.bin", "points3D.ply", "points3D_visual.ply"})
        EXPECT_TRUE(fs::is_regular_file(staging / "sparse" / "0" / name)) << name;
    const auto points = lfs::io::read_colmap_point3D_binary_records(staging / "sparse" / "0" / "points3D.bin");
    ASSERT_TRUE(points.has_value()) << points.error().format();
    EXPECT_EQ(points->value.size(), handoff.point_count);

    fs::remove_all(root, ec);
}

namespace {
    class PersistentSlamHandoffTest : public testing::Test {
    protected:
        void SetUp() override {
            std::filesystem::create_directories(staging);
            auto rgb = lfs::core::Tensor::empty({24, 32, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
            std::fill_n(rgb.ptr<uint8_t>(), 24 * 32 * 3, 150);
            lfs::core::save_image_u8(jpeg, rgb, 90);
            ASSERT_TRUE(lfs::core::save_png(png, rgb.ptr<uint8_t>(), 32, 24, 3, 8, 1));
            const std::vector<uint8_t> pixels(16 * 12, 0);
            ASSERT_TRUE(lfs::core::save_png(mask, pixels.data(), 16, 12, 1, 8, 1));

            state.lens_count = 1;
            state.image_width = 32;
            state.image_height = 24;
            state.fx = state.fy = 24.0;
            state.cx = 16.0;
            state.cy = 12.0;
            lfs::slam::CameraSample first;
            first.id = 1;
            first.is_slam_keyframe = true;
            first.source_image_path = png;
            first.image_path = jpeg;
            first.source_mask_path = mask;
            first.image_width = 32;
            first.image_height = 24;
            first.rotation = glm::dmat3(1.0);
            first.center = glm::dvec3(0.0);
            auto second = first;
            second.id = 2;
            second.source_image_path = jpeg;
            second.source_mask_path.clear();
            second.center.x = 1.0;
            state.cameras = {first, second};
        }

        void TearDown() override {
            std::error_code error;
            std::filesystem::remove_all(root, error);
        }

        const std::filesystem::path root = std::filesystem::temp_directory_path() /
                                           std::format("lfs_persistent_handoff_{}",
                                                       std::chrono::steady_clock::now().time_since_epoch().count());
        const std::filesystem::path staging = root / "staging";
        const std::filesystem::path png = root / "Frame.png";
        const std::filesystem::path jpeg = root / "frame.jpg";
        const std::filesystem::path mask = root / "input-mask.png";
        lfs::slam::Snapshot state;
    };
} // namespace

TEST_F(PersistentSlamHandoffTest, MaterializesOriginalEncodingsAndRebasesIndependentAssets) {
    namespace fs = std::filesystem;
    auto built = lfs::slam::buildLoadedSceneFromSnapshot(state, staging, {}, {}, nullptr, {}, true);
    auto& cameras = std::get<lfs::io::LoadedScene>(built.load_result.data).cameras;
    ASSERT_EQ(cameras.size(), 2u);
    const auto& first = cameras[0];
    const auto& second = cameras[1];
    EXPECT_EQ(first->image_path().extension(), ".png");
    EXPECT_EQ(second->image_path().extension(), ".jpg");
    EXPECT_NE(first->image_path().stem(), second->image_path().stem());
    EXPECT_FALSE(fs::equivalent(first->image_path(), png));
    EXPECT_FALSE(fs::equivalent(second->image_path(), jpeg));
    EXPECT_TRUE(fs::is_regular_file(first->mask_path()));
    ASSERT_TRUE(second->has_mask());
    ASSERT_TRUE(fs::is_regular_file(second->mask_path()));
    EXPECT_EQ(built.mask_count, 2u);
    EXPECT_EQ(fs::file_size(first->image_path()), fs::file_size(png));
    EXPECT_EQ(fs::file_size(second->image_path()), fs::file_size(jpeg));

    const auto published = root / "published";
    fs::rename(staging, published);
    for (const auto& camera : cameras)
        camera->rebase_asset_paths(staging, published);
    fs::remove(png);
    fs::remove(jpeg);
    fs::remove(mask);
    EXPECT_EQ(first->image_path().parent_path(), published / "images");
    EXPECT_EQ(first->mask_path().parent_path(), published / "masks");
    EXPECT_EQ(second->mask_path().parent_path(), published / "masks");
    EXPECT_TRUE(fs::is_regular_file(first->image_path()));
    EXPECT_TRUE(fs::is_regular_file(second->image_path()));
    EXPECT_TRUE(fs::is_regular_file(first->mask_path()));
    EXPECT_TRUE(fs::is_regular_file(second->mask_path()));
}

TEST_F(PersistentSlamHandoffTest, FailsBeforeSparseModelWhenGeneratedMaskCannotBeWritten) {
    using lfs::slam::DatasetExportPhase;
    const auto block_mask = [&](DatasetExportPhase phase, size_t done, size_t) {
        if (phase == DatasetExportPhase::Masks && done == 0)
            std::filesystem::create_directories(staging / "masks" / "frame.png");
    };
    EXPECT_THROW((void)lfs::slam::buildLoadedSceneFromSnapshot(state, staging, {}, {}, nullptr, block_mask, true),
                 std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(staging / "sparse" / "0" / "images.bin"));
    EXPECT_TRUE(std::filesystem::is_regular_file(mask));
}

TEST_F(PersistentSlamHandoffTest, AcceptsParentAliasButRejectsDestinationAndSparseLinks) {
    namespace fs = std::filesystem;
    const auto output_parent = root / "output";
    fs::create_directory(output_parent);
    const auto alias = root / "alias";
    std::error_code error;
    fs::create_directory_symlink(output_parent, alias, error);
    if (error)
        GTEST_SKIP() << "Cannot create a directory symlink: " << error.message();
    const auto destination = alias / "new_dataset";
    EXPECT_NO_THROW(lfs::slam::validateDatasetExportDestination(state, destination));
    EXPECT_THROW(lfs::slam::validateDatasetExportDestination(state, alias), std::runtime_error);
    EXPECT_THROW(lfs::slam::validateDatasetExportDestination(state, alias / ""), std::runtime_error);
    ASSERT_NO_THROW(lfs::slam::exportColmapDataset(state, alias, 100));
    EXPECT_TRUE(fs::is_regular_file(output_parent / "sparse" / "0" / "images.bin"));
    fs::create_directories(destination / "sparse");
    fs::create_directory_symlink(staging, destination / "sparse" / "0", error);
    ASSERT_FALSE(error) << error.message();
    EXPECT_THROW(lfs::slam::validateDatasetExportDestination(state, destination), std::runtime_error);
    EXPECT_THROW(lfs::slam::exportColmapDataset(state, destination, 100), std::runtime_error);
    EXPECT_TRUE(fs::is_empty(staging));
}

TEST_F(PersistentSlamHandoffTest, WritesTheIntrinsicsUsedByTheInMemoryCamera) {
    state.image_width = 64;
    state.image_height = 48;
    state.fx = 48.0;
    state.fy = 42.0;
    state.cx = 30.0;
    state.cy = 22.0;
    for (auto& sample : state.cameras) {
        sample.image_width = 64;
        sample.image_height = 48;
    }

    const auto built = lfs::slam::buildLoadedSceneFromSnapshot(state, staging, {}, {}, nullptr, {}, true);
    const auto& memory = std::get<lfs::io::LoadedScene>(built.load_result.data).cameras;
    const auto read = lfs::io::read_colmap_cameras_only(staging / "sparse" / "0");
    ASSERT_TRUE(read);
    const auto& saved = std::get<0>(*read);
    ASSERT_EQ(saved.size(), 2u);
    ASSERT_EQ(memory.size(), saved.size());
    EXPECT_EQ(memory.front()->camera_width(), 32);
    EXPECT_EQ(memory.front()->camera_height(), 24);
    EXPECT_FLOAT_EQ(memory.front()->focal_x(), 24.0f);
    // The SLAM principal point is expressed at pixel centers.
    EXPECT_FLOAT_EQ(memory.front()->center_y(), (22.0f + 0.5f) * 0.5f);
    for (size_t i = 0; i < saved.size(); ++i) {
        EXPECT_EQ(saved[i]->camera_width(), memory[i]->camera_width());
        EXPECT_EQ(saved[i]->camera_height(), memory[i]->camera_height());
        EXPECT_FLOAT_EQ(saved[i]->focal_x(), memory[i]->focal_x());
        EXPECT_FLOAT_EQ(saved[i]->focal_y(), memory[i]->focal_y());
        EXPECT_FLOAT_EQ(saved[i]->center_x(), memory[i]->center_x());
        EXPECT_FLOAT_EQ(saved[i]->center_y(), memory[i]->center_y());
    }
}

TEST_F(PersistentSlamHandoffTest, DistortedCamerasCarryUndistortionWithoutBeingPrepared) {
    using lfs::core::CameraModelType;
    struct Lens {
        const char* name;
        bool fisheye;
        std::array<double, 4> radial;
        std::array<double, 2> tangential;
        CameraModelType model;
        bool distorted;
    };
    const std::array lenses{
        Lens{"opencv", false, {0.08, -0.02, 0.0, 0.0}, {0.001, -0.002}, CameraModelType::PINHOLE, true},
        Lens{"opencv_fisheye", true, {0.02, -0.005, 0.001, 0.0}, {}, CameraModelType::FISHEYE, true},
        Lens{"pinhole", false, {}, {}, CameraModelType::PINHOLE, false},
    };
    for (const auto& lens : lenses) {
        SCOPED_TRACE(lens.name);
        state.fisheye = lens.fisheye;
        state.radial_distortion = lens.radial;
        state.tangential_distortion = lens.tangential;

        const auto built = lfs::slam::buildLoadedSceneFromSnapshot(state, root / lens.name);
        const auto& cameras = std::get<lfs::io::LoadedScene>(built.load_result.data).cameras;
        ASSERT_EQ(cameras.size(), 2u);
        for (const auto& camera : cameras) {
            EXPECT_EQ(camera->camera_model_type(), lens.model);
            EXPECT_EQ(camera->is_undistort_precomputed(), lens.distorted);
            EXPECT_FALSE(camera->is_undistort_prepared());
            EXPECT_EQ(camera->camera_width(), 32);
            EXPECT_EQ(camera->camera_height(), 24);
            EXPECT_FLOAT_EQ(camera->focal_x(), 24.0f);
            if (!lens.distorted)
                continue;
            const auto& params = camera->undistort_params();
            EXPECT_EQ(params.model_type, lens.model);
            EXPECT_EQ(params.src_width, 32);
            EXPECT_EQ(params.src_height, 24);
            EXPECT_GT(params.dst_width, 0);
            EXPECT_GT(params.dst_height, 0);
            EXPECT_TRUE(std::isfinite(params.dst_fx) && params.dst_fx > 0.0f);
            EXPECT_TRUE(std::isfinite(params.dst_fy) && params.dst_fy > 0.0f);
        }
    }
}

TEST_F(PersistentSlamHandoffTest, MaterializesRelativeSourceSymlink) {
    namespace fs = std::filesystem;
    const auto link = root / "relative.png";
    std::error_code error;
    fs::create_symlink(png.filename(), link, error);
    if (error)
        GTEST_SKIP() << "Cannot create a relative symlink: " << error.message();
    state.cameras.front().source_image_path = link;

    const auto built = lfs::slam::buildLoadedSceneFromSnapshot(state, staging, {}, {}, nullptr, {}, true);
    const auto& processed = std::get<lfs::io::LoadedScene>(built.load_result.data).cameras;
    ASSERT_EQ(processed.size(), 2u);
    const auto saved = processed.front()->image_path();
    EXPECT_FALSE(fs::is_symlink(saved));
    EXPECT_FALSE(fs::equivalent(saved, png));
    fs::remove(png);
    EXPECT_TRUE(fs::is_regular_file(saved));
}

TEST_F(PersistentSlamHandoffTest, RejectsTruncatedSameSizePngMaskAndProtectedExternalMasks) {
    namespace fs = std::filesystem;
    // Create a valid 32x24 PNG mask and truncate its IDAT payload while keeping a valid IHDR header.
    const auto truncated_mask = root / "truncated_mask.png";
    const std::vector<uint8_t> pixels(32 * 24, 128);
    ASSERT_TRUE(lfs::core::save_png(truncated_mask, pixels.data(), 32, 24, 1, 8, 1));
    const auto full_size = fs::file_size(truncated_mask);
    ASSERT_GT(full_size, 48u);
    fs::resize_file(truncated_mask, 48u);
    state.cameras.front().source_mask_path = truncated_mask;
    EXPECT_THROW((void)lfs::slam::buildLoadedSceneFromSnapshot(state, staging, {}, {}, nullptr, {}, true),
                 std::runtime_error);
    EXPECT_FALSE(fs::exists(staging / "sparse" / "0" / "images.bin"));

    // Protected external mask paths (file or directory) inside destination/masks must block overwrite.
    const auto dest = root / "target_dataset";
    const auto dropped_file = dest / "masks" / "operator.png";
    fs::create_directories(dropped_file.parent_path());
    ASSERT_TRUE(lfs::core::save_png(dropped_file, pixels.data(), 32, 24, 1, 8, 1));
    const std::array<fs::path, 1> protected_file{dropped_file};
    EXPECT_THROW(lfs::slam::validateDatasetExportDestination(state, dest, protected_file), std::runtime_error);
    const std::array<fs::path, 1> protected_dir{dest / "masks"};
    EXPECT_THROW(lfs::slam::validateDatasetExportDestination(state, dest, protected_dir), std::runtime_error);
}

TEST(SlamColmapExport, MonoRadialK3ExportsFullOpenCvModel) {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_mono_k3_full_opencv";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    const fs::path img0 = root / "f0.jpg";
    auto rgb = lfs::core::Tensor::empty({24, 32, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.ptr<uint8_t>(), 120, 24 * 32 * 3);
    lfs::core::save_image_u8(img0, rgb, 90);

    lfs::slam::Snapshot snap;
    snap.image_width = 32;
    snap.image_height = 24;
    snap.fx = 28.0;
    snap.fy = 28.0;
    snap.cx = 16.0;
    snap.cy = 12.0;
    snap.radial_distortion = {0.12, -0.35, 0.08, 0.0};
    snap.tangential_distortion = {0.001, -0.002};

    lfs::slam::CameraSample cam0;
    cam0.id = 1;
    cam0.timestamp = 0.0;
    cam0.is_slam_keyframe = true;
    cam0.source_image_path = img0;
    cam0.image_path = img0;
    cam0.image_width = 32;
    cam0.image_height = 24;
    cam0.rotation = glm::dmat3(1.0);
    cam0.center = glm::dvec3(0.0, 0.0, 0.0);
    lfs::slam::CameraSample cam1 = cam0;
    cam1.id = 2;
    cam1.timestamp = 0.5;
    const fs::path img1 = root / "f1.jpg";
    lfs::core::save_image_u8(img1, rgb, 90);
    cam1.source_image_path = img1;
    cam1.image_path = img1;
    cam1.center = glm::dvec3(1.0, 0.0, 0.0);
    snap.cameras = {cam0, cam1};

    const fs::path out_dir = root / "colmap_out";
    lfs::slam::DatasetExportOptions opts;
    opts.undistort = false;
    lfs::slam::exportColmapDataset(snap, out_dir, 100, {}, nullptr, opts);

    std::ifstream cf(out_dir / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ASSERT_TRUE(cf.good());
    uint64_t n_cams = 0;
    cf.read(reinterpret_cast<char*>(&n_cams), sizeof(n_cams));
    ASSERT_EQ(n_cams, 1u);
    uint32_t cam_id = 0;
    int32_t model_id = 0;
    uint64_t w = 0, h = 0;
    cf.read(reinterpret_cast<char*>(&cam_id), sizeof(cam_id));
    cf.read(reinterpret_cast<char*>(&model_id), sizeof(model_id));
    cf.read(reinterpret_cast<char*>(&w), sizeof(w));
    cf.read(reinterpret_cast<char*>(&h), sizeof(h));
    EXPECT_EQ(model_id, 6); // FULL_OPENCV
    std::array<double, 12> params{};
    cf.read(reinterpret_cast<char*>(params.data()), sizeof(params));
    EXPECT_NEAR(params[4], 0.12, 1e-12);
    EXPECT_NEAR(params[5], -0.35, 1e-12);
    EXPECT_NEAR(params[6], 0.001, 1e-12);
    EXPECT_NEAR(params[7], -0.002, 1e-12);
    EXPECT_NEAR(params[8], 0.08, 1e-12);

    fs::remove_all(root, ec);
}

TEST(SlamMultiVideoMetadata, SkipsZeroTrackAndUnreadableClipsAndEnforcesTrackConsistency) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;

    auto make_clip = [](const fs::path& path, const size_t tracks, const double duration_s) {
        RecordingMetadata meta;
        meta.source = path;
        nlohmann::json video_tracks = nlohmann::json::array();
        for (size_t t = 0; t < tracks; ++t) {
            video_tracks.push_back({{"stream_index", int(t)},
                                    {"width", 3840},
                                    {"height", 2880},
                                    {"average_frame_rate", {30, 1}},
                                    {"duration_seconds", duration_s}});
        }
        meta.report = {{"vendor", "dji"},
                       {"product", "action_cam"},
                       {"video_tracks", std::move(video_tracks)},
                       {"tracking_calibration_ready", tracks > 0},
                       {"status", "ready"}};
        return meta;
    };

    // 1. A cover-picture-only stub (0 camera tracks) at index 0 is skipped while valid clips proceed.
    const std::vector<fs::path> with_stub = {"clip_stub.mp4", "clip_a.mp4", "clip_b.mp4"};
    const auto merged = readMultiVideoMetadata(
        with_stub, CameraVendor::Auto, {},
        [&](const fs::path& p) {
            if (p == "clip_stub.mp4")
                return make_clip(p, 0, 0.0);
            if (p == "clip_a.mp4")
                return make_clip(p, 1, 10.0);
            return make_clip(p, 1, 15.0);
        });
    EXPECT_EQ(merged.source, fs::path("clip_a.mp4"));
    EXPECT_EQ(merged.report.at("input_kind").get<std::string>(), "multi_video");
    EXPECT_EQ(merged.report.at("video_count").get<size_t>(), 2u);
    ASSERT_EQ(merged.report.at("video_paths").size(), 2u);
    EXPECT_EQ(merged.report.at("video_paths")[0].get<std::string>(), "clip_a.mp4");
    EXPECT_EQ(merged.report.at("video_paths")[1].get<std::string>(), "clip_b.mp4");
    ASSERT_EQ(merged.report.at("clips").size(), 2u);
    EXPECT_EQ(merged.report.at("clips")[0].at("index").get<size_t>(), 0u);
    EXPECT_EQ(merged.report.at("clips")[1].at("index").get<size_t>(), 1u);
    EXPECT_NEAR(merged.report.at("duration_seconds").get<double>(), 25.0, 1e-9);
    ASSERT_TRUE(merged.report.contains("skipped_clips"));
    ASSERT_EQ(merged.report.at("skipped_clips").size(), 1u);
    EXPECT_EQ(merged.report.at("skipped_clips")[0].at("filename").get<std::string>(), "clip_stub.mp4");
    EXPECT_EQ(merged.clip_previews.size(), 2u);

    // 2. An unreadable clip alongside 1 valid clip degrades cleanly to that single valid clip.
    const std::vector<fs::path> one_valid = {"corrupt.mp4", "valid.mp4"};
    const auto single = readMultiVideoMetadata(
        one_valid, CameraVendor::Auto, {},
        [&](const fs::path& p) {
            if (p == "corrupt.mp4")
                throw std::runtime_error("Cannot open recording metadata");
            return make_clip(p, 1, 12.0);
        });
    EXPECT_EQ(single.source, fs::path("valid.mp4"));
    EXPECT_EQ(single.report.at("video_count").get<size_t>(), 1u);
    ASSERT_EQ(single.report.at("video_paths").size(), 1u);
    EXPECT_EQ(single.report.at("video_paths")[0].get<std::string>(), "valid.mp4");
    ASSERT_TRUE(single.report.contains("skipped_clips"));
    ASSERT_EQ(single.report.at("skipped_clips").size(), 1u);
    EXPECT_EQ(single.clip_previews.size(), 1u);

    // 3. All unusable clips still fail clearly.
    EXPECT_THROW(
        (void)readMultiVideoMetadata(
            {"stub0.mp4", "stub1.mp4"}, CameraVendor::Auto, {},
            [&](const fs::path& p) { return make_clip(p, 0, 0.0); }),
        std::runtime_error);

    // 4. Mixing 1-track and 2-track videos still fails clearly.
    EXPECT_THROW(
        (void)readMultiVideoMetadata(
            {"mono.mp4", "rig.insv"}, CameraVendor::Auto, {},
            [&](const fs::path& p) { return make_clip(p, p == "rig.insv" ? 2 : 1, 10.0); }),
        std::runtime_error);

    // 5. Unsupported >=3-track videos still fail clearly.
    EXPECT_THROW(
        (void)readMultiVideoMetadata(
            {"mono.mp4", "three.mp4"}, CameraVendor::Auto, {},
            [&](const fs::path& p) { return make_clip(p, p == "three.mp4" ? 3 : 1, 10.0); }),
        std::runtime_error);
}

TEST(SlamColmapExport, ParallelSubmapSnapshotPreservesNativeSourceResolutionInCamerasBin) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_parallel_native_cameras";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    // Native 64x48 images on disk while SLAM tracked at 32x24 (2x scale factor).
    auto native_rgb = lfs::core::Tensor::empty({48, 64, 3}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(native_rgb.ptr<uint8_t>(), 140, 48 * 64 * 3);
    const fs::path img0 = root / "clip0_f0.jpg";
    const fs::path img1 = root / "clip1_f0.jpg";
    lfs::core::save_image_u8(img0, native_rgb, 92);
    lfs::core::save_image_u8(img1, native_rgb, 92);

    Calibration cal;
    cal.model = Calibration::Model::Fisheye;
    cal.width = 32;
    cal.height = 24;
    cal.fx = 18.0;
    cal.fy = 18.0;
    cal.cx = 15.5;
    cal.cy = 11.5;
    cal.k = {0.15, 0.12, -0.08, 0.01};
    cal.source = "Embedded fisheye calibration";
    cal.centered_principal_point = true;

    ParallelSubmapResult par;
    par.merged_map = std::make_unique<engine::SlamMap>();
    par.merged_camera = engine::CameraModel::fromMono(cal);
    par.total_frames_processed = 2;

    auto make_kf = [&](uint32_t clip_id, double t, const fs::path& img_path, double x) {
        auto kf = std::make_shared<engine::Keyframe>();
        kf->frame_id = (uint64_t(clip_id) << 32) | 1u;
        kf->clip_id = clip_id;
        kf->mono_camera_index = 0;
        kf->timestamp = t;
        kf->source_local_timestamp = 0.0;
        kf->source_image_path = img_path;
        kf->source_image_width = 64;
        kf->source_image_height = 48;
        kf->pose_cw.R = Eigen::Matrix3d::Identity();
        kf->pose_cw.t = Eigen::Vector3d(-x, 0.0, 0.0);
        return kf;
    };
    par.merged_map->addKeyframe(make_kf(0, 0.0, img0, 0.0));
    par.merged_map->addKeyframe(make_kf(1, 1.0, img1, 1.0));

    Snapshot snap;
    snap.video_count = 2;
    populateSnapshotFromMergedMap(par, snap);
    EXPECT_EQ(snap.image_width, 32);
    EXPECT_EQ(snap.image_height, 24);
    EXPECT_EQ(snap.source_image_width, 64);
    EXPECT_EQ(snap.source_image_height, 48);
    EXPECT_EQ(snap.calibration_source, "Embedded fisheye calibration");
    EXPECT_TRUE(snap.centered_principal_point);

    const fs::path out_dir = root / "colmap_out";
    DatasetExportOptions opts;
    opts.undistort = false;
    exportColmapDataset(snap, out_dir, 100, {}, nullptr, opts);

    std::ifstream cf(out_dir / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ASSERT_TRUE(cf.good());
    uint64_t n_cams = 0;
    cf.read(reinterpret_cast<char*>(&n_cams), sizeof(n_cams));
    ASSERT_EQ(n_cams, 1u);
    uint32_t cam_id = 0;
    int32_t model_id = 0;
    uint64_t w = 0, h = 0;
    cf.read(reinterpret_cast<char*>(&cam_id), sizeof(cam_id));
    cf.read(reinterpret_cast<char*>(&model_id), sizeof(model_id));
    cf.read(reinterpret_cast<char*>(&w), sizeof(w));
    cf.read(reinterpret_cast<char*>(&h), sizeof(h));
    EXPECT_EQ(model_id, 5); // OPENCV_FISHEYE
    EXPECT_EQ(w, 64u);
    EXPECT_EQ(h, 48u);
    std::array<double, 8> params{};
    cf.read(reinterpret_cast<char*>(params.data()), sizeof(params));
    EXPECT_NEAR(params[0], 36.0, 1e-9);
    EXPECT_NEAR(params[1], 36.0, 1e-9);
    EXPECT_NEAR(params[2], 32.0, 1e-9);
    EXPECT_NEAR(params[3], 24.0, 1e-9);
    EXPECT_NEAR(params[4], 0.15, 1e-9);

    fs::remove_all(root, ec);
}

namespace {
    bool hasCudaDeviceForVideoTests() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    void writeSyntheticColorMp4(const std::filesystem::path& path,
                                const int width,
                                const int height,
                                const int fps,
                                const int frame_count,
                                const int clip_tag) {
        lfs::io::video::VideoExportOptions opts;
        opts.preset = lfs::io::video::VideoPreset::CUSTOM;
        opts.width = width;
        opts.height = height;
        opts.framerate = fps;
        opts.crf = 18;

        lfs::io::video::VideoEncoder encoder;
        const auto opened = encoder.open(path, opts);
        ASSERT_TRUE(opened.has_value()) << opened.error();

        const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        std::vector<float> rgb(pixels * 3u, 0.0f);
        float* d_rgb = nullptr;
        ASSERT_EQ(cudaMalloc(&d_rgb, rgb.size() * sizeof(float)), cudaSuccess);
        struct CudaDeleter {
            void operator()(float* p) const {
                if (p)
                    (void)cudaFree(p);
            }
        };
        std::unique_ptr<float, CudaDeleter> guard(d_rgb);

        for (int f = 0; f < frame_count; ++f) {
            const float r = static_cast<float>(30 + clip_tag * 80) / 255.0f;
            const float g = static_cast<float>(20 + f * 5) / 255.0f;
            const float b = static_cast<float>(240 - f * 4) / 255.0f;
            for (size_t p = 0; p < pixels; ++p) {
                rgb[p * 3 + 0] = r;
                rgb[p * 3 + 1] = g;
                rgb[p * 3 + 2] = b;
            }
            ASSERT_EQ(cudaMemcpy(d_rgb, rgb.data(), rgb.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            const auto wrote = encoder.writeFrameGpu(d_rgb, width, height);
            ASSERT_TRUE(wrote.has_value()) << wrote.error();
        }
        const auto closed = encoder.close();
        ASSERT_TRUE(closed.has_value()) << closed.error();
    }

    std::array<double, 3> meanRgbCpu(const lfs::core::Tensor& rgb) {
        const auto cpu = rgb.device() == lfs::core::Device::CPU ? rgb.contiguous() : rgb.to(lfs::core::Device::CPU).contiguous();
        const size_t n = static_cast<size_t>(cpu.shape()[0]) * static_cast<size_t>(cpu.shape()[1]);
        const uint8_t* ptr = cpu.ptr<uint8_t>();
        double sr = 0.0, sg = 0.0, sb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sr += ptr[i * 3 + 0];
            sg += ptr[i * 3 + 1];
            sb += ptr[i * 3 + 2];
        }
        const double inv = n > 0 ? 1.0 / static_cast<double>(n) : 0.0;
        return {sr * inv, sg * inv, sb * inv};
    }
} // namespace

TEST(SlamVideoSeek, KeyframeIndexGuidedSeekAndNativeExtractionMatchExactFrames) {
    if (!hasCudaDeviceForVideoTests())
        GTEST_SKIP() << "CUDA device required to encode synthetic MP4 fixture";
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_video_seek_for_target";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    const fs::path clip_path = root / "clip0.mp4";
    // 10 fps, 45 frames => 4.5s with 1.0s IDR GOP spacing (keyframes at 0.0, 1.0, 2.0, 3.0, 4.0s).
    writeSyntheticColorMp4(clip_path, 64, 48, 10, 45, 0);

    VideoOptions vopts;
    vopts.decoder = VideoDecoder::Software;
    vopts.read_motion_metadata = false;
    Video video(clip_path, /*max_width=*/0, std::stop_token{}, vopts);
    EXPECT_EQ(video.diagnostics().attitude_stream_index, -1);

    // Target inside first GOP needs no initial seek.
    EXPECT_FALSE(video.seekForTarget(-1.0, 0.2));
    // Target in a later GOP jumps directly to its IDR keyframe.
    EXPECT_TRUE(video.seekForTarget(-1.0, 2.3));
    VideoFrame frame;
    ASSERT_TRUE(video.next(frame, 2.3 - 0.002));
    EXPECT_NEAR(frame.timestamp, 2.3, 0.055);
    const auto rgb23 = meanRgbCpu(frame.rgb);
    EXPECT_NEAR(rgb23[0], 30.0, 15.0);
    EXPECT_NEAR(rgb23[1], 20.0 + 23.0 * 5.0, 15.0);
    EXPECT_NEAR(rgb23[2], 240.0 - 23.0 * 4.0, 15.0);

    // Same-GOP forward step avoids redundant seek.
    EXPECT_FALSE(video.seekForTarget(frame.timestamp, 2.7));
    // Crossing into the next GOP triggers keyframe-guided seek even under 3.5s gap.
    EXPECT_TRUE(video.seekForTarget(frame.timestamp, 3.6));
    ASSERT_TRUE(video.next(frame, 3.6 - 0.002));
    EXPECT_NEAR(frame.timestamp, 3.6, 0.055);
    const auto rgb36 = meanRgbCpu(frame.rgb);
    EXPECT_NEAR(rgb36[1], 20.0 + 36.0 * 5.0, 15.0);

    // Backward seek rewinds cleanly to the earlier GOP.
    EXPECT_TRUE(video.seekForTarget(frame.timestamp, 1.2));
    ASSERT_TRUE(video.next(frame, 1.2 - 0.002));
    EXPECT_NEAR(frame.timestamp, 1.2, 0.055);
    const auto rgb12 = meanRgbCpu(frame.rgb);
    EXPECT_NEAR(rgb12[1], 20.0 + 12.0 * 5.0, 15.0);

    // extractNativeVideoFrames returns exact frames across sparse GOP hops.
    std::vector<NativeFrameRequest> reqs = {
        {1u, 0.1, -1},
        {2u, 1.4, -1},
        {3u, 2.8, -1},
        {4u, 4.1, -1},
    };
    std::unordered_map<uint64_t, std::array<double, 3>> got;
    extractNativeVideoFrames(
        clip_path, std::nullopt, VideoColorMatrix::SoftwareDefault, std::move(reqs),
        [&](uint64_t id, const lfs::core::Tensor& rgb) { got[id] = meanRgbCpu(rgb); });
    ASSERT_EQ(got.size(), 4u);
    EXPECT_NEAR(got[1u][1], 20.0 + 1.0 * 5.0, 15.0);
    EXPECT_NEAR(got[2u][1], 20.0 + 14.0 * 5.0, 15.0);
    EXPECT_NEAR(got[3u][1], 20.0 + 28.0 * 5.0, 15.0);
    EXPECT_NEAR(got[4u][1], 20.0 + 41.0 * 5.0, 15.0);

    fs::remove_all(root, ec);
}

TEST(SlamColmapExport, Av1SoftwareDecodeExtractsNativeFramesViaLibdav1d) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_av1_sw_decode";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    const fs::path av1_clip = root / "sample_av1.mp4";
    const std::string cmd =
        "ffmpeg -y -hide_banner -loglevel error -f lavfi -i testsrc2=size=160x120:rate=10:duration=1 "
        "-c:v libaom-av1 -cpu-used 8 -pix_fmt yuv420p \"" +
        av1_clip.string() + "\"";
    if (std::system(cmd.c_str()) != 0 || !fs::exists(av1_clip)) {
        fs::remove_all(root, ec);
        GTEST_SKIP() << "system ffmpeg with libaom-av1 unavailable to generate synthetic AV1 clip";
    }

    // Force CPU-only decoding (exact scenario of GPUs without AV1 NVDEC): must use libdav1d cleanly.
    VideoOptions opts{};
    opts.decoder = VideoDecoder::Software;
    opts.color_matrix = VideoColorMatrix::SoftwareDefault;
    opts.allow_cpu_fallback = false;
    Video video(av1_clip, 0, {}, opts);
    EXPECT_EQ(video.width(), 160);
    EXPECT_EQ(video.height(), 120);
    int decoded = 0;
    VideoFrame f;
    while (video.next(f, -1.0)) {
        ASSERT_TRUE(f.rgb.is_valid());
        EXPECT_FALSE(f.hardware);
        EXPECT_EQ(f.rgb.shape()[0], 120u);
        EXPECT_EQ(f.rgb.shape()[1], 160u);
        ++decoded;
    }
    EXPECT_EQ(decoded, 10);

    // Verify extractNativeVideoFrames delivers every requested frame cleanly from the AV1 clip.
    std::vector<NativeFrameRequest> reqs = {
        {10u, 0.0, -1},
        {20u, 0.4, -1},
        {30u, 0.9, -1},
    };
    int delivered = 0;
    extractNativeVideoFrames(
        av1_clip, std::nullopt, VideoColorMatrix::SoftwareDefault, std::move(reqs),
        [&](uint64_t, const lfs::core::Tensor& rgb) {
            EXPECT_TRUE(rgb.is_valid());
            EXPECT_EQ(rgb.shape()[0], 120u);
            EXPECT_EQ(rgb.shape()[1], 160u);
            ++delivered;
        });
    EXPECT_EQ(delivered, 3);

    fs::remove_all(root, ec);
}

TEST(SlamColmapExport, ParallelMultiClipVideoExtractionWritesDeterministicImagesAndProgress) {
    if (!hasCudaDeviceForVideoTests())
        GTEST_SKIP() << "CUDA device required to encode synthetic MP4 fixtures";
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_parallel_multiclip_export";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    std::vector<fs::path> clips;
    for (int c = 0; c < 3; ++c) {
        const fs::path p = root / std::format("clip{}.mp4", c);
        writeSyntheticColorMp4(p, 64, 48, 10, 45, c);
        clips.push_back(p);
    }

    Snapshot state;
    state.video_count = 3;
    state.source_video_paths = clips;
    state.image_width = 64;
    state.image_height = 48;
    state.source_image_width = 64;
    state.source_image_height = 48;
    state.fx = 50.0;
    state.fy = 50.0;
    state.cx = 32.0;
    state.cy = 24.0;

    const std::array<int, 3> target_frames = {2, 22, 38};
    uint64_t next_id = 1;
    for (int c = 0; c < 3; ++c) {
        for (size_t k = 0; k < target_frames.size(); ++k) {
            CameraSample s;
            s.id = next_id++;
            s.source_video_index = c;
            s.source_video_path = clips[static_cast<size_t>(c)];
            s.timestamp = static_cast<double>(c) * 10.0 + static_cast<double>(target_frames[k]) / 10.0;
            s.source_local_timestamp = static_cast<double>(target_frames[k]) / 10.0;
            s.image_width = 64;
            s.image_height = 48;
            s.center = glm::dvec3(static_cast<double>(c) * 2.0 + static_cast<double>(k) * 0.4, 0.0, 0.0);
            s.rotation = glm::dmat3(1.0);
            state.cameras.push_back(std::move(s));
        }
    }

    std::vector<size_t> image_progress_counts;
    const fs::path out_dir = root / "colmap_out";
    DatasetExportOptions opts;
    opts.undistort = false;
    opts.progress = [&](DatasetExportPhase phase, size_t completed, size_t /*total*/) {
        if (phase == DatasetExportPhase::Images)
            image_progress_counts.push_back(completed);
    };
    exportColmapDataset(state, out_dir, 100, {}, nullptr, opts);

    ASSERT_FALSE(image_progress_counts.empty());
    EXPECT_EQ(image_progress_counts.back(), 9u);
    for (size_t i = 1; i < image_progress_counts.size(); ++i)
        EXPECT_GE(image_progress_counts[i], image_progress_counts[i - 1]);

    // Verify all 9 exported images match the exact (clip_tag, frame_idx) ground truth colors.
    std::vector<fs::path> exported_jpgs;
    for (const auto& entry : fs::directory_iterator(out_dir / "images")) {
        if (entry.is_regular_file() && entry.path().extension() == ".jpg")
            exported_jpgs.push_back(entry.path());
    }
    std::sort(exported_jpgs.begin(), exported_jpgs.end());
    ASSERT_EQ(exported_jpgs.size(), 9u);
    for (int c = 0; c < 3; ++c) {
        for (size_t k = 0; k < target_frames.size(); ++k) {
            const size_t idx = static_cast<size_t>(c) * 3u + k;
            auto [data, w, h, ch] = lfs::core::load_image(exported_jpgs[idx]);
            ASSERT_NE(data, nullptr);
            EXPECT_EQ(w, 64);
            EXPECT_EQ(h, 48);
            double sr = 0.0, sg = 0.0, sb = 0.0;
            const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
            for (size_t i = 0; i < n; ++i) {
                sr += data[i * ch + 0];
                sg += data[i * ch + 1];
                sb += data[i * ch + 2];
            }
            lfs::core::free_image(data);
            const double inv = 1.0 / static_cast<double>(n);
            const int f = target_frames[k];
            EXPECT_NEAR(sr * inv, 30.0 + c * 80.0, 15.0);
            EXPECT_NEAR(sg * inv, 20.0 + f * 5.0, 15.0);
            EXPECT_NEAR(sb * inv, 240.0 - f * 4.0, 15.0);
        }
    }

    // Tag synthetic clips with explicit BT.709 SDR colorimetry so readMultiVideoMetadata classifies
    // them as confirmed SDR and exportColmapDataset reuses staged JPEGs under HdrToSdr.
    const auto remux_bt709 = [](const fs::path& src_path, const fs::path& dst_path) -> bool {
        AVFormatContext* in_raw = nullptr;
        if (avformat_open_input(&in_raw, src_path.string().c_str(), nullptr, nullptr) < 0)
            return false;
        const auto close_in = [](AVFormatContext* c) { avformat_close_input(&c); };
        std::unique_ptr<AVFormatContext, decltype(close_in)> in_fmt(in_raw, close_in);
        if (avformat_find_stream_info(in_fmt.get(), nullptr) < 0)
            return false;

        AVFormatContext* out_raw = nullptr;
        if (avformat_alloc_output_context2(&out_raw, nullptr, "mp4", dst_path.string().c_str()) < 0 || !out_raw)
            return false;
        const auto close_out = [](AVFormatContext* c) {
            if (c) {
                if (c->pb)
                    avio_closep(&c->pb);
                avformat_free_context(c);
            }
        };
        std::unique_ptr<AVFormatContext, decltype(close_out)> out_fmt(out_raw, close_out);

        for (unsigned i = 0; i < in_fmt->nb_streams; ++i) {
            AVStream* out_s = avformat_new_stream(out_fmt.get(), nullptr);
            if (!out_s || avcodec_parameters_copy(out_s->codecpar, in_fmt->streams[i]->codecpar) < 0)
                return false;
            out_s->time_base = in_fmt->streams[i]->time_base;
            out_s->codecpar->codec_tag = 0;
            if (out_s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                out_s->codecpar->color_trc = AVCOL_TRC_BT709;
                out_s->codecpar->color_primaries = AVCOL_PRI_BT709;
                out_s->codecpar->color_space = AVCOL_SPC_BT709;
            }
        }
        if (avio_open(&out_fmt->pb, dst_path.string().c_str(), AVIO_FLAG_WRITE) < 0)
            return false;
        if (avformat_write_header(out_fmt.get(), nullptr) < 0)
            return false;
        AVPacket* pkt = av_packet_alloc();
        const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
        std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(pkt, free_pkt);
        if (!pkt)
            return false;
        while (av_read_frame(in_fmt.get(), pkt) >= 0) {
            const AVStream* in_s = in_fmt->streams[pkt->stream_index];
            const AVStream* out_s = out_fmt->streams[pkt->stream_index];
            av_packet_rescale_ts(pkt, in_s->time_base, out_s->time_base);
            pkt->pos = -1;
            const int write_rc = av_interleaved_write_frame(out_fmt.get(), pkt);
            av_packet_unref(pkt);
            if (write_rc < 0)
                return false;
        }
        return av_write_trailer(out_fmt.get()) >= 0;
    };

    std::vector<fs::path> tagged_sdr_clips;
    tagged_sdr_clips.reserve(clips.size());
    for (size_t c = 0; c < clips.size(); ++c) {
        const fs::path tagged = root / std::format("clip{}_bt709.mp4", c);
        ASSERT_TRUE(remux_bt709(clips[c], tagged));
        tagged_sdr_clips.push_back(tagged);
    }
    state.source_video_paths = tagged_sdr_clips;
    for (auto& cam : state.cameras)
        cam.source_video_path = tagged_sdr_clips[static_cast<size_t>(cam.source_video_index)];

    const auto staged_path = root / "staged.jpg";
    auto staged_rgb = lfs::core::Tensor::full({48, 64, 3}, 210, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    lfs::core::save_image_u8(staged_path, staged_rgb, 92);
    state.cameras.front().image_path = staged_path;
    state.cameras.back().image_path = staged_path;
    const auto metadata = readMultiVideoMetadata(tagged_sdr_clips, CameraVendor::Auto, {});
    ASSERT_FALSE(metadata.stream_hdr_formats.empty());
    for (const auto& [k, fmt] : metadata.stream_hdr_formats) {
        (void)k;
        EXPECT_EQ(fmt, lfs::io::HdrFormat::SDR);
    }
    state.resolved_video_colors = std::make_shared<const lfs::io::video::VideoStreamColorTable>(
        lfs::io::video::buildVideoStreamColorTable(metadata.stream_hdr_formats, state.tracking_color));
    const auto second_export = root / "colmap_sdr_reuse";
    opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
    exportColmapDataset(state, second_export, 100, {}, nullptr, opts);

    for (const auto* name : {"clip00_staged.jpg", "clip02_staged.jpg"}) {
        std::ifstream staged(staged_path, std::ios::binary);
        std::ifstream exported(second_export / "images" / name, std::ios::binary);
        ASSERT_TRUE(staged.good());
        ASSERT_TRUE(exported.good());
        EXPECT_TRUE(std::equal(std::istreambuf_iterator<char>(staged), std::istreambuf_iterator<char>(),
                               std::istreambuf_iterator<char>(exported), std::istreambuf_iterator<char>()));
    }

    fs::remove_all(root, ec);
}

TEST(SlamColmapExport, ColorOverrideReusesSdrAndRejectsMissingVideoForIncompatibleStagedImage) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "lfs_test_colmap_color_override_contract";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    const fs::path staged_a = root / "frame_000001.jpg";
    const fs::path staged_b = root / "frame_000002.jpg";
    auto rgb = lfs::core::Tensor::full({48, 64, 3}, 180, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    lfs::core::save_image_u8(staged_a, rgb, 92);
    lfs::core::save_image_u8(staged_b, rgb, 92);

    const fs::path missing_video = root / "deleted_source.mp4";
    auto make_state = [&](const lfs::io::video::VideoColorOptions& tracking_color,
                          const std::optional<lfs::io::video::VideoSourceColor> stream_format) {
        Snapshot state;
        state.source_video_path = missing_video;
        state.source_video_paths = {missing_video};
        state.tracking_color = tracking_color;
        state.image_width = 64;
        state.image_height = 48;
        state.source_image_width = 64;
        state.source_image_height = 48;
        state.fx = 50.0;
        state.fy = 50.0;
        state.cx = 32.0;
        state.cy = 24.0;
        if (stream_format) {
            lfs::io::video::VideoStreamSourceColors formats;
            formats[lfs::io::video::VideoColorStreamKey::make(missing_video, 0)] = *stream_format;
            state.resolved_video_colors = std::make_shared<const lfs::io::video::VideoStreamColorTable>(
                lfs::io::video::buildVideoStreamColorTable(formats, tracking_color));
        }
        for (int i = 0; i < 2; ++i) {
            CameraSample s;
            s.id = static_cast<uint32_t>(i + 1);
            s.timestamp = static_cast<double>(i);
            s.source_video_path = missing_video;
            s.video_stream_index = 0;
            s.image_path = i == 0 ? staged_a : staged_b;
            s.image_width = 64;
            s.image_height = 48;
            s.center = glm::dvec3(static_cast<double>(i), 0.0, 0.0);
            s.rotation = glm::dmat3(1.0);
            state.cameras.push_back(std::move(s));
        }
        return state;
    };

    // Known SDR stream tracked as Original can reuse staged JPEGs under HdrToSdr even without the video.
    {
        const auto state = make_state(lfs::io::video::VideoColorOptions::original(), lfs::io::HdrFormat::SDR);
        DatasetExportOptions opts;
        opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        const fs::path out_dir = root / "sdr_reuse_missing_video";
        EXPECT_NO_THROW(exportColmapDataset(state, out_dir, 100, {}, nullptr, opts));
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "frame_000001.jpg"));
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "frame_000002.jpg"));
    }

    // HDR10 stream tracked as Auto resolves identically to explicit HdrToSdr, so staged JPEGs remain valid.
    {
        const auto state = make_state(lfs::io::video::VideoColorOptions::autoMode(), lfs::io::HdrFormat::HDR10);
        DatasetExportOptions opts;
        opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        const fs::path out_dir = root / "hdr_auto_matches_explicit";
        EXPECT_NO_THROW(exportColmapDataset(state, out_dir, 100, {}, nullptr, opts));
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "frame_000001.jpg"));
    }

    // A recorded Log profile tracked as Auto matches the same built-in LUT chosen by hand, and no other LUT.
    {
        using lfs::io::video::VideoColorOptions;
        const auto state = make_state(VideoColorOptions::autoMode(),
                                      lfs::io::video::VideoSourceColor{lfs::io::HdrFormat::SDR, "sony-slog3"});
        DatasetExportOptions opts;
        opts.color = VideoColorOptions::builtin("sony-slog3");
        const fs::path out_dir = root / "log_auto_matches_builtin";
        EXPECT_NO_THROW(exportColmapDataset(state, out_dir, 100, {}, nullptr, opts));
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "frame_000001.jpg"));
        for (const auto& other : {VideoColorOptions::builtin("apple-log"), VideoColorOptions::original()}) {
            opts.color = other;
            EXPECT_THROW(exportColmapDataset(state, root / "log_other_lut", 100, {}, nullptr, opts), std::runtime_error);
        }
    }

    // HDR10 stream tracked as Original cannot silently reuse staged JPEGs for HdrToSdr when the video is gone,
    // and preflight failure must preserve existing files in the target directory.
    {
        const auto state = make_state(lfs::io::video::VideoColorOptions::original(), lfs::io::HdrFormat::HDR10);
        const fs::path out_dir = root / "hdr_missing_video";
        fs::create_directories(out_dir / "images");
        fs::create_directories(out_dir / "sparse" / "0");
        {
            std::ofstream(out_dir / "images" / "sentinel.txt") << "keep";
            std::ofstream(out_dir / "sparse" / "0" / "keep.bin") << "keep";
        }
        DatasetExportOptions opts;
        opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        EXPECT_THROW(exportColmapDataset(state, out_dir, 100, {}, nullptr, opts),
                     std::runtime_error);
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "sentinel.txt"));
        EXPECT_TRUE(fs::is_regular_file(out_dir / "sparse" / "0" / "keep.bin"));
    }

    // Unclassified stream with no resolved color table must not silently reuse staged JPEGs on color change.
    {
        const auto state = make_state(lfs::io::video::VideoColorOptions::original(), std::nullopt);
        DatasetExportOptions opts;
        opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        EXPECT_THROW(exportColmapDataset(state, root / "unknown_missing_video", 100, {}, nullptr, opts),
                     std::runtime_error);
    }

    // Mixed-stream container (stream 0 SDR, stream 1 HDR10): exact stream index matching allows SDR
    // stream reuse while rejecting HDR stream override and ambiguous (-1) lookup without source video.
    {
        lfs::io::video::VideoStreamSourceColors mixed_formats;
        mixed_formats[lfs::io::video::VideoColorStreamKey::make(missing_video, 0)] = lfs::io::HdrFormat::SDR;
        mixed_formats[lfs::io::video::VideoColorStreamKey::make(missing_video, 1)] = lfs::io::HdrFormat::HDR10;
        const auto mixed_table = std::make_shared<const lfs::io::video::VideoStreamColorTable>(
            lfs::io::video::buildVideoStreamColorTable(mixed_formats, lfs::io::video::VideoColorOptions::original()));

        auto sdr_stream_state = make_state(lfs::io::video::VideoColorOptions::original(), std::nullopt);
        sdr_stream_state.resolved_video_colors = mixed_table;
        for (auto& c : sdr_stream_state.cameras)
            c.video_stream_index = 0;

        DatasetExportOptions opts;
        opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        EXPECT_NO_THROW(exportColmapDataset(sdr_stream_state, root / "mixed_stream0_sdr", 100, {}, nullptr, opts));

        auto hdr_stream_state = sdr_stream_state;
        for (auto& c : hdr_stream_state.cameras)
            c.video_stream_index = 1;
        EXPECT_THROW(exportColmapDataset(hdr_stream_state, root / "mixed_stream1_hdr", 100, {}, nullptr, opts),
                     std::runtime_error);

        auto unknown_stream_state = sdr_stream_state;
        for (auto& c : unknown_stream_state.cameras)
            c.video_stream_index = -1;
        EXPECT_THROW(exportColmapDataset(unknown_stream_state, root / "mixed_stream_unknown", 100, {}, nullptr, opts),
                     std::runtime_error);
    }

    // Equirectangular panorama export rejects incompatible color override before clearing output directory.
    {
        auto pano = make_state(lfs::io::video::VideoColorOptions::original(), lfs::io::HdrFormat::HDR10);
        pano.equirectangular = true;
        for (size_t i = 0; i < pano.cameras.size(); ++i) {
            pano.cameras[i].source_image_path = i == 0 ? staged_a : staged_b;
            pano.cameras[i].source_video_path.clear();
        }
        const fs::path out_dir = root / "panorama_override_rejected";
        fs::create_directories(out_dir / "images");
        {
            std::ofstream(out_dir / "images" / "sentinel.txt") << "keep-pano";
        }
        DatasetExportOptions override_opts;
        override_opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        EXPECT_THROW(exportColmapDataset(pano, out_dir, 100, {}, nullptr, override_opts), std::runtime_error);
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "sentinel.txt"));

        // Inheriting the tracked panorama conversion succeeds cleanly.
        EXPECT_NO_THROW(exportColmapDataset(pano, root / "panorama_inherited", 100));
    }

    // Mismatched staged image geometry for a video-backed snapshot fails preflight cleanly when video is missing.
    {
        const fs::path wrong_size_a = root / "thumb_32x24_a.jpg";
        const fs::path wrong_size_b = root / "thumb_32x24_b.jpg";
        auto small_rgb = lfs::core::Tensor::full({24, 32, 3}, 120, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        lfs::core::save_image_u8(wrong_size_a, small_rgb, 92);
        lfs::core::save_image_u8(wrong_size_b, small_rgb, 92);

        auto mismatched = make_state(lfs::io::video::VideoColorOptions::original(), lfs::io::HdrFormat::SDR);
        mismatched.cameras[0].image_path = wrong_size_a;
        mismatched.cameras[1].image_path = wrong_size_b;

        const fs::path out_dir = root / "geometry_mismatch_missing_video";
        fs::create_directories(out_dir / "images");
        {
            std::ofstream(out_dir / "images" / "sentinel.txt") << "keep-geom";
        }
        EXPECT_THROW(exportColmapDataset(mismatched, out_dir, 100), std::runtime_error);
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "sentinel.txt"));
        EXPECT_THROW((void)buildLoadedSceneFromSnapshot(mismatched, root / "handoff_geom_mismatch"),
                     std::runtime_error);
    }

    // Corrupt/truncated source container must fail preflight BEFORE clearing destination directories.
    {
        const fs::path corrupt_video = root / "corrupt_source.mp4";
        {
            std::ofstream(corrupt_video, std::ios::binary) << "not-a-valid-mp4-container";
        }
        auto corrupt_state = make_state(lfs::io::video::VideoColorOptions::original(), std::nullopt);
        corrupt_state.source_video_path = corrupt_video;
        corrupt_state.source_video_paths = {corrupt_video};
        for (auto& c : corrupt_state.cameras) {
            c.source_video_path = corrupt_video;
            c.image_path.clear();
            c.video_stream_index = -1;
        }
        const fs::path out_dir = root / "corrupt_video_preserves_dest";
        fs::create_directories(out_dir / "images");
        fs::create_directories(out_dir / "sparse" / "0");
        {
            std::ofstream(out_dir / "images" / "sentinel.txt") << "keep-corrupt";
            std::ofstream(out_dir / "sparse" / "0" / "keep.bin") << "keep-corrupt";
        }
        EXPECT_THROW(exportColmapDataset(corrupt_state, out_dir, 100), std::runtime_error);
        EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "sentinel.txt"));
        EXPECT_TRUE(fs::is_regular_file(out_dir / "sparse" / "0" / "keep.bin"));
    }

    // Invalid explicit video stream index must fail preflight BEFORE clearing destination directories.
    {
        const AVCodec* sw_codec = avcodec_find_encoder_by_name("libx264");
        if (!sw_codec)
            sw_codec = avcodec_find_encoder(AV_CODEC_ID_H264);
        if (!sw_codec)
            sw_codec = avcodec_find_encoder(AV_CODEC_ID_MPEG4);
        if (sw_codec) {
            const fs::path valid_mp4 = root / "valid_stream_preflight.mp4";
            AVFormatContext* fmt = nullptr;
            ASSERT_GE(avformat_alloc_output_context2(&fmt, nullptr, "mp4", valid_mp4.string().c_str()), 0);
            ASSERT_NE(fmt, nullptr);
            const auto close_fmt = [](AVFormatContext* c) {
                if (c) {
                    if (c->pb)
                        avio_closep(&c->pb);
                    avformat_free_context(c);
                }
            };
            std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt_guard(fmt, close_fmt);
            AVCodecContext* enc = avcodec_alloc_context3(sw_codec);
            ASSERT_NE(enc, nullptr);
            const auto close_enc = [](AVCodecContext* c) { avcodec_free_context(&c); };
            std::unique_ptr<AVCodecContext, decltype(close_enc)> enc_guard(enc, close_enc);
            enc->width = 64;
            enc->height = 48;
            enc->pix_fmt = AV_PIX_FMT_YUV420P;
            enc->time_base = {1, 10};
            enc->framerate = {10, 1};
            if (fmt->oformat->flags & AVFMT_GLOBALHEADER)
                enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
            ASSERT_GE(avcodec_open2(enc, sw_codec, nullptr), 0);
            AVStream* stream = avformat_new_stream(fmt, nullptr);
            ASSERT_NE(stream, nullptr);
            stream->time_base = enc->time_base;
            ASSERT_GE(avcodec_parameters_from_context(stream->codecpar, enc), 0);
            ASSERT_GE(avio_open(&fmt->pb, valid_mp4.string().c_str(), AVIO_FLAG_WRITE), 0);
            ASSERT_GE(avformat_write_header(fmt, nullptr), 0);
            AVFrame* frame = av_frame_alloc();
            AVPacket* pkt = av_packet_alloc();
            const auto free_frame = [](AVFrame* f) { av_frame_free(&f); };
            const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
            std::unique_ptr<AVFrame, decltype(free_frame)> frame_guard(frame, free_frame);
            std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(pkt, free_pkt);
            ASSERT_NE(frame, nullptr);
            ASSERT_NE(pkt, nullptr);
            auto drain = [&]() {
                while (avcodec_receive_packet(enc, pkt) == 0) {
                    av_packet_rescale_ts(pkt, enc->time_base, stream->time_base);
                    pkt->stream_index = stream->index;
                    ASSERT_GE(av_interleaved_write_frame(fmt, pkt), 0);
                }
            };
            for (int i = 0; i < 4; ++i) {
                frame->format = enc->pix_fmt;
                frame->width = enc->width;
                frame->height = enc->height;
                ASSERT_GE(av_frame_get_buffer(frame, 0), 0);
                std::memset(frame->data[0], 128, size_t(frame->linesize[0]) * size_t(enc->height));
                std::memset(frame->data[1], 128, size_t(frame->linesize[1]) * size_t(enc->height / 2));
                std::memset(frame->data[2], 128, size_t(frame->linesize[2]) * size_t(enc->height / 2));
                frame->pts = i;
                ASSERT_GE(avcodec_send_frame(enc, frame), 0);
                av_frame_unref(frame);
                drain();
            }
            ASSERT_GE(avcodec_send_frame(enc, nullptr), 0);
            drain();
            ASSERT_GE(av_write_trailer(fmt), 0);
            fmt_guard.reset();

            auto bad_stream_state = make_state(lfs::io::video::VideoColorOptions::original(), std::nullopt);
            bad_stream_state.source_video_path = valid_mp4;
            bad_stream_state.source_video_paths = {valid_mp4};
            for (auto& c : bad_stream_state.cameras) {
                c.source_video_path = valid_mp4;
                c.image_path.clear();
                c.video_stream_index = 99;
            }
            const fs::path out_dir = root / "invalid_stream_preserves_dest";
            fs::create_directories(out_dir / "images");
            fs::create_directories(out_dir / "sparse" / "0");
            {
                std::ofstream(out_dir / "images" / "sentinel.txt") << "keep-stream";
                std::ofstream(out_dir / "sparse" / "0" / "keep.bin") << "keep-stream";
            }
            EXPECT_THROW(exportColmapDataset(bad_stream_state, out_dir, 100), std::runtime_error);
            EXPECT_TRUE(fs::is_regular_file(out_dir / "images" / "sentinel.txt"));
            EXPECT_TRUE(fs::is_regular_file(out_dir / "sparse" / "0" / "keep.bin"));
        }
    }

    fs::remove_all(root, ec);
}

TEST(SlamVideoColorMetadata, BitstreamOnlyPqDetectedAndUntaggedStreamNotFrozenAsSdr) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;

    const AVCodec* encoder_codec = avcodec_find_encoder_by_name("libx264");
    if (!encoder_codec)
        encoder_codec = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!encoder_codec)
        encoder_codec = avcodec_find_encoder(AV_CODEC_ID_HEVC);
    if (!encoder_codec)
        GTEST_SKIP() << "No H.264/HEVC encoder available for bitstream VUI color metadata test";

    const auto write_bitstream_mp4 = [&](const fs::path& path, const bool embed_pq_vui) -> bool {
        AVFormatContext* fmt = nullptr;
        if (avformat_alloc_output_context2(&fmt, nullptr, "mp4", path.string().c_str()) < 0 || !fmt)
            return false;
        const auto close_fmt = [](AVFormatContext* c) {
            if (c) {
                if (c->pb)
                    avio_closep(&c->pb);
                avformat_free_context(c);
            }
        };
        std::unique_ptr<AVFormatContext, decltype(close_fmt)> fmt_guard(fmt, close_fmt);

        AVCodecContext* enc = avcodec_alloc_context3(encoder_codec);
        if (!enc)
            return false;
        const auto close_enc = [](AVCodecContext* c) { avcodec_free_context(&c); };
        std::unique_ptr<AVCodecContext, decltype(close_enc)> enc_guard(enc, close_enc);

        enc->width = 64;
        enc->height = 48;
        enc->pix_fmt = AV_PIX_FMT_YUV420P;
        enc->time_base = {1, 10};
        enc->framerate = {10, 1};
        if (fmt->oformat->flags & AVFMT_GLOBALHEADER)
            enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        if (embed_pq_vui) {
            enc->color_trc = AVCOL_TRC_SMPTE2084;
            enc->color_primaries = AVCOL_PRI_BT2020;
            enc->colorspace = AVCOL_SPC_BT2020_NCL;
        }
        if (avcodec_open2(enc, encoder_codec, nullptr) < 0)
            return false;

        AVStream* stream = avformat_new_stream(fmt, nullptr);
        if (!stream)
            return false;
        stream->time_base = enc->time_base;
        if (avcodec_parameters_from_context(stream->codecpar, enc) < 0)
            return false;
        // Strip container-level colr box tags so header-only avformat_open_input sees AVCOL_TRC_UNSPECIFIED
        // while the encoded bitstream SPS/VUI carries SMPTE 2084 when embed_pq_vui is true.
        stream->codecpar->color_trc = AVCOL_TRC_UNSPECIFIED;
        stream->codecpar->color_primaries = AVCOL_PRI_UNSPECIFIED;
        stream->codecpar->color_space = AVCOL_SPC_UNSPECIFIED;

        if (avio_open(&fmt->pb, path.string().c_str(), AVIO_FLAG_WRITE) < 0)
            return false;
        if (avformat_write_header(fmt, nullptr) < 0)
            return false;

        AVFrame* frame = av_frame_alloc();
        AVPacket* pkt = av_packet_alloc();
        const auto free_frame = [](AVFrame* f) { av_frame_free(&f); };
        const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
        std::unique_ptr<AVFrame, decltype(free_frame)> frame_guard(frame, free_frame);
        std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(pkt, free_pkt);
        if (!frame || !pkt)
            return false;

        auto drain = [&]() -> bool {
            while (avcodec_receive_packet(enc, pkt) == 0) {
                av_packet_rescale_ts(pkt, enc->time_base, stream->time_base);
                pkt->stream_index = stream->index;
                if (av_interleaved_write_frame(fmt, pkt) < 0)
                    return false;
            }
            return true;
        };

        for (int i = 0; i < 4; ++i) {
            frame->format = enc->pix_fmt;
            frame->width = enc->width;
            frame->height = enc->height;
            if (av_frame_get_buffer(frame, 0) < 0)
                return false;
            std::memset(frame->data[0], 128 + i * 8, size_t(frame->linesize[0]) * size_t(enc->height));
            std::memset(frame->data[1], 128, size_t(frame->linesize[1]) * size_t(enc->height / 2));
            std::memset(frame->data[2], 128, size_t(frame->linesize[2]) * size_t(enc->height / 2));
            frame->pts = i;
            if (avcodec_send_frame(enc, frame) < 0)
                return false;
            av_frame_unref(frame);
            if (!drain())
                return false;
        }
        if (avcodec_send_frame(enc, nullptr) < 0 || !drain())
            return false;
        return av_write_trailer(fmt) >= 0;
    };

    const fs::path root = fs::temp_directory_path() / "lfs_test_bitstream_pq_metadata";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    const fs::path pq_mp4 = root / "bitstream_pq.mp4";
    ASSERT_TRUE(write_bitstream_mp4(pq_mp4, /*embed_pq_vui=*/true));

    // Confirm container headers omit transfer metadata before avformat_find_stream_info().
    {
        AVFormatContext* raw = nullptr;
        ASSERT_GE(avformat_open_input(&raw, pq_mp4.string().c_str(), nullptr, nullptr), 0);
        ASSERT_GE(raw->nb_streams, 1u);
        EXPECT_EQ(raw->streams[0]->codecpar->color_trc, AVCOL_TRC_UNSPECIFIED);
        avformat_close_input(&raw);
    }

    // readRecordingMetadata must probe bitstream colorimetry and classify stream 0 as HDR10 (not SDR).
    const auto pq_meta = readRecordingMetadata(pq_mp4, CameraVendor::Auto);
    ASSERT_TRUE(pq_meta.report.contains("video_tracks") && !pq_meta.report["video_tracks"].empty());
    const auto& pq_track = pq_meta.report["video_tracks"][0];
    EXPECT_TRUE(pq_track.value("hdr", false));
    EXPECT_TRUE(pq_track.value("hdr_to_sdr_supported", false));
    EXPECT_EQ(pq_track.value("hdr_type", std::string{}), "HDR10");
    EXPECT_TRUE(pq_track.value("color_known", false));
    const auto pq_key = lfs::io::video::VideoColorStreamKey::make(pq_mp4, 0);
    ASSERT_TRUE(pq_meta.stream_hdr_formats.contains(pq_key));
    EXPECT_EQ(pq_meta.stream_hdr_formats.at(pq_key), lfs::io::HdrFormat::HDR10);

    // An UNKNOWN entry in an authoritative table must not suppress Video's own stream color probe.
    {
        lfs::io::video::VideoStreamSourceColors unknown_formats;
        unknown_formats[pq_key] = lfs::io::HdrFormat::UNKNOWN;
        VideoOptions vopts;
        vopts.decoder = VideoDecoder::Software;
        vopts.color = lfs::io::video::VideoColorOptions::original();
        vopts.resolved_colors = std::make_shared<const lfs::io::video::VideoStreamColorTable>(
            lfs::io::video::buildVideoStreamColorTable(unknown_formats, vopts.color));
        Video video(pq_mp4, 64, {}, vopts);
        EXPECT_EQ(video.diagnostics().resolved_color.hdr_format, lfs::io::HdrFormat::HDR10);
    }

    // Genuinely untagged MP4 (unspecified in both container and bitstream) must be recorded as UNKNOWN
    // (not frozen as confirmed SDR) and must not generate a file-level fallback entry.
    const fs::path untagged_mp4 = root / "untagged.mp4";
    ASSERT_TRUE(write_bitstream_mp4(untagged_mp4, /*embed_pq_vui=*/false));
    const auto untagged_meta = readRecordingMetadata(untagged_mp4, CameraVendor::Auto);
    ASSERT_TRUE(untagged_meta.report.contains("video_tracks") && !untagged_meta.report["video_tracks"].empty());
    EXPECT_FALSE(untagged_meta.report["video_tracks"][0].value("color_known", true));
    const auto untagged_key = lfs::io::video::VideoColorStreamKey::make(untagged_mp4, 0);
    ASSERT_TRUE(untagged_meta.stream_hdr_formats.contains(untagged_key));
    EXPECT_EQ(untagged_meta.stream_hdr_formats.at(untagged_key), lfs::io::HdrFormat::UNKNOWN);
    {
        const auto untagged_table = lfs::io::video::buildVideoStreamColorTable(
            untagged_meta.stream_hdr_formats, lfs::io::video::VideoColorOptions::hdrToSdr());
        EXPECT_FALSE(untagged_table.find(untagged_mp4, -1).has_value());
    }

    // A Log LUT replaces the plain conversion of the decoded frame.
    {
        VideoOptions vopts;
        vopts.decoder = VideoDecoder::Software;
        vopts.color = lfs::io::video::VideoColorOptions::builtin("sony-slog3");
        Video video(untagged_mp4, 64, {}, vopts);
        VideoFrame frame;
        ASSERT_TRUE(video.next(frame, 0.0));
        const auto lut = lfs::io::video::logProfileLut("sony-slog3");
        // S-Log3 defaults to full range when container/bitstream color_range is unspecified.
        const float code = 128.0f / 255.0f;
        const auto expected = lfs::io::video::sampleCubeLut(lfs::io::video::cubeLutView(*lut), {code, code, code});
        const auto rgb = frame.rgb.cpu().contiguous();
        const auto* const pixel = rgb.ptr<uint8_t>() + (24 * 64 + 32) * 3;
        EXPECT_NEAR(pixel[0], expected.r * 255.0f, 1.5f);
        EXPECT_NEAR(pixel[1], expected.g * 255.0f, 1.5f);
        EXPECT_NEAR(pixel[2], expected.b * 255.0f, 1.5f);
        EXPECT_STREQ(video.diagnostics().color_conversion_backend, "cpu_lut3d");
        EXPECT_EQ(video.diagnostics().color_converted_frames, 1u);
    }

    // Mixed 2-stream container (stream 0 = HDR10 PQ, stream 1 = untagged): stream 1 must NOT
    // inherit stream 0's HDR10 classification through a file-level fallback.
    {
        const fs::path mixed_mp4 = root / "mixed_hdr0_untagged1.mp4";
        AVFormatContext* in0_raw = nullptr;
        AVFormatContext* in1_raw = nullptr;
        ASSERT_GE(avformat_open_input(&in0_raw, pq_mp4.string().c_str(), nullptr, nullptr), 0);
        ASSERT_GE(avformat_open_input(&in1_raw, untagged_mp4.string().c_str(), nullptr, nullptr), 0);
        const auto close_in = [](AVFormatContext* c) { avformat_close_input(&c); };
        std::unique_ptr<AVFormatContext, decltype(close_in)> in0(in0_raw, close_in);
        std::unique_ptr<AVFormatContext, decltype(close_in)> in1(in1_raw, close_in);
        ASSERT_GE(avformat_find_stream_info(in0.get(), nullptr), 0);
        ASSERT_GE(avformat_find_stream_info(in1.get(), nullptr), 0);

        AVFormatContext* out_raw = nullptr;
        ASSERT_GE(avformat_alloc_output_context2(&out_raw, nullptr, "mp4", mixed_mp4.string().c_str()), 0);
        ASSERT_NE(out_raw, nullptr);
        const auto close_out = [](AVFormatContext* c) {
            if (c) {
                if (c->pb)
                    avio_closep(&c->pb);
                avformat_free_context(c);
            }
        };
        std::unique_ptr<AVFormatContext, decltype(close_out)> out(out_raw, close_out);
        AVStream* out_s0 = avformat_new_stream(out.get(), nullptr);
        AVStream* out_s1 = avformat_new_stream(out.get(), nullptr);
        ASSERT_NE(out_s0, nullptr);
        ASSERT_NE(out_s1, nullptr);
        ASSERT_GE(avcodec_parameters_copy(out_s0->codecpar, in0->streams[0]->codecpar), 0);
        ASSERT_GE(avcodec_parameters_copy(out_s1->codecpar, in1->streams[0]->codecpar), 0);
        out_s0->time_base = in0->streams[0]->time_base;
        out_s1->time_base = in1->streams[0]->time_base;
        out_s0->codecpar->codec_tag = 0;
        out_s1->codecpar->codec_tag = 0;
        ASSERT_GE(avio_open(&out->pb, mixed_mp4.string().c_str(), AVIO_FLAG_WRITE), 0);
        ASSERT_GE(avformat_write_header(out.get(), nullptr), 0);

        AVPacket* pkt = av_packet_alloc();
        const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
        std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(pkt, free_pkt);
        ASSERT_NE(pkt, nullptr);
        auto copy_stream = [&](AVFormatContext* src, const int dst_idx) {
            while (av_read_frame(src, pkt) >= 0) {
                if (pkt->stream_index == 0) {
                    av_packet_rescale_ts(pkt, src->streams[0]->time_base, out->streams[dst_idx]->time_base);
                    pkt->stream_index = dst_idx;
                    pkt->pos = -1;
                    ASSERT_GE(av_interleaved_write_frame(out.get(), pkt), 0);
                }
                av_packet_unref(pkt);
            }
        };
        copy_stream(in0.get(), 0);
        copy_stream(in1.get(), 1);
        ASSERT_GE(av_write_trailer(out.get()), 0);
        out.reset();

        const auto mixed_meta = readRecordingMetadata(mixed_mp4, CameraVendor::Auto);
        const auto k0 = lfs::io::video::VideoColorStreamKey::make(mixed_mp4, 0);
        const auto k1 = lfs::io::video::VideoColorStreamKey::make(mixed_mp4, 1);
        ASSERT_TRUE(mixed_meta.stream_hdr_formats.contains(k0));
        ASSERT_TRUE(mixed_meta.stream_hdr_formats.contains(k1));
        EXPECT_EQ(mixed_meta.stream_hdr_formats.at(k0), lfs::io::HdrFormat::HDR10);
        EXPECT_EQ(mixed_meta.stream_hdr_formats.at(k1), lfs::io::HdrFormat::UNKNOWN);

        const auto mixed_table = std::make_shared<const lfs::io::video::VideoStreamColorTable>(
            lfs::io::video::buildVideoStreamColorTable(
                mixed_meta.stream_hdr_formats, lfs::io::video::VideoColorOptions::hdrToSdr()));
        EXPECT_FALSE(mixed_table->find(mixed_mp4, -1).has_value());

        VideoOptions s1_opts;
        s1_opts.decoder = VideoDecoder::Software;
        s1_opts.video_stream_index = 1;
        s1_opts.color = lfs::io::video::VideoColorOptions::hdrToSdr();
        s1_opts.resolved_colors = mixed_table;
        Video s1_video(mixed_mp4, 64, {}, s1_opts);
        EXPECT_EQ(s1_video.diagnostics().resolved_color.operation,
                  lfs::io::video::ResolvedVideoColor::Operation::Identity);
        EXPECT_EQ(s1_video.diagnostics().resolved_color.hdr_format, lfs::io::HdrFormat::UNKNOWN);
    }

    // Mixed SDR + untagged 2-stream container: decoding stream 1 must preserve UNKNOWN (never
    // promote it to confirmed SDR), so recordResolvedVideoStream() never synthesizes a -1 fallback.
    {
        const fs::path mixed_sdr_mp4 = root / "mixed_sdr0_untagged1.mp4";
        AVFormatContext* in0_raw = nullptr;
        AVFormatContext* in1_raw = nullptr;
        ASSERT_GE(avformat_open_input(&in0_raw, untagged_mp4.string().c_str(), nullptr, nullptr), 0);
        ASSERT_GE(avformat_open_input(&in1_raw, untagged_mp4.string().c_str(), nullptr, nullptr), 0);
        const auto close_in = [](AVFormatContext* c) { avformat_close_input(&c); };
        std::unique_ptr<AVFormatContext, decltype(close_in)> in0(in0_raw, close_in);
        std::unique_ptr<AVFormatContext, decltype(close_in)> in1(in1_raw, close_in);
        ASSERT_GE(avformat_find_stream_info(in0.get(), nullptr), 0);
        ASSERT_GE(avformat_find_stream_info(in1.get(), nullptr), 0);

        AVFormatContext* out_raw = nullptr;
        ASSERT_GE(avformat_alloc_output_context2(&out_raw, nullptr, "mp4", mixed_sdr_mp4.string().c_str()), 0);
        ASSERT_NE(out_raw, nullptr);
        const auto close_out = [](AVFormatContext* c) {
            if (c) {
                if (c->pb)
                    avio_closep(&c->pb);
                avformat_free_context(c);
            }
        };
        std::unique_ptr<AVFormatContext, decltype(close_out)> out(out_raw, close_out);
        AVStream* out_s0 = avformat_new_stream(out.get(), nullptr);
        AVStream* out_s1 = avformat_new_stream(out.get(), nullptr);
        ASSERT_NE(out_s0, nullptr);
        ASSERT_NE(out_s1, nullptr);
        ASSERT_GE(avcodec_parameters_copy(out_s0->codecpar, in0->streams[0]->codecpar), 0);
        ASSERT_GE(avcodec_parameters_copy(out_s1->codecpar, in1->streams[0]->codecpar), 0);
        out_s0->time_base = in0->streams[0]->time_base;
        out_s1->time_base = in1->streams[0]->time_base;
        out_s0->codecpar->codec_tag = 0;
        out_s1->codecpar->codec_tag = 0;
        out_s0->codecpar->color_trc = AVCOL_TRC_BT709;
        out_s0->codecpar->color_primaries = AVCOL_PRI_BT709;
        out_s0->codecpar->color_space = AVCOL_SPC_BT709;
        ASSERT_GE(avio_open(&out->pb, mixed_sdr_mp4.string().c_str(), AVIO_FLAG_WRITE), 0);
        ASSERT_GE(avformat_write_header(out.get(), nullptr), 0);

        AVPacket* pkt = av_packet_alloc();
        const auto free_pkt = [](AVPacket* p) { av_packet_free(&p); };
        std::unique_ptr<AVPacket, decltype(free_pkt)> pkt_guard(pkt, free_pkt);
        ASSERT_NE(pkt, nullptr);
        auto copy_stream = [&](AVFormatContext* src, const int dst_idx) {
            while (av_read_frame(src, pkt) >= 0) {
                if (pkt->stream_index == 0) {
                    av_packet_rescale_ts(pkt, src->streams[0]->time_base, out->streams[dst_idx]->time_base);
                    pkt->stream_index = dst_idx;
                    pkt->pos = -1;
                    ASSERT_GE(av_interleaved_write_frame(out.get(), pkt), 0);
                }
                av_packet_unref(pkt);
            }
        };
        copy_stream(in0.get(), 0);
        copy_stream(in1.get(), 1);
        ASSERT_GE(av_write_trailer(out.get()), 0);
        out.reset();

        const auto meta = readRecordingMetadata(mixed_sdr_mp4, CameraVendor::Auto);
        auto table = std::make_shared<const lfs::io::video::VideoStreamColorTable>(
            lfs::io::video::buildVideoStreamColorTable(
                meta.stream_hdr_formats, lfs::io::video::VideoColorOptions::original()));

        VideoOptions s0_opts;
        s0_opts.decoder = VideoDecoder::Software;
        s0_opts.video_stream_index = 0;
        s0_opts.color = lfs::io::video::VideoColorOptions::original();
        s0_opts.resolved_colors = table;
        Video s0_video(mixed_sdr_mp4, 64, {}, s0_opts);

        VideoOptions s1_opts = s0_opts;
        s1_opts.video_stream_index = 1;
        Video s1_video(mixed_sdr_mp4, 64, {}, s1_opts);

        EXPECT_EQ(s0_video.diagnostics().resolved_color.hdr_format, lfs::io::HdrFormat::SDR);
        EXPECT_EQ(s1_video.diagnostics().resolved_color.operation,
                  lfs::io::video::ResolvedVideoColor::Operation::Identity);
        EXPECT_EQ(s1_video.diagnostics().resolved_color.hdr_format, lfs::io::HdrFormat::UNKNOWN);

        recordResolvedVideoStream(table, mixed_sdr_mp4, s0_video.diagnostics().video_stream_index,
                                  s0_video.diagnostics().resolved_color);
        recordResolvedVideoStream(table, mixed_sdr_mp4, s1_video.diagnostics().video_stream_index,
                                  s1_video.diagnostics().resolved_color);

        ASSERT_TRUE(table->find(mixed_sdr_mp4, 0).has_value());
        ASSERT_TRUE(table->find(mixed_sdr_mp4, 1).has_value());
        EXPECT_EQ(table->find(mixed_sdr_mp4, 0)->hdr_format, lfs::io::HdrFormat::SDR);
        EXPECT_EQ(table->find(mixed_sdr_mp4, 1)->hdr_format, lfs::io::HdrFormat::UNKNOWN);
        EXPECT_FALSE(table->find(mixed_sdr_mp4, -1).has_value());
    }

    fs::remove_all(root, ec);
}

TEST(SlamColmapExport, AutoCircularFisheyeExportsNativeMaskToKeyframesAndNonKeyframes) {
    namespace fs = std::filesystem;
    using namespace lfs::slam;

    static std::atomic<uint64_t> serial{0};
    const uint64_t tag =
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
        (serial.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
    const fs::path root = fs::temp_directory_path() / std::format("lfs_test_auto_circular_fisheye_{}", tag);
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);

    // End-to-end probeVideoAutoCircularFisheye check on real image-sequence directories on disk.
    {
        const fs::path fish_seq = root / "fisheye_seq";
        const fs::path rect_seq = root / "rect_seq";
        fs::create_directories(fish_seq);
        fs::create_directories(rect_seq);
        constexpr int kSeqW = 256;
        constexpr int kSeqH = 256;
        auto fish_rgb = lfs::core::Tensor::empty({size_t(kSeqH), size_t(kSeqW), size_t{3}},
                                                 lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memset(fish_rgb.ptr<uint8_t>(), 4, size_t(kSeqW) * size_t(kSeqH) * 3);
        uint8_t* fpx = fish_rgb.ptr<uint8_t>();
        for (int y = 0; y < kSeqH; ++y) {
            for (int x = 0; x < kSeqW; ++x) {
                if (std::hypot(double(x) - 128.0, double(y) - 128.0) <= 114.0) {
                    const uint8_t v = uint8_t(130 + ((x * 7 + y * 13) % 70));
                    uint8_t* p = fpx + (size_t(y) * size_t(kSeqW) + size_t(x)) * 3;
                    p[0] = v;
                    p[1] = v;
                    p[2] = v;
                }
            }
        }
        auto rect_rgb = lfs::core::Tensor::empty({size_t(kSeqH), size_t(kSeqW), size_t{3}},
                                                 lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        std::memset(rect_rgb.ptr<uint8_t>(), 140, size_t(kSeqW) * size_t(kSeqH) * 3);
        for (int i = 0; i < 4; ++i) {
            lfs::core::save_image_u8(fish_seq / std::format("frame_{:04}.png", i), fish_rgb);
            lfs::core::save_image_u8(rect_seq / std::format("frame_{:04}.png", i), rect_rgb);
        }

        VideoOptions vopts;
        vopts.sequence_fps = 1.0;

        Calibration auto_pinhole;
        auto_pinhole.width = kSeqW;
        auto_pinhole.height = kSeqH;
        auto_pinhole.fx = 220.0;
        auto_pinhole.fy = 220.0;
        auto_pinhole.cx = 128.0;
        auto_pinhole.cy = 128.0;
        auto_pinhole.source = "Automatic pinhole estimate (self-calibrated)";

        const auto detected = probeVideoAutoCircularFisheye(fish_seq, vopts, auto_pinhole, 128, 128);
        ASSERT_TRUE(detected.has_value());
        EXPECT_EQ(detected->calibration.model, Calibration::Model::Fisheye);
        EXPECT_TRUE(detected->calibration.isAutoCircularFisheye());
        ASSERT_TRUE(detected->tracking_mask.is_valid());
        ASSERT_TRUE(detected->native_mask.is_valid());
        EXPECT_EQ(detected->tracking_mask.shape()[0], 128u);
        EXPECT_EQ(detected->native_mask.shape()[0], size_t(kSeqH));

        // Explicit or metadata calibrations must bypass auto circular fisheye probing.
        Calibration explicit_cal = auto_pinhole;
        explicit_cal.source = "Calibration file: camera.json";
        EXPECT_FALSE(probeVideoAutoCircularFisheye(fish_seq, vopts, explicit_cal, 128, 128).has_value());

        Calibration meta_cal = auto_pinhole;
        meta_cal.source = "Embedded metadata calibration";
        EXPECT_FALSE(probeVideoAutoCircularFisheye(fish_seq, vopts, meta_cal, 128, 128).has_value());

        // Rectilinear image sequence must not trigger false detection.
        EXPECT_FALSE(probeVideoAutoCircularFisheye(rect_seq, vopts, auto_pinhole, 128, 128).has_value());
    }

    constexpr int kW = 64;
    constexpr int kH = 64;
    auto rgb = lfs::core::Tensor::empty({size_t(kH), size_t(kW), size_t{3}},
                                        lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(rgb.ptr<uint8_t>(), 150, size_t(kW) * size_t(kH) * 3);
    const fs::path img0 = root / "frame_0.jpg";
    const fs::path img1 = root / "frame_1.jpg";
    const fs::path img2 = root / "frame_2.jpg";
    const fs::path img3 = root / "frame_3.jpg";
    lfs::core::save_image_u8(img0, rgb, 92);
    lfs::core::save_image_u8(img1, rgb, 92);
    lfs::core::save_image_u8(img2, rgb, 92);
    lfs::core::save_image_u8(img3, rgb, 92);

    const auto aperture_mask = buildCircularApertureMask(kW, kH, 32.0, 32.0, 26.0, 2.0);
    ASSERT_TRUE(aperture_mask.is_valid());

    // Dynamic mask clearing the top half of the frame (tests AND composition with native_valid_mask).
    auto dynamic_mask = lfs::core::Tensor::empty({size_t(kH), size_t(kW)},
                                                 lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    std::memset(dynamic_mask.ptr<uint8_t>(), 255, size_t(kW) * size_t(kH));
    std::memset(dynamic_mask.ptr<uint8_t>(), 0, size_t(kW) * size_t(kH / 2));

    // User source mask clearing the right half of the frame (tests AND composition with source_mask_path).
    std::vector<uint8_t> user_mask_buf(size_t(kW) * size_t(kH), 255);
    for (int y = 0; y < kH; ++y)
        for (int x = kW / 2; x < kW; ++x)
            user_mask_buf[size_t(y) * size_t(kW) + size_t(x)] = 0;
    const fs::path user_mask_path = root / "user_mask_3.png";
    ASSERT_TRUE(lfs::core::save_png(user_mask_path, user_mask_buf.data(), kW, kH, 1, 8, 1));

    // Verify ParallelSubmapResult propagates clip_native_valid_masks onto exported keyframe samples.
    {
        Calibration cal;
        cal.model = Calibration::Model::Fisheye;
        cal.width = kW;
        cal.height = kH;
        cal.fx = 22.0;
        cal.fy = 22.0;
        cal.cx = 32.0;
        cal.cy = 32.0;
        cal.k = {0.04, -0.015, 0.0, 0.0};
        cal.source = "Automatic circular fisheye estimate (self-calibrated)";

        ParallelSubmapResult par;
        par.merged_map = std::make_unique<engine::SlamMap>();
        par.merged_camera = engine::CameraModel::fromMono(cal);
        par.total_frames_processed = 2;
        par.clip_native_valid_masks[0] = aperture_mask;

        auto make_kf = [&](uint32_t id, double t, const fs::path& p, double x) {
            auto kf = std::make_shared<engine::Keyframe>();
            kf->frame_id = id;
            kf->clip_id = 0;
            kf->mono_camera_index = 0;
            kf->timestamp = t;
            kf->source_local_timestamp = t;
            kf->source_image_path = p;
            kf->source_image_width = kW;
            kf->source_image_height = kH;
            kf->pose_cw.R = Eigen::Matrix3d::Identity();
            kf->pose_cw.t = Eigen::Vector3d(-x, 0.0, 0.0);
            return kf;
        };
        par.merged_map->addKeyframe(make_kf(1, 0.0, img0, 0.0));
        par.merged_map->addKeyframe(make_kf(2, 1.0, img2, 1.0));

        Snapshot par_snap;
        populateSnapshotFromMergedMap(par, par_snap);
        ASSERT_EQ(par_snap.cameras.size(), 2u);
        EXPECT_TRUE(par_snap.fisheye);
        EXPECT_EQ(par_snap.cameras[0].native_valid_mask.data_ptr(), aperture_mask.data_ptr());
        EXPECT_EQ(par_snap.cameras[1].native_valid_mask.data_ptr(), aperture_mask.data_ptr());
    }

    // Export 4 frames: KF0 (aperture only), non-KF1 (propagated aperture), KF2 (aperture AND dynamic),
    // KF3 (aperture AND user source_mask_path).
    Snapshot state;
    state.image_width = kW;
    state.image_height = kH;
    state.source_image_width = kW;
    state.source_image_height = kH;
    state.fx = 22.0;
    state.fy = 22.0;
    state.cx = 32.0;
    state.cy = 32.0;
    state.fisheye = true;
    state.radial_distortion = {0.04, -0.015, 0.0, 0.0};
    state.calibration_source = "Automatic circular fisheye estimate (self-calibrated)";

    auto make_sample = [&](uint32_t id, double t, const fs::path& p, double x, bool is_kf) {
        CameraSample s;
        s.id = id;
        s.is_slam_keyframe = is_kf;
        s.timestamp = t;
        s.source_local_timestamp = t;
        s.source_video_index = 0;
        s.source_image_path = p;
        s.source_image_width = kW;
        s.source_image_height = kH;
        s.image_width = kW;
        s.image_height = kH;
        s.rotation = glm::dmat3(1.0);
        s.center = glm::dvec3(x, 0.0, 0.0);
        s.sharpness = 200.0f;
        if (is_kf)
            s.native_valid_mask = aperture_mask;
        return s;
    };

    const CameraSample kf0 = make_sample(1, 0.0, img0, 0.0, true);
    const CameraSample non_kf = make_sample(2, 0.5, img1, 0.5, false);
    CameraSample kf2 = make_sample(3, 1.0, img2, 1.0, true);
    kf2.depth_valid_mask = dynamic_mask;
    CameraSample kf3 = make_sample(4, 1.5, img3, 1.5, true);
    kf3.source_mask_path = user_mask_path;
    state.cameras = {kf0, kf2, kf3};
    state.trajectory = {kf0, non_kf, kf2, kf3};

    const fs::path out_dir = root / "colmap_out";
    DatasetFrameSelectionOptions sel;
    sel.enabled = true;
    sel.use_tracked_trajectory = true;
    sel.sharp_only = false;
    sel.spatial_select = false;
    DatasetExportOptions opts;
    opts.undistort = false;
    exportColmapDataset(state, out_dir, 100, sel, nullptr, opts);

    const fs::path masks_dir = out_dir / "masks";
    ASSERT_TRUE(fs::exists(masks_dir));
    auto check_px = [&](const std::string& stem, int x, int y, uint8_t expected) {
        const fs::path mp = masks_dir / stem;
        ASSERT_TRUE(fs::exists(mp)) << "Missing mask " << stem;
        auto [data, mw, mh, mc] = lfs::core::load_image(mp);
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(mw, kW);
        EXPECT_EQ(mh, kH);
        EXPECT_EQ(data[(size_t(y) * size_t(mw) + size_t(x)) * size_t(mc)], expected)
            << stem << " at (" << x << "," << y << ")";
        lfs::core::free_image(data);
    };

    // KF0 and non-KF1: circular aperture propagated cleanly to both.
    for (const auto& stem : {"frame_0.png", "frame_1.png"}) {
        check_px(stem, 0, 0, 0);
        check_px(stem, 32, 32, 255);
    }
    // KF2: logical AND of circular aperture and top-half dynamic mask.
    check_px("frame_2.png", 0, 0, 0);
    check_px("frame_2.png", 32, 20, 0);   // cleared by dynamic mask
    check_px("frame_2.png", 32, 42, 255); // valid in both
    // KF3: logical AND of circular aperture and right-half user mask.
    check_px("frame_3.png", 0, 0, 0);     // cleared by circular aperture
    check_px("frame_3.png", 44, 32, 0);   // cleared by user mask
    check_px("frame_3.png", 20, 32, 255); // valid in both

    // Display rotation = 90 deg rotates an off-center aperture mask 90 deg clockwise
    // into a completely disjoint footprint from the unrotated disk.
    {
        const auto off_mask = buildCircularApertureMask(kW, kH, 16.0, 18.0, 10.0, 0.0);
        Snapshot rot_state;
        rot_state.image_width = kW;
        rot_state.image_height = kH;
        rot_state.source_image_width = kW;
        rot_state.source_image_height = kH;
        rot_state.fx = 22.0;
        rot_state.fy = 22.0;
        rot_state.cx = 16.0;
        rot_state.cy = 18.0;
        rot_state.fisheye = true;
        rot_state.display_rotation = 90;
        CameraSample r0 = make_sample(10, 0.0, img0, 0.0, true);
        r0.native_valid_mask = off_mask;
        CameraSample r1 = make_sample(11, 1.0, img1, 1.0, true);
        r1.native_valid_mask = off_mask;
        rot_state.cameras = {r0, r1};
        const fs::path rot_out = root / "colmap_rot";
        exportColmapDataset(rot_state, rot_out, 100, {}, nullptr, opts);
        auto [data, mw, mh, mc] = lfs::core::load_image(rot_out / "masks" / "frame_0.png");
        ASSERT_NE(data, nullptr);
        // Sensor (16, 18) rotated 90 deg CW in 64x64 maps to (63-18, 16) = (45, 16);
        // the original unrotated center (16, 18) must be masked out.
        EXPECT_EQ(data[(size_t(16) * size_t(mw) + size_t(45)) * size_t(mc)], 255);
        EXPECT_EQ(data[(size_t(18) * size_t(mw) + size_t(16)) * size_t(mc)], 0);
        lfs::core::free_image(data);
    }

    fs::remove_all(root, ec);
}

TEST(SlamLiveExportTest, ExplicitExportFpsUncappedAndRespectsOverlap) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_explicit_export_fps";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{root};

    constexpr uint32_t kClips = 3;
    constexpr size_t kPerClip = 1200;

    Snapshot snap;
    snap.video_count = kClips;
    for (uint32_t clip = 0; clip < kClips; ++clip) {
        const auto p = root / std::format("clip_{}.mp4", clip);
        std::ofstream ofs(p, std::ios::binary);
        ofs << "placeholder";
        snap.source_video_paths.push_back(p);
    }
    snap.source_video_path = snap.source_video_paths.front();
    snap.image_width = 640;
    snap.image_height = 480;
    snap.fx = 500.0;
    snap.fy = 500.0;
    snap.cx = 320.0;
    snap.cy = 240.0;

    // 3 clips x 1200 s = 3600 s total tracked duration at 1 Hz (3600 tracked frames).
    // Moving smoothly along a long corridor so frames are spatially distinct.
    uint32_t next_id = 1;
    for (uint32_t clip = 0; clip < kClips; ++clip) {
        for (size_t i = 0; i < kPerClip; ++i) {
            const double t = static_cast<double>(i);
            const double x = static_cast<double>(clip) * 500.0 + static_cast<double>(i) * 0.4;
            CameraSample s;
            s.id = next_id++;
            s.source_video_index = clip;
            s.source_video_path = snap.source_video_paths[clip];
            s.timestamp = t;
            s.source_local_timestamp = t;
            s.source_pts = static_cast<int64_t>(i * 1000);
            s.rotation = glm::dmat3(1.0);
            s.center = glm::dvec3(x, 0.0, 0.0);
            s.image_width = 640;
            s.image_height = 480;
            s.sharpness = (i % 10 == 0) ? 10.0f : 120.0f; // 10% blurry, 90% sharp (3240 sharp)
            s.is_slam_keyframe = (i % 20 == 0);
            snap.trajectory.push_back(s);
            if (s.is_slam_keyframe)
                snap.cameras.push_back(s);
        }
    }

    // 1. Default extraction rate (2 fps, no artificial 300/1000 cap): target scales with duration, bounded only by tracked frames.
    DatasetFrameSelectionOptions default_opts;
    default_opts.enabled = true;
    default_opts.sharp_only = true;
    default_opts.min_sharpness_ratio = 0.80f;
    default_opts.spatial_select = true;
    default_opts.max_overlap_pct = 70.0f;
    const auto default_prop = proposeDatasetKeyframes(snap, default_opts);
    EXPECT_NEAR(default_prop.tracked_duration_sec, 3597.0, 5.0);
    EXPECT_EQ(default_prop.auto_target_frames, kClips * kPerClip);
    EXPECT_GT(default_prop.proposed_keyframes, 1200u);
    EXPECT_LE(default_prop.proposed_keyframes, 3240u); // blurry frames still rejected

    // 2. Explicit 0.5 fps on 3600s capture -> ~1800 target (exceeds old 1000 cap!) and fast via spatial grid.
    DatasetFrameSelectionOptions half_fps = default_opts;
    half_fps.target_export_fps = 0.5f;
    const auto t0 = std::chrono::steady_clock::now();
    const auto p_half = proposeDatasetKeyframes(snap, half_fps);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    EXPECT_NEAR(static_cast<double>(p_half.auto_target_frames), 1799.0, 5.0);
    EXPECT_GT(p_half.proposed_keyframes, 1200u);
    EXPECT_LE(p_half.proposed_keyframes, p_half.auto_target_frames);
    EXPECT_LT(ms, 2000);

    // 3. Explicit 0.1 fps is honored (not clamped up to 0.25 fps).
    DatasetFrameSelectionOptions low_fps = default_opts;
    low_fps.target_export_fps = 0.1f;
    const auto p_low = proposeDatasetKeyframes(snap, low_fps);
    EXPECT_NEAR(static_cast<double>(p_low.auto_target_frames), 360.0, 5.0);
    EXPECT_LE(p_low.proposed_keyframes, p_low.auto_target_frames);

    // 4. Tight overlap threshold can still reduce extracted frames below the explicit FPS estimate.
    DatasetFrameSelectionOptions tight_ov = default_opts;
    tight_ov.target_export_fps = 1.0f;
    tight_ov.max_overlap_pct = 20.0f;
    const auto p_tight = proposeDatasetKeyframes(snap, tight_ov);
    EXPECT_NEAR(static_cast<double>(p_tight.auto_target_frames), 3597.0, 5.0);
    EXPECT_LT(p_tight.proposed_keyframes, p_tight.auto_target_frames);
}

TEST(SlamColmapExport, ProgressReportsAreMonotonicForColmapAndInMemoryHandoff) {
    using namespace lfs;
    const test::licht::TemporaryDirectory temporary("lfs-slam-export-progress");
    const auto& root = temporary.path;
    constexpr int width = 32;
    constexpr int height = 24;
    const std::vector<uint8_t> rgb(width * height * 3, 110);
    std::vector<uint8_t> alpha(width * height, 255);
    std::fill_n(alpha.begin(), width * 4, 0);

    const auto img1 = root / "f1.png";
    const auto img2 = root / "f2.png";
    const auto msk1 = root / "m1.png";
    const auto msk2 = root / "m2.png";
    ASSERT_TRUE(core::save_png(img1, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(img2, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(msk1, alpha.data(), width, height, 1, 8, 1));
    ASSERT_TRUE(core::save_png(msk2, alpha.data(), width, height, 1, 8, 1));

    slam::Snapshot state;
    state.image_width = width;
    state.image_height = height;
    state.fx = 28.0;
    state.fy = 28.0;
    state.cx = 16.0;
    state.cy = 12.0;

    slam::CameraSample cam1;
    cam1.id = 1;
    cam1.source_image_path = img1;
    cam1.source_mask_path = msk1;
    cam1.image_width = width;
    cam1.image_height = height;
    cam1.rotation = glm::dmat3(1.0);
    auto cam2 = cam1;
    cam2.id = 2;
    cam2.source_image_path = img2;
    cam2.source_mask_path = msk2;
    cam2.center = glm::dvec3(0.2, 0.0, 0.0);
    state.cameras = {cam1, cam2};

    auto verify_monotonic = [](const std::vector<std::tuple<int, size_t, size_t>>& events) {
        ASSERT_FALSE(events.empty());
        int max_phase = -1;
        size_t last_done = 0;
        bool saw_images_end = false;
        bool saw_masks_end = false;
        bool saw_writing = false;
        for (const auto& [phase, done, total] : events) {
            EXPECT_GE(phase, max_phase) << "Export phase regressed from " << max_phase << " to " << phase;
            if (phase == max_phase) {
                EXPECT_GE(done, last_done);
            }
            if (phase == static_cast<int>(slam::DatasetExportPhase::Images) && total == 2 && done == 2)
                saw_images_end = true;
            if (phase == static_cast<int>(slam::DatasetExportPhase::Masks) && total == 2 && done == 2)
                saw_masks_end = true;
            if (phase == static_cast<int>(slam::DatasetExportPhase::Writing))
                saw_writing = true;
            max_phase = phase;
            last_done = done;
        }
        EXPECT_TRUE(saw_images_end);
        EXPECT_TRUE(saw_masks_end);
        EXPECT_TRUE(saw_writing);
    };

    std::vector<std::tuple<int, size_t, size_t>> colmap_events;
    slam::DatasetExportOptions opts;
    opts.binary = true;
    opts.undistort = false;
    opts.progress = [&](slam::DatasetExportPhase phase, size_t done, size_t total) {
        colmap_events.emplace_back(static_cast<int>(phase), done, total);
    };
    ASSERT_NO_THROW(slam::exportColmapDataset(state, root / "colmap_out", 100, {}, nullptr, opts));
    verify_monotonic(colmap_events);

    std::vector<std::tuple<int, size_t, size_t>> handoff_events;
    auto handoff = slam::buildLoadedSceneFromSnapshot(
        state, root / "handoff_cache", {}, {}, nullptr,
        [&](slam::DatasetExportPhase phase, size_t done, size_t total) {
            handoff_events.emplace_back(static_cast<int>(phase), done, total);
        });
    EXPECT_EQ(handoff.camera_count, 2u);
    verify_monotonic(handoff_events);
}

TEST(SlamColmapExport, CooperativeCancellationStopsColmapExportAndInMemoryHandoff) {
    using namespace lfs;
    const test::licht::TemporaryDirectory temporary("lfs-slam-export-cancel");
    const auto& root = temporary.path;
    constexpr int width = 32;
    constexpr int height = 24;
    const std::vector<uint8_t> rgb(width * height * 3, 120);
    std::vector<uint8_t> alpha(width * height, 255);
    std::fill_n(alpha.begin(), width * 4, 0);

    const auto img1 = root / "f1.png";
    const auto img2 = root / "f2.png";
    const auto img3 = root / "f3.png";
    const auto msk1 = root / "m1.png";
    ASSERT_TRUE(core::save_png(img1, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(img2, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(img3, rgb.data(), width, height, 3, 8, 1));
    ASSERT_TRUE(core::save_png(msk1, alpha.data(), width, height, 1, 8, 1));

    slam::Snapshot state;
    state.image_width = width;
    state.image_height = height;
    state.fx = 28.0;
    state.fy = 28.0;
    state.cx = 16.0;
    state.cy = 12.0;
    for (uint32_t i = 0; i < 3; ++i) {
        slam::CameraSample cam;
        cam.id = i + 1;
        cam.source_image_path = (i == 0) ? img1 : ((i == 1) ? img2 : img3);
        cam.source_mask_path = msk1;
        cam.image_width = width;
        cam.image_height = height;
        cam.rotation = glm::dmat3(1.0);
        cam.center = glm::dvec3(0.2 * double(i), 0.0, 0.0);
        state.cameras.push_back(std::move(cam));
    }

    // 1. Pre-cancelled token throws OperationCancelled without touching an existing directory.
    {
        const auto existing_out = root / "pre_cancelled";
        std::filesystem::create_directories(existing_out / "sparse" / "0");
        const auto sentinel = existing_out / "sparse" / "0" / "keep.txt";
        {
            std::ofstream out(sentinel);
            out << "untouched";
        }
        std::stop_source stop;
        stop.request_stop();
        slam::DatasetExportOptions opts;
        opts.binary = true;
        opts.stop = stop.get_token();
        EXPECT_THROW(slam::exportColmapDataset(state, existing_out, 100, {}, nullptr, opts),
                     core::OperationCancelled);
        EXPECT_TRUE(std::filesystem::is_regular_file(sentinel));
    }

    // 2. Mid-flight cancellation during disk export progress aborts promptly with OperationCancelled.
    {
        std::stop_source stop;
        slam::DatasetExportOptions opts;
        opts.binary = true;
        opts.stop = stop.get_token();
        opts.progress = [&](slam::DatasetExportPhase phase, size_t done, size_t) {
            if (phase == slam::DatasetExportPhase::Images && done >= 1)
                stop.request_stop();
        };
        const auto mid_out = root / "mid_cancelled";
        EXPECT_THROW(slam::exportColmapDataset(state, mid_out, 100, {}, nullptr, opts),
                     core::OperationCancelled);
        EXPECT_FALSE(std::filesystem::exists(mid_out / "sparse" / "0" / "cameras.bin"));
    }

    // 3. Mid-flight cancellation during persistent in-memory handoff aborts promptly with OperationCancelled.
    {
        const auto handoff_dir = root / "handoff_cancel";
        std::filesystem::create_directories(handoff_dir);
        std::stop_source stop;
        EXPECT_THROW(
            (void)slam::buildLoadedSceneFromSnapshot(
                state, handoff_dir, {}, {}, nullptr,
                [&](slam::DatasetExportPhase phase, size_t done, size_t) {
                    if (phase == slam::DatasetExportPhase::Images && done >= 1)
                        stop.request_stop();
                },
                /*persist_dataset=*/true, std::nullopt, stop.get_token()),
            core::OperationCancelled);
        EXPECT_FALSE(std::filesystem::exists(handoff_dir / "sparse" / "0" / "cameras.bin"));
    }

    // 4. Mid-flight cancellation during transient in-memory handoff aborts promptly with OperationCancelled.
    {
        std::stop_source stop;
        EXPECT_THROW(
            (void)slam::buildLoadedSceneFromSnapshot(
                state, root / "handoff_transient_cancel", {}, {}, nullptr,
                [&](slam::DatasetExportPhase phase, size_t done, size_t) {
                    if (phase == slam::DatasetExportPhase::Images && done >= 1)
                        stop.request_stop();
                },
                /*persist_dataset=*/false, std::nullopt, stop.get_token()),
            core::OperationCancelled);
    }
}

TEST(SlamLiveExportTest, ExportColmapResizesWorkingResolutionNativeMaskToCameraSize) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_export_working_res_mask";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};

    constexpr int kWidth = 64;
    constexpr int kHeight = 48;
    auto img0 = root / "cam0.png";
    auto img1 = root / "cam1.png";
    std::vector<uint8_t> rgb(static_cast<size_t>(kWidth) * kHeight * 3, 180);
    ASSERT_TRUE(lfs::core::save_png(img0, rgb.data(), kWidth, kHeight, 3, 8, 1));
    ASSERT_TRUE(lfs::core::save_png(img1, rgb.data(), kWidth, kHeight, 3, 8, 1));

    // Working-resolution mask (half native dimensions) with a masked top-left block.
    constexpr int kMaskW = kWidth / 2;
    constexpr int kMaskH = kHeight / 2;
    auto lowres_mask = lfs::core::Tensor::empty({kMaskH, kMaskW}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    uint8_t* mptr = lowres_mask.ptr<uint8_t>();
    std::fill_n(mptr, static_cast<size_t>(kMaskW) * kMaskH, uint8_t{255});
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            mptr[static_cast<size_t>(y) * kMaskW + x] = 0;

    lfs::slam::Snapshot state;
    state.image_width = kWidth;
    state.image_height = kHeight;
    state.fx = 50.0;
    state.fy = 50.0;
    state.cx = kWidth * 0.5;
    state.cy = kHeight * 0.5;
    state.points = lfs::core::Tensor::zeros({4, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    state.colors = lfs::core::Tensor::full({4, 3}, 0.5f, lfs::core::Device::CPU, lfs::core::DataType::Float32);

    auto make_cam = [&](uint32_t id, const fs::path& img, float tx) {
        lfs::slam::CameraSample c;
        c.id = id;
        c.timestamp = double(id);
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(tx, 0.0, 0.0);
        c.image_path = img;
        c.source_image_path = img;
        c.image_width = kWidth;
        c.image_height = kHeight;
        c.source_image_width = kWidth;
        c.source_image_height = kHeight;
        c.fx = 50.0;
        c.fy = 50.0;
        c.cx = kWidth * 0.5;
        c.cy = kHeight * 0.5;
        c.native_valid_mask = lowres_mask;
        return c;
    };
    state.cameras.push_back(make_cam(0, img0, 0.0f));
    state.cameras.push_back(make_cam(1, img1, 0.5f));

    const auto out_dir = root / "colmap_out";
    lfs::slam::DatasetExportOptions opts;
    opts.binary = true;
    ASSERT_NO_THROW(lfs::slam::exportColmapDataset(state, out_dir, 100, {}, nullptr, opts));

    const auto mask0 = out_dir / "masks" / "cam0.png";
    const auto mask1 = out_dir / "masks" / "cam1.png";
    ASSERT_TRUE(fs::is_regular_file(mask0));
    ASSERT_TRUE(fs::is_regular_file(mask1));

    auto [data, mw, mh, mc] = lfs::core::load_image(mask0);
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(mw, kWidth);
    EXPECT_EQ(mh, kHeight);
    EXPECT_EQ(data[0], 0);
    EXPECT_EQ(data[(static_cast<size_t>(kHeight - 1) * kWidth + (kWidth - 1)) * mc], 255);
    lfs::core::free_image(data);
}

TEST(SlamColmapExport, OpticalSharpnessCudaMatchesCpuBitExactlyAndReportsPreparingProgress) {
    // Verify GPU optical sharpness matches CPU across both step=1 (<960px) and step=2 (>=960px) sizes.
    for (const auto [w, h] : std::array<std::pair<int, int>, 2>{{{65, 49}, {1024, 961}}}) {
        auto cpu_rgb = lfs::core::Tensor::empty(
            {static_cast<size_t>(h), static_cast<size_t>(w), 3},
            lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* ptr = cpu_rgb.ptr<uint8_t>();
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t base = (static_cast<size_t>(y) * w + x) * 3;
                ptr[base + 0] = static_cast<uint8_t>((x * 7 + y * 3) & 0xFF);
                ptr[base + 1] = static_cast<uint8_t>(((x * x + y * 13) ^ (x * 5 - y * 11)) & 0xFF);
                ptr[base + 2] = static_cast<uint8_t>((x + y * 17) & 0xFF);
            }
        }
        const float cpu_score = lfs::slam::computeOpticalSharpness(ptr, w, h);
        const float cpu_tensor_score = lfs::slam::computeOpticalSharpness(cpu_rgb);
        const float cuda_tensor_score = lfs::slam::computeOpticalSharpness(cpu_rgb.cuda());
        EXPECT_GT(cpu_score, 0.0f);
        EXPECT_FLOAT_EQ(cpu_tensor_score, cpu_score);
        EXPECT_NEAR(cuda_tensor_score, cpu_score, 1e-5f);
    }

    // Verify proposeDatasetKeyframes emits Preparing progress updates when scoring uncached images.
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_slam_prep_progress";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};
    lfs::slam::Snapshot state;
    state.image_width = 32;
    state.image_height = 24;
    state.fx = 50.0;
    state.fy = 50.0;
    state.cx = 16.0;
    state.cy = 12.0;

    for (uint32_t i = 0; i < 4; ++i) {
        const auto img_path = root / std::format("f{}.png", i);
        std::vector<uint8_t> rgb(32 * 24 * 3, 0);
        for (size_t k = 0; k < rgb.size(); k += 3)
            rgb[k + 1] = static_cast<uint8_t>(((k / 3 + i * 7) % 2) ? 220 : 20);
        ASSERT_TRUE(lfs::core::save_png(img_path, rgb.data(), 32, 24, 3, 8, 1));

        lfs::slam::CameraSample c;
        c.id = i;
        c.timestamp = double(i);
        c.rotation = glm::dmat3(1.0);
        c.center = glm::dvec3(double(i), 0.0, 0.0);
        c.image_path = img_path;
        c.source_image_path = img_path;
        c.image_width = 32;
        c.image_height = 24;
        c.source_image_width = 32;
        c.source_image_height = 24;
        c.fx = 50.0;
        c.fy = 50.0;
        c.cx = 16.0;
        c.cy = 12.0;
        state.cameras.push_back(std::move(c));
    }

    std::vector<std::tuple<lfs::slam::DatasetExportPhase, size_t, size_t>> events;
    lfs::slam::DatasetFrameSelectionOptions sel;
    sel.enabled = true;
    sel.sharp_only = true;
    std::unordered_map<uint32_t, float> cache;
    const auto proposal = lfs::slam::proposeDatasetKeyframes(
        state, sel, &cache,
        [&](lfs::slam::DatasetExportPhase phase, size_t done, size_t total) {
            events.emplace_back(phase, done, total);
        });
    EXPECT_EQ(proposal.total_keyframes, 4u);
    EXPECT_EQ(cache.size(), 4u);
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(std::get<0>(events.front()), lfs::slam::DatasetExportPhase::Preparing);
    EXPECT_EQ(std::get<1>(events.front()), 0u);
    EXPECT_EQ(std::get<2>(events.front()), 4u);
    EXPECT_EQ(std::get<0>(events.back()), lfs::slam::DatasetExportPhase::Preparing);
    EXPECT_EQ(std::get<1>(events.back()), 4u);
    EXPECT_EQ(std::get<2>(events.back()), 4u);
}

TEST(SlamVideoSeek, ExtractNativeVideoBatchesExtractsAllChunkedFramesWithoutLoss) {
    if (!hasCudaDeviceForVideoTests())
        GTEST_SKIP() << "CUDA device required to encode synthetic MP4 fixture";
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_batch_extract";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};

    const auto video_path = root / "clip.mp4";
    constexpr int kW = 64;
    constexpr int kH = 48;
    constexpr int kFrames = 120;
    writeSyntheticColorMp4(video_path, kW, kH, 30, kFrames, 0);

    lfs::slam::NativeVideoExtractBatch batch;
    batch.source = video_path;
    for (int f = 0; f < kFrames; f += 2) {
        batch.requests.push_back({static_cast<uint64_t>(f), double(f) / 30.0});
    }
    const size_t expected_count = batch.requests.size();
    std::mutex seen_mutex;
    std::unordered_set<uint64_t> seen;
    lfs::slam::extractNativeVideoBatches(
        {std::move(batch)}, lfs::slam::VideoColorMatrix::SoftwareDefault,
        [&](uint64_t user_id, const lfs::core::Tensor& rgb) {
            EXPECT_TRUE(rgb.is_valid());
            EXPECT_EQ(rgb.shape()[0], size_t(kH));
            EXPECT_EQ(rgb.shape()[1], size_t(kW));
            std::lock_guard lock(seen_mutex);
            seen.insert(user_id);
        });
    EXPECT_EQ(seen.size(), expected_count);
}

TEST(SlamColmapExport, StaleOrPreWarpDepthFallsBackToRescaledSparsePoints) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_stale_depth_export_fallback";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};

    auto rgb = lfs::core::Tensor::full({32, 48, 3}, 128, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const auto img0 = root / "f0.jpg";
    const auto img1 = root / "f1.jpg";
    lfs::core::save_image_u8(img0, rgb, 90);
    lfs::core::save_image_u8(img1, rgb, 90);

    Snapshot state;
    state.image_width = 48;
    state.image_height = 32;
    state.fx = 40.0;
    state.fy = 40.0;
    state.cx = 24.0;
    state.cy = 16.0;
    CameraSample c0;
    c0.id = 1;
    c0.image_path = img0;
    c0.source_image_path = img0;
    c0.image_width = 48;
    c0.image_height = 32;
    c0.rotation = glm::dmat3(1.0);
    c0.center = glm::dvec3(0.0, 0.0, 0.0);
    CameraSample c1 = c0;
    c1.id = 2;
    c1.image_path = img1;
    c1.source_image_path = img1;
    c1.center = glm::dvec3(10.0, 0.0, 0.0);
    state.cameras = {c0, c1};

    // Rescaled sparse points at x in [50, 60] (60 points) vs tiny stale pre-rescale depth at x in [0, 1] (1200 points).
    constexpr size_t kSparse = 60;
    constexpr size_t kDepth = 1200;
    state.points = lfs::core::Tensor::empty({kSparse, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    state.colors = lfs::core::Tensor::full({kSparse, 3}, 0.5f, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    for (size_t i = 0; i < kSparse; ++i) {
        state.points.ptr<float>()[3 * i + 0] = 50.0f + float(i) * 0.1f;
        state.points.ptr<float>()[3 * i + 1] = 0.0f;
        state.points.ptr<float>()[3 * i + 2] = 5.0f;
    }
    state.depth_points = lfs::core::Tensor::empty({kDepth, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    state.depth_colors = lfs::core::Tensor::full({kDepth, 3}, 0.5f, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    for (size_t i = 0; i < kDepth; ++i) {
        state.depth_points.ptr<float>()[3 * i + 0] = float(i % 20) * 0.05f;
        state.depth_points.ptr<float>()[3 * i + 1] = float(i / 20) * 0.05f;
        state.depth_points.ptr<float>()[3 * i + 2] = 0.5f;
    }
    state.map_warp_epoch = 2;
    state.depth_warp_epoch = 1;
    state.depth_surface_stale = true;

    // 1. In-memory handoff must ignore stale pre-warp depth and export the 60 rescaled sparse points.
    const auto handoff = buildLoadedSceneFromSnapshot(state, root / "handoff_stale");
    ASSERT_EQ(handoff.point_count, kSparse);
    const auto& loaded = std::get<lfs::io::LoadedScene>(handoff.load_result.data);
    ASSERT_NE(loaded.point_cloud, nullptr);
    EXPECT_GT(loaded.point_cloud->means.ptr<float>()[0], 40.0f);

    // 2. Disk COLMAP export must likewise fall back to sparse points when warp epochs diverge.
    state.depth_surface_stale = false; // Even if stale flag wasn't set, warp_epoch mismatch still guards export.
    const auto out_dir = root / "colmap_warp_mismatch";
    exportColmapDataset(state, out_dir, 4'000'000, {}, nullptr, {.binary = false});
    std::ifstream pts_in(out_dir / "sparse" / "0" / "points3D.txt");
    ASSERT_TRUE(pts_in.is_open());
    size_t txt_points = 0;
    std::string line;
    while (std::getline(pts_in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream iss(line);
        uint64_t id = 0;
        double x = 0.0, y = 0.0, z = 0.0;
        ASSERT_TRUE(bool(iss >> id >> x >> y >> z));
        EXPECT_GT(x, 40.0);
        ++txt_points;
    }
    EXPECT_EQ(txt_points, kSparse);
}

TEST(SlamColmapExport, StaticPerCameraMasksExportedUndistortedAndWiredForHandoff) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_static_camera_masks_export";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};

    constexpr int kW = 96;
    constexpr int kH = 96;
    auto rgb = lfs::core::Tensor::full({kH, kW, 3}, 160, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const auto raw_l1_0 = root / "l1_0.jpg";
    const auto raw_l2_0 = root / "l2_0.jpg";
    const auto raw_l1_1 = root / "l1_1.jpg";
    const auto raw_l2_1 = root / "l2_1.jpg";
    for (const auto& p : {raw_l1_0, raw_l2_0, raw_l1_1, raw_l2_1})
        lfs::core::save_image_u8(p, rgb, 90);

    // Circular fisheye lens masks: distinct radii for lens 1 vs lens 2.
    auto mask_l1 = buildFisheyeCircleMask(kW, kH, 48.0, 48.0, 0.40);
    auto mask_l2 = buildFisheyeCircleMask(kW, kH, 48.0, 48.0, 0.35);

    Snapshot state;
    state.lens_count = 2;
    state.fisheye = true;
    state.image_width = kW;
    state.image_height = kH;
    state.source_image_width = kW;
    state.source_image_height = kH;

    auto make_rig_sample = [&](uint32_t id, uint64_t pair, unsigned lens, const fs::path& img,
                               const lfs::core::Tensor& valid_mask, double fx_val) {
        CameraSample s;
        s.id = id;
        s.pair_index = pair;
        s.lens_index = lens;
        s.source_image_path = img;
        s.image_width = kW;
        s.image_height = kH;
        s.source_image_width = kW;
        s.source_image_height = kH;
        s.colmap_model_id = 5; // OPENCV_FISHEYE
        s.colmap_width = kW;
        s.colmap_height = kH;
        s.colmap_params = {fx_val, fx_val, 48.0, 48.0, 0.02, -0.01, 0.0, 0.0};
        s.rotation = glm::dmat3(1.0);
        s.center = glm::dvec3(double(pair), double(lens) * 0.05, 0.0);
        s.native_valid_mask = valid_mask;
        return s;
    };

    state.cameras = {
        make_rig_sample(1, 0, 0, raw_l1_0, mask_l1, 32.0),
        make_rig_sample(2, 0, 1, raw_l2_0, mask_l2, 33.0),
        make_rig_sample(3, 1, 0, raw_l1_1, mask_l1, 32.0),
        make_rig_sample(4, 1, 1, raw_l2_1, mask_l2, 33.0),
    };

    // 1. Persistent in-memory handoff exports camera_masks/lens1.png & lens2.png, binds them via
    //    Camera::extra_mask_paths and result.camera_masks, leaves primary mask_path empty on
    //    static-only cameras, and still writes masks/ on disk for external tool compatibility.
    const auto persistent_staging = root / "persistent_staging";
    fs::create_directories(persistent_staging);
    const auto built = buildLoadedSceneFromSnapshot(state, persistent_staging, {}, {}, nullptr, {}, true);
    ASSERT_EQ(built.camera_count, 4u);
    EXPECT_EQ(built.mask_count, 4u);
    ASSERT_TRUE(fs::is_regular_file(persistent_staging / "camera_masks" / "camera_masks.json"));
    EXPECT_EQ(lfs::io::discover_colmap_camera_masks(persistent_staging), built.camera_masks);
    ASSERT_EQ(built.camera_masks.size(), 2u);
    EXPECT_EQ(built.camera_masks[0].camera, "1");
    EXPECT_EQ(built.camera_masks[0].file.filename(), "lens1.png");
    EXPECT_EQ(built.camera_masks[1].camera, "2");
    EXPECT_EQ(built.camera_masks[1].file.filename(), "lens2.png");
    EXPECT_TRUE(fs::is_regular_file(persistent_staging / "camera_masks" / "lens1.png"));
    EXPECT_TRUE(fs::is_regular_file(persistent_staging / "camera_masks" / "lens2.png"));
    EXPECT_TRUE(fs::is_regular_file(persistent_staging / "masks" / "rig_000000000000_lens1.png"));
    EXPECT_TRUE(fs::is_regular_file(persistent_staging / "masks" / "rig_000000000000_lens2.png"));

    const auto& loaded = std::get<lfs::io::LoadedScene>(built.load_result.data);
    ASSERT_EQ(loaded.cameras.size(), 4u);
    for (const auto& cam : loaded.cameras) {
        EXPECT_TRUE(cam->mask_path().empty());
        ASSERT_EQ(cam->extra_mask_paths().size(), 1u);
        EXPECT_TRUE(cam->has_mask());
        const auto expected_file = cam->camera_id() == 1 ? "lens1.png" : "lens2.png";
        EXPECT_EQ(cam->extra_mask_paths()[0].filename(), expected_file);
    }

    // Disk export needs one static mask per pinhole camera, shared across both frames.
    const auto undistort_out = root / "colmap_undistort";
    std::vector<lfs::core::param::CameraMaskSpec> exported_masks;
    exportColmapDataset(state, undistort_out, 100, {}, nullptr, {.binary = false, .undistort = true}, &exported_masks);
    const auto reopened = lfs::io::read_colmap_cameras_and_images_text(undistort_out);
    ASSERT_TRUE(reopened) << reopened.error().message;
    const auto& cameras = std::get<0>(reopened->value);
    const auto expected = lfs::core::count_camera_views(*loaded.cameras[0]) + lfs::core::count_camera_views(*loaded.cameras[1]);
    ASSERT_EQ(exported_masks.size(), expected);
    ASSERT_EQ(cameras.size(), expected * 2);
    EXPECT_EQ(lfs::io::discover_colmap_camera_masks(undistort_out), exported_masks);
    for (const auto& spec : exported_masks) {
        ASSERT_TRUE(fs::is_regular_file(spec.file));
        const auto [mw, mh, mc] = lfs::core::get_image_info(spec.file);
        EXPECT_EQ(mc, 1);
        int matched = 0;
        for (const auto& camera : cameras) {
            if (std::to_string(camera->camera_id()) != spec.camera)
                continue;
            const auto [iw, ih, ic] = lfs::core::get_image_info(camera->image_path());
            EXPECT_EQ(mw, iw);
            EXPECT_EQ(mh, ih);
            ++matched;
        }
        EXPECT_EQ(matched, 2);
    }
}

TEST(SlamColmapExport, CopyDepthStatusPreservesExistingDepthTensorWarpAndStaleness) {
    using namespace lfs::slam;
    Snapshot latest;
    latest.state = "Draining depth";
    latest.map_version = 20;
    latest.map_warp_epoch = 1;
    latest.depth_points = lfs::core::Tensor::zeros({64, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    latest.depth_point_count = 64;
    latest.depth_map_version = 10;
    latest.depth_warp_epoch = 0;
    latest.depth_surface_stale = true;
    latest.depth_surface_map_version_compatible = false;
    latest.depth_surface_compatible_map_version = 10;

    // Simulate an in-flight depth job after store_surface() stamped post-warp metadata
    // onto job.state while consolidation is still running and acceptDepth() has not swapped tensors yet.
    Snapshot in_flight;
    in_flight.depth_points = lfs::core::Tensor::zeros({256, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
    in_flight.depth_point_count = 256;
    in_flight.depth_map_version = 20;
    in_flight.depth_warp_epoch = 1;
    in_flight.depth_surface_stale = false;
    in_flight.depth_surface_map_version_compatible = true;
    in_flight.depth_surface_compatible_map_version = 20;
    in_flight.depth_message = "Carving & consolidating surface...";
    in_flight.depth_views = 12;

    copyDepthStatus(latest, in_flight);

    // Status/progress updates must land, while tensor-identity metadata stays bound to latest.depth_points.
    EXPECT_EQ(latest.depth_message, "Carving & consolidating surface...");
    EXPECT_EQ(latest.message, "Carving & consolidating surface...");
    EXPECT_EQ(latest.depth_views, 12u);
    EXPECT_EQ(latest.depth_point_count, 64u);
    EXPECT_EQ(latest.depth_map_version, 10u);
    EXPECT_EQ(latest.depth_warp_epoch, 0u);
    EXPECT_TRUE(latest.depth_surface_stale);
    EXPECT_FALSE(latest.depth_surface_map_version_compatible);
    EXPECT_EQ(latest.depth_surface_compatible_map_version, 10u);
}

TEST(SlamColmapExport, StaticPerCameraMasksStayAlignedWhenFirstLensFrameMissing) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / "lfs_test_static_camera_masks_missing_first_lens";
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleanup{root};

    constexpr int kW = 96;
    constexpr int kH = 96;
    auto rgb = lfs::core::Tensor::full({kH, kW, 3}, 160, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const auto missing_l1_0 = root / "missing_l1_0.jpg"; // Intentionally not created on disk.
    const auto raw_l2_0 = root / "l2_0.jpg";
    const auto raw_l1_1 = root / "l1_1.jpg";
    const auto raw_l2_1 = root / "l2_1.jpg";
    for (const auto& p : {raw_l2_0, raw_l1_1, raw_l2_1})
        lfs::core::save_image_u8(p, rgb, 90);

    auto mask_l1 = buildFisheyeCircleMask(kW, kH, 48.0, 48.0, 0.40);
    auto mask_l2 = buildFisheyeCircleMask(kW, kH, 48.0, 48.0, 0.35);

    Snapshot state;
    state.lens_count = 2;
    state.fisheye = true;
    state.image_width = kW;
    state.image_height = kH;
    state.source_image_width = kW;
    state.source_image_height = kH;

    auto make_rig_sample = [&](uint32_t id, uint64_t pair, unsigned lens, const fs::path& img,
                               const lfs::core::Tensor& valid_mask, double fx_val) {
        CameraSample s;
        s.id = id;
        s.pair_index = pair;
        s.lens_index = lens;
        s.source_image_path = img;
        s.image_width = kW;
        s.image_height = kH;
        s.source_image_width = kW;
        s.source_image_height = kH;
        s.colmap_model_id = 5; // OPENCV_FISHEYE
        s.colmap_width = kW;
        s.colmap_height = kH;
        s.colmap_params = {fx_val, fx_val, 48.0, 48.0, 0.02, -0.01, 0.0, 0.0};
        s.rotation = glm::dmat3(1.0);
        s.center = glm::dvec3(double(pair), double(lens) * 0.05, 0.0);
        s.native_valid_mask = valid_mask;
        return s;
    };

    state.cameras = {
        make_rig_sample(1, 0, 0, missing_l1_0, mask_l1, 32.0),
        make_rig_sample(2, 0, 1, raw_l2_0, mask_l2, 33.0),
        make_rig_sample(3, 1, 0, raw_l1_1, mask_l1, 32.0),
        make_rig_sample(4, 1, 1, raw_l2_1, mask_l2, 33.0),
    };

    const auto persistent_staging = root / "persistent_staging";
    fs::create_directories(persistent_staging);
    const auto built = buildLoadedSceneFromSnapshot(state, persistent_staging, {}, {}, nullptr, {}, true);
    ASSERT_EQ(built.camera_count, 3u);
    ASSERT_EQ(built.camera_masks.size(), 2u);

    std::unordered_map<int, std::string> mask_by_camera_id;
    for (const auto& spec : built.camera_masks) {
        ASSERT_TRUE(fs::is_regular_file(spec.file));
        mask_by_camera_id[std::stoi(spec.camera)] = spec.file.filename().string();
    }
    // Lens 2 is materialized first -> camera_id 1; Lens 1 is materialized second -> camera_id 2.
    EXPECT_EQ(mask_by_camera_id[1], "lens2.png");
    EXPECT_EQ(mask_by_camera_id[2], "lens1.png");

    const auto& loaded = std::get<lfs::io::LoadedScene>(built.load_result.data);
    ASSERT_EQ(loaded.cameras.size(), 3u);
    for (const auto& cam : loaded.cameras) {
        const auto name = cam->image_name();
        const int expected_cam_id = (name.find("_lens2.") != std::string::npos) ? 1 : 2;
        EXPECT_EQ(cam->camera_id(), expected_cam_id) << name;
        ASSERT_EQ(cam->extra_mask_paths().size(), 1u) << name;
        EXPECT_EQ(cam->extra_mask_paths()[0].filename().string(), mask_by_camera_id[expected_cam_id]) << name;
    }

    // Persistent sparse/0/cameras.bin & images.bin must match the exact same camera_id numbering.
    const auto sparse_res = lfs::io::read_colmap_cameras_and_images(persistent_staging);
    ASSERT_TRUE(sparse_res.has_value()) << sparse_res.error().message;
    const auto& [sparse_cams, sparse_center] = sparse_res->value;
    (void)sparse_center;
    ASSERT_EQ(sparse_cams.size(), 3u);
    for (const auto& cam : sparse_cams) {
        const auto name = cam->image_name();
        const int expected_cam_id = (name.find("_lens2.") != std::string::npos) ? 1 : 2;
        EXPECT_EQ(cam->camera_id(), expected_cam_id) << name;
    }
}

TEST(SlamColmapExport, ReopenedExportFindsItsCameraMasks) {
    using namespace lfs::slam;
    namespace fs = std::filesystem;
    const lfs::test::licht::TemporaryDirectory temporary("camera-masks-reopened");
    constexpr int SIZE = 96;
    const auto rgb = lfs::core::Tensor::full({SIZE, SIZE, 3}, 160, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
    const std::array lens_masks{buildFisheyeCircleMask(SIZE, SIZE, 48.0, 48.0, 0.40),
                                buildFisheyeCircleMask(SIZE, SIZE, 48.0, 48.0, 0.35)};

    // Without the first frame of lens 1, COLMAP camera 1 is lens 2.
    for (const bool first_lens_missing : {false, true}) {
        SCOPED_TRACE(first_lens_missing ? "first frame of lens 1 missing" : "all frames");
        const auto root = temporary.path / (first_lens_missing ? "missing" : "complete");
        fs::create_directories(root);
        Snapshot state;
        state.lens_count = 2;
        state.fisheye = true;
        state.image_width = state.source_image_width = SIZE;
        state.image_height = state.source_image_height = SIZE;
        for (unsigned index = 0; index < 4; ++index) {
            const unsigned lens = index % 2;
            CameraSample sample;
            sample.id = index + 1;
            sample.pair_index = index / 2;
            sample.lens_index = lens;
            sample.source_image_path = root / std::format("raw_{}.jpg", index);
            sample.image_width = sample.source_image_width = SIZE;
            sample.image_height = sample.source_image_height = SIZE;
            sample.colmap_model_id = 5; // OPENCV_FISHEYE
            sample.colmap_width = sample.colmap_height = SIZE;
            sample.colmap_params = {32.0 + lens, 32.0 + lens, 48.0, 48.0, 0.02, -0.01, 0.0, 0.0};
            sample.rotation = glm::dmat3(1.0);
            sample.center = glm::dvec3(index / 2, lens * 0.05, 0.0);
            sample.native_valid_mask = lens_masks[lens];
            if (index > 0 || !first_lens_missing)
                lfs::core::save_image_u8(sample.source_image_path, rgb, 90);
            state.cameras.push_back(std::move(sample));
        }

        const auto out = root / "colmap";
        std::vector<lfs::core::param::CameraMaskSpec> exported;
        exportColmapDataset(state, out, 100, {}, nullptr, {.binary = false}, &exported);
        ASSERT_EQ(exported.size(), 2u);
        EXPECT_EQ(exported[0].camera, "1");
        EXPECT_EQ(exported[0].file.filename(), first_lens_missing ? "lens2.png" : "lens1.png");

        const auto manifest = out / "camera_masks" / "camera_masks.json";
        ASSERT_TRUE(fs::is_regular_file(manifest));
        EXPECT_EQ(lfs::io::discover_colmap_camera_masks(out), exported);
        // Exports of older versions have no list.
        fs::remove(manifest);
        EXPECT_EQ(lfs::io::discover_colmap_camera_masks(out), exported);

        // Exporting again without masks leaves none of the old ones to be found.
        for (auto& sample : state.cameras)
            sample.native_valid_mask = {};
        exportColmapDataset(state, out, 100, {}, nullptr, {.binary = false}, &exported);
        EXPECT_TRUE(exported.empty());
        EXPECT_TRUE(lfs::io::discover_colmap_camera_masks(out).empty());
    }
}

TEST(SlamColmapExport, SpatialOverlapDoesNotTerminatePrematurelyOnSharperRedundantFrames) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory temporary("lfs-overlap-premature");
    const auto fake_video = temporary.path / "synthetic_overlap_test.mp4";
    std::ofstream(lfs::core::native_fs::native_path(fake_video), std::ios::binary) << "x";
    // Exercise both the dense scan path (<= 1024 frames) and the spatial-grid lazy heap path (> 1024 frames).
    for (const size_t total_frames : {size_t(64), size_t(1200)}) {
        Snapshot snap;
        snap.lens_count = 1;
        snap.image_width = 640;
        snap.image_height = 480;
        snap.fx = 500.0;
        snap.fy = 500.0;
        snap.cx = 320.0;
        snap.cy = 240.0;
        snap.source_video_path = fake_video;

        // First half: very sharp cluster of redundant frames near x = 0 (high base_bonus ~6.0).
        // Second half: slightly softer (still above min_sharpness_ratio) well-separated frames along x = 1..20m.
        const size_t cluster_n = total_frames / 2;
        const size_t path_n = total_frames - cluster_n;
        const auto dummy_img = lfs::core::Tensor::full({8, 8, 3}, uint8_t(128), lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        for (size_t i = 0; i < total_frames; ++i) {
            CameraSample s;
            s.id = static_cast<uint32_t>(i + 1);
            s.timestamp = double(i) / 10.0;
            s.is_slam_keyframe = true;
            s.image_width = 640;
            s.image_height = 480;
            s.fx = 500.0;
            s.fy = 500.0;
            s.cx = 320.0;
            s.cy = 240.0;
            s.image_rgb = dummy_img;
            s.rotation = glm::dmat3(1.0);
            if (i < cluster_n) {
                s.center = glm::dvec3(0.02 * (double(i % 5) / 5.0), 0.0, 0.0);
                s.sharpness = 120.0f;
            } else {
                const size_t k = i - cluster_n;
                s.center = glm::dvec3(1.0 + 19.0 * double(k) / double(std::max<size_t>(1, path_n - 1)), 0.0, 0.0);
                s.sharpness = 92.0f;
            }
            snap.cameras.push_back(std::move(s));
        }

        DatasetFrameSelectionOptions opts;
        opts.enabled = true;
        opts.sharp_only = false;
        opts.spatial_select = true;
        opts.max_overlap_pct = 55.0f;
        opts.target_max_frames = 0;
        opts.target_export_fps = 2.0f;

        const auto prop = proposeDatasetKeyframes(snap, opts);
        // Must NOT prematurely break on the redundant sharper cluster; must cover the distant path!
        EXPECT_GE(prop.proposed_keyframes, 8u) << "total_frames=" << total_frames;
        double max_selected_x = 0.0;
        for (const uint32_t id : prop.selected_camera_ids)
            max_selected_x = std::max(max_selected_x, snap.cameras[id - 1].center.x);
        EXPECT_GT(max_selected_x, 15.0) << "total_frames=" << total_frames;
    }
}

TEST(SlamColmapExport, DualFisheye360InPlaceRotationScoresFullOverlap) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory temporary("lfs-overlap-360");
    const auto fake_video = temporary.path / "synthetic_360_spin.mp4";
    std::ofstream(lfs::core::native_fs::native_path(fake_video), std::ios::binary) << "x";
    Snapshot snap;
    snap.lens_count = 2;
    snap.fisheye = true;
    snap.image_width = 640;
    snap.image_height = 640;
    snap.source_video_path = fake_video;
    const auto dummy_img = lfs::core::Tensor::full({8, 8, 3}, uint8_t(128), lfs::core::Device::CPU, lfs::core::DataType::UInt8);

    // 20 exposure pairs standing at the exact same position while spinning 360 degrees in place,
    // followed by 10 exposure pairs walking forward 20 meters.
    uint32_t next_id = 1;
    for (size_t p = 0; p < 30; ++p) {
        const double yaw = (p < 20) ? (double(p) * std::numbers::pi / 10.0) : 0.0;
        const double x = (p < 20) ? 0.0 : (2.0 * double(p - 19));
        const double c = std::cos(yaw);
        const double s = std::sin(yaw);
        // Back-to-back lenses: lens 0 faces (+sin(yaw), 0, +cos(yaw)), lens 1 faces opposite (-sin, 0, -cos).
        for (unsigned lens = 0; lens < 2; ++lens) {
            const double sign = lens == 0 ? 1.0 : -1.0;
            CameraSample cam;
            cam.id = next_id++;
            cam.pair_index = p;
            cam.lens_index = lens;
            cam.timestamp = double(p) * 0.5;
            cam.is_slam_keyframe = true;
            cam.image_width = 640;
            cam.image_height = 640;
            cam.colmap_model_id = 5; // OPENCV_FISHEYE
            cam.colmap_width = 640;
            cam.colmap_height = 640;
            cam.colmap_params = {200.0, 200.0, 320.0, 320.0, 0.0, 0.0, 0.0, 0.0};
            cam.image_rgb = dummy_img;
            cam.sharpness = 100.0f;
            cam.rotation = glm::dmat3(
                glm::dvec3(sign * c, 0.0, -sign * s),
                glm::dvec3(0.0, 1.0, 0.0),
                glm::dvec3(sign * s, 0.0, sign * c));
            cam.center = glm::dvec3(x + sign * 0.02 * s, 0.0, sign * 0.02 * c);
            snap.cameras.push_back(std::move(cam));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = false;
    opts.spatial_select = true;
    opts.max_overlap_pct = 75.0f;
    opts.target_max_frames = 0;
    opts.target_export_fps = -1.0f; // Pure overlap-only mode

    const auto prop = proposeDatasetKeyframes(snap, opts);
    size_t stationary_selected_pairs = 0;
    size_t moving_selected_pairs = 0;
    std::unordered_set<uint64_t> seen_pairs;
    for (const uint32_t id : prop.selected_camera_ids) {
        const auto& cam = snap.cameras[id - 1];
        if (!seen_pairs.insert(cam.pair_index).second)
            continue;
        if (cam.pair_index < 20)
            ++stationary_selected_pairs;
        else
            ++moving_selected_pairs;
    }
    // In-place 360 spin must collapse to a single pair (full spherical overlap), while forward motion is retained!
    EXPECT_EQ(stationary_selected_pairs, 1u);
    EXPECT_GE(moving_selected_pairs, 3u);
}

TEST(SlamColmapExport, OverlapOnlyModeScalesMonotonicallyWithoutFpsCap) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory temporary("lfs-overlap-only");
    const auto fake_video = temporary.path / "synthetic_overlap_only.mp4";
    std::ofstream(lfs::core::native_fs::native_path(fake_video), std::ios::binary) << "x";
    Snapshot snap;
    snap.lens_count = 1;
    snap.image_width = 640;
    snap.image_height = 480;
    snap.fx = 500.0;
    snap.fy = 500.0;
    snap.cx = 320.0;
    snap.cy = 240.0;
    snap.source_video_path = fake_video;
    const auto dummy_img = lfs::core::Tensor::full({8, 8, 3}, uint8_t(128), lfs::core::Device::CPU, lfs::core::DataType::UInt8);

    // 4-second fast flyover (at 2 fps cap this would be capped at 8 frames!) moving 24 meters at 4m depth.
    constexpr size_t kN = 120;
    for (size_t i = 0; i < kN; ++i) {
        CameraSample s;
        s.id = static_cast<uint32_t>(i + 1);
        s.timestamp = double(i) / 30.0;
        s.is_slam_keyframe = true;
        s.image_width = 640;
        s.image_height = 480;
        s.fx = 500.0;
        s.fy = 500.0;
        s.cx = 320.0;
        s.cy = 240.0;
        s.image_rgb = dummy_img;
        s.sharpness = 100.0f;
        s.rotation = glm::dmat3(1.0);
        s.center = glm::dvec3(24.0 * double(i) / double(kN - 1), 0.0, 0.0);
        snap.cameras.push_back(std::move(s));
    }
    // Populate 3D map points at depth z = 4.0m along the entire 24m wall.
    std::vector<float> pts;
    pts.reserve(200 * 3);
    for (int i = 0; i < 200; ++i) {
        pts.push_back(24.0f * float(i) / 199.0f);
        pts.push_back(0.0f);
        pts.push_back(4.0f);
    }
    snap.points = lfs::core::Tensor::from_vector(pts, {200, 3}, lfs::core::Device::CPU);

    auto run_overlap_only = [&](float pct) {
        DatasetFrameSelectionOptions opts;
        opts.enabled = true;
        opts.sharp_only = false;
        opts.spatial_select = true;
        opts.max_overlap_pct = pct;
        opts.target_max_frames = 0;
        opts.target_export_fps = -1.0f;
        return proposeDatasetKeyframes(snap, opts);
    };
    const auto p30 = run_overlap_only(30.0f);
    const auto p50 = run_overlap_only(50.0f);
    const auto p70 = run_overlap_only(70.0f);
    const auto p90 = run_overlap_only(90.0f);

    EXPECT_EQ(p70.auto_target_frames, 0u);
    EXPECT_LT(p30.proposed_keyframes, p50.proposed_keyframes);
    EXPECT_LT(p50.proposed_keyframes, p70.proposed_keyframes);
    EXPECT_LT(p70.proposed_keyframes, p90.proposed_keyframes);
    // At 70% overlap (~1.3m spacing over 24m), overlap-only must exceed the 8-frame 2fps video cap!
    EXPECT_GT(p70.proposed_keyframes, 12u);
    EXPECT_GE(p90.proposed_keyframes, 20u);
}

TEST(SlamColmapExport, TwoLensNarrowOpposingPinholeRigIsNotTreatedAs360Omnidirectional) {
    using namespace lfs::slam;
    const lfs::test::licht::TemporaryDirectory temporary("lfs-overlap-narrow-rig");
    const auto fake_video = temporary.path / "synthetic_narrow_rig.mp4";
    std::ofstream(lfs::core::native_fs::native_path(fake_video), std::ios::binary) << "x";
    Snapshot snap;
    snap.lens_count = 2;
    snap.fisheye = false;
    snap.image_width = 640;
    snap.image_height = 480;
    snap.fx = 550.0; // ~60 deg horizontal FOV (< 2.0 rad)
    snap.fy = 550.0;
    snap.cx = 320.0;
    snap.cy = 240.0;
    snap.source_video_path = fake_video;
    const auto dummy_img = lfs::core::Tensor::full({8, 8, 3}, uint8_t(128), lfs::core::Device::CPU, lfs::core::DataType::UInt8);

    // 4 stationary yaw poses at 0, 90, 180, 270 deg with 2 opposing narrow pinhole lenses.
    // Rotating 90 deg views completely unseen sideways regions so at least 2 distinct orientations must be kept,
    // plus a moving tail so the selection runs with >2 units.
    uint32_t next_id = 1;
    for (uint64_t p = 0; p < 8; ++p) {
        const double yaw = (p < 4) ? (double(p) * 0.5 * std::numbers::pi) : 0.0;
        const double x = (p < 4) ? 0.0 : double(p - 3) * 3.0;
        const double c = std::cos(yaw), s = std::sin(yaw);
        for (unsigned lens = 0; lens < 2; ++lens) {
            const double sign = lens == 0 ? 1.0 : -1.0;
            CameraSample cam;
            cam.id = next_id++;
            cam.pair_index = p;
            cam.lens_index = lens;
            cam.timestamp = double(p) * 0.5;
            cam.is_slam_keyframe = true;
            cam.image_width = 640;
            cam.image_height = 480;
            cam.colmap_model_id = 1; // PINHOLE
            cam.colmap_width = 640;
            cam.colmap_height = 480;
            cam.colmap_params = {550.0, 550.0, 320.0, 240.0};
            cam.fx = 550.0;
            cam.fy = 550.0;
            cam.cx = 320.0;
            cam.cy = 240.0;
            cam.image_rgb = dummy_img;
            cam.sharpness = 100.0f;
            cam.rotation = glm::dmat3(
                glm::dvec3(sign * c, 0.0, -sign * s),
                glm::dvec3(0.0, 1.0, 0.0),
                glm::dvec3(sign * s, 0.0, sign * c));
            cam.center = glm::dvec3(x, 0.0, 0.0);
            snap.cameras.push_back(std::move(cam));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = false;
    opts.spatial_select = true;
    opts.max_overlap_pct = 75.0f;
    opts.target_max_frames = 0;
    opts.target_export_fps = -1.0f;

    const auto prop = proposeDatasetKeyframes(snap, opts);
    std::unordered_set<uint64_t> stationary_pairs;
    for (const uint32_t id : prop.selected_camera_ids) {
        const auto& cam = snap.cameras[id - 1];
        if (cam.pair_index < 4)
            stationary_pairs.insert(cam.pair_index);
    }
    EXPECT_GE(stationary_pairs.size(), 2u);
}

TEST(SlamColmapExport, ForwardFacingDualFisheyeStereoIsNotOmnidirectionalDuringExport) {
    using namespace lfs::slam;
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_test_fwd_fisheye_stereo_export";
    std::filesystem::create_directories(tmp);
    const auto fake_video = tmp / "fwd_fisheye_stereo.mp4";
    {
        std::ofstream out(fake_video, std::ios::binary);
        out << "dummy";
    }
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{tmp};

    Snapshot snap;
    snap.lens_count = 2;
    snap.fisheye = true;
    snap.image_width = 1280;
    snap.image_height = 720;
    snap.fx = 600.0;
    snap.fy = 600.0;
    snap.cx = 640.0;
    snap.cy = 360.0;
    snap.source_video_path = fake_video;
    const auto dummy_img = lfs::core::Tensor::full({8, 8, 3}, uint8_t(128), lfs::core::Device::CPU, lfs::core::DataType::UInt8);

    // 4 stationary yaw poses at 0, 90, 180, 270 deg with 2 forward-facing fisheye stereo lenses
    // (parallel optical axes along +Z, 0.11m baseline), plus a moving tail.
    // Because both lenses face forward (non-opposing), rotating 90/180 deg reveals unseen geometry
    // and must NOT be discarded as a 360-degree omnidirectional sphere.
    uint32_t next_id = 1;
    for (uint64_t p = 0; p < 8; ++p) {
        const double yaw = (p < 4) ? (double(p) * 0.5 * std::numbers::pi) : 0.0;
        const double x = (p < 4) ? 0.0 : double(p - 3) * 3.0;
        const double c = std::cos(yaw), s = std::sin(yaw);
        for (unsigned lens = 0; lens < 2; ++lens) {
            const double baseline_x = (lens == 0) ? -0.055 : 0.055;
            CameraSample cam;
            cam.id = next_id++;
            cam.pair_index = p;
            cam.lens_index = lens;
            cam.timestamp = double(p) * 0.5;
            cam.is_slam_keyframe = true;
            cam.image_width = 1280;
            cam.image_height = 720;
            cam.colmap_model_id = 5; // OPENCV_FISHEYE
            cam.colmap_width = 1280;
            cam.colmap_height = 720;
            cam.colmap_params = {600.0, 600.0, 640.0, 360.0, 0.0, 0.0, 0.0, 0.0};
            cam.fx = 600.0;
            cam.fy = 600.0;
            cam.cx = 640.0;
            cam.cy = 360.0;
            cam.image_rgb = dummy_img;
            cam.sharpness = 100.0f;
            cam.rotation = glm::dmat3(
                glm::dvec3(c, 0.0, -s),
                glm::dvec3(0.0, 1.0, 0.0),
                glm::dvec3(s, 0.0, c));
            cam.center = glm::dvec3(x + baseline_x * c, 0.0, -baseline_x * s);
            snap.cameras.push_back(std::move(cam));
        }
    }

    DatasetFrameSelectionOptions opts;
    opts.enabled = true;
    opts.sharp_only = false;
    opts.spatial_select = true;
    opts.max_overlap_pct = 75.0f;
    opts.target_max_frames = 0;
    opts.target_export_fps = -1.0f;

    const auto prop = proposeDatasetKeyframes(snap, opts);
    std::unordered_set<uint64_t> stationary_pairs;
    for (const uint32_t id : prop.selected_camera_ids) {
        const auto& cam = snap.cameras[id - 1];
        if (cam.pair_index < 4)
            stationary_pairs.insert(cam.pair_index);
    }
    EXPECT_GE(stationary_pairs.size(), 2u);
}

TEST(SlamHybridKlt, AdaptiveCircuitBreakerDisablesUnorderedImageSequenceAndResetsOnNewClip) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_SKIP() << "CUDA is required";

    using namespace lfs::slam;
    constexpr int kW = 1280, kH = 720;
    Calibration cal;
    cal.width = kW;
    cal.height = kH;
    cal.fx = 1040.0;
    cal.fy = 1040.0;
    cal.cx = 640.0;
    cal.cy = 360.0;

    Options opts;
    opts.no_dense = true;
    opts.deterministic_ordered_mapping = false;
    opts.ordered_offline_reconstruction = true;
    opts.final_sparse_ba_budget_seconds = 0.0;
    opts.bulk_publish_interval = 10.0;

    // 0. Verify low-resolution (<1280px) image sequences stay off KLT by default (overlapped SIFT path).
    {
        Calibration low_cal;
        low_cal.width = 640;
        low_cal.height = 480;
        low_cal.fx = 520.0;
        low_cal.fy = 520.0;
        low_cal.cx = 320.0;
        low_cal.cy = 240.0;
        std::stop_source low_stop;
        Tracker low_tracker(low_cal, opts, low_stop.get_token());
        Snapshot low_state;
        auto render_low = [&](double cam_x) {
            auto img = lfs::core::Tensor::empty({480u, 640u, 3u}, lfs::core::Device::CPU,
                                                lfs::core::DataType::UInt8);
            uint8_t* ptr = img.ptr<uint8_t>();
            for (int y = 0; y < 480; ++y) {
                const double wy = (double(y) - 240.0) * 3.0 / 520.0;
                for (int x = 0; x < 640; ++x) {
                    const double wx = (double(x) - 320.0) * 3.0 / 520.0 + cam_x;
                    const double w1 = std::sin(7.3 * wx + 2.1 * wy) * std::cos(6.7 * wy - 1.9 * wx);
                    const double w2 = std::cos(15.1 * wx - 11.7 * wy);
                    const double checker = ((int(std::floor(wx * 4.0)) + int(std::floor(wy * 4.0))) & 1) ? 28.0 : -28.0;
                    const uint8_t u = static_cast<uint8_t>(std::clamp(128.0 + 42.0 * w1 + 26.0 * w2 + checker, 10.0, 245.0));
                    const size_t idx = (size_t(y) * 640u + size_t(x)) * 3u;
                    ptr[idx + 0] = u;
                    ptr[idx + 1] = u;
                    ptr[idx + 2] = u;
                }
            }
            return img.to(lfs::core::Device::CUDA);
        };
        for (int i = 0; i < 12; ++i) {
            VideoFrame vf;
            vf.timestamp = double(i) / 30.0;
            vf.source_local_timestamp = vf.timestamp;
            vf.source_video_index = 0;
            vf.source_image_path = std::filesystem::path(std::format("/synthetic/low_{:04}.png", i));
            vf.source_image_width = 640;
            vf.source_image_height = 480;
            vf.rgb = render_low(0.06 * double(i));
            low_tracker.process(vf, low_state);
        }
        EXPECT_FALSE(low_tracker.shouldSkipEagerPrepare());
        EXPECT_EQ(low_tracker.kltDiagnostics().frames_total, 0u);
    }

    std::stop_source stop;
    Tracker tracker(cal, opts, stop.get_token());
    Snapshot state;

    // During initialization (before KLT can run), skip_eager_prepare stays false so the decoder
    // can overlap PopSIFT; once tracking initializes with KLT support, it flips to true.
    EXPECT_FALSE(tracker.shouldSkipEagerPrepare());

    // Render a rich synthetic textured wall projected through a known pinhole camera at varying poses.
    auto render_planar_scene = [&](double cam_x, double cam_y, uint64_t seed_salt) {
        auto img = lfs::core::Tensor::empty({size_t(kH), size_t(kW), 3u}, lfs::core::Device::CPU,
                                            lfs::core::DataType::UInt8);
        uint8_t* ptr = img.ptr<uint8_t>();
        const double z = 3.0;
        const double salt_x = double((seed_salt * 97u) % 500u);
        const double salt_y = double((seed_salt * 193u) % 500u);
        for (int y = 0; y < kH; ++y) {
            const double wy = (double(y) - cal.cy) * z / cal.fy + cam_y + salt_y;
            for (int x = 0; x < kW; ++x) {
                const double wx = (double(x) - cal.cx) * z / cal.fx + cam_x + salt_x;
                const double w1 = std::sin(7.3 * wx + 2.1 * wy) * std::cos(6.7 * wy - 1.9 * wx);
                const double w2 = std::cos(15.1 * wx - 11.7 * wy);
                const double w3 = std::sin(23.3 * wx + 19.1 * wy);
                const double checker = ((int(std::floor(wx * 4.0)) + int(std::floor(wy * 4.0))) & 1) ? 28.0 : -28.0;
                const double val = std::clamp(128.0 + 42.0 * w1 + 26.0 * w2 + 18.0 * w3 + checker, 10.0, 245.0);
                const uint8_t u = static_cast<uint8_t>(std::lround(val));
                const size_t idx = (size_t(y) * size_t(kW) + size_t(x)) * 3u;
                ptr[idx + 0] = u;
                ptr[idx + 1] = static_cast<uint8_t>(std::clamp(int(u) + int(12.0 * w2), 0, 255));
                ptr[idx + 2] = static_cast<uint8_t>(std::clamp(int(u) - int(12.0 * w1), 0, 255));
            }
        }
        return img.to(lfs::core::Device::CUDA);
    };

    auto make_seq_frame = [&](int idx, double cam_x, double cam_y, uint64_t salt) {
        VideoFrame vf;
        vf.timestamp = double(idx) / 30.0;
        vf.source_local_timestamp = vf.timestamp;
        vf.source_video_index = 0;
        vf.source_image_path = std::filesystem::path(std::format("/synthetic/frame_{:04}.png", idx));
        vf.source_image_width = kW;
        vf.source_image_height = kH;
        vf.rgb = render_planar_scene(cam_x, cam_y, salt);
        return vf;
    };

    // 1. Feed sequential panning image-sequence frames to initialize the map.
    int frame_idx = 0;
    double cur_x = 0.0;
    bool initialized = false;
    for (int i = 0; i < 16; ++i) {
        cur_x += 0.06;
        auto vf = make_seq_frame(frame_idx++, cur_x, 0.0, 0);
        tracker.process(vf, state);
        if (state.state == "Tracking") {
            initialized = true;
            break;
        }
    }
    ASSERT_TRUE(initialized);
    // Immediately after the initializing keyframe, the next frame still requires SIFT, so eager
    // preparation stays enabled until one post-KF SIFT frame unlocks KLT non-keyframe tracking.
    EXPECT_FALSE(tracker.shouldSkipEagerPrepare());
    cur_x += 0.02;
    auto post_kf = make_seq_frame(frame_idx++, cur_x, 0.0, 0);
    tracker.process(post_kf, state);
    EXPECT_TRUE(tracker.shouldSkipEagerPrepare());

    // 2. Feed unordered image-sequence frames with non-overlapping visual content so KLT probes fail
    //    consecutively: after 3 failures -> 25-frame cooldown (skip_eager_prepare == false), and after
    //    cooldown fails again on image sequence -> auto-disables KLT for the clip.
    bool saw_cooldown = false;
    bool saw_disabled = false;
    for (int i = 0; i < 80; ++i) {
        // Alternate between slightly shifted copies of a known view (so SIFT stays tracking cleanly)
        // and completely unrelated scenes, OR feed large rapid jumps + salt shifts so KLT fails while
        // we verify the circuit breaker trips and disables cleanly.
        const uint64_t salt = (i % 2 == 0) ? uint64_t(i + 1) : uint64_t(0);
        const double x_use = (salt == 0) ? (cur_x + 0.005 * double(i % 3)) : (cur_x + 5.0 * double(i + 1));
        auto vf = make_seq_frame(frame_idx++, x_use, 0.0, salt);
        tracker.process(vf, state);
        const auto diag = tracker.kltDiagnostics();
        if (diag.cooldown_remaining > 0) {
            saw_cooldown = true;
            EXPECT_FALSE(tracker.shouldSkipEagerPrepare());
        }
        if (diag.clip_disabled) {
            saw_disabled = true;
            EXPECT_FALSE(tracker.shouldSkipEagerPrepare());
            break;
        }
    }
    EXPECT_TRUE(saw_cooldown);
    EXPECT_TRUE(saw_disabled);

    // Once disabled, further frames must not accumulate additional KLT failure overhead.
    const auto diag_at_disable = tracker.kltDiagnostics();
    const size_t fails_at_disable =
        diag_at_disable.fail_seed + diag_at_disable.fail_low_track + diag_at_disable.fail_pose;
    for (int i = 0; i < 6; ++i) {
        auto vf = make_seq_frame(frame_idx++, cur_x + 0.01 * double(i), 0.0, uint64_t(i + 100));
        tracker.process(vf, state);
    }
    const auto diag_after = tracker.kltDiagnostics();
    const size_t fails_after = diag_after.fail_seed + diag_after.fail_low_track + diag_after.fail_pose;
    EXPECT_EQ(fails_after, fails_at_disable);

    // 3. beginNewClip must cleanly reset the circuit breaker and re-enable KLT for the next clip.
    tracker.beginNewClip(1);
    const auto diag_reset = tracker.kltDiagnostics();
    EXPECT_FALSE(diag_reset.clip_disabled);
    EXPECT_EQ(diag_reset.cooldown_remaining, 0u);
    EXPECT_EQ(diag_reset.consecutive_failures, 0u);
    EXPECT_FALSE(tracker.shouldSkipEagerPrepare());
}
