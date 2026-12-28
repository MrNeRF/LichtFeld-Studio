/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"

#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
    using lfs::core::Camera;
    using lfs::core::NodeId;
    using lfs::core::NodeType;
    using lfs::core::NULL_NODE;
    using lfs::core::Scene;
    using lfs::core::Tensor;

    std::shared_ptr<Camera> makeCamera(const int uid, const std::string& name) {
        return std::make_shared<Camera>(
            Tensor::eye(3, lfs::core::Device::CPU), Tensor::zeros({3}, lfs::core::Device::CPU),
            500.0f, 500.0f, 32.0f, 24.0f, Tensor::empty({0}, lfs::core::Device::CPU),
            Tensor::empty({0}, lfs::core::Device::CPU), lfs::core::CameraModelType::PINHOLE,
            name, std::filesystem::path{}, std::filesystem::path{}, 64, 48, uid, 1);
    }

    NodeId addCamera(Scene& scene, const int uid, const std::string& name, const NodeId parent = NULL_NODE) {
        return scene.addCamera(name, parent, makeCamera(uid, name));
    }

    // The contract the lookup must keep: the first camera node in storage order wins.
    std::shared_ptr<const Camera> firstCameraInOrder(const Scene& scene, const int uid) {
        for (const auto* node : scene.getNodes()) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid)
                return node->camera;
        }
        return nullptr;
    }

    std::string nameOf(const std::shared_ptr<const Camera>& camera) {
        return camera ? camera->image_name() : std::string("<none>");
    }
} // namespace

TEST(SceneCameraUid, RepeatedUidFollowsStorageOrder) {
    Scene scene;
    const auto a = addCamera(scene, 1, "a");
    addCamera(scene, 1, "b");
    addCamera(scene, 1, "c");
    EXPECT_EQ(nameOf(scene.getCameraByUid(1)), "a");

    ASSERT_TRUE(scene.moveNode(a, NULL_NODE, 3));
    EXPECT_EQ(nameOf(scene.getCameraByUid(1)), "b");

    scene.removeNode("b");
    EXPECT_EQ(nameOf(scene.getCameraByUid(1)), "c");
    scene.removeNode("c");
    EXPECT_EQ(nameOf(scene.getCameraByUid(1)), "a");
    scene.removeNode("a");
    EXPECT_EQ(scene.getCameraByUid(1), nullptr);
}

TEST(SceneCameraUid, RemovingAParentAndClearingForgetTheCameras) {
    Scene scene;
    const auto group = scene.addGroup("Group");
    addCamera(scene, 1, "child", group);
    addCamera(scene, 2, "root");
    scene.removeNodeById(group);
    EXPECT_EQ(scene.getCameraByUid(1), nullptr);
    EXPECT_EQ(nameOf(scene.getCameraByUid(2)), "root");

    scene.clear();
    EXPECT_EQ(scene.getCameraByUid(2), nullptr);
    addCamera(scene, 2, "again");
    EXPECT_EQ(nameOf(scene.getCameraByUid(2)), "again");
}

TEST(SceneCameraUid, ReplacingARepeatedCameraInPlaceKeepsItsTurn) {
    Scene scene;
    const auto first = addCamera(scene, 1, "a");
    addCamera(scene, 1, "b");

    // Undo swaps the camera of a live node like this.
    auto* node = scene.getNodeById(first);
    node->camera = makeCamera(1, "a2");
    scene.syncCameraUidIndex(first, 1);
    EXPECT_EQ(nameOf(scene.getCameraByUid(1)), "a2");
}

TEST(SceneCameraUid, MatchesAScanThroughRandomEdits) {
    constexpr int UID_COUNT = 12;
    Scene scene;
    std::mt19937 random(4767);
    std::vector<NodeId> live;
    const auto pick = [&](const size_t count) { return static_cast<size_t>(random() % count); };
    for (int step = 0; step < 600; ++step) {
        const auto action = pick(4);
        if (live.empty() || action < 2) {
            live.push_back(addCamera(scene, static_cast<int>(pick(UID_COUNT)), "camera" + std::to_string(step)));
        } else if (action == 2) {
            const auto index = pick(live.size());
            scene.removeNodeById(live[index]);
            live.erase(live.begin() + static_cast<std::ptrdiff_t>(index));
        } else {
            (void)scene.moveNode(live[pick(live.size())], NULL_NODE, static_cast<int>(pick(live.size() + 1)));
        }
        for (int uid = 0; uid < UID_COUNT; ++uid)
            ASSERT_EQ(scene.getCameraByUid(uid), firstCameraInOrder(scene, uid)) << "step " << step << " uid " << uid;
    }
}
