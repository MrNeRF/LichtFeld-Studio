/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/uuid.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "visualizer/app_store.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
    using lfs::core::Camera;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::NodeId;
    using lfs::core::NodeType;
    using lfs::core::NULL_NODE;
    using lfs::core::PointCloud;
    using lfs::core::Scene;
    using lfs::core::Tensor;
    using lfs::core::Uuid;

    std::shared_ptr<Camera> makeCamera(const int uid) {
        return std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            500.0f, 500.0f, 32.0f, 24.0f, Tensor::empty({0}, Device::CPU),
            Tensor::empty({0}, Device::CPU), lfs::core::CameraModelType::PINHOLE,
            "camera.jpg", std::filesystem::path{}, std::filesystem::path{}, 64, 48, uid, 1);
    }

    std::shared_ptr<PointCloud> makePointCloud(const size_t count) {
        return std::make_shared<PointCloud>(
            Tensor::zeros({count, 3}, Device::CPU), Tensor::zeros({count, 3}, Device::CPU));
    }

    std::unique_ptr<lfs::core::SplatData> makeSplat(const size_t count) {
        std::vector<float> rotation(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i)
            rotation[i * 4] = 1.0f;
        return std::make_unique<lfs::core::SplatData>(
            0, Tensor::zeros({count, 3}, Device::CPU), Tensor::zeros({count, 1, 3}, Device::CPU), Tensor{},
            Tensor::zeros({count, 3}, Device::CPU),
            Tensor::from_vector(rotation, {count, 4}, Device::CPU),
            Tensor::zeros({count, 1}, Device::CPU), 1.0f);
    }

    std::shared_ptr<Tensor> makeMask(const std::vector<int>& values) {
        return std::make_shared<Tensor>(
            Tensor::from_vector(values, {values.size()}, Device::CPU).to(DataType::UInt8));
    }

    std::vector<int> maskValues(const std::shared_ptr<Tensor>& mask) {
        if (!mask)
            return {};
        const auto values = mask->cpu().to(DataType::Int32).to_vector_int();
        return {values.begin(), values.end()};
    }

    struct SceneRecipe {
        struct Node {
            Uuid uuid;
            NodeType type;
            std::string name;
            int parent;
            int camera_uid;
        };
        std::vector<Node> nodes;
        int training_model = -1;

        // The same recipe yields scenes with equal ids, uuids and storage order.
        void build(Scene& scene, std::vector<NodeId>& ids) const {
            ids.clear();
            for (const auto& node : nodes) {
                Scene::RestoreNodeDesc desc;
                desc.uuid = node.uuid;
                desc.type = node.type;
                desc.name = node.name;
                desc.parent = node.parent < 0 ? NULL_NODE : ids[static_cast<size_t>(node.parent)];
                if (node.type == NodeType::CAMERA)
                    desc.camera = makeCamera(node.camera_uid);
                if (node.type == NodeType::POINTCLOUD)
                    desc.point_cloud = makePointCloud(2);
                ids.push_back(scene.restoreNodeWithUuid(std::move(desc)));
                ASSERT_NE(ids.back(), NULL_NODE);
            }
            scene.setInitialPointCloud(makePointCloud(1));
            if (training_model >= 0)
                scene.setTrainingModelNode(ids[static_cast<size_t>(training_model)]);
        }
    };

    constexpr int NAME_COUNT = 14;
    constexpr int UID_COUNT = 9;

    SceneRecipe randomRecipe(std::mt19937& random, const int count) {
        const auto pick = [&](const int limit) { return static_cast<int>(random() % static_cast<unsigned>(limit)); };
        SceneRecipe recipe;
        std::vector<int> groups;
        for (int i = 0; i < count; ++i) {
            const int kind = pick(10);
            const auto type = kind < 4 ? NodeType::GROUP : kind < 9 ? NodeType::CAMERA
                                                                    : NodeType::POINTCLOUD;
            const int parent = groups.empty() || pick(6) == 0
                                   ? -1
                                   : groups[static_cast<size_t>(pick(static_cast<int>(groups.size())))];
            // Few names and uids, so that both repeat within and across subtrees.
            recipe.nodes.push_back({lfs::core::generate_uuid_v4(), type,
                                    "name" + std::to_string(pick(NAME_COUNT)), parent, pick(UID_COUNT)});
            if (type == NodeType::GROUP)
                groups.push_back(i);
        }
        recipe.training_model = pick(count);
        return recipe;
    }

    void expectSameScene(const Scene& actual, const Scene& expected, const SceneRecipe& recipe,
                         const std::string& context) {
        SCOPED_TRACE(context);
        const auto actual_nodes = actual.getNodes();
        const auto expected_nodes = expected.getNodes();
        ASSERT_EQ(actual_nodes.size(), expected_nodes.size());
        for (size_t i = 0; i < actual_nodes.size(); ++i) {
            EXPECT_EQ(actual_nodes[i]->id, expected_nodes[i]->id);
            EXPECT_EQ(actual_nodes[i]->uuid, expected_nodes[i]->uuid);
            EXPECT_EQ(actual_nodes[i]->name, expected_nodes[i]->name);
            EXPECT_EQ(actual_nodes[i]->parent_id, expected_nodes[i]->parent_id);
            EXPECT_EQ(actual_nodes[i]->children, expected_nodes[i]->children);
            EXPECT_EQ(actual.getNodeById(actual_nodes[i]->id), actual_nodes[i]);
        }
        for (int i = 0; i < NAME_COUNT; ++i) {
            const auto name = "name" + std::to_string(i);
            EXPECT_EQ(actual.getNodeIdByName(name), expected.getNodeIdByName(name)) << name;
        }
        for (const auto& node : recipe.nodes)
            EXPECT_EQ(actual.getNodeIdByUuid(node.uuid), expected.getNodeIdByUuid(node.uuid));
        for (int uid = 0; uid < UID_COUNT; ++uid) {
            std::shared_ptr<const Camera> first;
            for (const auto* node : actual_nodes) {
                if (!first && node->camera && node->camera->uid() == uid)
                    first = node->camera;
            }
            EXPECT_EQ(actual.getCameraByUid(uid), first) << "uid " << uid;
        }
        EXPECT_EQ(actual.getTrainingModelNodeId(), expected.getTrainingModelNodeId());
        EXPECT_EQ(actual.getInitialPointCloud() != nullptr, expected.getInitialPointCloud() != nullptr);
    }

    // Removes a subtree the slow way: every node on its own, deepest first.
    void removeOneByOne(Scene& scene, const NodeId id) {
        const auto* node = scene.getNodeById(id);
        if (!node)
            return;
        const auto children = node->children;
        for (const auto child : children)
            removeOneByOne(scene, child);
        scene.removeNodeById(id);
    }

    struct SceneChanges {
        int count = 0;
        int document = 0;
        lfs::event::ScopedHandler handler;

        SceneChanges() {
            handler.subscribe<lfs::core::events::state::SceneChanged>([this](const auto& event) {
                ++count;
                document += event.document_changed ? 1 : 0;
            });
        }
    };
} // namespace

TEST(SceneBatchRemoval, SubtreeMatchesOneByOneRemoval) {
    std::mt19937 random(4767);
    for (int round = 0; round < 150; ++round) {
        const auto recipe = randomRecipe(random, 40);
        Scene batch;
        Scene single;
        std::vector<NodeId> batch_ids;
        std::vector<NodeId> single_ids;
        recipe.build(batch, batch_ids);
        recipe.build(single, single_ids);
        ASSERT_EQ(batch_ids, single_ids);
        for (int step = 0; step < 3; ++step) {
            const auto id = batch_ids[random() % batch_ids.size()];
            batch.removeNodeById(id);
            removeOneByOne(single, id);
            expectSameScene(batch, single, recipe, "round " + std::to_string(round) + " step " + std::to_string(step));
        }
    }
}

TEST(SceneBatchRemoval, NodeListMatchesOneByOneRemoval) {
    std::mt19937 random(12000);
    for (int round = 0; round < 150; ++round) {
        const auto recipe = randomRecipe(random, 40);
        Scene batch;
        Scene single;
        std::vector<NodeId> ids;
        recipe.build(batch, ids);
        recipe.build(single, ids);
        // Repeated, nested and unknown ids are all allowed.
        std::vector<NodeId> doomed{NULL_NODE, 9999};
        for (int i = 0; i < 6; ++i)
            doomed.push_back(ids[random() % ids.size()]);
        doomed.push_back(doomed.back());
        batch.removeNodesById(doomed);
        for (const auto id : doomed)
            removeOneByOne(single, id);
        expectSameScene(batch, single, recipe, "round " + std::to_string(round));
    }
}

TEST(SceneBatchRemoval, SurvivorsMatchTheSceneBeforeRemoval) {
    std::mt19937 random(24000);
    for (int round = 0; round < 100; ++round) {
        const auto recipe = randomRecipe(random, 40);
        Scene scene;
        std::vector<NodeId> ids;
        recipe.build(scene, ids);
        const auto root = random() % ids.size();

        std::set<NodeId> removed{ids[root]};
        for (size_t i = root + 1; i < ids.size(); ++i) {
            const int parent = recipe.nodes[i].parent;
            if (parent >= 0 && removed.contains(ids[static_cast<size_t>(parent)]))
                removed.insert(ids[i]);
        }
        std::vector<NodeId> survivors;
        std::vector<std::vector<NodeId>> expected_children;
        // The initial point cloud goes only with the last point cloud node.
        bool point_cloud_removed = false;
        bool point_cloud_survives = false;
        std::vector<NodeId> expected_owner(NAME_COUNT, NULL_NODE);
        for (int i = 0; i < NAME_COUNT; ++i) {
            const auto owner = scene.getNodeIdByName("name" + std::to_string(i));
            if (!removed.contains(owner))
                expected_owner[static_cast<size_t>(i)] = owner;
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            const bool is_point_cloud = recipe.nodes[i].type == NodeType::POINTCLOUD;
            if (removed.contains(ids[i])) {
                point_cloud_removed |= is_point_cloud;
                continue;
            }
            survivors.push_back(ids[i]);
            auto children = scene.getNodeById(ids[i])->children;
            std::erase_if(children, [&](const NodeId child) { return removed.contains(child); });
            expected_children.push_back(std::move(children));
            point_cloud_survives |= is_point_cloud;
            auto& owner = expected_owner[std::stoul(recipe.nodes[i].name.substr(4))];
            if (owner == NULL_NODE)
                owner = ids[i];
        }

        scene.removeNodeById(ids[root]);
        std::vector<NodeId> actual;
        std::vector<std::vector<NodeId>> actual_children;
        for (const auto* node : scene.getNodes()) {
            actual.push_back(node->id);
            actual_children.push_back(node->children);
        }
        EXPECT_EQ(actual, survivors);
        EXPECT_EQ(actual_children, expected_children);
        for (size_t i = 0; i < ids.size(); ++i) {
            EXPECT_EQ(scene.getNodeIdByUuid(recipe.nodes[i].uuid),
                      removed.contains(ids[i]) ? NULL_NODE : ids[i]);
        }
        EXPECT_EQ(scene.getInitialPointCloud() != nullptr, point_cloud_survives || !point_cloud_removed);
        for (int i = 0; i < NAME_COUNT; ++i)
            EXPECT_EQ(scene.getNodeIdByName("name" + std::to_string(i)), expected_owner[static_cast<size_t>(i)]);
    }
}

TEST(SceneBatchRemoval, NameStaysWithASurvivingOwnerThatIsNotFirst) {
    Scene scene;
    const auto restore = [&](const std::string& name, const NodeId parent) {
        return scene.restoreNodeWithUuid({.uuid = lfs::core::generate_uuid_v4(), .name = name, .parent = parent});
    };
    const auto owner = restore("same", NULL_NODE);
    const auto group = restore("group", NULL_NODE);
    restore("same", group);
    const auto other = restore("same", NULL_NODE);
    ASSERT_TRUE(scene.moveNode(owner, NULL_NODE, 3));
    ASSERT_EQ(scene.getNodeIdByName("same"), owner);
    scene.removeNodeById(group);
    EXPECT_EQ(scene.getNodeIdByName("same"), owner);
    scene.removeNodeById(owner);
    EXPECT_EQ(scene.getNodeIdByName("same"), other);
}

TEST(SceneBatchRemoval, KeepChildrenPromotesThemBehindTheirNewSiblings) {
    Scene scene;
    const auto parent = scene.addGroup("parent");
    const auto group = scene.addGroup("group", parent);
    const auto a = scene.addGroup("a", group);
    const auto nested = scene.addGroup("nested", a);
    const auto b = scene.addGroup("b", group);
    const auto sibling = scene.addGroup("sibling", parent);

    scene.removeNodeById(group, true);
    EXPECT_EQ(scene.getNodeById(parent)->children, (std::vector<NodeId>{sibling, a, b}));
    EXPECT_EQ(scene.getNodeById(a)->parent_id, parent);
    EXPECT_EQ(scene.getNodeById(b)->parent_id, parent);
    EXPECT_EQ(scene.getNodeById(nested)->parent_id, a);

    scene.removeNodeById(parent, true);
    EXPECT_EQ(scene.getRootNodes(), (std::vector<NodeId>{a, b, sibling}));
    EXPECT_EQ(scene.getNodeCount(), 4u);
}

TEST(SceneBatchRemoval, TrainingModelIsForgottenOnlyWithItsSubtree) {
    Scene scene;
    const auto group = scene.addGroup("group");
    const auto model = scene.addSplat("model", makeSplat(2), group);
    const auto unrelated = scene.addGroup("unrelated");
    scene.addGroup("child", unrelated);
    scene.setTrainingModelNode(model);
    const auto uuid = scene.getNodeUuid(model);
    ASSERT_EQ(scene.getTrainingModelNodeUuid(), uuid);

    scene.removeNodeById(unrelated);
    EXPECT_EQ(scene.getTrainingModelNodeUuid(), uuid);
    EXPECT_EQ(scene.getTrainingModelNodeId(), model);
    scene.removeNodeById(group);
    EXPECT_TRUE(scene.getTrainingModelNodeUuid().is_nil());
}

TEST(SceneBatchRemoval, DocumentChangesUnlessEveryRemovedNodeIsTransient) {
    lfs::event::EventBridge::instance().clear_all();
    const auto document_changed = [](const bool root_transient, const bool child_transient, const bool as_list) {
        Scene scene;
        const auto root = scene.addGroup("root");
        const auto child = scene.addGroup("child", root);
        scene.getNodeById(root)->transient = root_transient;
        scene.getNodeById(child)->transient = child_transient;
        SceneChanges changes;
        if (as_list)
            scene.removeNodesById(std::vector{child, root});
        else
            scene.removeNodeById(root);
        EXPECT_GT(changes.count, 0);
        return changes.document > 0;
    };
    for (const bool as_list : {false, true}) {
        EXPECT_FALSE(document_changed(true, true, as_list));
        EXPECT_TRUE(document_changed(true, false, as_list));
        EXPECT_TRUE(document_changed(false, true, as_list));
        EXPECT_TRUE(document_changed(false, false, as_list));
    }

    Scene scene;
    scene.addGroup("kept");
    SceneChanges changes;
    scene.removeNodesById(std::vector<NodeId>{NULL_NODE, 77});
    EXPECT_EQ(changes.count, 0);
    lfs::event::EventBridge::instance().clear_all();
}

TEST(SceneBatchRemoval, NodesThatMayNotBeRemovedAreSkippedAlone) {
    Scene scene;
    const auto preview = scene.addExternalPreview("Trainer", "Preview");
    const auto a = scene.addGroup("a");
    const auto b = scene.addGroup("b");
    scene.removeNodesById(std::vector{a, preview, b});
    EXPECT_EQ(scene.getNodeById(a), nullptr);
    EXPECT_EQ(scene.getNodeById(b), nullptr);
    EXPECT_NE(scene.getNodeById(preview), nullptr);
}

TEST(SceneBatchRemoval, SelectionOfSurvivingNodesIsKept) {
    Scene scene;
    const auto group = scene.addGroup("group");
    scene.addSplat("first", makeSplat(2), group);
    scene.addSplat("kept", makeSplat(3));
    scene.addSplat("second", makeSplat(2), group);
    scene.addSplat("tail", makeSplat(1));
    scene.setSelectionMask(makeMask({1, 1, 0, 1, 0, 0, 1, 1}));
    scene.removeNodeById(group);
    EXPECT_EQ(maskValues(scene.getSelectionMask()), (std::vector<int>{0, 1, 0, 1}));
}

TEST(SceneBatchRemoval, PointCloudSelectionOfSurvivingNodesIsKept) {
    Scene scene;
    const auto group = scene.addGroup("group");
    const auto first = scene.addPointCloud("first", makePointCloud(2), group);
    scene.addPointCloud("kept", makePointCloud(3));
    const auto second = scene.addPointCloud("second", makePointCloud(2), group);
    scene.setSelectionMask(lfs::core::SelectionDomain::PointCloud, makeMask({1, 0, 0, 1, 1, 0, 1}));
    scene.removeNodesById(std::vector{first, second});
    EXPECT_EQ(maskValues(scene.getSelectionMask(lfs::core::SelectionDomain::PointCloud)),
              (std::vector<int>{0, 1, 1}));
}

class SceneBatchRemovalUndo : public ::testing::Test {
protected:
    void SetUp() override {
        lfs::event::EventBridge::instance().clear_all();
        lfs::vis::services().clear();
        lfs::vis::op::undoHistory().clear();
        manager_ = std::make_unique<lfs::vis::SceneManager>();
        rendering_ = std::make_unique<lfs::vis::RenderingManager>();
        lfs::vis::services().set(manager_.get());
        lfs::vis::services().set(rendering_.get());
    }

    void TearDown() override {
        lfs::vis::op::undoHistory().clear();
        lfs::vis::services().clear();
        lfs::event::EventBridge::instance().clear_all();
        rendering_.reset();
        manager_.reset();
    }

    std::unique_ptr<lfs::vis::SceneManager> manager_;
    std::unique_ptr<lfs::vis::RenderingManager> rendering_;
};

TEST_F(SceneBatchRemovalUndo, DeletedCameraTreeComesBackInOrder) {
    auto& scene = manager_->getScene();
    scene.addGroup("before");
    const auto root = scene.addGroup("Camera Tracking");
    const auto group = scene.addCameraGroup("Cameras", root, 20);
    for (int i = 0; i < 20; ++i)
        scene.addCamera("camera" + std::to_string(i), group, makeCamera(100 + i), false);
    scene.addGroup("after");
    manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto describe = [&] {
        std::vector<std::string> lines;
        const std::function<void(NodeId, int)> visit = [&](const NodeId id, const int depth) {
            const auto* node = scene.getNodeById(id);
            lines.push_back(std::string(static_cast<size_t>(depth), ' ') + node->name + " " +
                            std::to_string(node->camera_uid));
            for (const auto child : node->children)
                visit(child, depth + 1);
        };
        for (const auto id : scene.getRootNodes())
            visit(id, 0);
        return lines;
    };
    const auto original = describe();
    ASSERT_TRUE(manager_->removeNodeWithResult(root, false));
    const auto removed = describe();
    EXPECT_EQ(removed.size(), 2u);
    EXPECT_EQ(scene.getCameraByUid(105), nullptr);

    for (int i = 0; i < 2; ++i) {
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(describe(), original);
        EXPECT_NE(scene.getCameraByUid(105), nullptr);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(describe(), removed);
        EXPECT_EQ(scene.getCameraByUid(105), nullptr);
    }
}

TEST_F(SceneBatchRemovalUndo, SelectedCamerasKeepEventsOrderAndOneHistoryStep) {
    auto& scene = manager_->getScene();
    const auto group = scene.addCameraGroup("Cameras", scene.addGroup("Camera Tracking"), 12);
    std::vector<NodeId> cameras;
    for (int i = 0; i < 12; ++i)
        cameras.push_back(scene.addCamera("camera" + std::to_string(i), group, makeCamera(i), i % 3 == 0));
    const auto extra = scene.addGroup("extra");
    scene.addGroup("after");
    manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    // Gaps between the cameras, an unsorted request and a group between two runs of cameras.
    const std::vector<NodeId> request{cameras[7], cameras[1], cameras[2], extra, cameras[4], cameras[11]};
    std::vector<std::string> expected;
    std::vector<Uuid> removed_uuids;
    for (const auto id : request) {
        const auto* const node = scene.getNodeById(id);
        expected.push_back(node->name + "|" + node->uuid.to_string() + (id == extra ? "|" : "|Cameras"));
        removed_uuids.push_back(node->uuid);
    }

    std::vector<std::string> removals;
    int additions = 0;
    lfs::event::ScopedHandler handler;
    handler.subscribe<lfs::core::events::state::PLYRemoved>([&](const auto& event) {
        if (event.from_history)
            return;
        EXPECT_FALSE(event.children_kept);
        removals.push_back(event.name + "|" + event.uuid.to_string() + "|" + event.parent_of_removed);
    });
    handler.subscribe<lfs::core::events::state::PLYAdded>([&](const auto& event) { additions += event.from_history; });

    const auto child_names = [&] {
        std::vector<std::string> names;
        for (const auto id : scene.getNode("Cameras")->children)
            names.push_back(scene.getNodeById(id)->name);
        return names;
    };
    const auto original = child_names();
    const std::vector<std::string> remaining{"camera0", "camera3", "camera5", "camera6", "camera8", "camera9", "camera10"};

    manager_->selectNodesById(request);
    ASSERT_TRUE(manager_->removeNodesByIdsWithResult(request, false));
    EXPECT_EQ(removals, expected);
    EXPECT_EQ(child_names(), remaining);
    EXPECT_TRUE(manager_->getSelectedNodeIds().empty());
    EXPECT_EQ(lfs::vis::app_store().import_overlay_state.get().num_images, 7u);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);

    for (int i = 0; i < 2; ++i) {
        additions = 0;
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(child_names(), original);
        // The whole document is announced: 12 cameras and the four groups.
        EXPECT_EQ(additions, 16);
        std::set<NodeId> restored;
        for (const auto& uuid : removed_uuids)
            restored.insert(scene.getNodeIdByUuid(uuid));
        const auto selected = manager_->getSelectedNodeIds();
        EXPECT_EQ(std::set<NodeId>(selected.begin(), selected.end()), restored);
        EXPECT_EQ(scene.getNodeById(cameras[3])->name, "camera3");
        EXPECT_TRUE(scene.getNode("camera0")->training_enabled);
        EXPECT_FALSE(scene.getNode("camera1")->training_enabled);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(child_names(), remaining);
        EXPECT_EQ(scene.getCameraByUid(7), nullptr);
    }
}

TEST_F(SceneBatchRemovalUndo, OneLockedCameraRefusesTheWholeSelection) {
    auto& scene = manager_->getScene();
    const auto group = scene.addCameraGroup("Cameras", NULL_NODE, 4);
    std::vector<NodeId> cameras;
    for (int i = 0; i < 4; ++i)
        cameras.push_back(scene.addCamera("camera" + std::to_string(i), group, makeCamera(i), false));
    scene.getNodeById(cameras[2])->locked.setQuiet(true);

    EXPECT_FALSE(manager_->removeNodesByIdsWithResult(cameras, false));
    EXPECT_EQ(scene.getNodeById(group)->children, cameras);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
}

TEST_F(SceneBatchRemovalUndo, ANodeRefusedDuringTheBatchStopsItAndIsReported) {
    auto& scene = manager_->getScene();
    scene.addGroup("document");
    manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    for (const bool transient : {false, true}) {
        SCOPED_TRACE(transient ? "transient" : "document");
        const auto cameras = scene.addCameraGroup("Cameras", NULL_NODE, 3);
        const auto first = scene.addCamera("first", cameras, makeCamera(1), false);
        const auto between = scene.addGroup("between");
        const auto refused = scene.addCamera("refused", cameras, makeCamera(2), false);
        const auto last = scene.addCamera("last", cameras, makeCamera(3), false);
        const std::vector<NodeId> request{first, between, refused, last};
        for (const auto id : request)
            scene.getNodeById(id)->transient = transient;

        // The batch was allowed as a whole; a listener locks one of its nodes while it runs.
        lfs::event::ScopedHandler handler;
        handler.subscribe<lfs::core::events::state::PLYRemoved>([&](const auto& event) {
            if (event.name == "first")
                scene.getNodeById(refused)->locked.setQuiet(true);
        });

        const auto result = manager_->removeNodesByIdsWithResult(request, false);
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error(), "Cannot delete 'refused': node is locked");
        EXPECT_EQ(scene.getNodeById(first), nullptr);
        EXPECT_EQ(scene.getNodeById(between), nullptr);
        EXPECT_EQ(scene.getNodeById(cameras)->children, (std::vector<NodeId>{refused, last}));
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);

        scene.getNodeById(refused)->locked.setQuiet(false);
        scene.removeNodeById(cameras);
    }
}

TEST_F(SceneBatchRemovalUndo, RemovingEveryCameraOfASceneClearsIt) {
    auto& scene = manager_->getScene();
    std::vector<NodeId> cameras;
    for (int i = 0; i < 5; ++i)
        cameras.push_back(scene.addCamera("camera" + std::to_string(i), NULL_NODE, makeCamera(i), false));
    manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
    int cleared = 0;
    int removed = 0;
    lfs::event::ScopedHandler handler;
    handler.subscribe<lfs::core::events::state::SceneCleared>([&](const auto&) { ++cleared; });
    handler.subscribe<lfs::core::events::state::PLYRemoved>([&](const auto&) { ++removed; });

    ASSERT_TRUE(manager_->removeNodesByIdsWithResult(cameras, false));
    EXPECT_EQ(scene.getNodeCount(), 0u);
    EXPECT_EQ(removed, 5);
    EXPECT_EQ(cleared, 1);
    EXPECT_EQ(manager_->getContentType(), lfs::vis::SceneManager::ContentType::Empty);

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    const auto roots = scene.getRootNodes();
    ASSERT_EQ(roots.size(), 5u);
    for (int i = 0; i < 5; ++i)
        EXPECT_EQ(scene.getNodeById(roots[static_cast<size_t>(i)])->name, "camera" + std::to_string(i));
}

TEST_F(SceneBatchRemovalUndo, TransientCamerasLeaveNoHistory) {
    auto& scene = manager_->getScene();
    scene.addGroup("document");
    const auto group = scene.addCameraGroup("Preview", NULL_NODE, 3);
    std::vector<NodeId> cameras;
    for (int i = 0; i < 3; ++i) {
        cameras.push_back(scene.addCamera("camera" + std::to_string(i), group, makeCamera(i), false));
        scene.getNodeById(cameras.back())->transient = true;
    }
    SceneChanges changes;
    ASSERT_TRUE(manager_->removeNodesByIdsWithResult(cameras, false));
    EXPECT_TRUE(scene.getNodeById(group)->children.empty());
    EXPECT_GT(changes.count, 0);
    EXPECT_EQ(changes.document, 0);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
}

TEST_F(SceneBatchRemovalUndo, GaussianSelectionSurvivesCameraUndo) {
    auto& scene = manager_->getScene();
    scene.addSplat("first", makeSplat(2));
    const auto group = scene.addCameraGroup("Cameras", NULL_NODE, 6);
    std::vector<NodeId> cameras;
    for (int i = 0; i < 6; ++i)
        cameras.push_back(scene.addCamera("camera" + std::to_string(i), group, makeCamera(i), false));
    scene.addSplat("second", makeSplat(3));
    manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
    const std::vector<int> selected{0, 1, 1, 0, 1};
    scene.setSelectionMask(makeMask(selected));

    ASSERT_TRUE(manager_->removeNodesByIdsWithResult({cameras[0], cameras[1], cameras[4]}, false));
    EXPECT_EQ(maskValues(scene.getSelectionMask()), selected);
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(maskValues(scene.getSelectionMask()), selected);
    EXPECT_EQ(scene.getNode("Cameras")->children.size(), 6u);
}
