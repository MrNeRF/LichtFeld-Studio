/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/event_bridge/scoped_handler.hpp"
#include "core/events.hpp"
#include "core/memory_pressure.hpp"
#include "core/mesh_data.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/formats/colmap.hpp"
#include "lfs/py_scene.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "visualizer/app_store.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using lfs::core::DataType;
using lfs::core::Device;
using lfs::core::Tensor;

TEST(SceneExternalPreview, OwnershipCannotBeRemovedByUserLocksOrGraphOperations) {
    lfs::core::Scene scene;
    const auto root_id = scene.addExternalPreview("Trainer", "Preview");
    const auto uuid = scene.getNodeUuid(root_id);
    auto* root = scene.getNodeById(root_id);
    ASSERT_NE(root, nullptr);
    ASSERT_EQ(root->children.size(), 1);
    const auto model_id = root->children.front();
    auto* model = scene.getNodeById(model_id);
    ASSERT_NE(model, nullptr);
    EXPECT_TRUE(root->transient);
    EXPECT_TRUE(model->transient);
    EXPECT_TRUE(model->isExternalPreview());
    root->locked = false;
    model->locked = false;
    scene.setNodeLocked(root->name, false);
    EXPECT_TRUE(root->locked.get());
    EXPECT_TRUE(scene.isNodeEffectivelyLocked(model_id));
    auto transform = glm::mat4(1.0f);
    transform[3][0] = 12.0f;
    EXPECT_FALSE(scene.updateExternalPreview(uuid, nullptr, transform, {}).get());
    EXPECT_EQ(model->local_transform.get(), transform);
    model->local_transform = glm::mat4(1.0f);
    scene.setNodeTransform(model_id, glm::mat4(1.0f));
    EXPECT_EQ(model->local_transform.get(), transform);
    EXPECT_FALSE(scene.renameNode(model_id, "Renamed"));
    EXPECT_FALSE(scene.reparent(model_id, lfs::core::NULL_NODE));
    const auto local = scene.addGroup("Local");
    EXPECT_FALSE(scene.reparent(local, root_id));
    EXPECT_EQ(scene.addGroup("Foreign child", root_id), lfs::core::NULL_NODE);
    EXPECT_EQ(scene.addCropBox("Crop", model_id), lfs::core::NULL_NODE);
    scene.setTrainingModelNode(model_id);
    EXPECT_EQ(scene.getTrainingModelNodeId(), lfs::core::NULL_NODE);
    scene.removeNodeById(root_id);
    scene.removeNodeById(model_id);
    EXPECT_NE(scene.getNodeByUuid(uuid), nullptr);
    EXPECT_TRUE(scene.detachSplatModelsForRemoval(root_id).empty());
    scene.setNodeVisibility(root_id, false);
    EXPECT_FALSE(scene.isNodeEffectivelyVisible(model_id));
    scene.removeExternalPreview(scene.getNodeUuid(local));
    EXPECT_NE(scene.getNodeById(local), nullptr);
    scene.removeExternalPreview(uuid);
    EXPECT_EQ(scene.getNodeByUuid(uuid), nullptr);
    EXPECT_FALSE(scene.hasExternalPreview());
    EXPECT_NE(scene.getNodeById(local), nullptr);
}

TEST(SceneExternalPreview, SceneClearInvalidatesTheOldOwner) {
    lfs::core::Scene scene;
    const auto id = scene.addExternalPreview("Trainer", "Preview");
    const auto uuid = scene.getNodeUuid(id);
    scene.clear();
    const auto replacement = scene.addExternalPreview("Trainer", "Preview");
    EXPECT_NE(scene.getNodeUuid(replacement), uuid);
    scene.removeExternalPreview(uuid);
    EXPECT_NE(scene.getNodeById(replacement), nullptr);
}

TEST(SceneExternalPreview, ViewerUpdatesInvalidateRenderingWithoutDirtyingTheDocument) {
    lfs::core::Scene scene;
    std::vector<bool> document_changes;
    lfs::event::ScopedHandler handlers;
    handlers.subscribe<lfs::core::events::state::SceneChanged>([&](const auto& event) {
        EXPECT_NE(event.mutation_flags, 0u);
        document_changes.push_back(event.document_changed);
    });
    const auto id = scene.addExternalPreview("Trainer", "Preview");
    const auto uuid = scene.getNodeUuid(id);
    scene.setNodeVisibility(id, false);
    auto transform = glm::mat4(1.0f);
    transform[3][0] = 2.0f;
    (void)scene.updateExternalPreview(uuid, nullptr, transform, {});
    scene.removeExternalPreview(uuid);
    ASSERT_EQ(document_changes.size(), 4);
    EXPECT_TRUE(std::ranges::none_of(document_changes, [](const bool value) { return value; }));
    document_changes.clear();
    {
        lfs::core::Scene::Transaction mixed(scene);
        scene.addExternalPreview("Trainer", "Preview");
        scene.addGroup("Local edit");
    }
    ASSERT_EQ(document_changes.size(), 1);
    EXPECT_TRUE(document_changes.front());
}

namespace {

    TEST(PySceneNodeTest, DeletedNodeWrapperRaisesInsteadOfRebinding) {
        lfs::core::Scene scene;
        const auto deleted_id = scene.addGroup("deleted");
        const auto original_uuid = scene.getNodeUuid(deleted_id);
        lfs::python::PySceneNode wrapper(
            scene.getNodeById(deleted_id), &scene);

        scene.removeNodeById(deleted_id);
        const auto replacement_id = scene.addGroup("replacement");
        ASSERT_NE(replacement_id, lfs::core::NULL_NODE);
        ASSERT_NE(scene.getNodeUuid(replacement_id), original_uuid);

        EXPECT_THROW(wrapper.id(), std::runtime_error);
        EXPECT_THROW(wrapper.uuid(), std::runtime_error);
        EXPECT_THROW(wrapper.type(), std::runtime_error);
    }

    class ScopedPlyRemovedSubscription {
    public:
        explicit ScopedPlyRemovedSubscription(const lfs::event::HandlerId id) : id_(id) {}
        ~ScopedPlyRemovedSubscription() { reset(); }

        ScopedPlyRemovedSubscription(const ScopedPlyRemovedSubscription&) = delete;
        ScopedPlyRemovedSubscription& operator=(const ScopedPlyRemovedSubscription&) = delete;

        void reset() {
            if (id_ == 0) {
                return;
            }
            lfs::event::EventBridge::instance().unsubscribe(
                typeid(lfs::core::events::state::PLYRemoved), id_);
            id_ = 0;
        }

    private:
        lfs::event::HandlerId id_;
    };

    std::unique_ptr<lfs::core::SplatData> make_test_splat(const std::vector<float>& xyz) {
        const size_t count = xyz.size() / 3;
        auto means = Tensor::from_vector(xyz, {count, size_t{3}}, Device::CUDA).to(DataType::Float32);
        auto sh0 = Tensor::zeros({count, size_t{1}, size_t{3}}, Device::CUDA, DataType::Float32);
        auto shN = Tensor::zeros({count, size_t{3}, size_t{3}}, Device::CUDA, DataType::Float32);
        auto scaling = Tensor::zeros({count, size_t{3}}, Device::CUDA, DataType::Float32);

        std::vector<float> rotation_data(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            rotation_data[i * 4] = 1.0f;
        }
        auto rotation = Tensor::from_vector(rotation_data, {count, size_t{4}}, Device::CUDA).to(DataType::Float32);
        auto opacity = Tensor::zeros({count, size_t{1}}, Device::CUDA, DataType::Float32);

        return std::make_unique<lfs::core::SplatData>(
            1,
            std::move(means),
            std::move(sh0),
            std::move(shN),
            std::move(scaling),
            std::move(rotation),
            std::move(opacity),
            1.0f);
    }

} // namespace

class SceneGraphIdentityTest : public ::testing::Test {
protected:
    void SetUp() override {
        lfs::event::EventBridge::instance().clear_all();
        lfs::vis::services().clear();
        lfs::vis::op::undoHistory().clear();

        scene_manager_ = std::make_unique<lfs::vis::SceneManager>();
        rendering_manager_ = std::make_unique<lfs::vis::RenderingManager>();
        lfs::vis::services().set(scene_manager_.get());
        lfs::vis::services().set(rendering_manager_.get());
    }

    void TearDown() override {
        lfs::vis::op::undoHistory().clear();
        lfs::vis::services().clear();
        lfs::event::EventBridge::instance().clear_all();
        rendering_manager_.reset();
        scene_manager_.reset();
    }

    std::unique_ptr<lfs::vis::SceneManager> scene_manager_;
    std::unique_ptr<lfs::vis::RenderingManager> rendering_manager_;
};

TEST_F(SceneGraphIdentityTest, DuplicatePointCloudCommandDeepCopiesPayloadAndSupportsUndo) {
    auto& scene = scene_manager_->getScene();
    const auto parent = scene.addGroup("parent");
    auto cloud = std::make_shared<lfs::core::PointCloud>();
    cloud->means = Tensor::from_vector({1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, {2, 3}, Device::CPU);
    cloud->colors = Tensor::full({2, 3}, 0.5f, Device::CPU);
    cloud->normals = Tensor::full({2, 3}, 0.25f, Device::CPU);
    cloud->sh0 = Tensor::full({2, 3, 1}, 0.125f, Device::CPU);
    cloud->shN = Tensor::full({2, 3, 3}, 0.0625f, Device::CPU);
    cloud->opacity = Tensor::full({2, 1}, 0.75f, Device::CPU);
    cloud->scaling = Tensor::full({2, 3}, 0.375f, Device::CPU);
    cloud->rotation = Tensor::full({2, 4}, 0.875f, Device::CPU);
    cloud->attribute_names = {"custom"};
    cloud->emit_zero_normals = true;
    const auto source_id = scene.addPointCloud("cloud", cloud, parent);
    auto* source = scene.getNodeById(source_id);
    ASSERT_NE(source, nullptr);
    glm::mat4 transform{1.f};
    transform[3] = glm::vec4{2.f, -3.f, 4.f, 1.f};
    scene.setNodeTransform(source_id, transform);
    source->visible = false;
    const auto source_uuid = source->uuid;

    scene.setSelectionMask(lfs::core::SelectionDomain::PointCloud,
                           std::make_shared<Tensor>(Tensor::from_vector(
                               std::vector<bool>{false, true}, {2}, Device::CPU)));
    const auto expect_mask = [&](const std::vector<bool>& expected) {
        const auto mask = scene.getSelectionMask(lfs::core::SelectionDomain::PointCloud);
        ASSERT_NE(mask, nullptr);
        EXPECT_EQ(mask->cpu().to_vector_bool(), expected);
    };

    lfs::core::events::cmd::DuplicateNodeById{.node_id = source_id}.emit();
    const auto* copy = scene.getNode("cloud_copy");
    ASSERT_NE(copy, nullptr);
    EXPECT_NE(copy->uuid, source_uuid);
    EXPECT_EQ(copy->type, lfs::core::NodeType::POINTCLOUD);
    EXPECT_EQ(copy->parent_id, parent);
    EXPECT_EQ(scene.getNodeTransform(copy->id), transform);
    EXPECT_FALSE(static_cast<bool>(copy->visible));
    ASSERT_NE(copy->point_cloud, nullptr);
    EXPECT_NE(copy->point_cloud.get(), cloud.get());
    EXPECT_EQ(copy->point_cloud->attribute_names, cloud->attribute_names);
    EXPECT_EQ(copy->point_cloud->emit_zero_normals, cloud->emit_zero_normals);
    for (auto member : {&lfs::core::PointCloud::means, &lfs::core::PointCloud::colors,
                        &lfs::core::PointCloud::normals, &lfs::core::PointCloud::sh0,
                        &lfs::core::PointCloud::shN, &lfs::core::PointCloud::opacity,
                        &lfs::core::PointCloud::scaling, &lfs::core::PointCloud::rotation}) {
        const auto& original = cloud.get()->*member;
        const auto& duplicate = copy->point_cloud.get()->*member;
        EXPECT_EQ(duplicate.to_vector(), original.to_vector());
        EXPECT_NE(duplicate.data_ptr(), original.data_ptr());
    }
    expect_mask({false, true, false, false});
    const auto copy_uuid = copy->uuid;
    lfs::vis::op::undoHistory().undo();
    EXPECT_EQ(scene.getNode("cloud_copy"), nullptr);
    expect_mask({false, true});
    ASSERT_NE(scene.getNode("cloud"), nullptr);
    EXPECT_EQ(scene.getNode("cloud")->point_cloud->means.to_vector(), cloud->means.to_vector());
    lfs::vis::op::undoHistory().redo();
    expect_mask({false, true, false, false});
    copy = scene.getNode("cloud_copy");
    ASSERT_NE(copy, nullptr);
    EXPECT_EQ(copy->uuid, copy_uuid);
    ASSERT_NE(copy->point_cloud, nullptr);
    EXPECT_EQ(copy->point_cloud->means.to_vector(), cloud->means.to_vector());
    EXPECT_EQ(copy->point_cloud->emit_zero_normals, cloud->emit_zero_normals);
    EXPECT_EQ(copy->point_cloud->attribute_names, cloud->attribute_names);
}

TEST_F(SceneGraphIdentityTest, DuplicateBasicPointCloudPreservesAbsentAttributesAndUniqueNames) {
    auto& scene = scene_manager_->getScene();
    auto cloud = std::make_shared<lfs::core::PointCloud>(
        Tensor::zeros({2, 3}, Device::CPU), Tensor::ones({2, 3}, Device::CPU));
    const auto id = scene.addPointCloud("cloud", cloud);
    ASSERT_EQ(scene_manager_->duplicateNodeTree(id), "cloud_copy");
    ASSERT_EQ(scene_manager_->duplicateNodeTree(id), "cloud_copy_2");
    const auto* copy = scene.getNode("cloud_copy");
    ASSERT_NE(copy, nullptr);
    ASSERT_NE(copy->point_cloud, nullptr);
    EXPECT_FALSE(copy->point_cloud->normals.is_valid());
    EXPECT_FALSE(copy->point_cloud->sh0.is_valid());
    EXPECT_FALSE(copy->point_cloud->shN.is_valid());
    EXPECT_FALSE(copy->point_cloud->opacity.is_valid());
    EXPECT_FALSE(copy->point_cloud->scaling.is_valid());
    EXPECT_FALSE(copy->point_cloud->rotation.is_valid());
    scene.getNodeById(id)->locked = true;
    EXPECT_TRUE(scene_manager_->duplicateNodeTree(id).empty());
    EXPECT_EQ(scene.getNode("cloud_copy_3"), nullptr);
}

TEST_F(SceneGraphIdentityTest, DuplicateMixedGroupPreservesPayloadsHierarchyAndTransforms) {
    auto& scene = scene_manager_->getScene();
    const auto parent = scene.addGroup("parent");
    const auto group = scene.addGroup("mixed", parent);
    const auto nested = scene.addGroup("nested", group);
    const auto first = scene.addSplat("first", make_test_splat({1.f, 2.f, 3.f}), group);
    const auto second = scene.addSplat("second", make_test_splat({4.f, 5.f, 6.f}), nested);
    auto cloud = std::make_shared<lfs::core::PointCloud>(
        Tensor::full({2, 3}, 0.25f, Device::CPU), Tensor::ones({2, 3}, Device::CPU));
    const auto points = scene.addPointCloud("points", cloud, nested);
    const auto crop = scene.addCropBox("crop", points);
    const auto ellipsoid = scene.addEllipsoid("ellipsoid", first);
    scene.getCropBoxData(crop)->min = glm::vec3{-3.f};
    scene.getEllipsoidData(ellipsoid)->radii = glm::vec3{2.f, 3.f, 4.f};
    auto mesh = std::make_shared<lfs::core::MeshData>(
        Tensor::from_vector({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f}, {3, 3}, Device::CPU),
        Tensor::from_vector(std::vector<int32_t>{0, 1, 2}, {1, 3}, Device::CPU));
    const auto mesh_id = scene.addMesh("mesh", mesh, group);
    const std::vector<lfs::core::NodeId> ids{group, nested, first, second, points, crop, ellipsoid, mesh_id};
    for (const auto id : ids) {
        ASSERT_NE(id, lfs::core::NULL_NODE);
        glm::mat4 transform{1.f};
        transform[0][0] = 1.5f;
        transform[3][0] = static_cast<float>(id) * 0.125f;
        scene.setNodeTransform(id, transform);
    }
    scene.getNodeById(second)->visible = false;
    const auto before_count = scene.getNodes().size();
    ASSERT_EQ(scene_manager_->duplicateNodeTree(group), "mixed_copy");
    const auto check_copy = [&] {
        EXPECT_EQ(scene.getNodes().size(), before_count + ids.size());
        for (const auto id : ids) {
            const auto* source = scene.getNodeById(id);
            ASSERT_NE(source, nullptr);
            const auto* copy = scene.getNode(source->name + "_copy");
            ASSERT_NE(copy, nullptr) << source->name;
            EXPECT_NE(copy->uuid, source->uuid);
            EXPECT_EQ(copy->type, source->type);
            ASSERT_EQ(copy->children.size(), source->children.size());
            EXPECT_EQ(copy->local_transform.get(), source->local_transform.get());
            EXPECT_EQ(scene.getWorldTransform(copy->id), scene.getWorldTransform(id));
            EXPECT_EQ(copy->visible.get(), source->visible.get());
            const auto* source_parent = scene.getNodeById(source->parent_id);
            ASSERT_NE(source_parent, nullptr);
            EXPECT_EQ(scene.getNodeById(copy->parent_id)->name,
                      id == group ? "parent" : source_parent->name + "_copy");
            for (size_t i = 0; i < source->children.size(); ++i)
                EXPECT_EQ(scene.getNodeById(copy->children[i])->name,
                          scene.getNodeById(source->children[i])->name + "_copy");
        }
        const auto* copied_points = scene.getNode("points_copy");
        ASSERT_NE(copied_points, nullptr);
        ASSERT_NE(copied_points->point_cloud, nullptr);
        EXPECT_NE(copied_points->point_cloud->means.data_ptr(), cloud->means.data_ptr());
        EXPECT_EQ(copied_points->point_cloud->means.to_vector(), cloud->means.to_vector());
        const auto* copied_mesh = scene.getNode("mesh_copy");
        ASSERT_NE(copied_mesh, nullptr);
        EXPECT_NE(copied_mesh->mesh->vertices.data_ptr(), mesh->vertices.data_ptr());
        EXPECT_EQ(copied_mesh->mesh->vertices.to_vector(), mesh->vertices.to_vector());
        EXPECT_EQ(scene.getNode("crop_copy")->cropbox->min, glm::vec3(-3.f));
        EXPECT_EQ(scene.getNode("ellipsoid_copy")->ellipsoid->radii, glm::vec3(2.f, 3.f, 4.f));
        EXPECT_EQ(scene.getNode("first_copy")->model->means_raw().cpu().to_vector(),
                  scene.getNodeById(first)->model->means_raw().cpu().to_vector());
    };
    check_copy();
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(scene.getNodes().size(), before_count);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    check_copy();
}

namespace {
    class DuplicateNoticeConsumer final : public lfs::NativeErrorConsumer {
    public:
        std::vector<std::string> messages;
        void on_error(const lfs::ErrorNotification& notification,
                      const lfs::ErrorDeliveryInfo&) noexcept override {
            if (notification.error.severity() == lfs::Severity::Info &&
                notification.surface == lfs::ErrorSurface::StatusOnly)
                messages.emplace_back(notification.error.user_message());
        }
    };
} // namespace

TEST_F(SceneGraphIdentityTest, DuplicateGroupSkipsTrainingDataOnceAndPreservesRenderDescendants) {
    using lfs::core::NodeType;
    auto& scene = scene_manager_->getScene();
    DuplicateNoticeConsumer notices;
    auto subscription = lfs::ErrorBus::instance().subscribe(notices);
    const auto group = scene.addGroup("group");
    const auto dataset = scene.addDataset("dataset");
    ASSERT_TRUE(scene.reparent(dataset, group));
    const auto cameras = scene.addCameraGroup("cameras", dataset, 2);
    auto camera = std::make_shared<lfs::core::Camera>(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        100.f, 110.f, 32.f, 24.f, Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
        "image.png", std::filesystem::path{}, std::filesystem::path{}, 64, 48, 7);
    const auto camera_id = scene.addCamera("camera", cameras, camera);
    const auto images = scene.restoreNodeWithUuid({.uuid = lfs::core::generate_uuid_v4(),
                                                   .type = NodeType::IMAGE_GROUP,
                                                   .name = "images",
                                                   .parent = dataset});
    const auto image = scene.restoreNodeWithUuid({.uuid = lfs::core::generate_uuid_v4(),
                                                  .type = NodeType::IMAGE,
                                                  .name = "image",
                                                  .parent = images});
    const auto points = scene.addPointCloud("points", std::make_shared<lfs::core::PointCloud>(Tensor::ones({2, 3}, Device::CPU), Tensor::ones({2, 3}, Device::CPU)), dataset);
    const auto splat = scene.addSplat("splat", make_test_splat({1.f, 2.f, 3.f}), group);
    glm::mat4 transform{1.f};
    transform[3] = glm::vec4{2.f, 3.f, 4.f, 1.f};
    scene.setNodeTransform(dataset, transform);
    scene.getNodeById(dataset)->visible = false;
    const auto before_count = scene.getNodes().size();
    const auto active_cameras = scene.getActiveCameras();
    ASSERT_EQ(active_cameras.size(), 1u);
    ASSERT_EQ(scene_manager_->publishLiveCameraCount(), 1u);
    const auto check_copy = [&] {
        EXPECT_EQ(scene.getNodes().size(), before_count + 3);
        EXPECT_EQ(scene.getActiveCameras(), active_cameras);
        EXPECT_EQ(scene.getAllCameras().size(), 1u);
        EXPECT_EQ(lfs::vis::app_store().import_overlay_state.get().num_images, 1u);
        for (const auto id : {dataset, cameras, camera_id, images, image}) {
            const auto* source = scene.getNodeById(id);
            ASSERT_NE(source, nullptr);
            EXPECT_EQ(scene.getNode(source->name + "_copy"), nullptr);
        }
        for (const auto id : {points, splat}) {
            const auto* copy = scene.getNode(scene.getNodeById(id)->name + "_copy");
            ASSERT_NE(copy, nullptr);
            EXPECT_EQ(copy->parent_id, scene.getNode("group_copy")->id);
            EXPECT_EQ(scene.getWorldTransform(copy->id), scene.getWorldTransform(id));
            EXPECT_EQ(scene.isNodeEffectivelyVisible(copy->id), scene.isNodeEffectivelyVisible(id));
        }
    };
    ASSERT_EQ(scene_manager_->duplicateNodeTree(group), "group_copy");
    check_copy();
    ASSERT_EQ(notices.messages.size(), 1u);
    EXPECT_EQ(notices.messages.front(), LOC("notification.duplicate_training_data_skipped"));
    const auto copy_uuid = scene.getNode("points_copy")->uuid;
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(scene.getNodes().size(), before_count);
    EXPECT_EQ(scene.getActiveCameras(), active_cameras);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    check_copy();
    EXPECT_EQ(scene.getNode("points_copy")->uuid, copy_uuid);
    EXPECT_EQ(notices.messages.size(), 1u);
    ASSERT_EQ(scene_manager_->duplicateNodeTree(group), "group_copy_2");
    EXPECT_EQ(notices.messages.size(), 2u);
    EXPECT_EQ(scene.getActiveCameras(), active_cameras);
    const auto final_count = scene.getNodes().size();
    EXPECT_TRUE(scene.duplicateNode("camera").empty());
    EXPECT_EQ(scene.getNodes().size(), final_count);
    EXPECT_EQ(notices.messages.size(), 3u);
}

TEST_F(SceneGraphIdentityTest, DuplicateGroupPreservesSequencerWithoutTrainingCamerasOrNotice) {
    auto& scene = scene_manager_->getScene();
    DuplicateNoticeConsumer notices;
    auto subscription = lfs::ErrorBus::instance().subscribe(notices);
    const auto group = scene.addGroup("group");
    const auto frames = scene.addKeyframeGroup("frames", group);
    auto keyframe = std::make_unique<lfs::core::KeyframeData>();
    keyframe->time = 2.5f;
    keyframe->position = glm::vec3{1.f, 2.f, 3.f};
    const auto frame = scene.addKeyframe("frame", frames, std::move(keyframe));
    const auto sequence = scene.addPlySequence("sequence", group, 0);
    const auto check_copy = [&] {
        EXPECT_EQ(scene.getNodes().size(), 8u);
        EXPECT_TRUE(scene.getActiveCameras().empty());
        EXPECT_TRUE(scene.getAllCameras().empty());
        for (const auto id : {frames, frame, sequence}) {
            const auto* source = scene.getNodeById(id);
            const auto* copy = scene.getNode(source->name + "_copy");
            ASSERT_NE(copy, nullptr);
            EXPECT_EQ(copy->type, source->type);
            EXPECT_EQ(copy->local_transform.get(), source->local_transform.get());
            EXPECT_NE(copy->uuid, source->uuid);
            EXPECT_EQ(scene.getNodeById(copy->parent_id)->name,
                      scene.getNodeById(source->parent_id)->name + "_copy");
        }
        const auto* copy = scene.getNode("frame_copy");
        ASSERT_NE(copy->keyframe, nullptr);
        EXPECT_EQ(copy->keyframe->time, 2.5f);
        EXPECT_EQ(copy->keyframe->position, glm::vec3(1.f, 2.f, 3.f));
        EXPECT_NE(copy->keyframe.get(), scene.getNodeById(frame)->keyframe.get());
        EXPECT_TRUE(notices.messages.empty());
    };
    ASSERT_EQ(scene_manager_->duplicateNodeTree(group), "group_copy");
    check_copy();
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(scene.getNodes().size(), 4u);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    check_copy();
}

// Locks the removed node's real event name and recursive subtree deletion; the underlying
// use-after-free requires a lifetime sanitizer to detect directly.
TEST_F(SceneGraphIdentityTest, DeleteGroupByIdEmitsRemovedEventsWithCorrectNames) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat("child_b", make_test_splat({1.0f, 0.0f, 0.0f}), group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    std::vector<std::string> removed_names;
    ScopedPlyRemovedSubscription subscription{
        lfs::core::events::state::PLYRemoved::when(
            [&removed_names](const auto& event) { removed_names.push_back(event.name); })};

    scene_manager_->removeNode(group_id, false);
    subscription.reset();

    EXPECT_EQ(removed_names, (std::vector<std::string>{"group"}));
    EXPECT_TRUE(std::none_of(
        removed_names.begin(), removed_names.end(), [](const std::string& name) { return name.empty(); }));
    EXPECT_EQ(scene.getNodeById(group_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_a_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_b_id), nullptr);
}

// Locks the removed node's real event name and child promotion; the underlying use-after-free
// requires a lifetime sanitizer to detect directly.
TEST_F(SceneGraphIdentityTest, DeleteGroupByIdKeepChildrenEmitsCorrectName) {
    auto& scene = scene_manager_->getScene();
    const auto parent_id = scene.addGroup("parent");
    const auto group_id = scene.addGroup("group", parent_id);
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat("child_b", make_test_splat({1.0f, 0.0f, 0.0f}), group_id);
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    std::vector<std::string> removed_names;
    ScopedPlyRemovedSubscription subscription{
        lfs::core::events::state::PLYRemoved::when(
            [&removed_names](const auto& event) { removed_names.push_back(event.name); })};

    scene_manager_->removeNode(group_id, true);
    subscription.reset();

    EXPECT_EQ(removed_names, (std::vector<std::string>{"group"}));
    EXPECT_EQ(scene.getNodeById(group_id), nullptr);
    const auto* child_a = scene.getNodeById(child_a_id);
    const auto* child_b = scene.getNodeById(child_b_id);
    ASSERT_NE(child_a, nullptr);
    ASSERT_NE(child_b, nullptr);
    EXPECT_EQ(child_a->parent_id, parent_id);
    EXPECT_EQ(child_b->parent_id, parent_id);
}

// Catches MergeGroupById passing a node-owned name into code that destroys its node (issue #1458).
TEST_F(SceneGraphIdentityTest, MergeGroupByIdCommandCreatesNamedSplat) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat(
        "child_b",
        make_test_splat({
            1.0f,
            0.0f,
            0.0f,
            2.0f,
            0.0f,
            0.0f,
        }),
        group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    lfs::core::events::cmd::MergeGroupById{.node_id = group_id}.emit();

    const auto* merged = scene.getNode("group");
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(merged->type, lfs::core::NodeType::SPLAT);
    EXPECT_EQ(merged->gaussian_count.load(std::memory_order_acquire), 3u);
    EXPECT_EQ(scene.getTotalGaussianCount(), 3u);
    EXPECT_EQ(scene.getNodeById(child_a_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_b_id), nullptr);
}

TEST_F(SceneGraphIdentityTest, MergePreservesNonSplatDescendantsAndWorldTransforms) {
    auto& scene = scene_manager_->getScene();
    const auto parent = scene.addGroup("parent");
    const auto group = scene.addGroup("mixed", parent);
    const auto nested = scene.addGroup("nested", group);
    scene.addSplat("splat", make_test_splat({1.f, 2.f, 3.f}), nested);
    auto cloud = std::make_shared<lfs::core::PointCloud>(
        Tensor::full({2, 3}, 0.25f, Device::CPU), Tensor::ones({2, 3}, Device::CPU));
    const auto points = scene.addPointCloud("points", cloud, group);
    auto mesh = std::make_shared<lfs::core::MeshData>(
        Tensor::from_vector({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f}, {3, 3}, Device::CPU),
        Tensor::from_vector(std::vector<int32_t>{0, 1, 2}, {1, 3}, Device::CPU));
    const auto first_mesh = scene.addMesh("first_mesh", mesh, nested);
    const auto second_mesh = scene.addMesh("second_mesh", mesh, group);
    for (const auto id : {parent, group, nested, points, first_mesh, second_mesh}) {
        glm::mat4 transform{1.f};
        transform[0][0] = 1.5f;
        transform[3][0] = static_cast<float>(id) * 0.125f;
        scene.setNodeTransform(id, transform);
    }
    std::vector<glm::mat4> worlds;
    std::vector<lfs::core::Uuid> parents;
    const std::vector<lfs::core::NodeId> kept{points, first_mesh, second_mesh};
    for (const auto id : kept) {
        worlds.push_back(scene.getWorldTransform(id));
        parents.push_back(scene.getNodeUuid(scene.getNodeById(id)->parent_id));
    }
    DuplicateNoticeConsumer notices;
    auto subscription = lfs::ErrorBus::instance().subscribe(notices);
    std::vector<std::string> removed;
    ScopedPlyRemovedSubscription removed_subscription{
        lfs::core::events::state::PLYRemoved::when(
            [&](const auto& event) { removed.push_back(event.name); })};
    ASSERT_EQ(scene_manager_->mergeGroupNode(group), "mixed");
    const auto check_kept = [&](const bool merged) {
        for (size_t i = 0; i < kept.size(); ++i) {
            const auto* node = scene.getNodeById(kept[i]);
            ASSERT_NE(node, nullptr);
            EXPECT_EQ(node->parent_id, merged ? parent : scene.getNodeIdByUuid(parents[i]));
            const auto world = scene.getWorldTransform(node->id);
            for (int col = 0; col < 4; ++col)
                for (int row = 0; row < 4; ++row)
                    EXPECT_NEAR(world[col][row], worlds[i][col][row], 1e-5f);
        }
        EXPECT_EQ(scene.getNode("points")->point_cloud->means.to_vector(), cloud->means.to_vector());
        EXPECT_EQ(scene.getNode("first_mesh")->mesh->vertices.to_vector(), mesh->vertices.to_vector());
    };
    check_kept(true);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
    EXPECT_EQ(notices.messages.size(), 1u);
    EXPECT_EQ(removed, (std::vector<std::string>{"nested", "splat", "mixed"}));
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    check_kept(false);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    check_kept(true);
}

TEST_F(SceneGraphIdentityTest, OrdinaryMoveStillRejectsSingularDestinationWithoutMutation) {
    auto& scene = scene_manager_->getScene();
    const auto parent = scene.addGroup("parent");
    const auto child = scene.addGroup("child");
    glm::mat4 singular{1.f};
    singular[0][0] = 0.f;
    scene.setNodeTransform(parent, singular);
    const auto before = scene.getWorldTransform(child);
    EXPECT_FALSE(scene.moveNode(child, parent, -1));
    EXPECT_EQ(scene.getNodeById(child)->parent_id, lfs::core::NULL_NODE);
    EXPECT_EQ(scene.getWorldTransform(child), before);
}

TEST_F(SceneGraphIdentityTest, MergeAllocationFailureReportsErrorAndPreservesScene) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto first_id = scene.addSplat("first", make_test_splat({1.f, 2.f, 3.f}), group_id);
    const auto second_id = scene.addSplat("second", make_test_splat({4.f, 5.f, 6.f}), group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(first_id, lfs::core::NULL_NODE);
    ASSERT_NE(second_id, lfs::core::NULL_NODE);
    const auto* first_model = scene.getNodeById(first_id)->model.get();
    const auto* second_model = scene.getNodeById(second_id)->model.get();
    const auto before_undo_count = lfs::vis::op::undoHistory().undoCount();

    class AllocationFailureConsumer final : public lfs::NativeErrorConsumer {
    public:
        std::vector<lfs::ErrorNotification> notifications;
        void on_error(const lfs::ErrorNotification& notification,
                      const lfs::ErrorDeliveryInfo&) noexcept override {
            notifications.push_back(notification);
        }
    } errors;
    auto subscription = lfs::ErrorBus::instance().subscribe(errors);

    auto& memory_pressure = lfs::core::MemoryPressureCoordinator::instance();
    memory_pressure.set_allocation_probe(
        [](lfs::core::MemoryDomain domain, size_t) {
            return domain == lfs::core::MemoryDomain::CudaDevice;
        });
    const auto merged_name = scene_manager_->mergeGroupNode(group_id);
    memory_pressure.set_allocation_probe({});

    EXPECT_TRUE(merged_name.empty());
    EXPECT_NE(scene.getNodeById(group_id), nullptr);
    ASSERT_NE(scene.getNodeById(first_id), nullptr);
    ASSERT_NE(scene.getNodeById(second_id), nullptr);
    EXPECT_EQ(scene.getNodeById(first_id)->model.get(), first_model);
    EXPECT_EQ(scene.getNodeById(second_id)->model.get(), second_model);
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), before_undo_count);
    ASSERT_EQ(errors.notifications.size(), 1u);
    EXPECT_EQ(errors.notifications.front().surface, lfs::ErrorSurface::Toast);
    EXPECT_EQ(errors.notifications.front().error.code(), lfs::ErrorCode::ResourceExhausted);
    EXPECT_EQ(errors.notifications.front().error.domain(), lfs::ErrorDomain::CUDA);
}

TEST_F(SceneGraphIdentityTest, MergeKeepsCameraAndPointCloudSubtrees) {
    using lfs::core::NodeType;
    for (const bool use_manager : {false, true}) {
        SCOPED_TRACE(use_manager);
        auto& scene = scene_manager_->getScene();
        scene.clear();
        lfs::vis::op::undoHistory().clear();
        const auto parent = scene.addGroup("parent");
        const auto group = scene.addGroup("group", parent);
        const auto nested = scene.addGroup("nested", group);
        const auto splat = scene.addSplat("splat", make_test_splat({0.f, 0.f, 0.f}), nested);
        scene.addCropBox("splat_crop", splat);
        scene.addEllipsoid("splat_ellipsoid", splat);
        const auto cameras = scene.addCameraGroup("cameras", nested, 1);
        auto camera = std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            100.f, 110.f, 32.f, 24.f, Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
            "image.png", std::filesystem::path{}, std::filesystem::path{}, 64, 48, 7);
        const auto camera_id = scene.addCamera("camera", cameras, camera);
        const auto points = scene.addPointCloud("points", std::make_shared<lfs::core::PointCloud>(Tensor::ones({2, 3}, Device::CPU), Tensor::ones({2, 3}, Device::CPU)), nested);
        const auto point_crop = scene.addCropBox("point_crop", points);
        // A splat below a retained container must still be incorporated and consumed.
        scene.addSplat("other", make_test_splat({1.f, 0.f, 0.f}), cameras);
        glm::mat4 parent_transform{1.f};
        parent_transform[0][0] = 0.f;
        scene.setNodeTransform(parent, parent_transform);
        glm::mat4 transform{1.f};
        transform[3] = glm::vec4{2.f, 3.f, 4.f, 1.f};
        scene.setNodeTransform(group, transform);
        scene.setNodeTransform(nested, transform);
        const auto world = scene.getWorldTransform(camera_id);
        ASSERT_EQ(scene.getActiveCameras().size(), 1u);
        scene.getNodeById(group)->visible = false;
        const auto merged = use_manager ? scene_manager_->mergeGroupNode(group) : scene.mergeGroup(group);
        ASSERT_EQ(merged, "group");
        const auto check = [&] {
            ASSERT_NE(scene.getNodeById(cameras), nullptr);
            ASSERT_NE(scene.getNodeById(camera_id), nullptr);
            ASSERT_NE(scene.getNodeById(points), nullptr);
            ASSERT_NE(scene.getNodeById(point_crop), nullptr);
            EXPECT_EQ(scene.getNodeById(cameras)->parent_id, parent);
            EXPECT_EQ(scene.getNodeById(camera_id)->parent_id, cameras);
            EXPECT_EQ(scene.getNodeById(points)->parent_id, parent);
            EXPECT_EQ(scene.getNodeById(point_crop)->parent_id, points);
            EXPECT_EQ(scene.getWorldTransform(camera_id), world);
            EXPECT_FALSE(scene.getNodeById(cameras)->visible);
            EXPECT_FALSE(scene.getNodeById(points)->visible);
            const auto active_cameras = scene.getActiveCameras();
            ASSERT_EQ(active_cameras.size(), 1u);
            EXPECT_EQ(active_cameras.front()->uid(), camera->uid());
            EXPECT_EQ(scene.getNode("splat_crop"), nullptr);
            EXPECT_EQ(scene.getNode("splat_ellipsoid"), nullptr);
            EXPECT_EQ(scene.getNode("other"), nullptr);
            EXPECT_EQ(scene.getNode("group")->model->size(), 2u);
        };
        check();
        if (use_manager) {
            ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
            ASSERT_NE(scene.getNode("splat_crop"), nullptr);
            EXPECT_EQ(scene.getNodeById(cameras)->parent_id, scene.getNodeIdByName("nested"));
            ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
            check();
        }
    }
}

TEST_F(SceneGraphIdentityTest, MergeTrainingGroupKeepsRenderedModelThroughUndoRedo) {
    auto& scene = scene_manager_->getScene();
    const auto group = scene.addGroup("group");
    const auto first = scene.addSplat("first", make_test_splat({0.f, 0.f, 0.f}), group);
    scene.addSplat("second", make_test_splat({1.f, 0.f, 0.f, 2.f, 0.f, 0.f}), group);
    scene.setTrainingModelNode(first);
    const auto original_uuid = scene.getTrainingModelNodeUuid();
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::Dataset);
    ASSERT_NE(scene_manager_->getModelForRendering(), nullptr);

    ASSERT_EQ(scene_manager_->mergeGroupNode(group), "group");
    const auto check_rendered = [&] {
        EXPECT_TRUE(scene.getTrainingModelNodeUuid().is_nil());
        EXPECT_EQ(scene_manager_->getContentType(), lfs::vis::SceneManager::ContentType::SplatFiles);
        const auto* model = scene_manager_->getModelForRendering();
        EXPECT_NE(model, nullptr);
        if (model)
            EXPECT_EQ(model->size(), 3u);
        const auto state = scene_manager_->buildRenderState();
        EXPECT_EQ(state.combined_model, model);
        EXPECT_GT(state.visible_splat_count, 0u);
    };
    check_rendered();
    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    EXPECT_EQ(scene.getTrainingModelNodeUuid(), original_uuid);
    EXPECT_EQ(scene_manager_->getContentType(), lfs::vis::SceneManager::ContentType::Dataset);
    EXPECT_NE(scene_manager_->getModelForRendering(), nullptr);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    check_rendered();
}

TEST_F(SceneGraphIdentityTest, CoreMergeRetiresTrainingModelRole) {
    auto& scene = scene_manager_->getScene();
    const auto group = scene.addGroup("group");
    const auto first = scene.addSplat("first", make_test_splat({0.f, 0.f, 0.f}), group);
    scene.addSplat("second", make_test_splat({1.f, 0.f, 0.f}), group);
    scene.setTrainingModelNode(first);
    ASSERT_EQ(scene.mergeGroup(group), "group");
    EXPECT_TRUE(scene.getTrainingModelNodeUuid().is_nil());
    ASSERT_NE(scene.getCombinedModel(), nullptr);
    EXPECT_EQ(scene.getCombinedModel()->size(), 2u);
}

TEST_F(SceneGraphIdentityTest, MergeUnderTransformedParentPreservesWorldGeometry) {
    for (const bool use_manager : {false, true}) {
        SCOPED_TRACE(use_manager);
        auto& scene = scene_manager_->getScene();
        scene.clear();
        lfs::vis::op::undoHistory().clear();
        const auto parent = scene.addGroup("parent");
        const auto group = scene.addGroup("group", parent);
        const auto nested = scene.addGroup("nested", group);
        const auto first = scene.addSplat("first", make_test_splat({1.f, 2.f, 3.f}), group);
        const auto second = scene.addSplat("second", make_test_splat({4.f, 5.f, 6.f}), nested);
        glm::mat4 parent_transform{1.f};
        parent_transform[0] = glm::vec4{0.f, 2.f, 0.f, 0.f};
        parent_transform[1] = glm::vec4{-3.f, 0.f, 0.f, 0.f};
        parent_transform[3] = glm::vec4{10.f, 20.f, 30.f, 1.f};
        scene.setNodeTransform(parent, parent_transform);
        glm::mat4 group_transform{1.f};
        group_transform[3][0] = 2.f;
        scene.setNodeTransform(group, group_transform);
        glm::mat4 nested_transform{1.f};
        nested_transform[3][1] = 3.f;
        scene.setNodeTransform(nested, nested_transform);
        const std::vector<glm::vec4> expected{
            scene.getWorldTransform(second) * glm::vec4{4.f, 5.f, 6.f, 1.f},
            scene.getWorldTransform(first) * glm::vec4{1.f, 2.f, 3.f, 1.f}};
        const auto merge = use_manager ? scene_manager_->mergeGroupNode(group) : scene.mergeGroup(group);
        ASSERT_EQ(merge, "group");
        const auto check_geometry = [&] {
            const auto* merged = scene.getNode("group");
            ASSERT_NE(merged, nullptr);
            ASSERT_NE(merged->model, nullptr);
            EXPECT_EQ(merged->parent_id, parent);
            const auto points = merged->model->means_raw().cpu().to_vector();
            ASSERT_EQ(points.size(), 6u);
            for (size_t i = 0; i < expected.size(); ++i) {
                const auto actual = scene.getWorldTransform(merged->id) *
                                    glm::vec4{points[3 * i], points[3 * i + 1], points[3 * i + 2], 1.f};
                for (int axis = 0; axis < 3; ++axis)
                    EXPECT_NEAR(actual[axis], expected[i][axis], 1e-5f);
            }
        };
        check_geometry();
        if (use_manager) {
            ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
            ASSERT_NE(scene.getNode("first"), nullptr);
            ASSERT_NE(scene.getNode("second"), nullptr);
            EXPECT_EQ(scene.getWorldTransform(scene.getNodeIdByName("first")) * glm::vec4(1.f, 2.f, 3.f, 1.f), expected[1]);
            ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
            check_geometry();
        }
    }
}

// Catches nested merge retaining the outer group's node-owned name across its destruction.
TEST_F(SceneGraphIdentityTest, MergeNestedGroupsKeepsOuterName) {
    auto& scene = scene_manager_->getScene();
    const auto outer_id = scene.addGroup("outer");
    const auto inner_id = scene.addGroup("inner", outer_id);
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), inner_id);
    const auto child_b_id = scene.addSplat(
        "child_b",
        make_test_splat({
            1.0f,
            0.0f,
            0.0f,
            2.0f,
            0.0f,
            0.0f,
        }),
        inner_id);
    ASSERT_NE(outer_id, lfs::core::NULL_NODE);
    ASSERT_NE(inner_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const std::string merged_name = scene_manager_->mergeGroupNode(outer_id);

    EXPECT_EQ(merged_name, "outer");
    const auto* merged = scene.getNode("outer");
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(merged->type, lfs::core::NodeType::SPLAT);
    EXPECT_EQ(merged->gaussian_count.load(std::memory_order_acquire), 3u);
    EXPECT_EQ(scene.getTotalGaussianCount(), 3u);
    EXPECT_EQ(scene.getNode("inner"), nullptr);
    EXPECT_EQ(scene.getNodeById(inner_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_a_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_b_id), nullptr);
    EXPECT_EQ(scene.getNodeCount(), 1u);
}

// Catches public NodeId entry points asserting on NULL_NODE instead of no-opping.
TEST_F(SceneGraphIdentityTest, NullNodeIdOperationsAreNoOps) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat("child_b", make_test_splat({1.0f, 0.0f, 0.0f}), group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    const size_t node_count = scene.getNodeCount();

    EXPECT_TRUE(scene_manager_->mergeGroupNode(lfs::core::NULL_NODE).empty());
    EXPECT_TRUE(scene_manager_->duplicateNodeTree(lfs::core::NULL_NODE).empty());
    EXPECT_FALSE(scene_manager_->renameNode(lfs::core::NULL_NODE, "x"));
    scene_manager_->removeNode(lfs::core::NULL_NODE, false);

    EXPECT_EQ(scene.getNodeCount(), node_count);
    const auto* group = scene.getNodeById(group_id);
    const auto* child_a = scene.getNodeById(child_a_id);
    const auto* child_b = scene.getNodeById(child_b_id);
    ASSERT_NE(group, nullptr);
    ASSERT_NE(child_a, nullptr);
    ASSERT_NE(child_b, nullptr);
    EXPECT_EQ(group->children, (std::vector<lfs::core::NodeId>{child_a_id, child_b_id}));
    EXPECT_EQ(child_a->parent_id, group_id);
    EXPECT_EQ(child_b->parent_id, group_id);
    EXPECT_EQ(scene.getNode("x"), nullptr);
}

// Catches public NodeId entry points asserting on or dereferencing a stale ID instead of no-opping.
TEST_F(SceneGraphIdentityTest, StaleNodeIdOperationsAreNoOps) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto stale_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat("child_b", make_test_splat({1.0f, 0.0f, 0.0f}), group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(stale_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager_->removeNode(stale_id, false);
    ASSERT_EQ(scene.getNodeById(stale_id), nullptr);
    const size_t node_count = scene.getNodeCount();

    EXPECT_TRUE(scene_manager_->mergeGroupNode(stale_id).empty());
    EXPECT_TRUE(scene_manager_->duplicateNodeTree(stale_id).empty());
    scene_manager_->removeNode(stale_id, false);

    EXPECT_EQ(scene.getNodeCount(), node_count);
    EXPECT_EQ(scene.getNodeById(stale_id), nullptr);
    const auto* group = scene.getNodeById(group_id);
    const auto* child_b = scene.getNodeById(child_b_id);
    ASSERT_NE(group, nullptr);
    ASSERT_NE(child_b, nullptr);
    EXPECT_EQ(group->children, (std::vector<lfs::core::NodeId>{child_b_id}));
    EXPECT_EQ(child_b->parent_id, group_id);
}

// Catches Scene::clear resetting the allocator so stale IDs alias newly created nodes.
TEST_F(SceneGraphIdentityTest, NodeIdsAreNotRecycledAcrossSceneClear) {
    auto& scene = scene_manager_->getScene();
    const std::vector<lfs::core::NodeId> old_ids{
        scene.addGroup("old_a"),
        scene.addGroup("old_b"),
    };
    ASSERT_NE(old_ids[0], lfs::core::NULL_NODE);
    ASSERT_NE(old_ids[1], lfs::core::NULL_NODE);

    scene.clear();

    const std::vector<lfs::core::NodeId> new_ids{
        scene.addGroup("new_a"),
        scene.addGroup("new_b"),
    };
    ASSERT_NE(new_ids[0], lfs::core::NULL_NODE);
    ASSERT_NE(new_ids[1], lfs::core::NULL_NODE);
    for (const auto new_id : new_ids) {
        EXPECT_EQ(std::find(old_ids.begin(), old_ids.end(), new_id), old_ids.end());
    }
}

// Catches a destroyed SceneManager leaving handlers that capture it; the next event called into freed memory.
TEST_F(SceneGraphIdentityTest, DestroyedSceneManagerUnregistersItsEventHandlers) {
    using namespace lfs::core::events;
    const auto node_selected = lfs::event::subscriber_count<ui::NodeSelected>();
    const auto add_group = lfs::event::subscriber_count<cmd::AddGroup>();
    const auto selection_changed = lfs::event::subscriber_count<state::SelectionChanged>();
    {
        lfs::vis::SceneManager destroyed;
        EXPECT_EQ(lfs::event::subscriber_count<ui::NodeSelected>(), node_selected + 1);
    }
    ASSERT_EQ(lfs::event::subscriber_count<ui::NodeSelected>(), node_selected);
    ASSERT_EQ(lfs::event::subscriber_count<cmd::AddGroup>(), add_group);
    ASSERT_EQ(lfs::event::subscriber_count<state::SelectionChanged>(), selection_changed);

    cmd::AddGroup{.name = "after_destroy", .parent_name = ""}.emit();
    auto& scene = scene_manager_->getScene();
    EXPECT_EQ(scene.getNodeCount(), 1u);
    const auto group = scene.getNodeIdByName("after_destroy");
    ASSERT_NE(group, lfs::core::NULL_NODE);
    scene_manager_->selectNode(group);
    EXPECT_EQ(scene_manager_->getSelectedNodeName(), "after_destroy");
}

// Catches source-path selection following lexicographic node names instead of node creation order.
TEST_F(SceneGraphIdentityTest, SceneInfoSourcePathIsMostRecentlyAddedNode) {
    auto& scene = scene_manager_->getScene();
    const auto older_id = scene.addSplat("z_older", make_test_splat({0.0f, 0.0f, 0.0f}));
    const auto newer_id = scene.addSplat("a_newer", make_test_splat({1.0f, 0.0f, 0.0f}));
    ASSERT_NE(older_id, lfs::core::NULL_NODE);
    ASSERT_NE(newer_id, lfs::core::NULL_NODE);
    const std::filesystem::path older_path{"/tmp/older.ply"};
    const std::filesystem::path newer_path{"/tmp/newer.sog"};
    scene_manager_->setPlyPath(older_id, older_path);
    scene_manager_->setPlyPath(newer_id, newer_path);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    const auto info = scene_manager_->getSceneInfo();

    EXPECT_EQ(info.source_path, newer_path);
    EXPECT_EQ(info.source_type, "SOG");
}

// Catches group merge leaving source paths keyed by IDs from the destroyed subtree.
TEST_F(SceneGraphIdentityTest, MergeClearsDescendantPlyPaths) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat("child_b", make_test_splat({1.0f, 0.0f, 0.0f}), group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    scene_manager_->setPlyPath(child_a_id, std::filesystem::path{"/tmp/child_a.ply"});
    scene_manager_->setPlyPath(child_b_id, std::filesystem::path{"/tmp/child_b.ply"});
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    ASSERT_EQ(scene_manager_->mergeGroupNode(group_id), "group");

    EXPECT_FALSE(scene_manager_->getPlyPath(child_a_id).has_value());
    EXPECT_FALSE(scene_manager_->getPlyPath(child_b_id).has_value());
    EXPECT_TRUE(scene_manager_->getSceneInfo().source_path.empty());
}

// Catches keep-children removal erasing source paths owned by the promoted child nodes.
TEST_F(SceneGraphIdentityTest, KeepChildrenRemovalPreservesChildPlyPaths) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat("child_b", make_test_splat({1.0f, 0.0f, 0.0f}), group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);
    const std::filesystem::path child_a_path{"/tmp/child_a.ply"};
    const std::filesystem::path child_b_path{"/tmp/child_b.ply"};
    scene_manager_->setPlyPath(child_a_id, child_a_path);
    scene_manager_->setPlyPath(child_b_id, child_b_path);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager_->removeNode(group_id, true);

    EXPECT_EQ(scene.getNodeById(group_id), nullptr);
    ASSERT_NE(scene.getNodeById(child_a_id), nullptr);
    ASSERT_NE(scene.getNodeById(child_b_id), nullptr);
    EXPECT_EQ(scene_manager_->getPlyPath(child_a_id), child_a_path);
    EXPECT_EQ(scene_manager_->getPlyPath(child_b_id), child_b_path);
}

// Catches the by-name merge overload retaining a node-owned label across subtree destruction.
TEST_F(SceneGraphIdentityTest, SceneMergeGroupByNameMergesSubtree) {
    auto& scene = scene_manager_->getScene();
    const auto group_id = scene.addGroup("group");
    const auto child_a_id = scene.addSplat("child_a", make_test_splat({0.0f, 0.0f, 0.0f}), group_id);
    const auto child_b_id = scene.addSplat(
        "child_b",
        make_test_splat({
            1.0f,
            0.0f,
            0.0f,
            2.0f,
            0.0f,
            0.0f,
        }),
        group_id);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_a_id, lfs::core::NULL_NODE);
    ASSERT_NE(child_b_id, lfs::core::NULL_NODE);

    const std::string merged_name = scene.mergeGroup(std::string{"group"});

    EXPECT_EQ(merged_name, "group");
    const auto* merged = scene.getNode("group");
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(merged->type, lfs::core::NodeType::SPLAT);
    EXPECT_EQ(merged->gaussian_count.load(std::memory_order_acquire), 3u);
    EXPECT_EQ(scene.getTotalGaussianCount(), 3u);
    EXPECT_EQ(scene.getNodeById(group_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_a_id), nullptr);
    EXPECT_EQ(scene.getNodeById(child_b_id), nullptr);
    EXPECT_EQ(scene.getNodeCount(), 1u);
}

// Catches path metadata being stranded under a node's old mutable label after rename.
TEST_F(SceneGraphIdentityTest, PlyPathSurvivesRename) {
    auto& scene = scene_manager_->getScene();
    const auto node_id = scene.addSplat("node", make_test_splat({0.0f, 0.0f, 0.0f}));
    ASSERT_NE(node_id, lfs::core::NULL_NODE);
    const std::filesystem::path source_path{"/tmp/a.ply"};
    scene_manager_->setPlyPath("node", source_path);

    ASSERT_TRUE(scene_manager_->renameNode(node_id, "renamed"));

    const auto renamed_path = scene_manager_->getPlyPath("renamed");
    ASSERT_TRUE(renamed_path.has_value());
    EXPECT_EQ(*renamed_path, source_path);
}

// Catches movePlyPath erasing another node's path when the renamed source has no path.
TEST_F(SceneGraphIdentityTest, RenameOntoForeignNameDoesNotDropItsPath) {
    auto& scene = scene_manager_->getScene();
    const auto source_id = scene.addSplat("source", make_test_splat({0.0f, 0.0f, 0.0f}));
    const auto owner_id = scene.addSplat("foreign", make_test_splat({1.0f, 0.0f, 0.0f}));
    ASSERT_NE(source_id, lfs::core::NULL_NODE);
    ASSERT_NE(owner_id, lfs::core::NULL_NODE);
    const std::filesystem::path foreign_path{"/tmp/foreign.ply"};
    scene_manager_->setPlyPath("foreign", foreign_path);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    ASSERT_TRUE(scene.renameNode(owner_id, "owner"));
    ASSERT_EQ(scene_manager_->getSceneInfo().source_path, foreign_path);
    ASSERT_TRUE(scene_manager_->renameNode(source_id, "foreign"));

    EXPECT_EQ(scene_manager_->getSceneInfo().source_path, foreign_path);
    const auto owner_path = scene_manager_->getPlyPath("owner");
    ASSERT_TRUE(owner_path.has_value());
    EXPECT_EQ(*owner_path, foreign_path);
}

// Catches removal leaving path metadata reachable through the deleted node's stale ID.
TEST_F(SceneGraphIdentityTest, PlyPathClearedWhenNodeRemoved) {
    auto& scene = scene_manager_->getScene();
    const auto anchor_id = scene.addGroup("anchor");
    const auto removed_id = scene.addSplat("node", make_test_splat({0.0f, 0.0f, 0.0f}));
    ASSERT_NE(anchor_id, lfs::core::NULL_NODE);
    ASSERT_NE(removed_id, lfs::core::NULL_NODE);
    scene_manager_->setPlyPath("node", std::filesystem::path{"/tmp/a.ply"});
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager_->removeNode(removed_id, false);

    ASSERT_EQ(scene.getNodeById(removed_id), nullptr);
    EXPECT_FALSE(scene_manager_->getPlyPath(removed_id).has_value());
    const auto replacement_id = scene.addSplat("node", make_test_splat({1.0f, 0.0f, 0.0f}));
    ASSERT_NE(replacement_id, lfs::core::NULL_NODE);
    EXPECT_NE(replacement_id, removed_id);
    EXPECT_FALSE(scene_manager_->getPlyPath("node").has_value());
}

// Catches topology undo restoring a path to a fresh node ID while retaining the destroyed ID's entry.
TEST_F(SceneGraphIdentityTest, PlyPathRestoredToFreshIdByTopologyUndo) {
    auto& scene = scene_manager_->getScene();
    const auto anchor_id = scene.addGroup("anchor");
    const auto removed_id = scene.addSplat("node", make_test_splat({0.0f, 0.0f, 0.0f}));
    ASSERT_NE(anchor_id, lfs::core::NULL_NODE);
    ASSERT_NE(removed_id, lfs::core::NULL_NODE);
    const std::filesystem::path source_path{"/tmp/a.ply"};
    scene_manager_->setPlyPath(removed_id, source_path);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);

    scene_manager_->removeNode(removed_id, false);
    ASSERT_EQ(scene.getNodeById(removed_id), nullptr);

    const auto undo_result = lfs::vis::op::undoHistory().undo();

    ASSERT_TRUE(undo_result.success);
    const auto* restored = scene.getNode("node");
    ASSERT_NE(restored, nullptr);
    EXPECT_NE(restored->id, removed_id);
    EXPECT_FALSE(scene_manager_->getPlyPath(removed_id).has_value());
    const auto restored_path = scene_manager_->getPlyPath(restored->id);
    ASSERT_TRUE(restored_path.has_value());
    EXPECT_EQ(*restored_path, source_path);
}

TEST(SceneCameraAssetPathTest, RebaseRewritesUnderOldRootAndRefreshesNodeMirrors) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device unavailable";
    }

    const auto old_root = std::filesystem::temp_directory_path() / "lfs-rebase-old";
    const auto new_root = std::filesystem::temp_directory_path() / "lfs-rebase-new";
    const auto outside = std::filesystem::temp_directory_path() / "lfs-rebase-elsewhere" / "photo.jpg";

    auto make_camera = [](const std::string& name,
                          const std::filesystem::path& image,
                          const std::filesystem::path& mask,
                          const std::filesystem::path& depth,
                          const std::filesystem::path& normal,
                          const int uid) {
        return std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f,
            Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE,
            name, image, mask, 64, 64, uid, 0, depth, normal);
    };

    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 2);
    scene.addCamera(
        "inside.png", group,
        make_camera("inside.png",
                    old_root / "images" / "inside.png",
                    old_root / "masks" / "inside.png",
                    old_root / "depth" / "inside.exr",
                    old_root / "normals" / "inside.png",
                    1));
    scene.addCamera(
        "outside.png", group,
        make_camera("outside.png", outside, {}, {}, {}, 2));

    EXPECT_EQ(scene.rebaseCameraAssetPaths(old_root / "", new_root), 2u);

    const auto cameras = scene.getAllCameras();
    ASSERT_EQ(cameras.size(), 2u);

    std::shared_ptr<lfs::core::Camera> inside;
    std::shared_ptr<lfs::core::Camera> outside_cam;
    for (const auto& cam : cameras) {
        if (cam->image_name() == "inside.png") {
            inside = cam;
        } else if (cam->image_name() == "outside.png") {
            outside_cam = cam;
        }
    }
    ASSERT_NE(inside, nullptr);
    ASSERT_NE(outside_cam, nullptr);

    EXPECT_EQ(inside->image_path(), new_root / "images" / "inside.png");
    EXPECT_EQ(inside->mask_path(), new_root / "masks" / "inside.png");
    EXPECT_EQ(inside->depth_path(), new_root / "depth" / "inside.exr");
    EXPECT_EQ(inside->normal_path(), new_root / "normals" / "inside.png");
    EXPECT_EQ(outside_cam->image_path(), outside);
    EXPECT_TRUE(outside_cam->mask_path().empty());

    const auto* inside_node = scene.getNode("inside.png");
    ASSERT_NE(inside_node, nullptr);
    EXPECT_EQ(inside_node->image_path, lfs::core::path_to_utf8(new_root / "images" / "inside.png"));
    EXPECT_EQ(inside_node->mask_path, lfs::core::path_to_utf8(new_root / "masks" / "inside.png"));
    EXPECT_EQ(inside_node->depth_path, lfs::core::path_to_utf8(new_root / "depth" / "inside.exr"));

    const auto* outside_node = scene.getNode("outside.png");
    ASSERT_NE(outside_node, nullptr);
    EXPECT_EQ(outside_node->image_path, lfs::core::path_to_utf8(outside));
    EXPECT_TRUE(outside_node->mask_path.empty());
}

TEST(SceneCameraAssetPathTest, RebaseSourceFormatsAndImageFolderOverrides) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
        GTEST_SKIP() << "CUDA device unavailable";

    struct Source {
        const char* root;
        const char* images;
        const char* separator;
        const char* expected_images;
    };
    const Source sources[] = {
        {R"(D:\datasets\zandspêeltuin)", R"(images\original)", "\\", "images/original"},
        {"D:/datasets/zandspêeltuin/", "images/original", "/", "images/original"},
        {R"(\\server\share\dataset)", R"(images\original)", "\\", "images/original"},
        {"/datasets/zandspêeltuin", "images/original", "/", "images/original"},
#ifndef _WIN32
        {R"(/datasets/literal\name)", R"(images/literal\folder)", "/", R"(images/literal\folder)"},
#endif
    };
    const auto destination = std::filesystem::temp_directory_path() / "lfs-rebased";
    for (const auto& source : sources) {
        SCOPED_TRACE(source.root);
        const auto root = lfs::core::utf8_to_path(source.root);
        auto path = [&](const std::string& suffix) {
            return lfs::core::utf8_to_path(std::string(source.root) + source.separator + suffix);
        };
        auto camera = std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f, Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE, "frame.png",
            path(std::string(source.images) + source.separator + "rigA" + source.separator + "frame.png"),
            path("masks/rigA/frame.png"), 64, 64, 1, 0,
            path("depth/rigA/frame.exr"), path("normals/rigA/frame.png"));
        lfs::core::Scene scene;
        const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 2);
        scene.addCamera("frame.png", group, camera);
        auto other_camera = std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f, Tensor(), Tensor(),
            lfs::core::CameraModelType::PINHOLE, "frame.png",
            path(std::string(source.images) + source.separator + "rigB" + source.separator + "frame.png"),
            std::filesystem::path(), 64, 64, 2, 0);
        scene.addCamera("other-frame.png", group, other_camera);
        scene.rebaseCameraAssetPaths(root, destination);
        const auto original_images = destination / source.expected_images;
        EXPECT_EQ(camera->image_path(), destination / source.expected_images / "rigA/frame.png");
        EXPECT_EQ(camera->mask_path(), destination / "masks/rigA/frame.png");
        EXPECT_EQ(camera->depth_path(), destination / "depth/rigA/frame.exr");
        EXPECT_EQ(camera->normal_path(), destination / "normals/rigA/frame.png");

        scene.rebaseCameraAssetPaths(original_images, destination / "photos");
        EXPECT_EQ(camera->image_path(), destination / "photos/rigA/frame.png");
        EXPECT_EQ(other_camera->image_path(), destination / "photos/rigB/frame.png");
        EXPECT_EQ(camera->mask_path(), destination / "masks/rigA/frame.png");
        EXPECT_EQ(lfs::core::utf8_to_path(scene.getNode("frame.png")->image_path),
                  destination / "photos/rigA/frame.png");

        // A sibling prefix and an escaping path must not be captured by root rebasing.
        auto sibling = std::string(source.root);
        while (sibling.ends_with('/'))
            sibling.pop_back();
        const auto outside = lfs::core::utf8_to_path(sibling + "-other/frame.png");
        camera->set_depth_path(outside);
        camera->set_normal_path(path("../elsewhere/frame.png"));
        const auto normal = camera->normal_path();
        const auto embedded_mask = lfs::core::generate_uuid_v4();
        const auto mask = path("masks/embedded.png");
        camera->set_mask_path(mask, embedded_mask);
        scene.rebaseCameraAssetPaths(root, destination);
        EXPECT_EQ(camera->depth_path(), outside);
        EXPECT_EQ(camera->normal_path(), normal);
        EXPECT_EQ(camera->mask_path(), mask);
        EXPECT_EQ(camera->mask_asset_uuid(), embedded_mask);
        if (std::string_view(source.root).starts_with("\\\\")) {
            const std::filesystem::path external("/server/share/dataset/external.png");
            camera->set_normal_path(external);
            scene.rebaseCameraAssetPaths(root, destination);
            EXPECT_EQ(camera->normal_path(), external);
        }
    }
}

// Fails when the camera caches are rebuilt without a lock: the training thread and the UI thread both rebuild them
// after every render invalidation (adding a crop box before starting training is enough) and free the cache buffer
// twice, which aborts with heap corruption.
TEST(SceneCameraCache, ConcurrentReadersSurviveRenderInvalidation) {
    const auto loaded = lfs::io::read_colmap_cameras_only(
        std::filesystem::path(PROJECT_ROOT_PATH) / "data" / "bicycle" / "sparse" / "0");
    ASSERT_TRUE(loaded.has_value());
    const auto& cameras = std::get<0>(*loaded);
    ASSERT_FALSE(cameras.empty());

    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), cameras.size());
    for (const auto& camera : cameras)
        ASSERT_NE(scene.addCamera(camera->image_name(), group, camera), lfs::core::NULL_NODE);
    const size_t all = scene.getAllCameras().size();
    const size_t visible = scene.getVisibleCameras().size();
    ASSERT_EQ(all, cameras.size());

    std::atomic<bool> stop = false;
    std::atomic<int> mismatches = 0;
    std::thread invalidator([&] {
        while (!stop.load(std::memory_order_relaxed))
            scene.invalidateTransformCache();
    });
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t)
        readers.emplace_back([&] {
            for (int i = 0; i < 4000; ++i) {
                if (scene.getAllCameras().size() != all)
                    mismatches.fetch_add(1);
                if (scene.getVisibleCameras().size() != visible)
                    mismatches.fetch_add(1);
            }
        });
    for (auto& reader : readers)
        reader.join();
    stop = true;
    invalidator.join();
    EXPECT_EQ(mismatches.load(), 0);
}

TEST(SceneCameraCache, ClearReleasesTheCachedCameras) {
    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Training", scene.addGroup("Cameras"), 1);
    std::weak_ptr<lfs::core::Camera> watched;
    {
        auto camera = std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            100.f, 110.f, 32.f, 24.f, Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
            "image.png", std::filesystem::path{}, std::filesystem::path{}, 64, 48, 7);
        watched = camera;
        ASSERT_NE(scene.addCamera("camera", group, camera), lfs::core::NULL_NODE);
    }
    ASSERT_EQ(scene.getAllCameras().size(), 1u);
    ASSERT_EQ(scene.getVisibleCameras().size(), 1u);
    scene.clear();
    EXPECT_TRUE(watched.expired()) << "the scene's camera lists keep a cleared camera alive";
    EXPECT_TRUE(scene.getAllCameras().empty());
    EXPECT_TRUE(scene.getVisibleCameras().empty());
}

TEST(SceneCameraUidIndex, StaysConsistentAcrossAllMutationPaths) {
    auto make_camera = [](const int uid, const std::string& name) {
        return std::make_shared<lfs::core::Camera>(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            100.f, 100.f, 32.f, 24.f, Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
            name, std::filesystem::path{}, std::filesystem::path{}, 64, 48, uid);
    };

    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Cameras", scene.addGroup("Dataset"), 4);

    // 1. Basic add, const/non-const lookup, transform, and training flag.
    const auto cam10 = make_camera(10, "cam10.png");
    const auto id10 = scene.addCamera("cam10", group, cam10, true);
    ASSERT_NE(id10, lfs::core::NULL_NODE);
    glm::mat4 tx10(1.0f);
    tx10[3] = glm::vec4(3.0f, 4.0f, 5.0f, 1.0f);
    scene.setNodeTransform(id10, tx10);
    EXPECT_EQ(scene.getCameraByUid(10), cam10);
    const lfs::core::Scene& const_scene = scene;
    EXPECT_EQ(const_scene.getCameraByUid(10), cam10);
    const auto found_tx10 = const_scene.getCameraSceneTransformByUid(10);
    ASSERT_TRUE(found_tx10.has_value());
    EXPECT_EQ(*found_tx10, tx10);
    EXPECT_TRUE(const_scene.isCameraTrainingEnabled(10));
    scene.setCameraTrainingEnabled(id10, false);
    EXPECT_FALSE(const_scene.isCameraTrainingEnabled(10));

    // 2. Duplicate UIDs preserve first-inserted precedence and fall back on removal.
    const auto cam42_a = make_camera(42, "cam42_a.png");
    const auto cam42_b = make_camera(42, "cam42_b.png");
    const auto id42_a = scene.addCamera("cam42_a", group, cam42_a, true);
    const auto id42_b = scene.addCamera("cam42_b", group, cam42_b, false);
    EXPECT_EQ(scene.getCameraByUid(42), cam42_a);
    EXPECT_TRUE(const_scene.isCameraTrainingEnabled(42));
    scene.removeNodeById(id42_a);
    EXPECT_EQ(scene.getCameraByUid(42), cam42_b);
    EXPECT_FALSE(const_scene.isCameraTrainingEnabled(42));
    scene.removeNodeById(id42_b);
    EXPECT_EQ(scene.getCameraByUid(42), nullptr);
    EXPECT_FALSE(const_scene.getCameraSceneTransformByUid(42).has_value());

    // 3. In-place camera replacement & clearing (undo restore path) via syncCameraUidIndex.
    auto* node10 = scene.getNodeById(id10);
    ASSERT_NE(node10, nullptr);
    const auto cam11 = make_camera(11, "cam11.png");
    node10->camera = cam11;
    node10->camera_uid = 11;
    scene.syncCameraUidIndex(id10, 10);
    EXPECT_EQ(scene.getCameraByUid(10), nullptr);
    EXPECT_EQ(scene.getCameraByUid(11), cam11);
    node10->camera.reset();
    node10->camera_uid = -1;
    scene.syncCameraUidIndex(id10, 11);
    EXPECT_EQ(scene.getCameraByUid(11), nullptr);
    node10->camera = cam10;
    node10->camera_uid = 10;
    scene.syncCameraUidIndex(id10);
    EXPECT_EQ(scene.getCameraByUid(10), cam10);

    // 4. External preview camera add / replace / shrink.
    const auto preview_root = scene.addExternalPreview("Ext", "Model");
    const auto preview_uuid = scene.getNodeUuid(preview_root);
    std::vector<lfs::core::Scene::ExternalPreviewCamera> preview_cams;
    preview_cams.push_back({make_camera(500, "ext0.png"), glm::mat4(1.0f)});
    preview_cams.push_back({make_camera(501, "ext1.png"), glm::mat4(1.0f)});
    ASSERT_TRUE(scene.updateExternalPreviewCameras(preview_uuid, "ExtCams", preview_cams));
    EXPECT_NE(scene.getCameraByUid(500), nullptr);
    EXPECT_NE(scene.getCameraByUid(501), nullptr);

    std::vector<lfs::core::Scene::ExternalPreviewCamera> shrunk_cams;
    shrunk_cams.push_back({make_camera(999, "ext0_updated.png"), glm::mat4(1.0f)});
    ASSERT_TRUE(scene.updateExternalPreviewCameras(preview_uuid, "ExtCams", shrunk_cams));
    ASSERT_NE(scene.getCameraByUid(500), nullptr);
    EXPECT_EQ(scene.getCameraByUid(500)->image_name(), "ext0_updated.png");
    EXPECT_EQ(scene.getCameraByUid(501), nullptr);
    EXPECT_EQ(scene.getCameraByUid(999), nullptr);

    // 5. commitRestoreStage swaps the index cleanly.
    auto staged = lfs::core::Scene::createRestoreStage(scene);
    const auto staged_group = staged->addCameraGroup("Restored", staged->addGroup("Root"), 1);
    const auto cam77 = make_camera(77, "cam77.png");
    ASSERT_NE(staged->addCamera("cam77", staged_group, cam77, true), lfs::core::NULL_NODE);
    auto old_scene = scene.commitRestoreStage(std::move(staged));
    EXPECT_EQ(scene.getCameraByUid(10), nullptr);
    EXPECT_EQ(scene.getCameraByUid(500), nullptr);
    EXPECT_EQ(scene.getCameraByUid(77), cam77);
    EXPECT_EQ(old_scene->getCameraByUid(10), cam10);

    // 6. restoreNodeWithUuid and clear preserve consistency.
    const auto cam88 = make_camera(88, "cam88.png");
    lfs::core::Scene::RestoreNodeDesc desc;
    desc.uuid = lfs::core::generate_uuid_v4();
    desc.parent = staged_group;
    desc.type = lfs::core::NodeType::CAMERA;
    desc.name = "cam88";
    desc.camera = cam88;
    ASSERT_NE(scene.restoreNodeWithUuid(std::move(desc)), lfs::core::NULL_NODE);
    EXPECT_EQ(scene.getCameraByUid(88), cam88);

    scene.clear();
    EXPECT_EQ(scene.getCameraByUid(77), nullptr);
    EXPECT_EQ(scene.getCameraByUid(88), nullptr);
    EXPECT_FALSE(scene.getCameraSceneTransformByUid(77).has_value());
}

TEST(SceneCameraUidIndex, ScalesLinearlyForLargeCameraCounts) {
    constexpr int kCameraCount = 25000;
    lfs::core::Scene scene;
    const auto group = scene.addCameraGroup("Large", scene.addGroup("Dataset"), kCameraCount);
    const auto identity_r = Tensor::eye(3, Device::CPU);
    const auto zero_t = Tensor::zeros({3}, Device::CPU);

    const auto start = std::chrono::steady_clock::now();
    {
        lfs::core::Scene::Transaction tx(scene, true);
        int next_uid = 0;
        for (int i = 0; i < kCameraCount; ++i) {
            while (scene.getCameraByUid(next_uid))
                ++next_uid;
            const int uid = next_uid++;
            auto cam = std::make_shared<lfs::core::Camera>(
                identity_r, zero_t,
                500.f, 500.f, 320.f, 240.f, Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
                "cam_" + std::to_string(i) + ".jpg", std::filesystem::path{}, std::filesystem::path{},
                640, 480, uid);
            ASSERT_NE(scene.addCamera("cam_" + std::to_string(i), group, std::move(cam), (i % 2) == 0),
                      lfs::core::NULL_NODE);
        }
    }
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();

    EXPECT_LT(elapsed_ms, 5000) << "Inserting and probing 25k cameras took " << elapsed_ms << " ms";
    ASSERT_NE(scene.getCameraByUid(0), nullptr);
    ASSERT_NE(scene.getCameraByUid(kCameraCount / 2), nullptr);
    ASSERT_NE(scene.getCameraByUid(kCameraCount - 1), nullptr);
    EXPECT_EQ(scene.getCameraByUid(kCameraCount), nullptr);
    EXPECT_TRUE(scene.getCameraSceneTransformByUid(kCameraCount - 1).has_value());
    EXPECT_TRUE(scene.isCameraTrainingEnabled(0));
    EXPECT_FALSE(scene.isCameraTrainingEnabled(1));
}
