/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/include/app/mcp_app_utils.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/mesh_data.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "gui/scene_graph_context_actions.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen_service.hpp"
#include "training/trainer.hpp"
#include "visualizer/core/training_manager.hpp"
#include "visualizer/gui_capabilities.hpp"

#include "core/temporal_motion.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::NodeId;
    using lfs::core::NodeType;
    using lfs::core::Tensor;

    std::unique_ptr<lfs::core::SplatData> make_splat(
        const size_t count,
        const float offset,
        const Device device) {
        std::vector<float> means;
        means.reserve(count * 3);
        for (size_t i = 0; i < count; ++i) {
            means.push_back(offset + static_cast<float>(i));
            means.push_back(static_cast<float>(i % 3));
            means.push_back(-static_cast<float>(i));
        }

        std::vector<float> rotation(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i)
            rotation[i * 4] = 1.0f;

        return std::make_unique<lfs::core::SplatData>(
            1,
            Tensor::from_vector(means, {count, size_t{3}}, device),
            Tensor::zeros({count, size_t{1}, size_t{3}}, device, DataType::Float32),
            Tensor::zeros({count, size_t{3}, size_t{3}}, device, DataType::Float32),
            Tensor::zeros({count, size_t{3}}, device, DataType::Float32),
            Tensor::from_vector(rotation, {count, size_t{4}}, device),
            Tensor::zeros({count, size_t{1}}, device, DataType::Float32),
            1.0f);
    }

    std::unique_ptr<lfs::core::SplatData> make_cpu_splat(const size_t count, const float offset) {
        return make_splat(count, offset, Device::CPU);
    }

    std::unique_ptr<lfs::core::SplatData> make_cuda_splat(const size_t count, const float offset) {
        return make_splat(count, offset, Device::GPU);
    }

    uint64_t hash_tensor(const Tensor& tensor) {
        if (!tensor.is_valid())
            return 0;
        const auto values = tensor.cpu().contiguous().to_vector();
        uint64_t hash = 1469598103934665603ull;
        for (const float value : values) {
            uint32_t bits = 0;
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            hash ^= bits;
            hash *= 1099511628211ull;
        }
        return hash;
    }

    std::string scene_state(const lfs::vis::SceneManager& manager, const bool include_ids = true) {
        const auto& scene = manager.getScene();
        std::ostringstream out;
        out << std::setprecision(9);
        std::vector<const lfs::core::SceneNode*> ordered_nodes;
        const auto append_subtree = [&](const auto& self, const NodeId id) -> void {
            const auto* node = scene.getNodeById(id);
            if (!node)
                return;
            ordered_nodes.push_back(node);
            for (const NodeId child : node->children)
                self(self, child);
        };
        for (const NodeId root : scene.getRootNodes())
            append_subtree(append_subtree, root);

        for (const auto* node : ordered_nodes) {
            if (include_ids)
                out << node->id << ':';
            out << node->uuid.to_string() << ':' << node->name << ':'
                << static_cast<int>(node->type) << ':';
            if (include_ids) {
                out << node->parent_id;
            } else if (const auto* parent = scene.getNodeById(node->parent_id)) {
                out << parent->uuid.to_string();
            }
            out << ':'
                << static_cast<bool>(node->visible) << ':' << static_cast<bool>(node->locked) << ':'
                << node->gaussian_count.load(std::memory_order_acquire) << ':';
            for (const NodeId child : node->children) {
                if (include_ids) {
                    out << child;
                } else if (const auto* child_node = scene.getNodeById(child)) {
                    out << child_node->uuid.to_string();
                }
                out << ',';
            }
            const auto transform = scene.getNodeTransform(node->id);
            for (int col = 0; col < 4; ++col)
                for (int row = 0; row < 4; ++row)
                    out << ':' << transform[col][row];
            out << ':' << (node->model ? hash_tensor(node->model->means_raw()) : 0);
            out << ':' << (node->model && node->model->has_deleted_mask() ? hash_tensor(node->model->deleted()) : 0)
                << ';';
        }
        std::vector<NodeId> selected = manager.getSelectedNodeIds();
        std::ranges::sort(selected);
        out << "selection:";
        for (const NodeId id : selected) {
            const auto* node = scene.getNodeById(id);
            if (include_ids)
                out << id;
            else if (node)
                out << node->uuid.to_string();
            out << ',';
        }
        if (const auto mask = scene.getSelectionMask())
            out << "mask:" << hash_tensor(*mask);
        return out.str();
    }

    std::unordered_map<lfs::core::Uuid, NodeId> node_ids_by_uuid(const lfs::vis::SceneManager& manager) {
        std::unordered_map<lfs::core::Uuid, NodeId> result;
        for (const auto* node : manager.getScene().getNodes())
            result.emplace(node->uuid, node->id);
        return result;
    }

    void expect_common_node_ids(
        const lfs::vis::SceneManager& manager,
        const std::unordered_map<lfs::core::Uuid, NodeId>& expected,
        const std::unordered_map<lfs::core::Uuid, NodeId>& other,
        const int seed = -1,
        const int operation = -1,
        const int kind = -1) {
        const auto current = node_ids_by_uuid(manager);
        for (const auto& [uuid, id] : expected) {
            if (!other.contains(uuid))
                continue;
            const auto current_it = current.find(uuid);
            if (current_it == current.end())
                continue;
            EXPECT_EQ(current_it->second, id)
                << "seed=" << seed << " operation=" << operation << " kind=" << kind;
        }
    }

    void check_scene_invariants(const lfs::vis::SceneManager& manager) {
        const auto& scene = manager.getScene();
        std::unordered_set<NodeId> ids;
        std::unordered_set<lfs::core::Uuid> uuids;
        std::unordered_set<std::string> names;
        size_t visible_gaussians = 0;
        for (const auto* node : scene.getNodes()) {
            ASSERT_NE(node, nullptr);
            ASSERT_TRUE(ids.insert(node->id).second);
            ASSERT_TRUE(uuids.insert(node->uuid).second);
            ASSERT_TRUE(names.insert(node->name).second);
            if (node->parent_id == lfs::core::NULL_NODE) {
                EXPECT_FALSE(std::ranges::any_of(scene.getNodes(), [&](const auto* parent) {
                    return parent && std::ranges::count(parent->children, node->id) != 0;
                }));
            } else {
                const auto* parent = scene.getNodeById(node->parent_id);
                ASSERT_NE(parent, nullptr);
                EXPECT_EQ(std::ranges::count(parent->children, node->id), 1);
            }
            for (const NodeId child_id : node->children) {
                const auto* child = scene.getNodeById(child_id);
                ASSERT_NE(child, nullptr);
                EXPECT_EQ(child->parent_id, node->id);
                EXPECT_EQ(std::ranges::count(node->children, child_id), 1);
            }
            EXPECT_EQ(std::ranges::count(node->children, node->id), 0);
            if (node->type == NodeType::SPLAT && scene.isNodeEffectivelyVisible(node->id))
                visible_gaussians += node->gaussian_count.load(std::memory_order_acquire);
        }
        EXPECT_EQ(scene.getTotalGaussianCount(), visible_gaussians);

        for (const auto* node : scene.getNodes()) {
            std::unordered_set<NodeId> visited;
            for (NodeId current = node->id; current != lfs::core::NULL_NODE;) {
                ASSERT_TRUE(visited.insert(current).second);
                const auto* current_node = scene.getNodeById(current);
                ASSERT_NE(current_node, nullptr);
                current = current_node->parent_id;
            }
        }
        for (const NodeId id : manager.getSelectedNodeIds())
            EXPECT_NE(scene.getNodeById(id), nullptr);
    }

    class SceneGraphFuzzTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::event::EventBridge::instance().clear_all();
            lfs::vis::services().clear();
            lfs::vis::op::undoHistory().clear();
            manager_ = std::make_unique<lfs::vis::SceneManager>();
            rendering_ = std::make_unique<lfs::vis::RenderingManager>(screens_);
            lfs::vis::services().set(manager_.get());
            lfs::vis::services().set(rendering_.get());
            manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        }

        void TearDown() override {
            lfs::vis::op::undoHistory().clear();
            lfs::vis::services().clear();
            rendering_.reset();
            manager_.reset();
            lfs::event::EventBridge::instance().clear_all();
        }

        void reseed_if_empty(const size_t undo_count, const size_t redo_count) {
            // Direct reseeding changes topology outside history. Keep an empty
            // scene intact while the model can still replay undo or redo.
            if (manager_->getScene().getNodes().empty() && undo_count == 0 && redo_count == 0)
                seed_scene();
        }

        void seed_scene() {
            auto& scene = manager_->getScene();
            const NodeId left = scene.addGroup("left");
            const NodeId right = scene.addGroup("right");
            const NodeId nested = scene.addGroup("nested", left);
            scene.addSplat("a", make_cuda_splat(2, 0.0f), left);
            scene.addSplat("b", make_cuda_splat(3, 10.0f), left);
            scene.addSplat("c", make_cuda_splat(2, 20.0f), nested);
            scene.addSplat("d", make_cuda_splat(1, 30.0f), right);
        }

        std::unique_ptr<lfs::vis::SceneManager> manager_;
        lfs::vis::screen::ScreenService screens_;
        std::unique_ptr<lfs::vis::RenderingManager> rendering_;
    };

    class SceneGraphRegression : public SceneGraphFuzzTest {};

    TEST_F(SceneGraphRegression, NodeSummaryCountsFollowCutUndoRedo) {
        auto& scene = manager_->getScene();
        const auto first = scene.addSplat("first", make_cuda_splat(100000, 0.0f));
        const auto second = scene.addSplat("second", make_cuda_splat(100000, 10.0f));
        const auto untouched = scene.addSplat("untouched", make_cuda_splat(7, 20.0f));
        const auto group = scene.addGroup("empty");
        const auto check = [&](const size_t expected) {
            lfs::app::SceneNodeCounts counts(scene);
            EXPECT_EQ(counts.get(*scene.getNodeById(first)), expected);
            EXPECT_EQ(counts.get(*scene.getNodeById(second)), expected);
            EXPECT_EQ(counts.get(*scene.getNodeById(untouched)), 7u);
            EXPECT_EQ(counts.get(*scene.getNodeById(group)), 0u);
            EXPECT_EQ(scene.getNodeById(first)->model->size(), 100000u);
            EXPECT_EQ(scene.getTotalGaussianCount(), 200007u);
            EXPECT_EQ(scene.getActiveGaussianCountsByNode().at(first), expected);
        };
        check(100000);
        std::vector<bool> selected(200007, false);
        std::fill_n(selected.begin(), 39628, true);
        std::fill_n(selected.begin() + 100000, 39628, true);
        scene.setSelectionMask(std::make_shared<Tensor>(
            Tensor::from_vector(selected, {selected.size()}, Device::GPU)));
        ASSERT_TRUE(manager_->cutSelectedGaussians());
        check(60372);
        EXPECT_EQ(scene.selectedCount(), 0u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        check(100000);
        EXPECT_EQ(scene.selectedCount(), 79256u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        check(60372);
    }

    TEST_F(SceneGraphRegression, NodeSummaryCountsFollowDeleteAndPaste) {
        auto& scene = manager_->getScene();
        const auto id = scene.addSplat("source", make_cuda_splat(6, 0.0f));
        scene.setSelectionMask(std::make_shared<Tensor>(Tensor::from_vector(
            std::vector<bool>{true, true, false, false, false, false}, {6}, Device::GPU)));
        ASSERT_TRUE(manager_->copySelectedGaussians());
        ASSERT_TRUE(manager_->deleteSelectedGaussiansWithHistory());
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 4u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 6u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 4u);
        const auto pasted = manager_->pasteGaussians();
        ASSERT_EQ(pasted.size(), 1u);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNode(pasted.front())), 2u);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 4u);
    }

    TEST_F(SceneGraphRegression, NodeSummaryCountsFollowCropAndCompaction) {
        auto& scene = manager_->getScene();
        const auto id = scene.addSplat("source", make_cuda_splat(3, 0.0f));
        lfs::core::events::cmd::CropPLYEllipsoid{
            .world_transform = glm::mat4(1.0f),
            .radii = glm::vec3(0.5f),
            .inverse = false,
        }
            .emit();
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 1u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 3u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 1u);
        EXPECT_EQ(manager_->applyDeleted(), 2u);
        EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*scene.getNodeById(id)), 1u);
        EXPECT_EQ(scene.getNodeById(id)->model->size(), 1u);
    }

    TEST_F(SceneGraphRegression, EmptyGroupsDoNotOfferMerge) {
        auto& scene = manager_->getScene();
        const auto empty = scene.addGroup("empty");
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, empty));
        const auto nested = scene.addGroup("nested", empty);
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, empty));
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, nested));
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, lfs::core::NULL_NODE));
    }

    TEST_F(SceneGraphRegression, PopulatedGroupsKeepMergeAction) {
        auto& scene = manager_->getScene();
        const auto group = scene.addGroup("group");
        const auto nested = scene.addGroup("nested", group);
        const auto splat = scene.addSplat("source", make_cpu_splat(2, 0.0f), nested);
        EXPECT_TRUE(lfs::vis::gui::showGroupMergeAction(scene, nested));
        EXPECT_TRUE(lfs::vis::gui::showGroupMergeAction(scene, group));
        scene.setNodeVisibility(splat, false);
        EXPECT_TRUE(lfs::vis::gui::showGroupMergeAction(scene, group));
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, splat));
        scene.removeNodeById(splat);
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, group));
    }

    TEST_F(SceneGraphRegression, TemporalSplatCopyPasteMirrorAndMergeSafety) {
        auto& scene = manager_->getScene();
        auto make_temporal = [&](const float offset) {
            auto splat = make_cpu_splat(2, offset);
            splat->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 3.0};
            auto rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(2);
            (*rows)[0][0] = 0.25;
            (*rows)[1][0] = 1.75;
            splat->temporal_rows = std::move(rows);
            return splat;
        };

        const auto group = scene.addGroup("mixed_temporal");
        const auto animated = scene.addSplat("animated", make_temporal(0.0f), group);
        EXPECT_TRUE(lfs::vis::gui::showGroupMergeAction(scene, group));
        auto incompatible = make_temporal(2.0f);
        incompatible->temporal_time_range->last_seconds = 4.0;
        const auto sibling = scene.addSplat("incompatible_sibling", std::move(incompatible), group);
        ASSERT_NE(sibling, lfs::core::NULL_NODE);
        // Incompatible playback clocks are rejected before the scene is modified.
        EXPECT_FALSE(lfs::vis::gui::showGroupMergeAction(scene, group));
        EXPECT_NO_THROW({
            const auto merged = manager_->mergeGroupNode("mixed_temporal");
            EXPECT_TRUE(merged.empty());
        });

        // Undo and redo must restore geometry and motion together.
        manager_->selectNode("animated");
        const auto before_mirror = scene.getNodeById(animated)->model->means_raw().cpu().to_vector();
        auto& model = *scene.getNodeById(animated)->model;
        const auto original_rows = model.temporal_rows;
        ASSERT_TRUE(manager_->executeMirror(lfs::core::MirrorAxis::X));
        const auto reflected_rows = model.temporal_rows;
        EXPECT_NE(*reflected_rows, *original_rows);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(model.means_raw().cpu().to_vector(), before_mirror);
        EXPECT_EQ(model.temporal_rows, original_rows);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(model.temporal_rows, reflected_rows);

        // Copy & paste of an animated splat must preserve temporal motion and range.
        ASSERT_TRUE(manager_->copySelectedNodes());
        const auto pasted = manager_->pasteNodes();
        ASSERT_EQ(pasted.size(), 1u);
        const auto* pasted_node = scene.getNode(pasted.front());
        ASSERT_NE(pasted_node, nullptr);
        ASSERT_NE(pasted_node->model, nullptr);
        EXPECT_TRUE(pasted_node->model->has_temporal_motion());
        ASSERT_TRUE(pasted_node->model->temporal_time_range.has_value());
        EXPECT_DOUBLE_EQ(pasted_node->model->temporal_time_range->first_seconds, 0.0);
        EXPECT_DOUBLE_EQ(pasted_node->model->temporal_time_range->last_seconds, 3.0);
        EXPECT_DOUBLE_EQ((*pasted_node->model->temporal_rows)[0][0], 0.25);
        EXPECT_DOUBLE_EQ((*pasted_node->model->temporal_rows)[1][0], 1.75);
    }

    TEST_F(SceneGraphRegression, MirrorUsesPerNodeGaussianSelectionInMixedScene) {
        auto& scene = manager_->getScene();
        const auto group = scene.addGroup("mixed");
        auto motion = make_cpu_splat(3, 0.0f);
        motion->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
        motion->temporal_rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(3);
        const auto animated = scene.addSplat("animated", std::move(motion), group);
        const auto still = scene.addSplat("still", make_cpu_splat(2, 5.0f), group);
        manager_->selectNode("mixed");
        auto mask = Tensor::from_vector({1.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {5}, Device::CPU).to(lfs::core::DataType::UInt8);
        scene.setSelectionMask(std::make_shared<Tensor>(std::move(mask)));
        const auto original_still = scene.getNodeById(still)->model->means_raw().to_vector();
        ASSERT_TRUE(manager_->executeMirror(lfs::core::MirrorAxis::X));
        const auto reflected = scene.getNodeById(animated)->model->means_raw().to_vector();
        EXPECT_FLOAT_EQ(reflected[0], 1.0f);
        EXPECT_FLOAT_EQ(reflected[3], 0.0f);
        EXPECT_FLOAT_EQ(reflected[6], 2.0f);
        EXPECT_EQ(scene.getNodeById(still)->model->means_raw().to_vector(), original_still);
        EXPECT_FALSE(scene.getNodeById(still)->payload_diverged);
    }

    TEST_F(SceneGraphRegression, MirrorExcludesCpuSoftDeletedRowsFromPivotAndEdit) {
        auto& scene = manager_->getScene();
        auto model = make_cpu_splat(3, 0.0f);
        const auto deleted = Tensor::from_vector({0.0f, 0.0f, 1.0f}, {3}, Device::CPU).ne(0);
        model->soft_delete(deleted);
        ASSERT_EQ(model->deleted().device(), Device::CPU);
        const auto id = scene.addSplat("cpu", std::move(model));
        manager_->selectNode(id);
        ASSERT_TRUE(manager_->executeMirror(lfs::core::MirrorAxis::X));
        const auto& mirrored = *scene.getNodeById(id)->model;
        const auto positions = mirrored.means_raw().to_vector();
        EXPECT_FLOAT_EQ(positions[0], 1.0f);
        EXPECT_FLOAT_EQ(positions[3], 0.0f);
        EXPECT_FLOAT_EQ(positions[6], 2.0f);
        EXPECT_EQ(mirrored.deleted().to_vector_bool(), (std::vector<bool>{false, false, true}));
    }

    TEST_F(SceneGraphRegression, MirrorSequenceEditsOnlyDisplayedFrame) {
        auto& scene = manager_->getScene();
        const auto sequence = scene.addPlySequence("sequence", lfs::core::NULL_NODE, 2);
        const auto shown = scene.addSplat("shown", make_cpu_splat(2, 0.0f), sequence);
        const auto hidden = scene.addSplat("hidden", make_cpu_splat(2, 2.0f), sequence);
        scene.setNodeVisibility(hidden, false);
        const auto original = scene.getNodeById(shown)->model->means_raw().to_vector();
        const auto hidden_original = scene.getNodeById(hidden)->model->means_raw().to_vector();
        manager_->selectNode("sequence");
        ASSERT_TRUE(manager_->executeMirror(lfs::core::MirrorAxis::X));
        const auto mirrored = scene.getNodeById(shown)->model->means_raw().to_vector();
        EXPECT_TRUE(scene.getNodeById(shown)->payload_diverged);
        EXPECT_FALSE(scene.getNodeById(hidden)->payload_diverged);
        EXPECT_EQ(scene.getNodeById(hidden)->model->means_raw().to_vector(), hidden_original);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getNodeById(shown)->model->means_raw().to_vector(), original);
        scene.setNodeVisibility(shown, false);
        scene.setNodeVisibility(hidden, true);
        ASSERT_TRUE(scene.swapNodeModel("shown", nullptr));
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        ASSERT_TRUE(scene.getNodeById(shown)->model);
        EXPECT_EQ(scene.getNodeById(shown)->model->means_raw().to_vector(), mirrored);
        EXPECT_FALSE(scene.getNodeById(shown)->visible.get());
        EXPECT_TRUE(scene.getNodeById(hidden)->visible.get());
    }

    TEST_F(SceneGraphRegression, SequenceCropUndoSurvivesFrameResidencyChanges) {
        auto& scene = manager_->getScene();
        const auto sequence = scene.addPlySequence("sequence", lfs::core::NULL_NODE, 2);
        const auto shown = scene.addSplat("shown", make_cuda_splat(3, 0.0f), sequence);
        const auto neighbor = scene.addSplat("neighbor", make_cuda_splat(4, 2.0f), sequence);
        scene.setNodeVisibility(neighbor, false);
        const auto volume = scene.addEllipsoid("volume", shown);
        ASSERT_NE(volume, lfs::core::NULL_NODE);
        const auto volume_uuid = scene.getNodeById(volume)->uuid;
        const auto frame_uuid = scene.getNodeById(shown)->uuid;

        {
            lfs::vis::op::TransactionGuard action("Crop Ellipsoid");
            lfs::core::events::cmd::CropPLYEllipsoid{
                .world_transform = glm::mat4(1.0f),
                .radii = glm::vec3(0.5f),
                .inverse = false,
                .target_node_id = shown,
            }
                .emit();
            ASSERT_TRUE(manager_->removeNodeWithResult(volume));
            action.commit();
        }

        ASSERT_EQ(scene.getNodeByUuid(frame_uuid)->model->visible_count(), 1u);
        EXPECT_EQ(scene.getNodeByUuid(volume_uuid), nullptr);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoMemory().gpu_bytes, 0u);
        ASSERT_TRUE(scene.swapNodeModel("neighbor", nullptr));
        const auto undo = lfs::vis::op::undoHistory().undo();
        ASSERT_TRUE(undo.success) << undo.error;
        EXPECT_EQ(scene.getNodeByUuid(frame_uuid)->model->visible_count(), 3u);
        EXPECT_NE(scene.getNodeByUuid(volume_uuid), nullptr);
        EXPECT_FALSE(scene.getNodeByUuid(frame_uuid)->payload_diverged);

        scene.setNodeVisibility(shown, false);
        ASSERT_TRUE(scene.swapNodeModel("shown", nullptr));
        (void)scene.swapNodeModel("neighbor", make_cuda_splat(4, 2.0f));
        ASSERT_TRUE(scene.getNodeById(neighbor)->model);
        scene.setNodeVisibility(neighbor, true);
        const auto redo = lfs::vis::op::undoHistory().redo();
        ASSERT_TRUE(redo.success) << redo.error;
        ASSERT_TRUE(scene.getNodeByUuid(frame_uuid)->model);
        EXPECT_EQ(scene.getNodeByUuid(frame_uuid)->model->visible_count(), 1u);
        EXPECT_FALSE(scene.getNodeByUuid(frame_uuid)->visible.get());
        EXPECT_EQ(scene.getNodeByUuid(volume_uuid), nullptr);
        EXPECT_EQ(scene.getNodeById(neighbor)->model->visible_count(), 4u);
        EXPECT_TRUE(scene.getNodeById(neighbor)->visible.get());
    }

    TEST_F(SceneGraphRegression, BakeDatasetTransformIntoChildSplats) {
        auto& scene = manager_->getScene();
        const NodeId dataset_id = scene.addDataset("dataset");
        const NodeId splat_id = scene.addSplat("child", make_cpu_splat(2, 1.0f), dataset_id);
        ASSERT_NE(splat_id, lfs::core::NULL_NODE);
        const auto* splat = scene.getNodeById(splat_id);
        ASSERT_NE(splat, nullptr);
        ASSERT_NE(splat->model, nullptr);

        const auto original_means = splat->model->means_raw().cpu().to_vector();
        scene.setNodeTransform(dataset_id, glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, -2.0f, 3.0f)));

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"dataset"}, "Bake Dataset Transform");
        ASSERT_TRUE(result) << result.error();
        EXPECT_EQ(*result, 1u);

        const auto* baked = scene.getNodeById(splat_id);
        ASSERT_NE(baked, nullptr);
        ASSERT_NE(baked->model, nullptr);
        EXPECT_NE(baked->model->means_raw().cpu().to_vector(), original_means);
        EXPECT_EQ(baked->local_transform.get(), glm::mat4(1.0f));
        EXPECT_EQ(scene.getNodeById(dataset_id)->local_transform.get(), glm::mat4(1.0f));
    }

    TEST_F(SceneGraphRegression, BakeDatasetBeforeSelectedChildRegardlessOfSelectionOrder) {
        auto& scene = manager_->getScene();
        const NodeId dataset_id = scene.addDataset("dataset");
        const NodeId splat_id = scene.addSplat("child", make_cpu_splat(2, 1.0f), dataset_id);
        ASSERT_NE(splat_id, lfs::core::NULL_NODE);
        scene.setNodeTransform(dataset_id, glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, -2.0f, 3.0f)));
        scene.setNodeTransform(splat_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, -1.0f)));

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"child", "dataset"}, "Bake Dataset Transform");
        ASSERT_TRUE(result) << result.error();
        EXPECT_EQ(*result, 1u);
        EXPECT_EQ(scene.getNodeById(splat_id)->local_transform.get(), glm::mat4(1.0f));
        EXPECT_EQ(scene.getNodeById(dataset_id)->local_transform.get(), glm::mat4(1.0f));
    }

    TEST_F(SceneGraphRegression, BakeDatasetRejectsLockedChildrenWithoutMovingThem) {
        auto& scene = manager_->getScene();
        const NodeId dataset_id = scene.addDataset("dataset");
        const NodeId splat_id = scene.addSplat("child", make_cpu_splat(2, 1.0f), dataset_id);
        ASSERT_NE(splat_id, lfs::core::NULL_NODE);
        const auto dataset_transform = glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, -2.0f, 3.0f));
        scene.setNodeTransform(dataset_id, dataset_transform);
        scene.setNodeLocked("child", true);
        const auto child_transform = scene.getNodeById(splat_id)->local_transform.get();

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"dataset"}, "Bake Dataset Transform");
        ASSERT_FALSE(result);
        EXPECT_NE(result.error().find("locked children"), std::string::npos);
        EXPECT_EQ(scene.getNodeById(dataset_id)->local_transform.get(), dataset_transform);
        EXPECT_EQ(scene.getNodeById(splat_id)->local_transform.get(), child_transform);
    }

    TEST_F(SceneGraphRegression, BakeDatasetRejectsCameraExtrinsicsWithoutMutation) {
        auto& scene = manager_->getScene();
        const NodeId dataset_id = scene.addDataset("dataset");
        scene.addSplat("child", make_cpu_splat(2, 1.0f), dataset_id);
        scene.addCameraGroup("Cameras", dataset_id, 0);
        const auto dataset_transform = glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, -2.0f, 3.0f));
        scene.setNodeTransform(dataset_id, dataset_transform);

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"dataset"}, "Bake Dataset Transform");
        ASSERT_FALSE(result);
        EXPECT_NE(result.error().find("camera extrinsics"), std::string::npos);
        EXPECT_EQ(scene.getNodeById(dataset_id)->local_transform.get(), dataset_transform);
    }

    TEST_F(SceneGraphRegression, BakeSelectedNodeTransformsRejectsPausedTraining) {
        auto& scene = manager_->getScene();
        const NodeId cameras_id = scene.addCameraGroup("Cameras", lfs::core::NULL_NODE, 1);
        scene.addCamera("train.png", cameras_id, std::make_shared<lfs::core::Camera>());
        const NodeId model_id = scene.addSplat("training_model", make_cpu_splat(2, 1.0f));
        ASSERT_NE(model_id, lfs::core::NULL_NODE);
        scene.setTrainingModelNode("training_model");
        const auto model_transform = glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, -2.0f, 3.0f));
        scene.setNodeTransform(model_id, model_transform);

        auto trainer = std::make_unique<lfs::vis::TrainerManager>();
        trainer->setScene(&scene);
        trainer->setTrainerFromCheckpoint(std::make_unique<lfs::training::Trainer>(scene), 0);
        ASSERT_TRUE(trainer->isPaused());
        lfs::vis::services().set(trainer.get());

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"training_model"}, "Bake Transform");
        lfs::vis::services().set(static_cast<lfs::vis::TrainerManager*>(nullptr));
        ASSERT_FALSE(result);
        EXPECT_NE(result.error().find("training is active or stopping"), std::string::npos);
        EXPECT_EQ(scene.getNodeById(model_id)->local_transform.get(), model_transform);
    }

    TEST_F(SceneGraphRegression, BakeTransformPreservesTemporalPlayback) {
        using namespace lfs::core;
        auto& scene = manager_->getScene();
        auto model = make_cpu_splat(2, 1.0f);
        auto rows = std::make_shared<std::vector<TemporalSplatRow>>(2);
        for (auto& row : *rows) {
            row[3] = 0.3;
            row[7] = 0.6;
            row[10] = 0.2;
        }
        rows->back()[2] = axial_quartic_motion_tag;
        model->temporal_time_range = TemporalSplatTimeRange{-1.0, 1.0};
        model->temporal_rows = rows;
        const auto id = scene.addSplat("moving", std::move(model));
        ASSERT_NE(id, NULL_NODE);
        const auto uuid = scene.getNodeById(id)->uuid;
        const auto matrix = glm::scale(
            glm::rotate(glm::translate(glm::mat4(1), glm::vec3(2, -3, 5)), 0.8f, glm::vec3(1, 0, 0)),
            glm::vec3(2.0f));
        const auto sample = [](const SplatData& data, const int index, const double seconds) {
            const auto mean = data.means_raw().to_vector();
            const auto rotation = data.rotation_raw().to_vector();
            return evaluate_temporal_motion(
                glm::dvec3(mean[3 * index], mean[3 * index + 1], mean[3 * index + 2]),
                glm::dquat(rotation[4 * index], rotation[4 * index + 1], rotation[4 * index + 2], rotation[4 * index + 3]),
                decode_temporal_motion_row(data.temporal_rows->at(index)), seconds);
        };
        const auto original = scene.getNodeById(id)->model->clone();
        const auto static_id = scene.addSplat("still", make_cpu_splat(2, 0.0f));
        ASSERT_NE(static_id, NULL_NODE);
        scene.setNodeTransform(static_id, matrix);
        const auto nonuniform = glm::scale(glm::mat4(1), glm::vec3(2, 3, 4));
        scene.setNodeTransform(id, nonuniform);
        EXPECT_FALSE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"still", "moving"}));
        EXPECT_EQ(scene.getNodeById(static_id)->local_transform.get(), matrix);
        EXPECT_EQ(scene.getNodeById(id)->local_transform.get(), nonuniform);
        EXPECT_EQ(*scene.getNodeById(id)->model->temporal_rows, *rows);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);

        scene.setNodeTransform(id, matrix);

        ASSERT_TRUE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"moving"}));
        const auto* baked = scene.getNodeByUuid(uuid);
        ASSERT_NE(baked, nullptr);
        ASSERT_TRUE(baked->model->has_temporal_motion());
        EXPECT_EQ(baked->local_transform.get(), glm::mat4(1));
        for (int index = 0; index < 2; ++index) {
            for (const double seconds : {-0.75, 0.0, 0.75}) {
                const auto before = sample(original, index, seconds);
                const auto after = sample(*baked->model, index, seconds);
                const auto expected = glm::dvec3(glm::dmat4(matrix) * glm::dvec4(before.mean, 1));
                EXPECT_NEAR(glm::length(after.mean - expected), 0.0, 1e-5);
                const auto expected_rotation = glm::quat_cast(glm::dmat3(matrix) / 2.0) * before.rotation;
                EXPECT_NEAR(std::abs(glm::dot(after.rotation, expected_rotation)), 1.0, 1e-5);
                EXPECT_DOUBLE_EQ(after.visibility, before.visibility);
            }
        }

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getNodeByUuid(uuid)->local_transform.get(), matrix);
        EXPECT_EQ(*scene.getNodeByUuid(uuid)->model->temporal_rows, *rows);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(scene.getNodeByUuid(uuid)->local_transform.get(), glm::mat4(1));
        EXPECT_NE(*scene.getNodeByUuid(uuid)->model->temporal_rows, *rows);
    }

    TEST_F(SceneGraphRegression, BakeTemporalTransformToleratesFloat32SimilarityDrift) {
        auto& scene = manager_->getScene();
        auto model = make_cpu_splat(2, 0.0f);
        model->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
        model->temporal_rows = std::make_shared<const std::vector<lfs::core::TemporalSplatRow>>(2);
        const auto node = scene.addSplat("temporal", std::move(model));
        ASSERT_NE(node, lfs::core::NULL_NODE);

        auto transform = glm::rotate(glm::mat4(1), .6f, glm::vec3(0, 1, 0));
        transform[0] *= 2.0f;
        transform[1] *= 2.0f * (1.0f + 4e-6f);
        transform[2] *= 2.0f;
        EXPECT_TRUE(lfs::core::supports_temporal_splat_transform(transform));
        scene.setNodeTransform(node, transform);
        EXPECT_TRUE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"temporal"}));
        EXPECT_EQ(scene.getNodeTransform(node), glm::mat4(1));

        transform[1] *= 1.0f + 1e-4f;
        EXPECT_FALSE(lfs::core::supports_temporal_splat_transform(transform));
        scene.setNodeTransform(node, transform);
        EXPECT_FALSE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"temporal"}));
        EXPECT_EQ(scene.getNodeTransform(node), transform);
    }

    TEST_F(SceneGraphRegression, BakeSequenceHistoryLeavesStreamedFrameStateAlone) {
        auto& scene = manager_->getScene();
        const auto sequence = scene.addPlySequence("sequence", lfs::core::NULL_NODE, 2);
        const auto first = scene.addSplatPlaceholder("first", sequence);
        const auto second = scene.addSplatPlaceholder("second", sequence);
        ASSERT_NE(first, lfs::core::NULL_NODE);
        ASSERT_NE(second, lfs::core::NULL_NODE);
        EXPECT_FALSE(scene.swapNodeModel("first", make_cpu_splat(2, 0.0f)));
        ASSERT_TRUE(scene.getNodeById(first)->model);
        scene.setNodeVisibility(first, true);
        scene.setNodeVisibility(second, false);
        const auto matrix = glm::scale(glm::mat4(1), glm::vec3(2, 3, 4));
        scene.setNodeTransform(sequence, matrix);
        const auto static_splat = scene.addSplat("static_splat", make_cpu_splat(2, 1.0f));
        ASSERT_NE(static_splat, lfs::core::NULL_NODE);
        scene.setNodeTransform(static_splat, matrix);

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"sequence", "static_splat"});
        ASSERT_TRUE(result);
        EXPECT_EQ(*result, 2u);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
        EXPECT_EQ(scene.getNodeTransform(static_splat), glm::mat4(1));
        EXPECT_EQ(scene.getNodeById(sequence)->local_transform.get(), glm::mat4(1));
        EXPECT_EQ(scene.getWorldTransform(first), matrix);
        EXPECT_EQ(scene.getWorldTransform(second), matrix);
        EXPECT_FALSE(scene.getNodeById(second)->model);

        // These are the same in-place changes the player makes when it switches frames.
        EXPECT_TRUE(scene.swapNodeModel("first", nullptr));
        EXPECT_FALSE(scene.swapNodeModel("second", make_cpu_splat(3, 1.0f)));
        scene.setNodeVisibility(first, false);
        scene.setNodeVisibility(second, true);
        const auto* resident = scene.getNodeById(second)->model.get();
        ASSERT_NE(resident, nullptr);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getNodeTransform(static_splat), matrix);
        EXPECT_EQ(scene.getNodeById(sequence)->local_transform.get(), matrix);
        EXPECT_EQ(scene.getNodeById(second)->local_transform.get(), glm::mat4(1));
        EXPECT_EQ(scene.getWorldTransform(second), matrix);
        EXPECT_FALSE(scene.getNodeById(first)->model);
        EXPECT_EQ(scene.getNodeById(second)->model.get(), resident);
        EXPECT_TRUE(scene.getNodeById(second)->visible.get());

        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(scene.getNodeTransform(static_splat), glm::mat4(1));
        EXPECT_EQ(scene.getNodeById(sequence)->local_transform.get(), glm::mat4(1));
        EXPECT_EQ(scene.getWorldTransform(second), matrix);
        EXPECT_FALSE(scene.getNodeById(first)->model);
        EXPECT_EQ(scene.getNodeById(second)->model.get(), resident);
        EXPECT_FALSE(scene.getNodeById(first)->visible.get());
        EXPECT_TRUE(scene.getNodeById(second)->visible.get());
    }

    TEST_F(SceneGraphRegression, BakeDatasetLeavesNestedSequenceStreamingStateAlone) {
        auto& scene = manager_->getScene();
        const auto dataset = scene.addDataset("dataset");
        const auto sequence = scene.addPlySequence("sequence", dataset, 2);
        const auto first = scene.addSplatPlaceholder("first", sequence);
        const auto second = scene.addSplatPlaceholder("second", sequence);
        const auto splat = scene.addSplat("still", make_cpu_splat(2, 0.0f), dataset);
        ASSERT_NE(splat, lfs::core::NULL_NODE);
        EXPECT_FALSE(scene.swapNodeModel("first", make_cpu_splat(2, 0.0f)));
        scene.setNodeVisibility(second, false);
        const auto matrix = glm::translate(glm::mat4(1), glm::vec3(2, 3, 4));
        scene.setNodeTransform(dataset, matrix);

        const auto result = lfs::vis::cap::bakeNodeTransforms(*manager_, {"dataset"});
        ASSERT_TRUE(result);
        EXPECT_EQ(*result, 2u);
        EXPECT_EQ(scene.getWorldTransform(first), matrix);
        EXPECT_TRUE(scene.swapNodeModel("first", nullptr));
        EXPECT_FALSE(scene.swapNodeModel("second", make_cpu_splat(3, 0.0f)));
        scene.setNodeVisibility(first, false);
        scene.setNodeVisibility(second, true);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getWorldTransform(second), matrix);
        EXPECT_FALSE(scene.getNodeById(first)->model);
        EXPECT_TRUE(scene.getNodeById(second)->model);
        EXPECT_TRUE(scene.getNodeById(second)->visible.get());
    }

    TEST_F(SceneGraphRegression, BakeSequenceRejectsLockedFrameBeforeChangingAnything) {
        auto& scene = manager_->getScene();
        const auto sequence = scene.addPlySequence("sequence", lfs::core::NULL_NODE, 1);
        const auto frame = scene.addSplatPlaceholder("frame", sequence);
        ASSERT_NE(frame, lfs::core::NULL_NODE);
        scene.setNodeLocked("frame", true);
        const auto matrix = glm::translate(glm::mat4(1), glm::vec3(2, 3, 4));
        scene.setNodeTransform(sequence, matrix);

        EXPECT_FALSE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"sequence"}));
        EXPECT_EQ(scene.getNodeTransform(sequence), matrix);
        EXPECT_EQ(scene.getNodeTransform(frame), glm::mat4(1));
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphRegression, BakeResidentSequenceFrameMarksPayloadDiverged) {
        auto& scene = manager_->getScene();
        const auto sequence = scene.addPlySequence("sequence", lfs::core::NULL_NODE, 2);
        const auto frame = scene.addSplatPlaceholder("frame", sequence);
        const auto neighbor = scene.addSplatPlaceholder("neighbor", sequence);
        ASSERT_NE(frame, lfs::core::NULL_NODE);
        ASSERT_NE(neighbor, lfs::core::NULL_NODE);
        EXPECT_FALSE(scene.swapNodeModel("frame", make_cpu_splat(2, 0.0f)));
        ASSERT_TRUE(scene.getNodeById(frame)->model);
        const auto matrix = glm::translate(glm::mat4(1), glm::vec3(2, 3, 4));
        scene.setNodeTransform(sequence, matrix);
        ASSERT_TRUE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"sequence"}));
        ASSERT_EQ(scene.getNodeTransform(frame), matrix);

        ASSERT_TRUE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"frame"}));
        EXPECT_EQ(scene.getNodeTransform(frame), glm::mat4(1));
        EXPECT_TRUE(scene.getNodeById(frame)->payload_diverged);
        EXPECT_FALSE(scene.swapNodeModel("neighbor", make_cpu_splat(3, 1.0f)));
        scene.setNodeVisibility(frame, false);
        scene.setNodeVisibility(neighbor, true);
        const auto* resident = scene.getNodeById(neighbor)->model.get();

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getNodeTransform(frame), matrix);
        EXPECT_FALSE(scene.getNodeById(frame)->payload_diverged);
        EXPECT_EQ(scene.getNodeById(neighbor)->model.get(), resident);
        EXPECT_FALSE(scene.getNodeById(frame)->visible.get());
        EXPECT_TRUE(scene.getNodeById(neighbor)->visible.get());

        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(scene.getNodeTransform(frame), glm::mat4(1));
        EXPECT_TRUE(scene.getNodeById(frame)->payload_diverged);
        EXPECT_EQ(scene.getNodeById(neighbor)->model.get(), resident);
        EXPECT_FALSE(scene.getNodeById(frame)->visible.get());
    }

    TEST_F(SceneGraphRegression, BakeNestedDatasetRollsBackPayloadsBeforeContainerTransform) {
        auto& scene = manager_->getScene();
        const auto dataset = scene.addDataset("dataset");
        const auto sequence = scene.addPlySequence("sequence", dataset, 1);
        ASSERT_NE(scene.addSplatPlaceholder("frame", sequence), lfs::core::NULL_NODE);
        const auto first = scene.addSplat("first", make_cpu_splat(2, 0.0f), dataset);
        const auto second = scene.addSplat("second", make_cpu_splat(2, 1.0f), dataset);
        ASSERT_NE(first, lfs::core::NULL_NODE);
        ASSERT_NE(second, lfs::core::NULL_NODE);
        // Rotation computes four quaternion components. Copying them into this
        // malformed storage fails after the earlier node and this node's means change.
        scene.getMutableNode("second")->model->rotation_raw() =
            Tensor::zeros({2, 5}, Device::CPU, DataType::Float32);
        const auto first_means = scene.getNodeById(first)->model->means_raw().to_vector();
        const auto second_means = scene.getNodeById(second)->model->means_raw().to_vector();
        const auto matrix = glm::rotate(glm::mat4(1), 0.5f, glm::vec3(1, 0, 0));
        scene.setNodeTransform(dataset, matrix);

        EXPECT_FALSE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"dataset"}));
        EXPECT_EQ(scene.getNodeTransform(dataset), matrix);
        EXPECT_EQ(scene.getNodeTransform(first), glm::mat4(1));
        EXPECT_EQ(scene.getNodeTransform(second), glm::mat4(1));
        EXPECT_EQ(scene.getNodeById(first)->model->means_raw().to_vector(), first_means);
        EXPECT_EQ(scene.getNodeById(second)->model->means_raw().to_vector(), second_means);
        EXPECT_FALSE(scene.getNodeById(first)->payload_diverged);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphRegression, BakeSelectedSplatsRollsBackOnLaterPayloadFailure) {
        auto& scene = manager_->getScene();
        const auto first = scene.addSplat("first", make_cpu_splat(2, 0.0f));
        const auto second = scene.addSplat("second", make_cpu_splat(2, 1.0f));
        ASSERT_NE(first, lfs::core::NULL_NODE);
        ASSERT_NE(second, lfs::core::NULL_NODE);
        scene.getMutableNode("second")->model->rotation_raw() =
            Tensor::zeros({2, 5}, Device::CPU, DataType::Float32);
        const auto first_means = scene.getNodeById(first)->model->means_raw().to_vector();
        const auto second_means = scene.getNodeById(second)->model->means_raw().to_vector();
        const auto matrix = glm::rotate(glm::mat4(1), 0.5f, glm::vec3(1, 0, 0));
        scene.setNodeTransform(first, matrix);
        scene.setNodeTransform(second, matrix);

        EXPECT_FALSE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"first", "second"}));
        EXPECT_EQ(scene.getNodeTransform(first), matrix);
        EXPECT_EQ(scene.getNodeTransform(second), matrix);
        EXPECT_EQ(scene.getNodeById(first)->model->means_raw().to_vector(), first_means);
        EXPECT_EQ(scene.getNodeById(second)->model->means_raw().to_vector(), second_means);
        EXPECT_FALSE(scene.getNodeById(first)->payload_diverged);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphRegression, BakeTransformUndoRestoresMeans) {
        auto& scene = manager_->getScene();
        const NodeId node_id = scene.addSplat("bake", make_cpu_splat(2, 1.0f));
        ASSERT_NE(node_id, lfs::core::NULL_NODE);
        const auto* node = scene.getNodeById(node_id);
        ASSERT_NE(node, nullptr);
        ASSERT_NE(node->model, nullptr);

        const auto original_means = node->model->means_raw().cpu().to_vector();
        const auto original_transform =
            glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, -2.0f, 3.0f));
        scene.setNodeTransform(node_id, original_transform);

        ASSERT_TRUE(lfs::vis::cap::bakeNodeTransforms(*manager_, {"bake"}, "Bake Transform"));
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
        const auto* baked = scene.getNodeById(node_id);
        ASSERT_NE(baked, nullptr);
        ASSERT_NE(baked->model, nullptr);
        const auto baked_means = baked->model->means_raw().cpu().to_vector();
        EXPECT_NE(baked_means, original_means);
        EXPECT_EQ(baked->local_transform.get(), glm::mat4(1.0f));

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        const auto* undone = scene.getNodeByUuid(baked->uuid);
        ASSERT_NE(undone, nullptr);
        ASSERT_NE(undone->model, nullptr);
        EXPECT_EQ(undone->id, node_id);
        EXPECT_EQ(undone->model->means_raw().cpu().to_vector(), original_means);
        EXPECT_EQ(undone->local_transform.get(), original_transform);

        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        const auto* redone = scene.getNodeByUuid(undone->uuid);
        ASSERT_NE(redone, nullptr);
        ASSERT_NE(redone->model, nullptr);
        EXPECT_EQ(redone->id, node_id);
        EXPECT_EQ(redone->model->means_raw().cpu().to_vector(), baked_means);
        EXPECT_EQ(redone->local_transform.get(), glm::mat4(1.0f));

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getNodeByUuid(redone->uuid)->model->means_raw().cpu().to_vector(), original_means);
    }

    TEST_F(SceneGraphRegression, SoftDeleteSelectedIsAtomicOnFailure) {
        auto& scene = manager_->getScene();
        const NodeId first_id = scene.addSplat("first", make_cpu_splat(2, 0.0f));
        const NodeId second_id = scene.addSplat("second", make_cpu_splat(2, 10.0f));
        ASSERT_NE(first_id, lfs::core::NULL_NODE);
        ASSERT_NE(second_id, lfs::core::NULL_NODE);

        auto* first = scene.getNodeById(first_id);
        auto* second = scene.getNodeById(second_id);
        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        ASSERT_NE(first->model, nullptr);
        ASSERT_NE(second->model, nullptr);

        // The second model deliberately has a pre-existing deleted mask on a
        // different device. Preparation must reject the whole operation before
        // applying the first partial slice.
        second->model->deleted() = Tensor::zeros({2}, Device::GPU, DataType::Bool);
        second->model->notify_deleted_mask_changed();
        const auto before_second_deleted = second->model->deleted().clone();
        scene.setSelectionMask(std::make_shared<Tensor>(
            Tensor::from_vector(std::vector<bool>{true, false, true, false}, {4}, Device::CPU)));
        const auto before_selection = scene.getSelectionMask()->clone();

        const auto result = manager_->softDeleteSelectedGaussians();
        ASSERT_FALSE(result);
        EXPECT_FALSE(first->model->has_deleted_mask());
        ASSERT_TRUE(second->model->has_deleted_mask());
        EXPECT_EQ(second->model->deleted().cpu().to_vector_bool(),
                  before_second_deleted.cpu().to_vector_bool());
        EXPECT_EQ(scene.getSelectionMask()->cpu().to_vector_bool(),
                  before_selection.cpu().to_vector_bool());
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphFuzzTest, GroupNodesRejectsDuplicateIdsAtomically) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const std::string before = scene_state(*manager_);
        const size_t history_before = lfs::vis::op::undoHistory().undoCount();

        EXPECT_FALSE(manager_->groupNodes({a, a}));
        EXPECT_EQ(scene_state(*manager_), before);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), history_before);
    }

    TEST_F(SceneGraphFuzzTest, GroupSelectedUndoRestoresRootsAndRemovesGroup) {
        auto& scene = manager_->getScene();
        const NodeId a = scene.addSplat("a", make_cpu_splat(1, 0.0f));
        const NodeId b = scene.addSplat("b", make_cpu_splat(1, 1.0f));
        const auto roots_before = scene.getRootNodes();

        manager_->setNodeVisibility(a, false);
        const auto before_group = scene_state(*manager_);

        ASSERT_TRUE(manager_->groupNodes({a, b}));
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 2u);
        ASSERT_EQ(scene.getRootNodes().size(), 1u);
        ASSERT_EQ(scene.getNodeById(scene.getRootNodes().front())->type, NodeType::GROUP);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_), before_group);
        EXPECT_EQ(scene.getRootNodes(), roots_before);
        EXPECT_EQ(scene.getNode("a")->id, a);
        EXPECT_EQ(scene.getNode("b")->id, b);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_TRUE(scene.getNodeById(a)->visible);
    }

    TEST_F(SceneGraphFuzzTest, UngroupUndoRestoresChildrenWithStableIds) {
        auto& scene = manager_->getScene();
        const NodeId group = scene.addGroup("group");
        const NodeId a = scene.addSplat("a", make_cpu_splat(1, 0.0f), group);
        const NodeId b = scene.addSplat("b", make_cpu_splat(1, 1.0f), group);
        const NodeId other = scene.addSplat("other", make_cpu_splat(1, 2.0f));
        const auto group_uuid = scene.getNodeById(group)->uuid;

        manager_->setNodeVisibility(a, false);
        const auto node_count_before = scene.getNodeCount();
        ASSERT_TRUE(manager_->ungroupNode(group));
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 2u);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        ASSERT_EQ(scene.getNodeCount(), node_count_before);
        const auto* restored_group = scene.getNodeByUuid(group_uuid);
        ASSERT_NE(restored_group, nullptr);
        EXPECT_EQ(restored_group->children, (std::vector<NodeId>{a, b}));
        EXPECT_EQ(scene.getNodeById(a)->id, a);
        EXPECT_EQ(scene.getNodeById(b)->id, b);
        EXPECT_EQ(scene.getRootNodes().size(), 2u);
        EXPECT_EQ(scene.getRootNodes()[0], restored_group->id);
        EXPECT_EQ(scene.getRootNodes()[1], other);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_TRUE(scene.getNodeById(a)->visible);
    }

    TEST_F(SceneGraphFuzzTest, EmptySceneReseedPreservesPendingUndoAndRedo) {
        auto& scene = manager_->getScene();
        auto& history = lfs::vis::op::undoHistory();
        const auto options = lfs::vis::op::SceneGraphCaptureOptions{
            .mode = lfs::vis::op::SceneGraphCaptureMode::FULL,
            .include_selected_nodes = false,
            .include_scene_context = false,
        };
        auto before = lfs::vis::op::SceneGraphPatchEntry::captureStateByIds(
            *manager_, scene.getRootNodes(), options);
        const auto group = scene.addGroup("empty group");
        const auto uuid = scene.getNodeById(group)->uuid;
        auto after = lfs::vis::op::SceneGraphPatchEntry::captureStateByIds(
            *manager_, scene.getRootNodes(), options);
        history.push(std::make_unique<lfs::vis::op::SceneGraphPatchEntry>(
            *manager_, "Create empty group", std::move(before), std::move(after)));
        ASSERT_TRUE(manager_->ungroupNode(group));
        ASSERT_EQ(scene.getNodeCount(), 0u);
        ASSERT_EQ(history.undoCount(), 2u);
        ASSERT_EQ(history.redoCount(), 0u);
        const auto empty = scene_state(*manager_, false);

        reseed_if_empty(history.undoCount(), history.redoCount());
        ASSERT_EQ(scene_state(*manager_, false), empty);
        ASSERT_TRUE(history.undo().success);
        ASSERT_NE(scene.getNodeByUuid(uuid), nullptr);
        ASSERT_TRUE(history.undo().success);
        ASSERT_EQ(scene.getNodeCount(), 0u);
        ASSERT_EQ(history.undoCount(), 0u);
        ASSERT_EQ(history.redoCount(), 2u);

        reseed_if_empty(history.undoCount(), history.redoCount());
        ASSERT_EQ(scene_state(*manager_, false), empty);
        ASSERT_TRUE(history.redo().success);
        ASSERT_NE(scene.getNodeByUuid(uuid), nullptr);
        ASSERT_TRUE(history.redo().success);
        EXPECT_EQ(scene_state(*manager_, false), empty);
        check_scene_invariants(*manager_);

        history.clear();
        reseed_if_empty(history.undoCount(), history.redoCount());
        EXPECT_GT(scene.getNodeCount(), 0u);
        EXPECT_EQ(history.undoCount(), 0u);
        EXPECT_EQ(history.redoCount(), 0u);
        check_scene_invariants(*manager_);
    }

    TEST_F(SceneGraphFuzzTest, UngroupLastEmptyGroupSupportsRepeatedUndoRedo) {
        auto& scene = manager_->getScene();
        const auto group = scene.addGroup("empty group");
        const auto uuid = scene.getNodeById(group)->uuid;
        manager_->selectNode(group);
        const auto before = scene_state(*manager_, false);
        ASSERT_TRUE(manager_->ungroupNode(group));
        ASSERT_EQ(scene.getNodeCount(), 0u);
        const auto after = scene_state(*manager_, false);
        for (int repeat = 0; repeat < 3; ++repeat) {
            ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
            EXPECT_EQ(scene_state(*manager_, false), before);
            ASSERT_NE(scene.getNodeByUuid(uuid), nullptr);
            ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
            EXPECT_EQ(scene_state(*manager_, false), after);
            EXPECT_EQ(scene.getNodeCount(), 0u);
        }
    }

    TEST_F(SceneGraphFuzzTest, UngroupUndoRejectsUntrackedReseedWithoutChangingScene) {
        auto& scene = manager_->getScene();
        ASSERT_TRUE(manager_->ungroupNode(scene.addGroup("empty group")));
        ASSERT_EQ(scene.getNodeCount(), 0u);
        seed_scene();
        const auto before = scene_state(*manager_);
        const auto result = lfs::vis::op::undoHistory().undo();
        EXPECT_FALSE(result.success);
        EXPECT_NE(result.error.find("topology changed"), std::string::npos);
        EXPECT_EQ(scene_state(*manager_), before);
        check_scene_invariants(*manager_);
    }

    TEST_F(SceneGraphFuzzTest, GroupSelectedAllowsGroupAndSplatSiblings) {
        auto& scene = manager_->getScene();
        const NodeId first_group = scene.addGroup("first");
        const NodeId splat = scene.addSplat("splat", make_cpu_splat(1, 0.0f));

        ASSERT_TRUE(manager_->groupNodes({splat, first_group}));
        const auto roots = scene.getRootNodes();
        ASSERT_EQ(roots.size(), 1u);
        const auto* outer = scene.getNodeById(roots.front());
        ASSERT_NE(outer, nullptr);
        ASSERT_EQ(outer->children, (std::vector<NodeId>{first_group, splat}));
        EXPECT_EQ(scene.getNodeById(first_group)->parent_id, outer->id);
        EXPECT_EQ(scene.getNodeById(splat)->parent_id, outer->id);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene.getRootNodes(), (std::vector<NodeId>{first_group, splat}));
    }

    TEST_F(SceneGraphFuzzTest, DuplicateNestedTransformedGroupIsOneUndoStep) {
        auto& scene = manager_->getScene();
        const NodeId outer = scene.addGroup("outer");
        const NodeId inner = scene.addGroup("inner", outer);
        const NodeId splat = scene.addSplat("splat", make_cpu_splat(1, 0.0f), inner);
        const auto outer_transform = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, 1.0f, -2.0f));
        const auto inner_transform = glm::scale(glm::mat4(1.0f), glm::vec3(2.0f, 3.0f, 4.0f));
        scene.setNodeTransform(outer, outer_transform);
        scene.setNodeTransform(inner, inner_transform);
        const auto before = scene_state(*manager_);

        const auto duplicate_name = manager_->duplicateNodeTree(outer);
        ASSERT_FALSE(duplicate_name.empty());
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoName(), "Duplicate Node");
        const auto* duplicate = scene.getNode(duplicate_name);
        ASSERT_NE(duplicate, nullptr);
        EXPECT_EQ(scene.getNodeById(duplicate->children.front())->local_transform.get(), inner_transform);
        EXPECT_EQ(duplicate->local_transform.get(), outer_transform);

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_), before);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        ASSERT_NE(scene.getNode(duplicate_name), nullptr);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphRegression, DuplicateCompactedSplatClonesLiveMaskThroughHistoryAndCut) {
        auto& scene = manager_->getScene();
        scene.addSplat("before", make_cuda_splat(3, 0.0f));
        const auto source = scene.addSplat("source", make_cuda_splat(100000, 10.0f));
        scene.addSplat("after", make_cuda_splat(4, 20.0f));
        const auto rows = Tensor::arange(0, 100000, 1, Device::GPU);
        scene.getNodeById(source)->model->soft_delete(rows.lt(39628));
        scene.notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
        std::vector<bool> selected(100007, false);
        std::fill(selected.begin() + 39631, selected.begin() + 100003, true);
        scene.setSelectionMask(std::make_shared<Tensor>(
            Tensor::from_vector(selected, {selected.size()}, Device::GPU)));
        manager_->selectNode(source);
        const auto before = scene_state(*manager_, false);
        const auto name = manager_->duplicateNodeTree(source);
        ASSERT_FALSE(name.empty());
        ASSERT_EQ(scene.getNode(name)->model->size(), 60372u);
        selected.resize(160379, true);
        EXPECT_EQ(scene.getSelectionMask()->cpu().to_vector_bool(), selected);
        EXPECT_EQ(scene.selectedCount(), 120744u);
        EXPECT_EQ(manager_->getSelectedNodeIds(), (std::vector<NodeId>{source}));
        const auto after = scene_state(*manager_, false);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_, false), before);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(scene_state(*manager_, false), after);
        EXPECT_EQ(scene.getSelectionMask()->cpu().to_vector_bool(), selected);
        ASSERT_TRUE(manager_->cutSelectedGaussians());
        const auto* remaining_copy = scene.getNode(name);
        EXPECT_TRUE(!remaining_copy || remaining_copy->model->visible_count() == 0);
        EXPECT_EQ(scene.getNode("before")->model->visible_count(), 3u);
        EXPECT_EQ(scene.getNode("after")->model->visible_count(), 4u);
        const auto* remaining_source = scene.getNode("source");
        EXPECT_TRUE(!remaining_source || remaining_source->model->visible_count() == 0);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_, false), after);
    }

    TEST_F(SceneGraphRegression, DuplicatePreservesEllipsoidChild) {
        auto& scene = manager_->getScene();
        const NodeId source_id = scene.addSplat("source", make_cpu_splat(2, 0.0f));
        ASSERT_NE(source_id, lfs::core::NULL_NODE);
        const NodeId ellipsoid_id = scene.addEllipsoid("source_ellipsoid", source_id);
        ASSERT_NE(ellipsoid_id, lfs::core::NULL_NODE);
        auto* source_ellipsoid = scene.getEllipsoidData(ellipsoid_id);
        ASSERT_NE(source_ellipsoid, nullptr);
        source_ellipsoid->radii = glm::vec3(2.0f, 3.0f, 4.0f);
        source_ellipsoid->inverse = true;
        source_ellipsoid->enabled = true;
        scene.setNodeTransform(ellipsoid_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        const auto expected_data = *source_ellipsoid;
        const auto expected_transform = scene.getNodeById(ellipsoid_id)->local_transform.get();

        const auto duplicate_name = manager_->duplicateNodeTree(source_id);
        ASSERT_FALSE(duplicate_name.empty());
        const auto* duplicate = scene.getNode(duplicate_name);
        ASSERT_NE(duplicate, nullptr);
        ASSERT_NE(duplicate->uuid, scene.getNodeById(source_id)->uuid);
        const NodeId duplicate_ellipsoid_id = scene.getEllipsoidForSplat(duplicate->id);
        ASSERT_NE(duplicate_ellipsoid_id, lfs::core::NULL_NODE);
        const auto* duplicate_ellipsoid = scene.getEllipsoidData(duplicate_ellipsoid_id);
        ASSERT_NE(duplicate_ellipsoid, nullptr);
        EXPECT_EQ(duplicate_ellipsoid->radii, expected_data.radii);
        EXPECT_EQ(duplicate_ellipsoid->inverse, expected_data.inverse);
        EXPECT_EQ(duplicate_ellipsoid->enabled, expected_data.enabled);
        EXPECT_EQ(scene.getNodeById(duplicate_ellipsoid_id)->local_transform.get(), expected_transform);
    }

    TEST_F(SceneGraphRegression, PastePreservesEllipsoidChild) {
        auto& scene = manager_->getScene();
        const NodeId source_id = scene.addSplat("source", make_cpu_splat(2, 0.0f));
        ASSERT_NE(source_id, lfs::core::NULL_NODE);
        const NodeId ellipsoid_id = scene.addEllipsoid("source_ellipsoid", source_id);
        ASSERT_NE(ellipsoid_id, lfs::core::NULL_NODE);
        auto* source_ellipsoid = scene.getEllipsoidData(ellipsoid_id);
        ASSERT_NE(source_ellipsoid, nullptr);
        source_ellipsoid->radii = glm::vec3(2.0f, 3.0f, 4.0f);
        source_ellipsoid->inverse = true;
        source_ellipsoid->enabled = true;
        scene.setNodeTransform(ellipsoid_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        const auto expected_data = *source_ellipsoid;
        const auto expected_transform = scene.getNodeById(ellipsoid_id)->local_transform.get();

        manager_->selectNode(source_id);
        ASSERT_TRUE(manager_->copySelectedNodes());
        manager_->clearSelection();
        const auto pasted = manager_->pasteNodes();
        ASSERT_EQ(pasted.size(), 1u);
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
        const auto* pasted_node = scene.getNode(pasted.front());
        ASSERT_NE(pasted_node, nullptr);
        const NodeId pasted_ellipsoid_id = scene.getEllipsoidForSplat(pasted_node->id);
        ASSERT_NE(pasted_ellipsoid_id, lfs::core::NULL_NODE);
        const auto* pasted_ellipsoid = scene.getEllipsoidData(pasted_ellipsoid_id);
        ASSERT_NE(pasted_ellipsoid, nullptr);
        EXPECT_EQ(pasted_ellipsoid->radii, expected_data.radii);
        EXPECT_EQ(pasted_ellipsoid->inverse, expected_data.inverse);
        EXPECT_EQ(pasted_ellipsoid->enabled, expected_data.enabled);
        EXPECT_EQ(scene.getNodeById(pasted_ellipsoid_id)->local_transform.get(), expected_transform);
    }

    // An enabled crop shape only filters the view until it is applied, so merging must not crop.
    TEST_F(SceneGraphRegression, MergeKeepsSplatsOutsideAnUnappliedEllipsoid) {
        auto& scene = manager_->getScene();
        const NodeId group_id = scene.addGroup("ellipsoid_merge");
        const NodeId splat_id = scene.addSplat(
            "ellipsoid_model",
            make_cpu_splat(3, -2.0f),
            group_id);
        ASSERT_NE(group_id, lfs::core::NULL_NODE);
        ASSERT_NE(splat_id, lfs::core::NULL_NODE);
        const NodeId ellipsoid_id = scene.addEllipsoid("ellipsoid_model_ellipsoid", splat_id);
        ASSERT_NE(ellipsoid_id, lfs::core::NULL_NODE);
        auto* ellipsoid = scene.getEllipsoidData(ellipsoid_id);
        ASSERT_NE(ellipsoid, nullptr);
        ellipsoid->radii = glm::vec3(0.5f);
        ellipsoid->enabled = true;
        scene.setNodeTransform(
            ellipsoid_id,
            glm::translate(glm::mat4(1.0f), glm::vec3(-1.0f, 1.0f, -1.0f)));

        ASSERT_EQ(manager_->mergeGroupNode(group_id), "ellipsoid_merge");
        const auto* merged = scene.getNode("ellipsoid_merge");
        ASSERT_NE(merged, nullptr);
        ASSERT_NE(merged->model, nullptr);
        EXPECT_EQ(merged->model->size(), 3);
        EXPECT_EQ(merged->model->means_raw().cpu().to_vector(),
                  (std::vector<float>{-2.0f, 0.0f, 0.0f, -1.0f, 1.0f, -1.0f, 0.0f, 2.0f, -2.0f}));
    }

    TEST_F(SceneGraphFuzzTest, BatchRemovalRejectsDuplicateIdsAtomically) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const std::string before = scene_state(*manager_);
        const auto result = manager_->removeNodesByIdsWithResult({a, a});

        EXPECT_FALSE(result);
        EXPECT_EQ(scene_state(*manager_), before);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphFuzzTest, BatchRemovalIsOneUndoStep) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const NodeId d = scene.getNodeIdByName("d");
        const std::string before_graph = scene_state(*manager_, false);
        const auto before_ids = node_ids_by_uuid(*manager_);
        const auto a_uuid = scene.getNodeById(a)->uuid;
        const auto d_uuid = scene.getNodeById(d)->uuid;

        ASSERT_TRUE(manager_->removeNodesByIdsWithResult({a, d}));
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_, false), before_graph);
        const auto current_ids = node_ids_by_uuid(*manager_);
        for (const auto& [uuid, id] : before_ids) {
            if (uuid == a_uuid || uuid == d_uuid)
                continue;
            const auto current_id = current_ids.find(uuid);
            ASSERT_NE(current_id, current_ids.end());
            EXPECT_EQ(current_id->second, id);
        }
    }

    TEST_F(SceneGraphRegression, ScopedBatchDeleteRootUndoRedoIgnoresUnrelatedRoots) {
        auto& scene = manager_->getScene();
        const NodeId deleted_root = scene.addGroup("deleted_root");
        const NodeId other_root = scene.addGroup("other_root");
        ASSERT_NE(deleted_root, lfs::core::NULL_NODE);
        ASSERT_NE(other_root, lfs::core::NULL_NODE);
        ASSERT_NE(scene.addSplat("deleted_child", make_cuda_splat(1, 0.0f), deleted_root),
                  lfs::core::NULL_NODE);

        const auto before = scene_state(*manager_, false);
        ASSERT_TRUE(manager_->removeNodesByIdsWithResult({deleted_root}));
        ASSERT_NE(scene.addGroup("unrelated_root"), lfs::core::NULL_NODE);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_NE(scene.getNode("deleted_root"), nullptr);
        EXPECT_EQ(scene.getNode("unrelated_root"), nullptr);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        EXPECT_EQ(scene.getNode("deleted_root"), nullptr);
        EXPECT_EQ(scene.getNode("unrelated_root"), nullptr);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_, false), before);
    }

    TEST_F(SceneGraphFuzzTest, MoveNodeIntoSplatLeafIsRejected) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const NodeId b = scene.getNodeIdByName("b");
        const std::string before = scene_state(*manager_);

        EXPECT_FALSE(manager_->moveNode(a, b, 0));
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphFuzzTest, AddGroupUnderSplatLeafIsRejected) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const std::string before = scene_state(*manager_);

        EXPECT_TRUE(manager_->addGroupNode("invalid", a).empty());
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphFuzzTest, AddSplatUnderSplatLeafIsRejected) {
        seed_scene();
        auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const std::string before = scene_state(*manager_);

        EXPECT_EQ(scene.addSplat("invalid", make_cpu_splat(1, 0.0f), a), lfs::core::NULL_NODE);
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphFuzzTest, ReparentNodeIntoSplatLeafIsRejected) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId a = scene.getNodeIdByName("a");
        const NodeId b = scene.getNodeIdByName("b");
        const std::string before = scene_state(*manager_);

        EXPECT_FALSE(manager_->reparentNode(a, b));
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphFuzzTest, FailedMergePreservesSelection) {
        const NodeId empty_group = manager_->getScene().addGroup("empty");
        ASSERT_NE(empty_group, lfs::core::NULL_NODE);
        manager_->selectNode(empty_group);
        const std::string before = scene_state(*manager_);

        EXPECT_TRUE(manager_->mergeGroupNode(empty_group).empty());
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphFuzzTest, CopyPastePreservesGroupHierarchy) {
        seed_scene();
        auto& scene = manager_->getScene();
        const NodeId left = scene.getNodeIdByName("left");
        const NodeId nested = scene.getNodeIdByName("nested");
        const auto left_transform = glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, 0.0f, 2.0f));
        const auto nested_transform = glm::rotate(glm::mat4(1.0f), 0.35f, glm::vec3(0.0f, 1.0f, 0.0f));
        scene.setNodeTransform(left, left_transform);
        scene.setNodeTransform(nested, nested_transform);
        manager_->selectNode(left);
        ASSERT_TRUE(manager_->copySelectedNodes());
        manager_->clearSelection();
        const auto before = scene_state(*manager_);

        const auto pasted = manager_->pasteNodes();
        ASSERT_EQ(pasted.size(), 1u);
        ASSERT_EQ(lfs::vis::op::undoHistory().undoCount(), 1u);
        const auto* pasted_root = scene.getNode(pasted.front());
        ASSERT_NE(pasted_root, nullptr);
        ASSERT_EQ(pasted_root->type, NodeType::GROUP);
        ASSERT_EQ(pasted_root->children.size(), 3u);
        EXPECT_EQ(pasted_root->local_transform.get(), left_transform);
        EXPECT_NE(pasted_root->uuid, scene.getNodeById(left)->uuid);
        EXPECT_NE(pasted_root->name, scene.getNodeById(left)->name);
        for (size_t i = 0; i < pasted_root->children.size(); ++i) {
            const auto* source_child = scene.getNodeById(scene.getNodeById(left)->children[i]);
            const auto* pasted_child = scene.getNodeById(pasted_root->children[i]);
            ASSERT_NE(source_child, nullptr);
            ASSERT_NE(pasted_child, nullptr);
            EXPECT_EQ(pasted_child->type, source_child->type);
            EXPECT_EQ(pasted_child->local_transform.get(), source_child->local_transform.get());
            EXPECT_NE(pasted_child->uuid, source_child->uuid);
            EXPECT_EQ(pasted_child->name, source_child->name + " 1");
            if (source_child->type == NodeType::GROUP) {
                ASSERT_EQ(pasted_child->children.size(), source_child->children.size());
                for (size_t j = 0; j < source_child->children.size(); ++j) {
                    const auto* source_grandchild = scene.getNodeById(source_child->children[j]);
                    const auto* pasted_grandchild = scene.getNodeById(pasted_child->children[j]);
                    ASSERT_NE(source_grandchild, nullptr);
                    ASSERT_NE(pasted_grandchild, nullptr);
                    EXPECT_EQ(pasted_grandchild->type, source_grandchild->type);
                    EXPECT_EQ(pasted_grandchild->local_transform.get(), source_grandchild->local_transform.get());
                    EXPECT_NE(pasted_grandchild->uuid, source_grandchild->uuid);
                    EXPECT_EQ(pasted_grandchild->name, source_grandchild->name + " 1");
                }
            }
        }

        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_), before);
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteNestedNodesPreservesCopyTimeWorldTransform) {
        seed_scene();
        auto& scene = manager_->getScene();
        const auto parent = scene.getNodeIdByName("left");
        const auto nested = scene.getNodeIdByName("nested");
        const auto leaf = scene.getNodeIdByName("c");
        const auto parent_transform =
            glm::translate(glm::mat4(1.f), glm::vec3(4.f, -3.f, 2.f)) *
            glm::rotate(glm::mat4(1.f), 0.6f, glm::vec3(0.f, 1.f, 0.f)) *
            glm::scale(glm::mat4(1.f), glm::vec3(-2.f, 3.f, 0.5f));
        scene.setNodeTransform(parent, parent_transform);
        scene.setNodeTransform(nested, glm::translate(glm::mat4(1.f), glm::vec3(1.f, 2.f, 3.f)));
        scene.setNodeTransform(leaf, glm::rotate(glm::mat4(1.f), 0.3f, glm::vec3(1.f, 0.f, 0.f)));
        for (const auto source : {leaf, nested}) {
            const auto expected = scene.getWorldTransform(source);
            const auto child_local = scene.getNodeById(leaf)->local_transform.get();
            manager_->selectNode(source);
            ASSERT_TRUE(manager_->copySelectedNodes());
            scene.setNodeTransform(parent, glm::translate(parent_transform, glm::vec3(9.f, 0.f, 0.f)));
            const auto before = scene_state(*manager_);
            const auto pasted = manager_->pasteNodes();
            ASSERT_EQ(pasted.size(), 1u);
            const auto* root = scene.getNode(pasted.front());
            ASSERT_NE(root, nullptr);
            EXPECT_EQ(root->parent_id, lfs::core::NULL_NODE);
            EXPECT_EQ(root->local_transform.get(), expected);
            if (source == nested) {
                ASSERT_EQ(root->children.size(), 1u);
                EXPECT_EQ(scene.getNodeById(root->children.front())->local_transform.get(), child_local);
            }
            const auto uuid = root->uuid;
            ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
            EXPECT_EQ(scene_state(*manager_), before);
            ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
            ASSERT_NE(scene.getNodeByUuid(uuid), nullptr);
            EXPECT_EQ(scene.getWorldTransform(scene.getNodeByUuid(uuid)->id), expected);
            check_scene_invariants(*manager_);
        }
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteNestedGroupWithIdentityWorldTransform) {
        seed_scene();
        auto& scene = manager_->getScene();
        const auto parent = scene.getNodeIdByName("left");
        const auto nested = scene.getNodeIdByName("nested");
        scene.setNodeTransform(parent, glm::translate(glm::mat4(1.f), glm::vec3(4.f, 0.f, 0.f)));
        scene.setNodeTransform(nested, glm::translate(glm::mat4(1.f), glm::vec3(-4.f, 0.f, 0.f)));
        ASSERT_EQ(scene.getWorldTransform(nested), glm::mat4(1.f));
        manager_->selectNode(nested);
        ASSERT_TRUE(manager_->copySelectedNodes());
        const auto pasted = manager_->pasteNodes();
        ASSERT_EQ(pasted.size(), 1u);
        EXPECT_EQ(scene.getNode(pasted.front())->local_transform.get(), glm::mat4(1.f));
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteMultipleNestedNodesKeepsRelativeWorldPlacement) {
        seed_scene();
        auto& scene = manager_->getScene();
        const auto parent = scene.getNodeIdByName("left");
        scene.setNodeTransform(parent, glm::translate(glm::mat4(1.f), glm::vec3(5.f, 2.f, -3.f)));
        const auto nested = scene.getNodeIdByName("nested");
        scene.setNodeTransform(nested, glm::rotate(glm::mat4(1.f), 0.4f, glm::vec3(0.f, 0.f, 1.f)));
        scene.setNodeTransform(scene.getNodeIdByName("c"),
                               glm::translate(glm::mat4(1.f), glm::vec3(1.f, 2.f, 3.f)));
        const auto expected_a = scene.getWorldTransform(scene.getNodeIdByName("a"));
        const auto expected_c = scene.getWorldTransform(scene.getNodeIdByName("c"));
        manager_->selectNodes({"a", "c"});
        ASSERT_TRUE(manager_->copySelectedNodes());
        ASSERT_TRUE(manager_->removeNodeWithResult(parent));
        const auto before = scene_state(*manager_);
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto pasted = manager_->pasteNodes();
            ASSERT_EQ(pasted.size(), 2u);
            bool found_a = false;
            bool found_c = false;
            for (const auto& name : pasted) {
                const auto* node = scene.getNode(name);
                ASSERT_NE(node, nullptr);
                EXPECT_EQ(node->parent_id, lfs::core::NULL_NODE);
                const auto world = scene.getWorldTransform(node->id);
                found_a = found_a || world == expected_a;
                found_c = found_c || world == expected_c;
            }
            EXPECT_TRUE(found_a);
            EXPECT_TRUE(found_c);
            ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
            EXPECT_EQ(scene_state(*manager_), before);
        }
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteNestedGroupPreservesSingularWorldTransform) {
        seed_scene();
        auto& scene = manager_->getScene();
        const auto parent = scene.getNodeIdByName("left");
        const auto nested = scene.getNodeIdByName("nested");
        scene.setNodeTransform(parent, glm::scale(glm::mat4(1.f), glm::vec3(0.f, -2.f, 3.f)));
        scene.setNodeTransform(nested, glm::translate(glm::mat4(1.f), glm::vec3(1.f, 2.f, 3.f)));
        const auto expected = scene.getWorldTransform(nested);
        const auto expected_child = scene.getWorldTransform(scene.getNodeIdByName("c"));
        manager_->selectNode(nested);
        ASSERT_TRUE(manager_->copySelectedNodes());
        const auto pasted = manager_->pasteNodes();
        ASSERT_EQ(pasted.size(), 1u);
        const auto* root = scene.getNode(pasted.front());
        EXPECT_EQ(scene.getWorldTransform(root->id), expected);
        ASSERT_EQ(root->children.size(), 1u);
        EXPECT_EQ(scene.getWorldTransform(root->children.front()), expected_child);
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteGroupHierarchyCanBeRepeatedAfterSourceDelete) {
        seed_scene();
        const auto& scene = manager_->getScene();
        const NodeId left = scene.getNodeIdByName("left");
        manager_->selectNode(left);
        ASSERT_TRUE(manager_->copySelectedNodes());
        ASSERT_EQ(manager_->pasteNodes().size(), 1u);
        ASSERT_EQ(manager_->pasteNodes().size(), 1u);
        ASSERT_TRUE(manager_->removeNodeWithResult(left));
        ASSERT_EQ(manager_->pasteNodes().size(), 1u);
        check_scene_invariants(*manager_);
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteMeshBelowTransformedAncestorsPreservesWorldVertices) {
        auto& scene = manager_->getScene();
        auto& history = lfs::vis::op::undoHistory();
        for (const auto device : {Device::CPU, Device::GPU}) {
            for (const bool copy_group : {false, true}) {
                SCOPED_TRACE(copy_group ? "nested group" : "mesh directly");
                SCOPED_TRACE(device == Device::CPU ? "CPU" : "CUDA");
                manager_->clearSelection();
                history.clear();
                scene.clear();
                const auto outer = scene.addGroup("outer");
                const auto inner = scene.addGroup("inner", outer);
                auto mesh = std::make_shared<lfs::core::MeshData>();
                const std::vector<float> vertices{0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
                mesh->vertices = Tensor::from_vector(vertices, {3, 3}, device);
                mesh->indices = Tensor::from_vector(std::vector<int32_t>{0, 1, 2}, {1, 3}, device);
                const auto source = scene.addMesh("mesh", mesh, inner);
                const auto outer_transform =
                    glm::translate(glm::mat4(1.f), glm::vec3(4.f, -3.f, 2.f)) *
                    glm::rotate(glm::mat4(1.f), 0.6f, glm::vec3(0.f, 1.f, 0.f)) *
                    glm::scale(glm::mat4(1.f), glm::vec3(-2.f, 3.f, 0.5f));
                scene.setNodeTransform(outer, outer_transform);
                scene.setNodeTransform(inner,
                                       glm::translate(glm::mat4(1.f), glm::vec3(1.f, 2.f, -3.f)) *
                                           glm::rotate(glm::mat4(1.f), 0.3f, glm::vec3(1.f, 0.f, 0.f)));
                scene.setNodeTransform(source,
                                       glm::translate(glm::mat4(1.f), glm::vec3(-1.f, 0.5f, 2.f)) *
                                           glm::scale(glm::mat4(1.f), glm::vec3(0.5f, 2.f, 1.f)));
                const auto expected_world = scene.getWorldTransform(source);
                manager_->selectNode(copy_group ? inner : source);
                ASSERT_TRUE(manager_->copySelectedNodes());
                // Pasting must use copy-time placement even if an ancestor moves.
                scene.setNodeTransform(outer, glm::translate(outer_transform, glm::vec3(9.f, 1.f, -2.f)));
                const auto before = scene_state(*manager_);
                const auto history_before = history.undoCount();
                const auto pasted = manager_->pasteNodes();
                ASSERT_EQ(pasted.size(), 1u);
                ASSERT_EQ(history.undoCount(), history_before + 1);
                const auto* root = scene.getNode(pasted.front());
                ASSERT_NE(root, nullptr);
                EXPECT_EQ(root->parent_id, lfs::core::NULL_NODE);
                if (copy_group)
                    ASSERT_EQ(root->children.size(), 1u);
                const auto* copied = copy_group ? scene.getNodeById(root->children.front()) : root;
                ASSERT_NE(copied, nullptr);
                const auto uuid = copied->uuid;
                const auto verify_mesh = [&] {
                    const auto* node = scene.getNodeByUuid(uuid);
                    ASSERT_NE(node, nullptr);
                    ASSERT_NE(node->mesh, nullptr);
                    EXPECT_NE(node->mesh.get(), mesh.get());
                    EXPECT_EQ(node->mesh->vertices.device(), device);
                    const auto actual_vertices = node->mesh->vertices.cpu().to_vector();
                    ASSERT_EQ(actual_vertices, vertices);
                    const auto indices = node->mesh->indices.cpu();
                    ASSERT_EQ(indices.numel(), 3u);
                    for (int i = 0; i < 3; ++i)
                        EXPECT_EQ(indices.ptr<int32_t>()[i], i);
                    const auto world = scene.getWorldTransform(node->id);
                    for (size_t i = 0; i < vertices.size(); i += 3) {
                        const auto expected = expected_world * glm::vec4(vertices[i], vertices[i + 1], vertices[i + 2], 1.f);
                        const auto actual = world * glm::vec4(actual_vertices[i], actual_vertices[i + 1], actual_vertices[i + 2], 1.f);
                        for (int axis = 0; axis < 3; ++axis)
                            EXPECT_NEAR(actual[axis], expected[axis], 1e-5f);
                    }
                    check_scene_invariants(*manager_);
                };
                verify_mesh();
                for (int repeat = 0; repeat < 3; ++repeat) {
                    ASSERT_TRUE(history.undo().success);
                    EXPECT_EQ(scene_state(*manager_), before);
                    EXPECT_EQ(scene.getNodeByUuid(uuid), nullptr);
                    ASSERT_TRUE(history.redo().success);
                    verify_mesh();
                }
            }
        }
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteMixedGroupKeepsIndependentMeshPayloadsAndHistory) {
        seed_scene();
        auto& scene = manager_->getScene();
        const auto group = scene.getNodeIdByName("left");
        const auto nested = scene.getNodeIdByName("nested");
        auto mesh = std::make_shared<lfs::core::MeshData>();
        mesh->vertices = Tensor::from_vector({0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f}, {3, 3}, Device::CPU);
        mesh->indices = Tensor::from_vector(std::vector<int32_t>{0, 1, 2}, {1, 3}, Device::CPU);
        mesh->normals = Tensor::ones({3, 3}, Device::CPU);
        mesh->tangents = Tensor::ones({3, 4}, Device::CPU);
        mesh->texcoords = Tensor::ones({3, 2}, Device::CPU);
        mesh->colors = Tensor::ones({3, 4}, Device::CPU);
        mesh->materials.emplace_back();
        mesh->materials.back().name = "clipboard material";
        mesh->materials.back().roughness = 0.25f;
        mesh->materials.back().albedo_tex_path = "texture.png";
        mesh->submeshes.push_back({0, 3, 0});
        mesh->texture_images.push_back({{12, 34, 56, 255}, 1, 1, 4});
        const auto mesh_id = scene.addMesh("nested mesh", mesh, nested);
        const auto transform = glm::translate(glm::mat4(1.f), glm::vec3(2.f, 3.f, 4.f));
        scene.setNodeTransform(mesh_id, transform);
        scene.getNodeById(mesh_id)->visible.setQuiet(false);
        scene.getNodeById(mesh_id)->locked.setQuiet(true);
        manager_->selectNode(group);
        ASSERT_TRUE(manager_->copySelectedNodes());
        // The clipboard must own the values at copy time, not live source buffers.
        mesh->vertices.ptr<float>()[3] = 99.f;
        mesh->indices.ptr<int32_t>()[2] = 0;
        mesh->normals.ptr<float>()[0] = 99.f;
        mesh->materials.front().roughness = 0.9f;
        mesh->submeshes.front().index_count = 0;
        mesh->texture_images.front().pixels.front() = 99;

        const auto before = scene_state(*manager_);
        const auto pasted = manager_->pasteNodes();
        ASSERT_EQ(pasted.size(), 1u);
        const auto* copied = scene.getNode("nested mesh 1");
        ASSERT_NE(copied, nullptr);
        ASSERT_NE(copied->mesh, nullptr);
        const auto copied_uuid = copied->uuid;
        EXPECT_EQ(scene.getNodeById(copied->parent_id)->name, "nested 1");
        EXPECT_EQ(copied->local_transform.get(), transform);
        EXPECT_FALSE(static_cast<bool>(copied->visible));
        EXPECT_TRUE(static_cast<bool>(copied->locked));
        EXPECT_NE(copied->mesh->id(), mesh->id());
        EXPECT_EQ(copied->mesh->vertices.to_vector(), (std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0}));
        EXPECT_EQ(copied->mesh->indices.cpu().ptr<int32_t>()[2], 2);
        EXPECT_EQ(copied->mesh->normals.to_vector(), std::vector<float>(9, 1.f));
        EXPECT_EQ(copied->mesh->tangents.to_vector(), std::vector<float>(12, 1.f));
        EXPECT_EQ(copied->mesh->texcoords.to_vector(), std::vector<float>(6, 1.f));
        EXPECT_EQ(copied->mesh->colors.to_vector(), std::vector<float>(12, 1.f));
        ASSERT_EQ(copied->mesh->materials.size(), 1u);
        EXPECT_EQ(copied->mesh->materials.front().name, "clipboard material");
        EXPECT_FLOAT_EQ(copied->mesh->materials.front().roughness, 0.25f);
        EXPECT_EQ(copied->mesh->materials.front().albedo_tex_path, "texture.png");
        ASSERT_EQ(copied->mesh->submeshes.size(), 1u);
        EXPECT_EQ(copied->mesh->submeshes.front().index_count, 3u);
        ASSERT_EQ(copied->mesh->texture_images.size(), 1u);
        EXPECT_EQ(copied->mesh->texture_images.front().pixels, (std::vector<uint8_t>{12, 34, 56, 255}));
        EXPECT_EQ(scene.getNode("a 1")->model->size(), 2);
        EXPECT_EQ(scene.getNode("c 1")->model->size(), 2);
        ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
        EXPECT_EQ(scene_state(*manager_), before);
        ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
        ASSERT_NE(scene.getNodeByUuid(copied_uuid), nullptr);
        EXPECT_EQ(scene.getNodeByUuid(copied_uuid)->mesh->texture_images.front().pixels.front(), 12);

        scene.getNodeByUuid(copied_uuid)->mesh->vertices.ptr<float>()[3] = 42.f;
        scene.getNodeByUuid(copied_uuid)->mesh->texture_images.front().pixels.front() = 42;
        scene.removeNodeById(group);
        ASSERT_EQ(manager_->pasteNodes().size(), 1u);
        const auto* repeated = scene.getNode("nested mesh");
        ASSERT_NE(repeated, nullptr);
        ASSERT_NE(repeated->mesh, nullptr);
        EXPECT_EQ(repeated->mesh->vertices.to_vector(), (std::vector<float>{0, 0, 0, 1, 0, 0, 0, 1, 0}));
        check_scene_invariants(*manager_);
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteStandaloneMeshWithoutOptionalAttributesRemainsIndependent) {
        auto& scene = manager_->getScene();
        auto mesh = std::make_shared<lfs::core::MeshData>();
        mesh->vertices = Tensor::ones({3, 3}, Device::CPU);
        mesh->indices = Tensor::from_vector(std::vector<int32_t>{0, 1, 2}, {1, 3}, Device::CPU);
        manager_->selectNode(scene.addMesh("mesh", mesh));
        ASSERT_TRUE(manager_->copySelectedNodes());
        mesh->vertices = Tensor::zeros({3, 3}, Device::CPU);
        const auto first = manager_->pasteNodes();
        ASSERT_EQ(first.size(), 1u);
        const auto* copied = scene.getNode(first.front());
        ASSERT_NE(copied->mesh, nullptr);
        EXPECT_EQ(copied->mesh->vertices.to_vector(), std::vector<float>(9, 1.f));
        EXPECT_FALSE(copied->mesh->has_normals());
        EXPECT_FALSE(copied->mesh->has_tangents());
        EXPECT_FALSE(copied->mesh->has_texcoords());
        EXPECT_FALSE(copied->mesh->has_colors());
        copied->mesh->vertices = Tensor::zeros({3, 3}, Device::CPU);
        const auto second = manager_->pasteNodes();
        ASSERT_EQ(second.size(), 1u);
        EXPECT_EQ(scene.getNode(second.front())->mesh->vertices.to_vector(), std::vector<float>(9, 1.f));
    }

    TEST_F(SceneGraphFuzzTest, CopyPasteMeshOnlyGroupKeepsDeviceAndIndependentStorage) {
        auto& scene = manager_->getScene();
        for (const auto device : {Device::CPU, Device::GPU}) {
            const auto group = scene.addGroup(device == Device::CPU ? "cpu group" : "gpu group");
            auto mesh = std::make_shared<lfs::core::MeshData>();
            mesh->vertices = Tensor::ones({3, 3}, device);
            mesh->indices = Tensor::from_vector(std::vector<int32_t>{0, 1, 2}, {1, 3}, device);
            const auto source = scene.addMesh(device == Device::CPU ? "cpu mesh" : "gpu mesh", mesh, group);
            manager_->selectNode(group);
            ASSERT_TRUE(manager_->copySelectedNodes());
            const auto first = manager_->pasteNodes();
            ASSERT_EQ(first.size(), 1u);
            const auto* root = scene.getNode(first.front());
            ASSERT_EQ(root->children.size(), 1u);
            const auto* copied = scene.getNodeById(root->children.front());
            ASSERT_NE(copied->mesh, nullptr);
            EXPECT_EQ(copied->mesh->vertices.device(), device);
            EXPECT_NE(copied->mesh->vertices.ptr<float>(), mesh->vertices.ptr<float>());
            EXPECT_NE(copied->mesh->indices.ptr<int32_t>(), mesh->indices.ptr<int32_t>());
            EXPECT_EQ(copied->mesh->vertices.cpu().to_vector(), std::vector<float>(9, 1.f));
            EXPECT_NE(copied->mesh->id(), mesh->id());
            ASSERT_TRUE(manager_->removeNodeWithResult(source));
            ASSERT_EQ(manager_->pasteNodes().size(), 1u);
            check_scene_invariants(*manager_);
        }
    }

    TEST_F(SceneGraphFuzzTest, MergeBakesChildWorldTransforms) {
        auto& scene = manager_->getScene();
        const NodeId group = scene.addGroup("merge");
        const NodeId child = scene.addSplat("child", make_cpu_splat(2, 3.0f), group);
        ASSERT_NE(group, lfs::core::NULL_NODE);
        ASSERT_NE(child, lfs::core::NULL_NODE);
        scene.setNodeTransform(group, glm::translate(glm::mat4(1.0f), glm::vec3(5.0f, 2.0f, -1.0f)));
        scene.setNodeTransform(child, glm::translate(glm::mat4(1.0f), glm::vec3(-2.0f, 4.0f, 3.0f)));

        const auto before = scene.getWorldTransform(child);
        const auto source = scene.getNodeById(child)->model->means_raw().cpu().to_vector();
        std::vector<float> expected;
        for (size_t row = 0; row < 2; ++row) {
            const glm::vec4 world = before * glm::vec4(source[row * 3], source[row * 3 + 1], source[row * 3 + 2], 1.0f);
            expected.insert(expected.end(), {world.x, world.y, world.z});
        }

        ASSERT_EQ(manager_->mergeGroupNode(group), "merge");
        const auto* merged = scene.getNode("merge");
        ASSERT_NE(merged, nullptr);
        const auto actual = merged->model->means_raw().cpu().to_vector();
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], 1e-4f);
    }

    TEST_F(SceneGraphFuzzTest, MergeIncludesHiddenChildModels) {
        auto& scene = manager_->getScene();
        const NodeId group = scene.addGroup("merge_hidden");
        const NodeId visible_a = scene.addSplat("visible_a", make_cpu_splat(1, 1.0f), group);
        const NodeId hidden = scene.addSplat("hidden", make_cpu_splat(2, 10.0f), group);
        const NodeId visible_b = scene.addSplat("visible_b", make_cpu_splat(3, 20.0f), group);
        ASSERT_NE(group, lfs::core::NULL_NODE);
        ASSERT_NE(visible_a, lfs::core::NULL_NODE);
        ASSERT_NE(hidden, lfs::core::NULL_NODE);
        ASSERT_NE(visible_b, lfs::core::NULL_NODE);
        scene.setNodeVisibility(hidden, false);

        ASSERT_EQ(manager_->mergeGroupNode(group), "merge_hidden");
        const auto* merged = scene.getNode("merge_hidden");
        ASSERT_NE(merged, nullptr);
        ASSERT_NE(merged->model, nullptr);
        EXPECT_EQ(merged->model->size(), 6);
        const auto means = merged->model->means_raw().cpu().to_vector();
        ASSERT_EQ(means.size(), 18u);
        EXPECT_FLOAT_EQ(means[0], 1.0f);
        EXPECT_FLOAT_EQ(means[3], 10.0f);
        EXPECT_FLOAT_EQ(means[6], 11.0f);
        EXPECT_FLOAT_EQ(means[9], 20.0f);
        EXPECT_FLOAT_EQ(means[15], 22.0f);
    }

    TEST_F(SceneGraphFuzzTest, LockedNodeRejectsTransformMoveDeleteAndDuplicate) {
        seed_scene();
        auto& scene = manager_->getScene();
        const NodeId locked = scene.getNodeIdByName("a");
        const NodeId destination = scene.getNodeIdByName("right");
        const auto before_transform = scene.getNodeTransform(locked);
        const auto before_parent = scene.getNodeById(locked)->parent_id;
        const size_t before_count = scene.getNodeCount();
        scene.setNodeLocked("a", true);

        EXPECT_FALSE(manager_->setNodeTransform("a", glm::translate(glm::mat4(1.0f), glm::vec3(4.0f))));
        EXPECT_FALSE(manager_->moveNode(locked, destination, 0));
        EXPECT_FALSE(manager_->reparentNode(locked, lfs::core::NULL_NODE));
        const auto delete_result = manager_->removeNodeWithResult(locked);
        ASSERT_FALSE(delete_result);
        EXPECT_NE(delete_result.error().find("node is locked"), std::string::npos);
        EXPECT_TRUE(manager_->duplicateNodeTree(locked).empty());
        EXPECT_EQ(scene.getNodeCount(), before_count);
        EXPECT_EQ(scene.getNodeById(locked)->parent_id, before_parent);
        EXPECT_EQ(scene.getNodeTransform(locked), before_transform);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphFuzzTest, RenameRejectsExistingName) {
        auto& scene = manager_->getScene();
        const NodeId first = scene.addSplat("first", make_cpu_splat(1, 0.0f));
        const NodeId second = scene.addSplat("second", make_cpu_splat(1, 1.0f));
        ASSERT_NE(first, lfs::core::NULL_NODE);
        ASSERT_NE(second, lfs::core::NULL_NODE);

        EXPECT_FALSE(manager_->renameNode(first, "second"));
        EXPECT_NE(scene.getNode("first"), nullptr);
        EXPECT_NE(scene.getNode("second"), nullptr);
        EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    }

    TEST_F(SceneGraphFuzzTest, SeededOperationSequencesPreserveSceneInvariants) {
        constexpr int seed_count = 200;
        constexpr int operations_per_seed = 60;
        struct UndoFrame {
            std::string before;
            std::string after;
            std::string before_graph;
            std::string after_graph;
            std::unordered_map<lfs::core::Uuid, NodeId> before_ids;
            std::unordered_map<lfs::core::Uuid, NodeId> after_ids;
            int kind = -1;
            bool stable_common_ids = false;
        };
        for (int seed = 0; seed < seed_count; ++seed) {
            manager_->clearSelection();
            manager_->getScene().clear();
            lfs::vis::op::undoHistory().clear();
            seed_scene();
            std::mt19937 rng(static_cast<uint32_t>(0x51CE'0000u + seed));
            std::vector<UndoFrame> undo_frames;
            std::vector<UndoFrame> redo_frames;

            for (int operation = 0; operation < operations_per_seed; ++operation) {
                auto nodes = manager_->getScene().getNodes();
                reseed_if_empty(undo_frames.size(), redo_frames.size());
                nodes = manager_->getScene().getNodes();
                const auto pick = [&](const bool group_only = false) -> const lfs::core::SceneNode* {
                    std::vector<const lfs::core::SceneNode*> candidates;
                    for (const auto* node : nodes)
                        if (node && (!group_only || node->type == NodeType::GROUP))
                            candidates.push_back(node);
                    return candidates.empty() ? nullptr : candidates[rng() % candidates.size()];
                };

                std::string before = scene_state(*manager_);
                std::string before_graph = scene_state(*manager_, false);
                auto before_ids = node_ids_by_uuid(*manager_);
                const size_t undo_before = lfs::vis::op::undoHistory().undoCount();
                const int kind = static_cast<int>(rng() % 18);
                bool changed = false;
                bool history_candidate = false;
                bool history_navigation = false;
                bool untracked_mutation = false;
                std::string operation_error;
                switch (kind) {
                case 0:
                    changed = !manager_->addGroupNode(std::format("g_{}_{}", seed, operation)).empty();
                    history_candidate = changed;
                    break;
                case 1: {
                    const auto* node = pick();
                    changed = node && !manager_->duplicateNodeTree(node->id).empty();
                    history_candidate = changed;
                    break;
                }
                case 2: {
                    const auto* node = pick();
                    if (node) {
                        if ((rng() & 1u) != 0 && nodes.size() > 1) {
                            const auto* other = nodes[rng() % nodes.size()];
                            changed = other != node && manager_->renameNode(node->id, other->name);
                        } else {
                            changed = manager_->renameNode(node->id, std::format("r_{}_{}", seed, operation));
                        }
                    }
                    history_candidate = changed;
                    break;
                }
                case 3: {
                    const auto* node = pick();
                    if (node) {
                        const auto destination_kind = rng() % 4;
                        NodeId destination = lfs::core::NULL_NODE;
                        if (destination_kind == 1) {
                            destination = node->id;
                        } else if (destination_kind == 2 && !nodes.empty()) {
                            destination = nodes[rng() % nodes.size()]->id;
                        } else if (destination_kind == 3) {
                            if (const auto* parent = pick(true))
                                destination = parent->id;
                        }
                        changed = manager_->reparentNode(node->id, destination);
                    }
                    history_candidate = changed;
                    break;
                }
                case 4: {
                    const auto* node = pick();
                    const auto* parent = (rng() & 1u) != 0 ? pick(true) : pick();
                    if (node && parent) {
                        const auto index_kind = rng() % 5;
                        const int index = index_kind == 0
                                              ? 0
                                          : index_kind == 1
                                              ? static_cast<int>(parent->children.size() / 2)
                                          : index_kind == 2
                                              ? static_cast<int>(parent->children.size())
                                          : index_kind == 3
                                              ? static_cast<int>(parent->children.size() + 3)
                                              : -1;
                        changed = manager_->moveNode(node->id, parent->id, index);
                    }
                    history_candidate = changed;
                    break;
                }
                case 5: {
                    std::vector<NodeId> candidates;
                    for (const auto* node : nodes)
                        if (node && node->type != NodeType::GROUP)
                            candidates.push_back(node->id);
                    if (candidates.size() >= 2) {
                        std::ranges::shuffle(candidates, rng);
                        changed = manager_->groupNodes({candidates[0], candidates[1]});
                        history_candidate = changed;
                    }
                    break;
                }
                case 6: {
                    const auto* group = pick(true);
                    changed = group && manager_->ungroupNode(group->id);
                    history_candidate = changed;
                    break;
                }
                case 7: {
                    const auto* node = pick();
                    if (node) {
                        manager_->setNodeVisibility(node->id, !static_cast<bool>(node->visible));
                        changed = true;
                        history_candidate = true;
                    }
                    break;
                }
                case 8: {
                    const auto* node = pick();
                    if (node) {
                        manager_->selectNodesById({node->id});
                        manager_->copySelectedNodes();
                        // Selecting the node is part of the delete command's
                        // pre-state, just like it is in the GUI.
                        before = scene_state(*manager_);
                        before_graph = scene_state(*manager_, false);
                        before_ids = node_ids_by_uuid(*manager_);
                        if ((rng() & 1u) != 0) {
                            const auto result = manager_->removeNodeWithResult(node->id);
                            changed = result.has_value();
                            history_candidate = changed;
                        } else {
                            changed = true;
                            untracked_mutation = true;
                        }
                    }
                    break;
                }
                case 9: {
                    if (manager_->hasClipboard()) {
                        changed = !manager_->pasteNodes().empty();
                        history_candidate = changed;
                    }
                    break;
                }
                case 10: {
                    const auto* group = pick(true);
                    if (group) {
                        changed = !manager_->mergeGroupNode(group->id).empty();
                        history_candidate = changed;
                    }
                    break;
                }
                case 11: {
                    const auto* node = pick();
                    if (node) {
                        auto transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, -2.0f, 0.5f));
                        transform = glm::rotate(transform, 0.2f, glm::vec3(0.0f, 1.0f, 0.0f));
                        transform = glm::scale(transform, glm::vec3(1.2f, 0.8f, 1.1f));
                        manager_->setNodeTransform(node->name, transform);
                        changed = true;
                        untracked_mutation = true;
                    }
                    break;
                }
                case 12: {
                    auto& scene = manager_->getScene();
                    const size_t capacity = scene.getSelectionCapacity(lfs::core::SelectionDomain::Splat);
                    if (capacity > 0) {
                        std::vector<bool> mask(capacity, false);
                        mask[rng() % capacity] = true;
                        scene.setSelectionMask(
                            std::make_shared<Tensor>(Tensor::from_vector(mask, {capacity}, Device::GPU)));
                        // Installing this mask is part of the operation. A
                        // failed delete must preserve the state after this
                        // intentional selection change.
                        before = scene_state(*manager_);
                        const auto result = manager_->softDeleteSelectedGaussians();
                        if (!result)
                            operation_error = result.error();
                        changed = result.has_value();
                        untracked_mutation = changed;
                    }
                    break;
                }
                case 13:
                    history_navigation = true;
                    if (!undo_frames.empty() && lfs::vis::op::undoHistory().canUndo() &&
                        (redo_frames.empty() || (rng() & 1u) == 0)) {
                        const auto frame = undo_frames.back();
                        const auto replay_ids = node_ids_by_uuid(*manager_);
                        const auto result = lfs::vis::op::undoHistory().undo();
                        ASSERT_TRUE(result.success)
                            << result.error << " seed=" << seed << " operation=" << operation
                            << " kind=" << frame.kind;
                        EXPECT_EQ(scene_state(*manager_, false), frame.before_graph)
                            << "seed=" << seed << " operation=" << operation << " kind=" << frame.kind;
                        if (frame.stable_common_ids)
                            expect_common_node_ids(*manager_, replay_ids, frame.before_ids,
                                                   seed, operation, frame.kind);
                        undo_frames.pop_back();
                        redo_frames.push_back(frame);
                    } else if (!redo_frames.empty() && lfs::vis::op::undoHistory().canRedo()) {
                        const auto frame = redo_frames.back();
                        const auto replay_ids = node_ids_by_uuid(*manager_);
                        const auto result = lfs::vis::op::undoHistory().redo();
                        ASSERT_TRUE(result.success)
                            << result.error << " seed=" << seed << " operation=" << operation
                            << " kind=" << frame.kind;
                        EXPECT_EQ(scene_state(*manager_, false), frame.after_graph)
                            << "seed=" << seed << " operation=" << operation << " kind=" << frame.kind;
                        if (frame.stable_common_ids)
                            expect_common_node_ids(*manager_, replay_ids, frame.after_ids,
                                                   seed, operation, frame.kind);
                        redo_frames.pop_back();
                        undo_frames.push_back(frame);
                    }
                    break;
                case 14: {
                    if (nodes.size() >= 2) {
                        const auto* first = nodes[rng() % nodes.size()];
                        const auto* second = nodes[rng() % nodes.size()];
                        if (first != second) {
                            const auto result = manager_->removeNodesByIdsWithResult(
                                {first->id, second->id}, (rng() & 1u) != 0);
                            changed = static_cast<bool>(result);
                            history_candidate = changed;
                        }
                    }
                    break;
                }
                case 15: {
                    const auto* parent = (rng() & 1u) != 0 ? pick() : nullptr;
                    changed = manager_->getScene().addSplat(
                                  std::format("s_{}_{}", seed, operation),
                                  make_cuda_splat(1 + rng() % 3, static_cast<float>(operation)),
                                  parent ? parent->id : lfs::core::NULL_NODE) !=
                              lfs::core::NULL_NODE;
                    untracked_mutation = changed;
                    break;
                }
                case 16: {
                    const size_t removed = manager_->applyDeleted();
                    changed = removed > 0;
                    untracked_mutation = changed;
                    break;
                }
                case 17: {
                    const auto* node = pick();
                    if (node && node->type == NodeType::SPLAT && node->model && node->model->size() > 0) {
                        const auto options = lfs::vis::op::SceneGraphCaptureOptions{
                            .mode = lfs::vis::op::SceneGraphCaptureMode::FULL,
                            .include_selected_nodes = false,
                            .include_scene_context = false,
                        };
                        auto payload_before = lfs::vis::op::SceneGraphPatchEntry::captureStateByIds(
                            *manager_, manager_->getScene().getRootNodes(), options);
                        std::vector<bool> mask(static_cast<size_t>(node->model->size()), false);
                        mask[rng() % mask.size()] = true;
                        const auto mask_tensor = Tensor::from_vector(
                                                     mask, {mask.size()}, Device::CPU)
                                                     .to(node->model->means_raw().device());
                        node->model->soft_delete(mask_tensor);
                        manager_->getScene().markPayloadDiverged(node->id);
                        manager_->getScene().notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
                        auto payload_after = lfs::vis::op::SceneGraphPatchEntry::captureStateByIds(
                            *manager_, manager_->getScene().getRootNodes(), options);
                        lfs::vis::op::undoHistory().push(std::make_unique<lfs::vis::op::SceneGraphPatchEntry>(
                            *manager_,
                            "Fuzz Payload Mutation",
                            std::move(payload_before),
                            std::move(payload_after)));
                        changed = true;
                        history_candidate = true;
                    }
                    break;
                }
                }

                check_scene_invariants(*manager_);
                const std::string after = scene_state(*manager_);
                const std::string after_graph = scene_state(*manager_, false);
                const auto after_ids = node_ids_by_uuid(*manager_);
                const size_t undo_after = lfs::vis::op::undoHistory().undoCount();
                if (!changed && !history_candidate && !history_navigation)
                    EXPECT_EQ(after, before)
                        << "seed=" << seed << " operation=" << operation << " kind=" << kind
                        << " error=" << operation_error;
                if (history_candidate && undo_after == undo_before + 1) {
                    undo_frames.push_back(UndoFrame{
                        .before = before,
                        .after = after,
                        .before_graph = before_graph,
                        .after_graph = after_graph,
                        .before_ids = before_ids,
                        .after_ids = after_ids,
                        .kind = kind,
                        // UUIDs are the history identity. Every UUID present in
                        // both snapshots must retain its live node ID; only
                        // nodes absent immediately before replay may receive
                        // fresh IDs.
                        .stable_common_ids = true,
                    });
                    redo_frames.clear();
                } else if (history_candidate && undo_after == undo_before && !undo_frames.empty()) {
                    // Property entries can coalesce with the previous history
                    // entry.  Keep the model of the history stack in sync with
                    // the merged entry instead of replaying the old after-state.
                    auto& frame = undo_frames.back();
                    frame.after = after;
                    frame.after_graph = after_graph;
                    frame.after_ids = after_ids;
                    frame.kind = kind;
                    redo_frames.clear();
                }
                if (untracked_mutation) {
                    undo_frames.clear();
                    redo_frames.clear();
                }
            }
        }
    }

} // namespace
