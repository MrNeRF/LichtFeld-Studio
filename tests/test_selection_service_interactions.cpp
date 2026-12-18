/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/selection_ops.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "input/input_controller.hpp"
#include "input/key_codes.hpp"
#include "internal/viewport.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/rendering_types.hpp"
#include "scene/scene_manager.hpp"
#include "selection/selection_service.hpp"
#include "tools/selection_tool.hpp"
#include "tools/tool_base.hpp"
#include "visualizer/app_store.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <vector>

using lfs::core::DataType;
using lfs::core::Device;
using lfs::core::Tensor;
using lfs::vis::InputController;
using lfs::vis::ToolContext;
using lfs::vis::input::ACTION_PRESS;
using lfs::vis::input::KEY_DELETE;
using lfs::vis::input::KEYMOD_NONE;
using lfs::vis::tools::SelectionTool;

namespace {

    Tensor make_uint8_mask(const std::vector<uint8_t>& values) {
        auto tensor = Tensor::empty({values.size()}, Device::CPU, DataType::UInt8);
        std::copy(values.begin(), values.end(), tensor.ptr<uint8_t>());
        return tensor.cuda();
    }

    std::shared_ptr<Tensor> make_screen_positions(const std::vector<float>& xy) {
        return std::make_shared<Tensor>(
            Tensor::from_vector(xy, {xy.size() / 2, size_t{2}}, Device::CUDA).to(DataType::Float32));
    }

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

    std::vector<uint8_t> selection_values(const lfs::vis::SceneManager& scene_manager) {
        const auto mask = scene_manager.getScene().getSelectionMask();
        if (!mask || !mask->is_valid()) {
            return {};
        }
        return mask->cpu().to_vector_uint8();
    }

    std::vector<bool> deleted_values(const lfs::core::SplatData& splat) {
        if (!splat.has_deleted_mask()) {
            return {};
        }
        return splat.deleted().cpu().to_vector_bool();
    }

} // namespace

TEST(SceneSelectionCountTest, SceneClearResetsTheCachedSelectionCount) {
    lfs::core::Scene scene;
    ASSERT_NE(scene.addSplat("selected", make_test_splat({
                                             0.0f,
                                             0.0f,
                                             0.0f,
                                             1.0f,
                                             0.0f,
                                             0.0f,
                                             2.0f,
                                             0.0f,
                                             0.0f,
                                             3.0f,
                                             0.0f,
                                             0.0f,
                                         })),
              lfs::core::NULL_NODE);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 1, 0, 0})));
    ASSERT_EQ(scene.selectedCount(), 2u);

    scene.clear();

    EXPECT_EQ(scene.getSelectionMask(), nullptr);
    EXPECT_EQ(scene.selectedCount(), 0u);
}

TEST(SceneSelectionCountTest, ModelCompactionRecountsTheResizedMask) {
    lfs::core::Scene scene;
    ASSERT_NE(scene.addSplat("selected", make_test_splat({
                                             0.0f,
                                             0.0f,
                                             0.0f,
                                             1.0f,
                                             0.0f,
                                             0.0f,
                                             2.0f,
                                             0.0f,
                                             0.0f,
                                             3.0f,
                                             0.0f,
                                             0.0f,
                                         })),
              lfs::core::NULL_NODE);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 0, 0, 1})));
    ASSERT_EQ(scene.selectedCount(), 2u);

    scene.replaceNodeModel("selected", make_test_splat({
                                           0.0f,
                                           0.0f,
                                           0.0f,
                                           1.0f,
                                           0.0f,
                                           0.0f,
                                       }));

    const auto mask = scene.getSelectionMask();
    ASSERT_NE(mask, nullptr);
    EXPECT_EQ(mask->numel(), 2u);
    EXPECT_EQ(mask->count_nonzero(), 1u);
    EXPECT_EQ(scene.selectedCount(), mask->count_nonzero());
}

TEST(SceneSelectionCountTest, RemovingSelectedNodeKeepsTheCountInSync) {
    lfs::core::Scene scene;
    const auto id = scene.addSplat("selected", make_test_splat({
                                                   0.0f,
                                                   0.0f,
                                                   0.0f,
                                                   1.0f,
                                                   0.0f,
                                                   0.0f,
                                               }));
    ASSERT_NE(id, lfs::core::NULL_NODE);
    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({1, 0})));
    ASSERT_EQ(scene.selectedCount(), 1u);

    scene.removeNodeById(id);

    EXPECT_EQ(scene.getSelectionMask(), nullptr);
    EXPECT_EQ(scene.selectedCount(), 0u);
}

TEST(SceneSelectionCountTest, DeferredAndOrdinarySelectionCountsMatchTheirMasks) {
    lfs::core::Scene scene;
    ASSERT_NE(scene.addSplat("selected", make_test_splat({
                                             0.0f,
                                             0.0f,
                                             0.0f,
                                             1.0f,
                                             0.0f,
                                             0.0f,
                                             2.0f,
                                             0.0f,
                                             0.0f,
                                             3.0f,
                                             0.0f,
                                             0.0f,
                                         })),
              lfs::core::NULL_NODE);
    scene.setSelection({0, 2});
    ASSERT_EQ(scene.selectedCount(), 2u);

    scene.setSelectionMaskDeferred(
        std::make_shared<Tensor>(make_uint8_mask({0, 0, 0, 1})), true, 2);
    const auto deferred_mask = scene.getSelectionMask();
    ASSERT_NE(deferred_mask, nullptr);
    EXPECT_EQ(scene.selectedCount(), deferred_mask->count_nonzero());

    scene.setSelectionMask(std::make_shared<Tensor>(make_uint8_mask({0, 1, 1, 0})));
    const auto ordinary_mask = scene.getSelectionMask();
    ASSERT_NE(ordinary_mask, nullptr);
    EXPECT_EQ(scene.selectedCount(), ordinary_mask->count_nonzero());
    scene.clearSelection();
    EXPECT_EQ(scene.selectedCount(), 0u);
}

TEST(SelectionMaskNormalizationTest, MatchesReferenceForSoftDeletedGroupedMillionRowScene) {
    constexpr size_t kRows = 1'000'000;
    lfs::core::Scene scene;
    auto model = make_test_splat(std::vector<float>(kRows * 3, 0.0f));
    ASSERT_NE(scene.addSplat("synthetic", std::move(model)), lfs::core::NULL_NODE);
    ASSERT_NE(scene.addSelectionGroup("Group 2", glm::vec3(0.0f)), 0);

    auto mask_cpu = Tensor::zeros({kRows}, Device::CPU, DataType::UInt8);
    auto deleted_cpu = Tensor::zeros({kRows}, Device::CPU, DataType::Bool);
    auto* const mask_data = mask_cpu.ptr<uint8_t>();
    auto* const deleted_data = deleted_cpu.ptr<bool>();
    for (size_t i = 0; i < kRows; ++i) {
        mask_data[i] = (i % 3 == 0) ? 1 : ((i % 3 == 1) ? 2 : 0);
        deleted_data[i] = (i % 7 == 0);
    }

    auto* const node = scene.getNode("synthetic");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    ASSERT_TRUE(node->model->soft_delete(deleted_cpu.cuda()).is_valid());

    const auto input = mask_cpu.cuda();
    const auto live = node->model->deleted().logical_not().to(Device::CUDA).to(DataType::UInt8);
    const auto expected = input.where(
        live.ne(0), Tensor::zeros({kRows}, Device::CUDA, DataType::UInt8));
    const auto expected_count = expected.count_nonzero();

    scene.setSelectionMask(std::make_shared<Tensor>(input));
    const auto actual = scene.getSelectionMask();
    ASSERT_NE(actual, nullptr);
    EXPECT_EQ(actual->cpu().to_vector_uint8(), expected.cpu().to_vector_uint8());
    EXPECT_EQ(scene.selectedCount(), expected_count);

    scene.updateSelectionGroupCounts();
    size_t expected_group_one = 0;
    size_t expected_group_two = 0;
    for (size_t i = 0; i < kRows; ++i) {
        if (deleted_data[i]) {
            continue;
        }
        if (mask_data[i] == 1) {
            ++expected_group_one;
        } else if (mask_data[i] == 2) {
            ++expected_group_two;
        }
    }
    EXPECT_EQ(scene.getSelectionGroup(1)->count, expected_group_one);
    EXPECT_EQ(scene.getSelectionGroup(2)->count, expected_group_two);
}

class SelectionServiceInteractionsTest : public ::testing::Test {
protected:
    void SetUp() override {
        lfs::event::EventBridge::instance().clear_all();
        lfs::vis::services().clear();
        lfs::vis::op::undoHistory().clear();

        scene_manager_ = std::make_unique<lfs::vis::SceneManager>();
        rendering_manager_ = std::make_unique<lfs::vis::RenderingManager>();
        lfs::vis::services().set(scene_manager_.get());
        lfs::vis::services().set(rendering_manager_.get());

        scene_manager_->getScene().addSplat(
            "test",
            make_test_splat({
                0.0f,
                0.0f,
                0.0f,
                1.0f,
                0.0f,
                0.0f,
            }));

        scene_manager_->initSelectionService();
        service_ = scene_manager_->getSelectionService();
        service_->setTestingViewport({
            .x = 0.0f,
            .y = 0.0f,
            .width = 100.0f,
            .height = 100.0f,
            .render_width = 100,
            .render_height = 100,
        });
    }

    void TearDown() override {
        lfs::event::EventBridge::instance().clear_all();
        lfs::vis::services().clear();
        rendering_manager_.reset();
        scene_manager_.reset();
        lfs::vis::op::undoHistory().clear();
    }

    void set_initial_selection(const std::vector<uint8_t>& values) {
        scene_manager_->getScene().setSelectionMask(std::make_shared<Tensor>(make_uint8_mask(values)));
    }

    std::unique_ptr<lfs::vis::SceneManager> scene_manager_;
    std::unique_ptr<lfs::vis::RenderingManager> rendering_manager_;
    lfs::vis::SelectionService* service_ = nullptr;
};

TEST_F(SelectionServiceInteractionsTest, RevealBlocksRectangleSelectionForMovedOrShrunkSplats) {
    scene_manager_->selectNode("test");
    service_->setTestingScreenPositions(make_screen_positions({10.0f, 10.0f, 80.0f, 80.0f}));
    set_initial_selection({0, 1});

    for (const int effect : {1, 2, 3, 4, 5, 6, 7, 8, 10}) {
        SCOPED_TRACE(effect);
        rendering_manager_->setSequencerReveal(lfs::rendering::GaussianRevealState{
            .progress = 0.5f,
            .effect = effect});

        const auto result = service_->selectRect(
            0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace);
        EXPECT_FALSE(result.success);
        EXPECT_EQ(result.affected_count, 0u);
        EXPECT_FALSE(service_->beginInteractiveSelection(
            lfs::vis::SelectionShape::Rectangle, lfs::vis::SelectionMode::Replace,
            {0.0f, 0.0f}, 0.0f));
        EXPECT_FALSE(service_->isInteractiveSelectionActive());
        EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
    }
}

TEST_F(SelectionServiceInteractionsTest, RevealAllowsRectangleSelectionForColorOnlyEffectsOrNoClip) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    scene_manager_->selectNode("test");
    service_->setTestingScreenPositions(make_screen_positions({10.0f, 10.0f, 80.0f, 80.0f}));

    for (const int effect : {9, 11, 0}) {
        SCOPED_TRACE(effect);
        if (effect == 0) {
            rendering_manager_->setSequencerReveal(std::nullopt);
        } else {
            rendering_manager_->setSequencerReveal(lfs::rendering::GaussianRevealState{
                .progress = 0.5f,
                .effect = effect});
        }
        set_initial_selection({0, 1});
        const auto result = service_->selectRect(
            0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
        ASSERT_TRUE(result.success) << result.error;
        EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
        ASSERT_TRUE(service_->beginInteractiveSelection(
            lfs::vis::SelectionShape::Rectangle, lfs::vis::SelectionMode::Replace,
            {0.0f, 0.0f}, 0.0f));
        service_->cancelInteractiveSelection();
    }
}

TEST_F(SelectionServiceInteractionsTest, DeleteInSelectionToolDoesNotRemoveNodeWithoutGaussianSelection) {
    const auto node_id = scene_manager_->getScene().getNodeIdByName("test");
    ASSERT_NE(node_id, lfs::core::NULL_NODE);
    scene_manager_->selectNode("test");
    ASSERT_FALSE(scene_manager_->getScene().hasSelection());

    Viewport viewport(100, 100);
    ToolContext context(rendering_manager_.get(), scene_manager_.get(), &viewport, nullptr);
    InputController controller(nullptr, viewport);
    auto selection_tool = std::make_shared<SelectionTool>();
    selection_tool->setEnabled(true);
    controller.setSelectionTool(selection_tool);
    controller.setToolContext(&context);

    controller.handleKey(KEY_DELETE, ACTION_PRESS, KEYMOD_NONE);

    EXPECT_NE(scene_manager_->getScene().getNodeById(node_id), nullptr);
}

TEST_F(SelectionServiceInteractionsTest, DeleteCommitsInteractiveSelectionThenDeletesOnlyThoseGaussians) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    scene_manager_->selectNode("test");
    service_->setTestingScreenPositions(make_screen_positions({10.0f, 10.0f, 80.0f, 80.0f}));
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({50.0f, 50.0f});
    ASSERT_TRUE(service_->isInteractiveSelectionActive());
    ASSERT_FALSE(scene_manager_->getScene().hasSelection());

    Viewport viewport(100, 100);
    ToolContext context(rendering_manager_.get(), scene_manager_.get(), &viewport, nullptr);
    InputController controller(nullptr, viewport);
    auto selection_tool = std::make_shared<SelectionTool>();
    selection_tool->setEnabled(true);
    controller.setSelectionTool(selection_tool);
    controller.setToolContext(&context);

    controller.handleKey(KEY_DELETE, ACTION_PRESS, KEYMOD_NONE);

    EXPECT_FALSE(service_->isInteractiveSelectionActive());
    const auto* node = scene_manager_->getScene().getNode("test");
    ASSERT_NE(node, nullptr);
    ASSERT_NE(node->model, nullptr);
    EXPECT_EQ(deleted_values(*node->model), (std::vector<bool>{true, false}));
}

TEST_F(SelectionServiceInteractionsTest, SelectionAfterVisibilityChangeUsesRefreshedSelectedNodeMask) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy",
        make_test_splat({
            2.0f,
            0.0f,
            0.0f,
            3.0f,
            0.0f,
            0.0f,
        }));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);

    scene_manager_->selectNodes({"copy"});
    EXPECT_EQ(scene_manager_->getSelectedNodeMask(), (std::vector<bool>{false, true}));

    const auto original_id = scene_manager_->getScene().getNodeIdByName("test");
    ASSERT_NE(original_id, lfs::core::NULL_NODE);
    scene_manager_->setNodeVisibility(original_id, false);

    const auto result = service_->applyMask(std::vector<uint8_t>{1, 0}, lfs::vis::SelectionMode::Replace);

    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 0, 1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, BrushAndLassoAcceptSelectedNodeInMultiSplatScene) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy",
        make_test_splat({
            2.0f,
            0.0f,
            0.0f,
            3.0f,
            0.0f,
            0.0f,
        }));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    scene_manager_->selectNodes({"test"});
    set_initial_selection({0, 0, 1, 0});
    service_->setTestingScreenPositionsForCamera(0, make_screen_positions({
                                                        10.0f,
                                                        10.0f,
                                                        80.0f,
                                                        80.0f,
                                                    }));

    const auto brush = service_->selectBrush(10.0f, 10.0f, 5.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(brush.success) << brush.error;
    EXPECT_EQ(brush.affected_count, 2u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 1, 0}));

    const auto lasso = service_->selectLasso(
        {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}},
        lfs::vis::SelectionMode::Replace,
        0);
    ASSERT_TRUE(lasso.success) << lasso.error;
    EXPECT_EQ(lasso.affected_count, 2u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, RectangleSelectionSkipsLockedNodeAndKeepsUnlockedNodeSelectable) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy",
        make_test_splat({
            2.0f,
            0.0f,
            0.0f,
            3.0f,
            0.0f,
            0.0f,
        }));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    scene_manager_->selectNodes({"test", "copy"});

    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    service_->setTestingScreenPositionsForCamera(0, make_screen_positions({
                                                        10.0f,
                                                        10.0f,
                                                        80.0f,
                                                        80.0f,
                                                        10.0f,
                                                        10.0f,
                                                        80.0f,
                                                        80.0f,
                                                    }));
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
        10.0f,
        10.0f,
        80.0f,
        80.0f,
    }));

    const auto result = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(result.affected_count, 2u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 1, 0}));

    scene_manager_->getScene().setNodeLocked("copy", true);
    set_initial_selection({0, 0, 0, 0});
    const auto locked_result = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(locked_result.success) << locked_result.error;
    EXPECT_EQ(locked_result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 0, 0}));
}

TEST_F(SelectionServiceInteractionsTest, EverySelectionShapeSkipsLockedNode) {
    const auto parent_id = scene_manager_->getScene().addGroup("locked_parent");
    ASSERT_NE(parent_id, lfs::core::NULL_NODE);
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy",
        make_test_splat({2.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f}),
        parent_id);
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    scene_manager_->selectNodes({"test", "copy"});
    scene_manager_->getScene().setNodeLocked("locked_parent", true);
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    service_->setTestingScreenPositionsForCamera(0, make_screen_positions({
                                                        10.0f,
                                                        10.0f,
                                                        80.0f,
                                                        80.0f,
                                                        10.0f,
                                                        10.0f,
                                                        80.0f,
                                                        80.0f,
                                                    }));
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
        10.0f,
        10.0f,
        80.0f,
        80.0f,
    }));

    const auto expect_shape = [this](const auto& select, const std::vector<uint8_t>& expected) {
        set_initial_selection({0, 0, 0, 0});
        const auto result = select();
        EXPECT_TRUE(result.success) << result.error;
        if (!result.success) {
            return;
        }
        EXPECT_EQ(selection_values(*scene_manager_), expected);
    };
    const std::vector<uint8_t> unlocked_first_row{1, 0, 0, 0};
    expect_shape([this] {
        return service_->selectRect(0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 0);
    },
                 unlocked_first_row);
    expect_shape([this] {
        return service_->selectPolygon(
            {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}}, lfs::vis::SelectionMode::Replace, 0);
    },
                 unlocked_first_row);
    expect_shape([this] {
        return service_->selectLasso(
            {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}}, lfs::vis::SelectionMode::Replace, 0);
    },
                 unlocked_first_row);
    expect_shape([this] {
        return service_->selectBrush(10.0f, 10.0f, 5.0f, lfs::vis::SelectionMode::Replace, 0);
    },
                 unlocked_first_row);

    service_->setTestingHoveredGaussianId(2);
    set_initial_selection({0, 0, 0, 0});
    const auto ring = service_->selectRing(10.0f, 10.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(ring.success) << ring.error;
    EXPECT_TRUE(selection_values(*scene_manager_).empty());

    set_initial_selection({0, 0, 0, 0});
    const auto all = service_->selectAllFiltered();
    ASSERT_TRUE(all.success) << all.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1, 0, 0}));

    service_->setTestingHoveredGaussianId(0);
    expect_shape([this] {
        return service_->selectByColorAt(10.0f, 10.0f, lfs::vis::SelectionMode::Replace, {}, 0);
    },
                 std::vector<uint8_t>{1, 1, 0, 0});

    set_initial_selection({0, 0, 0, 0});
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({50.0f, 50.0f});
    service_->refreshInteractivePreview();
    const auto* preview = service_->interactivePreviewSelectionForTesting();
    ASSERT_NE(preview, nullptr);
    EXPECT_EQ(preview->cpu().to_vector_bool(), (std::vector<bool>{true, false, false, false}));
    const auto interactive = service_->finishInteractiveSelection();
    ASSERT_TRUE(interactive.success) << interactive.error;
    EXPECT_EQ(selection_values(*scene_manager_), unlocked_first_row);
}

TEST_F(SelectionServiceInteractionsTest, HiddenNodesStayOutOfInvertAndInteractiveSelection) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy", make_test_splat({2.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f}));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    ASSERT_NE(scene_manager_->getScene().getCombinedModel(), nullptr);
    scene_manager_->setNodeVisibility(copy_id, false);
    const auto visible_slots = scene_manager_->getScene().getVisibleSplatNodeSlots();
    ASSERT_EQ(visible_slots.size(), 1u);
    EXPECT_EQ(visible_slots.front().slot_index, 0u);
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));

    const std::vector<uint8_t> visible_only{1, 1, 0, 0};
    const auto expect_selection = [this](const auto& select, const std::vector<uint8_t>& expected) {
        set_initial_selection({0, 0, 0, 0});
        const auto result = select();
        EXPECT_TRUE(result.success) << result.error;
        if (result.success) {
            EXPECT_EQ(selection_values(*scene_manager_), expected);
        }
    };

    expect_selection([this] {
        return service_->selectRect(0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    },
                     visible_only);
    expect_selection([this] {
        return service_->selectLasso(
            {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}}, lfs::vis::SelectionMode::Replace, -1);
    },
                     visible_only);
    expect_selection([this] {
        return service_->selectPolygon(
            {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}}, lfs::vis::SelectionMode::Replace, -1);
    },
                     visible_only);
    expect_selection([this] {
        return service_->selectBrush(10.0f, 10.0f, 20.0f, lfs::vis::SelectionMode::Replace, -1);
    },
                     visible_only);
    service_->setTestingHoveredGaussianId(2);
    set_initial_selection({0, 0, 0, 0});
    EXPECT_FALSE(service_->selectByColorAt(80.0f, 80.0f, lfs::vis::SelectionMode::Replace, {}, -1).success);
    EXPECT_FALSE(scene_manager_->getScene().hasSelection());
    EXPECT_FALSE(service_->selectRing(80.0f, 80.0f, lfs::vis::SelectionMode::Replace, -1).success);
    EXPECT_FALSE(scene_manager_->getScene().hasSelection());

    const auto select_all = service_->selectAllFiltered();
    ASSERT_TRUE(select_all.success) << select_all.error;
    EXPECT_EQ(selection_values(*scene_manager_), visible_only);

    set_initial_selection({0, 0, 0, 0});
    const auto invert = service_->invertFiltered();
    ASSERT_TRUE(invert.success) << invert.error;
    EXPECT_EQ(selection_values(*scene_manager_), visible_only);

    set_initial_selection({0, 0, 0, 0});
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({50.0f, 50.0f});
    service_->refreshInteractivePreview();
    const auto* preview = service_->interactivePreviewSelectionForTesting();
    ASSERT_NE(preview, nullptr);
    EXPECT_EQ(preview->cpu().to_vector_bool(), (std::vector<bool>{true, true}));
    const auto committed = service_->finishInteractiveSelection();
    ASSERT_TRUE(committed.success) << committed.error;
    EXPECT_EQ(selection_values(*scene_manager_), visible_only);
}

TEST_F(SelectionServiceInteractionsTest, InvertStaysWithinSelectedNodeScope) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy", make_test_splat({2.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f}));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    ASSERT_NE(scene_manager_->getScene().getCombinedModel(), nullptr);
    scene_manager_->selectNode("test");

    const auto select_all = service_->selectAllFiltered();
    ASSERT_TRUE(select_all.success) << select_all.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1, 0, 0}));
    const auto invert = service_->invertFiltered();
    ASSERT_TRUE(invert.success) << invert.error;
    EXPECT_FALSE(scene_manager_->getScene().hasSelection());
}

TEST_F(SelectionServiceInteractionsTest, GrowingSelectionStaysWithinActiveNodeScope) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy", make_test_splat({2.0f, 0.0f, 0.0f, 3.0f, 0.0f, 0.0f}));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);
    scene_manager_->selectNode("test");
    const auto* model = scene_manager_->getScene().getCombinedModel();
    ASSERT_NE(model, nullptr);
    ASSERT_EQ(model->size(), 4u);

    auto input = make_uint8_mask({1, 0, 0, 0});
    auto grown = lfs::core::cuda::selection_grow(input, model->means(), 100.0f, 1).to(DataType::Bool);
    service_->restrictToEffectiveNodeScope(grown);
    EXPECT_EQ(grown.cpu().to_vector_bool(), (std::vector<bool>{true, true, false, false}));
}

TEST_F(SelectionServiceInteractionsTest, DeleteSelectedGaussiansMapsFullSelectionMaskAcrossHiddenNodes) {
    const auto copy_id = scene_manager_->getScene().addSplat(
        "copy",
        make_test_splat({
            2.0f,
            0.0f,
            0.0f,
            3.0f,
            0.0f,
            0.0f,
        }));
    ASSERT_NE(copy_id, lfs::core::NULL_NODE);

    const auto original_id = scene_manager_->getScene().getNodeIdByName("test");
    ASSERT_NE(original_id, lfs::core::NULL_NODE);
    scene_manager_->setNodeVisibility(original_id, false);
    scene_manager_->getScene().setSelectionMask(
        std::make_shared<Tensor>(make_uint8_mask({0, 0, 1, 0})));

    const auto result = scene_manager_->softDeleteSelectedGaussians();

    ASSERT_TRUE(result) << result.error();
    const auto* original = scene_manager_->getScene().getNodeById(original_id);
    const auto* copy = scene_manager_->getScene().getNodeById(copy_id);
    ASSERT_NE(original, nullptr);
    ASSERT_NE(copy, nullptr);
    ASSERT_NE(original->model, nullptr);
    ASSERT_NE(copy->model, nullptr);
    EXPECT_TRUE(deleted_values(*original->model).empty());
    EXPECT_EQ(deleted_values(*copy->model), (std::vector<bool>{true, false}));
}

TEST_F(SelectionServiceInteractionsTest, ClosedPolygonDragUpdatesVertexPosition) {
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Polygon,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({30.0f, 0.0f}));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({0.0f, 30.0f}));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({0.0f, 0.0f}));
    ASSERT_TRUE(service_->isInteractiveSelectionClosed());

    ASSERT_TRUE(service_->beginInteractivePolygonVertexDrag({30.0f, 0.0f}));
    service_->updateInteractiveSelection({40.0f, 0.0f});
    service_->endInteractivePolygonVertexDrag();
    service_->refreshInteractivePreview();

    ASSERT_TRUE(rendering_manager_->isPolygonPreviewActive());
    ASSERT_FALSE(rendering_manager_->isPolygonPreviewWorldSpace());
    const auto& points = rendering_manager_->getPolygonPoints();
    ASSERT_EQ(points.size(), 3u);
    EXPECT_FLOAT_EQ(points[0].first, 0.0f);
    EXPECT_FLOAT_EQ(points[0].second, 0.0f);
    EXPECT_FLOAT_EQ(points[1].first, 40.0f);
    EXPECT_FLOAT_EQ(points[1].second, 0.0f);
    EXPECT_FLOAT_EQ(points[2].first, 0.0f);
    EXPECT_FLOAT_EQ(points[2].second, 30.0f);
}

TEST_F(SelectionServiceInteractionsTest, ClosedPolygonInsertAndRemoveVertexUpdatePreview) {
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Polygon,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({30.0f, 0.0f}));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({0.0f, 30.0f}));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({0.0f, 0.0f}));
    ASSERT_TRUE(service_->isInteractiveSelectionClosed());

    ASSERT_TRUE(service_->insertInteractivePolygonVertex({15.0f, 15.0f}));
    service_->endInteractivePolygonVertexDrag();
    service_->refreshInteractivePreview();

    ASSERT_TRUE(rendering_manager_->isPolygonPreviewActive());
    const auto& inserted_points = rendering_manager_->getPolygonPoints();
    ASSERT_EQ(inserted_points.size(), 4u);
    EXPECT_FLOAT_EQ(inserted_points[0].first, 0.0f);
    EXPECT_FLOAT_EQ(inserted_points[0].second, 0.0f);
    EXPECT_FLOAT_EQ(inserted_points[1].first, 30.0f);
    EXPECT_FLOAT_EQ(inserted_points[1].second, 0.0f);
    EXPECT_FLOAT_EQ(inserted_points[2].first, 15.0f);
    EXPECT_FLOAT_EQ(inserted_points[2].second, 15.0f);
    EXPECT_FLOAT_EQ(inserted_points[3].first, 0.0f);
    EXPECT_FLOAT_EQ(inserted_points[3].second, 30.0f);

    ASSERT_TRUE(service_->removeInteractivePolygonVertex({15.0f, 15.0f}));
    service_->refreshInteractivePreview();

    const auto& reduced_points = rendering_manager_->getPolygonPoints();
    ASSERT_EQ(reduced_points.size(), 3u);
    EXPECT_FLOAT_EQ(reduced_points[0].first, 0.0f);
    EXPECT_FLOAT_EQ(reduced_points[0].second, 0.0f);
    EXPECT_FLOAT_EQ(reduced_points[1].first, 30.0f);
    EXPECT_FLOAT_EQ(reduced_points[1].second, 0.0f);
    EXPECT_FLOAT_EQ(reduced_points[2].first, 0.0f);
    EXPECT_FLOAT_EQ(reduced_points[2].second, 30.0f);
}

TEST_F(SelectionServiceInteractionsTest, InteractiveRectAndLassoPreviewTrackFrameCursor) {
    rendering_manager_->setRectPreview(0.0f, 0.0f, 10.0f, 10.0f);
    rendering_manager_->setLassoPreview({{0.0f, 0.0f}, {10.0f, 10.0f}});
    EXPECT_FALSE(rendering_manager_->rectPreviewTracksCursor());
    EXPECT_FALSE(rendering_manager_->lassoPreviewTracksCursor());
    rendering_manager_->clearSelectionPreviews();

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({40.0f, 50.0f});
    service_->refreshInteractivePreview();
    EXPECT_TRUE(rendering_manager_->isRectPreviewActive());
    EXPECT_TRUE(rendering_manager_->rectPreviewTracksCursor());
    service_->cancelInteractiveSelection();

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Lasso,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({40.0f, 50.0f});
    service_->refreshInteractivePreview();
    EXPECT_TRUE(rendering_manager_->isLassoPreviewActive());
    EXPECT_TRUE(rendering_manager_->lassoPreviewTracksCursor());
}

TEST_F(SelectionServiceInteractionsTest, CancelInteractiveSelectionLeavesSelectionAndUndoUntouched) {
    set_initial_selection({1, 0});
    service_->setTestingScreenPositions(make_screen_positions({
        80.0f,
        80.0f,
        10.0f,
        10.0f,
    }));

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Polygon,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({30.0f, 0.0f}));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({0.0f, 30.0f}));

    service_->cancelInteractiveSelection();

    EXPECT_FALSE(service_->isInteractiveSelectionActive());
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    EXPECT_EQ(lfs::vis::op::undoHistory().undoCount(), 0u);
    EXPECT_EQ(lfs::vis::op::undoHistory().redoCount(), 0u);
}

TEST_F(SelectionServiceInteractionsTest, TestingScreenPositionsBrushFallbackWorksInPointCloudMode) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
    }));

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Brush,
        lfs::vis::SelectionMode::Replace,
        {10.0f, 10.0f},
        5.0f));

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, TestingScreenPositionsRectangleFallbackWorksInPointCloudMode) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
    }));

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({50.0f, 50.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, TestingScreenPositionsPolygonFallbackWorksInPointCloudMode) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
    }));

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Polygon,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({50.0f, 0.0f}));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({0.0f, 50.0f}));

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, TestingScreenPositionsFallbackAppliesDepthFilterInPointCloudMode) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.25f, -0.25f, -0.25f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.25f};
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));

    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f,
        filters));
    service_->updateInteractiveSelection({50.0f, 50.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, InvalidIndexedCameraDoesNotFallBackToViewerPositions) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
    }));

    const auto invalid = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 0);
    EXPECT_FALSE(invalid.success);
    EXPECT_FALSE(scene_manager_->getScene().hasSelection());

    const auto result = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, RingsCommitUsesHoveredGaussian) {
    service_->setTestingHoveredGaussianId(1);

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings,
        lfs::vis::SelectionMode::Replace,
        {50.0f, 50.0f},
        0.0f));

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
    EXPECT_FALSE(service_->isInteractiveSelectionActive());
}

TEST_F(SelectionServiceInteractionsTest, RingsCommitAppliesDepthFilter) {
    set_initial_selection({0, 0});

    auto settings = rendering_manager_->getSettings();
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.25f, -0.25f, -0.25f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.25f};
    rendering_manager_->updateSettings(settings);
    service_->setTestingHoveredGaussianId(1);

    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings,
        lfs::vis::SelectionMode::Replace,
        {50.0f, 50.0f},
        0.0f,
        filters));

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.affected_count, 0u);
    EXPECT_TRUE(selection_values(*scene_manager_).empty());
    EXPECT_FALSE(service_->isInteractiveSelectionActive());
}

// Ordinary depth selection keeps a depth range across the whole viewport: with the default
// box only the distance along the filter's -Z view axis restricts, in either projection.
TEST_F(SelectionServiceInteractionsTest, DefaultDepthFilterSpansTheWholeViewport) {
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));
    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;
    const auto select_all_in_rect = [&](const bool orthographic, const glm::vec3& filter_eye) {
        set_initial_selection({0, 0});
        auto settings = rendering_manager_->getSettings();
        settings.point_cloud_mode = true;
        settings.orthographic = orthographic;
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = lfs::vis::RenderSettings{}.depth_filter_min;
        settings.depth_filter_max = lfs::vis::RenderSettings{}.depth_filter_max;
        settings.depth_filter_transform =
            lfs::geometry::EuclideanTransform(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), filter_eye);
        rendering_manager_->updateSettings(settings);

        EXPECT_TRUE(service_->beginInteractiveSelection(
            lfs::vis::SelectionShape::Rectangle,
            lfs::vis::SelectionMode::Replace,
            {0.0f, 0.0f},
            0.0f,
            filters));
        service_->updateInteractiveSelection({50.0f, 50.0f});
        EXPECT_TRUE(service_->finishInteractiveSelection().success);
        const auto values = selection_values(*scene_manager_);
        return std::count(values.begin(), values.end(), uint8_t{1});
    };

    for (const bool orthographic : {false, true}) {
        SCOPED_TRACE(orthographic);
        // Both gaussians are 3 units deep and hundreds of units off the filter axis.
        EXPECT_EQ(select_all_in_rect(orthographic, {500.0f, -300.0f, 3.0f}), 2);
        // Past the default far distance.
        EXPECT_EQ(select_all_in_rect(orthographic, {500.0f, -300.0f, 9.0f}), 0);
        // Behind the filter eye: depth runs along -Z, so +Z is never in range.
        EXPECT_EQ(select_all_in_rect(orthographic, {500.0f, -300.0f, -3.0f}), 0);
    }
}

// A positive frustum half width asks for a finite box around the filter axis.
TEST_F(SelectionServiceInteractionsTest, FiniteDepthFilterBoxRestrictsAcrossTheView) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.25f, -0.25f, -6.0f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.0f};
    settings.depth_filter_transform =
        lfs::geometry::EuclideanTransform(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 3.0f));
    rendering_manager_->updateSettings(settings);
    ASSERT_FALSE(lfs::vis::depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max));

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));
    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f,
        filters));
    service_->updateInteractiveSelection({50.0f, 50.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

// A stroke follows the depth filter when it is switched while the stroke is drawn.
TEST_F(SelectionServiceInteractionsTest, DepthFilterSwitchedMidStrokeAppliesToTheStroke) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_enabled = false;
    settings.depth_filter_min = {-0.25f, -0.25f, -6.0f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.0f};
    settings.depth_filter_transform =
        lfs::geometry::EuclideanTransform(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 3.0f));
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle,
        lfs::vis::SelectionMode::Replace,
        {0.0f, 0.0f},
        0.0f));
    service_->updateInteractiveSelection({50.0f, 50.0f});

    settings.depth_filter_enabled = true;
    rendering_manager_->updateSettings(settings);
    service_->updateInteractiveSelection({50.0f, 50.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

// An accumulated brush stroke holds filtered rows only. When the depth range changes
// while it is drawn, the stroke is built again so rows the old range rejected can pass.
TEST_F(SelectionServiceInteractionsTest, DepthRangeChangedMidStrokeRebuildsTheBrushStroke) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.25f, -0.25f, -6.0f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.0f};
    settings.depth_filter_transform =
        lfs::geometry::EuclideanTransform(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 3.0f));
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));
    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Brush,
        lfs::vis::SelectionMode::Replace,
        {10.0f, 10.0f},
        5.0f,
        filters));
    service_->updateInteractiveSelection({20.0f, 20.0f});

    // Widen the box to the whole viewport: the second gaussian is in range now.
    settings.depth_filter_min = lfs::vis::RenderSettings{}.depth_filter_min;
    settings.depth_filter_max = lfs::vis::RenderSettings{}.depth_filter_max;
    rendering_manager_->updateSettings(settings);
    service_->updateInteractiveSelection({20.0f, 20.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1}));
}

TEST_F(SelectionServiceInteractionsTest, RingDepthRangeExpansionReplaysRetainedSamples) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.25f, -0.25f, -6.0f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.0f};
    settings.depth_filter_transform =
        lfs::geometry::EuclideanTransform(
            glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 3.0f));
    rendering_manager_->updateSettings(settings);

    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        10.0f,
        10.0f,
    }));
    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings,
        lfs::vis::SelectionMode::Replace,
        {10.0f, 10.0f},
        0.0f,
        filters));
    const auto* preview = service_->interactivePreviewSelectionForTesting();
    ASSERT_NE(preview, nullptr);
    EXPECT_EQ(preview->cpu().to_vector_bool(), (std::vector<bool>{true, false}));

    settings.depth_filter_min = lfs::vis::RenderSettings{}.depth_filter_min;
    settings.depth_filter_max = lfs::vis::RenderSettings{}.depth_filter_max;
    rendering_manager_->updateSettings(settings);
    service_->refreshInteractivePreview();

    preview = service_->interactivePreviewSelectionForTesting();
    ASSERT_NE(preview, nullptr);
    EXPECT_EQ(preview->cpu().to_vector_bool(), (std::vector<bool>{false, true}));
    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, CommandRingSelectionUsesHoveredGaussianOverride) {
    service_->setTestingHoveredGaussianId(1);

    const auto result = service_->selectRing(50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, CommandRingUsesFocusedPanelLocalOrigin) {
    service_->setTestingViewport({
        .x = 70.0f,
        .y = 0.0f,
        .width = 100.0f,
        .height = 100.0f,
        .render_width = 100,
        .render_height = 100,
    });
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        50.0f,
        80.0f,
        50.0f,
    }));

    const auto result = service_->selectRing(
        80.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, InvalidIndexedCameraRingDoesNotUseViewerHover) {
    service_->setTestingHoveredGaussianId(1);
    const auto result = service_->selectRing(
        50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 42);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.error, "No hovered gaussian");
    EXPECT_FALSE(scene_manager_->getScene().hasSelection());
}

TEST_F(SelectionServiceInteractionsTest, IsolationReusesThePickingViewAndInvalidatesItOnSelectionChange) {
    auto settings = rendering_manager_->getSettings();
    settings.isolate_selected_gaussians = true;
    rendering_manager_->updateSettings(settings);
    set_initial_selection({1, 0});
    const auto canonical = rendering_manager_->buildSelectionRenderState(*scene_manager_);
    const auto first = rendering_manager_->buildSelectionRenderState(*scene_manager_, true);
    ASSERT_NE(first.combined_model, nullptr);
    ASSERT_NE(first.combined_model, canonical.combined_model);
    EXPECT_EQ(first.combined_model->deleted().cpu().to_vector_bool(), (std::vector<bool>{false, true}));
    EXPECT_EQ(rendering_manager_->buildSelectionRenderState(*scene_manager_, true).combined_model, first.combined_model);

    ASSERT_TRUE(service_->invertFiltered().success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
    const auto second = rendering_manager_->buildSelectionRenderState(*scene_manager_, true);
    ASSERT_NE(second.combined_model, nullptr);
    EXPECT_NE(second.combined_model->deleted_mask_version(), first.combined_model->deleted_mask_version());
    EXPECT_EQ(second.combined_model->deleted().cpu().to_vector_bool(), (std::vector<bool>{true, false}));
    EXPECT_FALSE(canonical.combined_model->has_deleted_mask());

    ASSERT_TRUE(service_->selectAllFiltered().success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1}));
    EXPECT_TRUE(rendering_manager_->selectionIsolationEnabled());

    set_initial_selection({0, 0});
    EXPECT_FALSE(rendering_manager_->selectionIsolationEnabled());
    const auto cleared = rendering_manager_->buildSelectionRenderState(*scene_manager_, true);
    EXPECT_EQ(cleared.combined_model, canonical.combined_model);
}

TEST_F(SelectionServiceInteractionsTest, ClearingSelectionGroupsDisablesIsolationAndUpdatesSettings) {
    auto& scene = scene_manager_->getScene();
    const auto second_group = scene.addSelectionGroup("Second", glm::vec3(0.0f));
    ASSERT_NE(second_group, 0);
    set_initial_selection({1, second_group});
    auto settings = rendering_manager_->getSettings();
    settings.isolate_selected_gaussians = true;
    rendering_manager_->updateSettings(settings);
    const auto generation = lfs::vis::app_store().render_settings_generation.get();

    scene.clearSelectionGroup(1);
    EXPECT_TRUE(rendering_manager_->selectionIsolationEnabled());
    EXPECT_EQ(lfs::vis::app_store().render_settings_generation.get(), generation);
    scene.clearSelectionGroup(second_group);
    EXPECT_FALSE(rendering_manager_->selectionIsolationEnabled());
    EXPECT_EQ(lfs::vis::app_store().render_settings_generation.get(), generation + 1);

    set_initial_selection({1, 0});
    rendering_manager_->updateSettings(settings);
    scene.resetSelectionState();
    EXPECT_FALSE(rendering_manager_->selectionIsolationEnabled());
}

TEST_F(SelectionServiceInteractionsTest, ClearingTheSceneReleasesTheCachedIsolationView) {
    set_initial_selection({1, 0});
    auto settings = rendering_manager_->getSettings();
    settings.isolate_selected_gaussians = true;
    rendering_manager_->updateSettings(settings);
    std::weak_ptr<const lfs::core::SplatData> cached =
        rendering_manager_->buildSelectionRenderState(*scene_manager_, true).owned_combined_model;
    ASSERT_FALSE(cached.expired());

    // Disable without drawing another frame. Scene teardown must still drop the view.
    settings.isolate_selected_gaussians = false;
    rendering_manager_->updateSettings(settings);
    ASSERT_TRUE(scene_manager_->clear());
    EXPECT_TRUE(cached.expired());
}

TEST_F(SelectionServiceInteractionsTest, IsolationTracksTemporalPoseAcrossSeeks) {
    auto moving = make_test_splat({2.0f, 0.0f, 0.0f});
    lfs::core::TemporalSplatRow row{};
    row[9] = -2.0;
    moving->temporal_rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(1, row);
    moving->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
    ASSERT_NE(scene_manager_->getScene().addSplat("moving", std::move(moving)), lfs::core::NULL_NODE);
    set_initial_selection({0, 0, 1});
    auto settings = rendering_manager_->getSettings();
    settings.isolate_selected_gaussians = true;
    rendering_manager_->updateSettings(settings);

    uint64_t previous_revision = 0;
    for (const double seconds : {0.0, 1.0, 0.0, 0.5}) {
        rendering_manager_->setTemporalSplatTime(seconds);
        const auto state = rendering_manager_->buildSelectionRenderState(*scene_manager_, true);
        ASSERT_NE(state.combined_model, nullptr);
        EXPECT_GT(state.combined_model->deleted_mask_version(), previous_revision);
        previous_revision = state.combined_model->deleted_mask_version();
        EXPECT_EQ(state.combined_model->deleted().cpu().to_vector_bool(), (std::vector<bool>{true, true, false}));
        EXPECT_NEAR(state.combined_model->means_raw().cpu().to_vector()[6], 2.0 * (1.0 - seconds), 1e-5);
    }
}

TEST_F(SelectionServiceInteractionsTest, IsolationSkipsHiddenColorPickCandidates) {
    auto settings = rendering_manager_->getSettings();
    settings.isolate_selected_gaussians = true;
    rendering_manager_->updateSettings(settings);
    auto* const node = scene_manager_->getScene().getNode("test");
    ASSERT_NE(node, nullptr);
    node->model->sh0() =
        Tensor::from_vector(std::vector<float>{1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f},
                            {2, 1, 3}, Device::CUDA);
    set_initial_selection({0, 1});
    service_->setTestingScreenPositions(make_screen_positions({10.0f, 10.0f, 15.0f, 10.0f}));
    const auto result = service_->selectByColorAt(10.0f, 10.0f, lfs::vis::SelectionMode::Replace, {}, -1);
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));

    settings.isolate_selected_gaussians = false;
    rendering_manager_->updateSettings(settings);
    ASSERT_TRUE(service_->selectByColorAt(10.0f, 10.0f, lfs::vis::SelectionMode::Replace, {}, -1).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, DeletingAllRowsOfASequenceFramePreservesTheFrameAcrossUndo) {
    auto& scene = scene_manager_->getScene();
    const auto sequence = scene.addPlySequence("sequence", lfs::core::NULL_NODE, 2);
    const auto first = scene.addSplat("first", make_test_splat({0.0f, 0.0f, 0.0f}), sequence);
    const auto second = scene.addSplat("second", make_test_splat({0.0f, 0.0f, 0.0f}), sequence);
    scene.setNodeVisibility(second, false);
    scene_manager_->selectNode("first");
    set_initial_selection({0, 0, 1, 0});

    ASSERT_TRUE(scene_manager_->deleteSelectedGaussiansWithHistory());
    const auto* frame = scene.getNodeById(first);
    ASSERT_NE(frame, nullptr);
    ASSERT_TRUE(frame->model);
    EXPECT_TRUE(frame->payload_diverged);
    EXPECT_EQ(deleted_values(*frame->model), (std::vector<bool>{true}));
    EXPECT_TRUE(deleted_values(*scene.getNodeById(second)->model).empty());

    ASSERT_TRUE(lfs::vis::op::undoHistory().undo().success);
    frame = scene.getNodeById(first);
    ASSERT_NE(frame, nullptr);
    EXPECT_FALSE(frame->payload_diverged);
    EXPECT_EQ(frame->model->visible_count(), 1u);
    ASSERT_TRUE(lfs::vis::op::undoHistory().redo().success);
    EXPECT_EQ(deleted_values(*scene.getNodeById(first)->model), (std::vector<bool>{true}));
}

TEST_F(SelectionServiceInteractionsTest, DepthSelectionFollowsTheTemporalPoseInAMixedScene) {
    auto moving = make_test_splat({2.0f, 0.0f, 0.0f});
    lfs::core::TemporalSplatRow row{};
    row[9] = -2.0; // Base linear velocity along X.
    moving->temporal_rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(1, row);
    moving->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
    ASSERT_NE(scene_manager_->getScene().addSplat("moving", std::move(moving)), lfs::core::NULL_NODE);

    auto settings = rendering_manager_->getSettings();
    settings.depth_filter_enabled = true;
    settings.crop_filter_for_selection = false;
    settings.depth_filter_min = {-0.25f, -0.25f, -0.25f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.25f};
    rendering_manager_->updateSettings(settings);

    rendering_manager_->setTemporalSplatTime(0.0);
    ASSERT_TRUE(service_->selectAllFiltered().success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 0}));
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle, lfs::vis::SelectionMode::Replace, {0.0f, 0.0f}, 0.0f));
    rendering_manager_->setTemporalSplatTime(1.0);
    EXPECT_FALSE(service_->isInteractiveSelectionActive());
    ASSERT_TRUE(service_->selectAllFiltered().success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, FilteredSelectionRespectsTheClipOnTheSourcesOwnClock) {
    auto clip = make_test_splat({0.0f, 0.0f, 0.0f});
    clip->temporal_rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(1);
    clip->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
    auto timeline = std::make_shared<lfs::core::TemporalPlaybackTimeline>();
    timeline->fps = 2.0;
    timeline->frames = 3;
    timeline->clips = {{.active_start = 1, .active_end = 3, .core_start = 1, .core_end = 3}};
    timeline->groups = {{.rows = 1, .clip = 0}};
    clip->playback_timeline = std::move(timeline);
    auto& scene = scene_manager_->getScene();
    const auto id = scene.addSplat("clip", std::move(clip));
    ASSERT_NE(id, lfs::core::NULL_NODE);
    const auto uuid = scene.getNodeById(id)->uuid;

    rendering_manager_->setTemporalSplatTime(1.0, {{uuid, 0.0}});
    service_->setTestingScreenPositions(make_screen_positions({10.0f, 10.0f, 20.0f, 20.0f, 15.0f, 15.0f}));
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rectangle, lfs::vis::SelectionMode::Replace, {0.0f, 0.0f}, 0.0f));
    service_->updateInteractiveSelection({30.0f, 30.0f});
    service_->refreshInteractivePreview();
    const auto* preview = service_->interactivePreviewSelectionForTesting();
    ASSERT_NE(preview, nullptr);
    EXPECT_EQ(preview->cpu().to_vector_bool(), (std::vector<bool>{true, true, false}));
    service_->cancelInteractiveSelection();
    const auto color = service_->selectByColorAt(15.0f, 15.0f, lfs::vis::SelectionMode::Replace, {}, -1);
    ASSERT_TRUE(color.success) << color.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1, 0}));
    ASSERT_TRUE(service_->selectAllFiltered().success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1, 0}));
    ASSERT_TRUE(service_->applyMask(std::vector<uint8_t>{0, 0, 1}, lfs::vis::SelectionMode::Replace).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 0, 1}));
    rendering_manager_->setTemporalSplatTime(1.0, {{uuid, 0.5}});
    ASSERT_TRUE(service_->selectAllFiltered().success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1, 1}));
}

TEST_F(SelectionServiceInteractionsTest, ComparisonSelectAllFilteredStillAppliesDepthFilter) {
    ASSERT_NE(scene_manager_->getScene().addSplat(
                  "right",
                  make_test_splat({
                      5.0f,
                      0.0f,
                      0.0f,
                  })),
              lfs::core::NULL_NODE);
    EXPECT_FALSE(scene_manager_->getScene().hasPreparedCombinedModel());

    auto settings = rendering_manager_->getSettings();
    settings.split_view_mode = lfs::vis::SplitViewMode::NodeComparison;
    settings.crop_filter_for_selection = false;
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.25f, -0.25f, -0.25f};
    settings.depth_filter_max = {0.25f, 0.25f, 0.25f};
    rendering_manager_->updateSettings(settings);
    ASSERT_TRUE(rendering_manager_->isNodeComparisonActive());

    const auto result = service_->selectAllFiltered();
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(result.affected_count, 1u);
    // A silent comparison no-op would keep every gaussian. The depth window
    // only contains the origin point of the first node.
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 0}));
    EXPECT_TRUE(scene_manager_->getScene().hasPreparedCombinedModel());
}

TEST_F(SelectionServiceInteractionsTest, SelectAllFilteredKeepsGaussiansInsideTheCropPolygon) {
    auto& scene = scene_manager_->getScene();
    // Concave L; the frame puts the second point in its notch (1..2, 1..2).
    lfs::core::CropPolygonData data;
    data.vertices = {{-2.0f, -2.0f}, {2.0f, -2.0f}, {2.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 2.0f}, {-2.0f, 2.0f}};
    data.half_depth = 1.0f;
    const auto polygon = scene.addCropPolygon("test_crop_polygon", scene.getNodeIdByName("test"), data,
                                              glm::translate(glm::mat4(1.0f), glm::vec3(-0.5f, -1.5f, 0.0f)));
    ASSERT_NE(polygon, lfs::core::NULL_NODE);

    auto settings = rendering_manager_->getSettings();
    settings.crop_filter_for_selection = true;
    rendering_manager_->updateSettings(settings);

    for (const bool inverse : {false, true}) {
        SCOPED_TRACE(inverse ? "inverse" : "inside");
        scene.getCropPolygonData(polygon)->inverse = inverse;
        const auto result = service_->selectAllFiltered();
        ASSERT_TRUE(result.success) << result.error;
        EXPECT_EQ(selection_values(*scene_manager_),
                  inverse ? (std::vector<uint8_t>{0, 1}) : (std::vector<uint8_t>{1, 0}));
    }
}

TEST_F(SelectionServiceInteractionsTest, ComparisonHoverKeepsOwnedPanelPositionsWithoutCombinedModel) {
    scene_manager_->getScene().addSplat("right", make_test_splat({0.0f, 0.0f, 0.0f}));
    auto settings = rendering_manager_->getSettings();
    settings.split_view_mode = lfs::vis::SplitViewMode::NodeComparison;
    rendering_manager_->updateSettings(settings);
    const auto positions = service_->getScreenPositions();
    ASSERT_NE(positions, nullptr);
    ASSERT_EQ(positions->numel(), 6u);
    const auto values = positions->cpu().to_vector();
    EXPECT_GT(values[0], -1.0e7f);
    EXPECT_GT(values[1], -1.0e7f);
    EXPECT_LT(values[4], -1.0e7f);
    EXPECT_LT(values[5], -1.0e7f);
    EXPECT_FALSE(scene_manager_->getScene().hasPreparedCombinedModel());
}

TEST_F(SelectionServiceInteractionsTest, RingsStrokeKeepsEveryHoveredGaussian) {
    service_->setTestingHoveredGaussianId(0);
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings, lfs::vis::SelectionMode::Replace,
        {10.0f, 10.0f}, 0.0f));
    service_->setTestingHoveredGaussianId(1);
    service_->updateInteractiveSelection({80.0f, 80.0f});
    service_->refreshInteractivePreview();
    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1}));
    EXPECT_EQ(result.affected_count, 2u);
}

TEST_F(SelectionServiceInteractionsTest, RingsStrokeRetainsEveryDistinctFractionalSampleWithoutCap) {
    service_->setTestingHoveredGaussianId(0);
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings, lfs::vis::SelectionMode::Replace,
        {0.25f, 0.25f}, 0.0f));

    constexpr size_t kDistinctSamples = 600;
    for (size_t i = 0; i < kDistinctSamples; ++i) {
        const float x = static_cast<float>(i % 30) + 0.25f;
        const float y = static_cast<float>(i / 30) + 0.25f;
        service_->updateInteractiveSelection({x, y});
    }
    EXPECT_EQ(service_->interactiveRingSampleCountForTesting(), kDistinctSamples);

    // Identical repeated cursor positions deduplicate.
    service_->updateInteractiveSelection({0.25f, 0.25f});
    service_->updateInteractiveSelection({29.25f, 19.25f});
    EXPECT_EQ(service_->interactiveRingSampleCountForTesting(), kDistinctSamples);

    // Distinct sub-pixel positions within the same integer pixel stay distinct so live
    // evaluation and replay never collapse a hit onto a prior miss in the same pixel.
    service_->updateInteractiveSelection({0.75f, 0.75f});
    service_->updateInteractiveSelection({29.75f, 19.75f});
    EXPECT_EQ(service_->interactiveRingSampleCountForTesting(), kDistinctSamples + 2);
    service_->cancelInteractiveSelection();
}

TEST_F(SelectionServiceInteractionsTest, RingsStrokeEvaluatesAllIntermediateSamplesBeforeCommit) {
    service_->setTestingScreenPositions(make_screen_positions({
        50.0f,
        50.0f,
        80.0f,
        80.0f,
    }));
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings, lfs::vis::SelectionMode::Replace,
        {10.0f, 10.0f}, 0.0f));

    // Two mouse updates without intermediate preview ticks: the first touches Gaussian 0
    // and the second moves onto empty space. Commit must still evaluate the intermediate hit.
    service_->updateInteractiveSelection({50.0f, 50.0f});
    service_->updateInteractiveSelection({10.0f, 90.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, RingsStrokeCanRemoveSeveralGaussians) {
    set_initial_selection({1, 1});
    service_->setTestingHoveredGaussianId(0);
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings, lfs::vis::SelectionMode::Remove,
        {10.0f, 10.0f}, 0.0f));
    service_->setTestingHoveredGaussianId(1);
    service_->updateInteractiveSelection({80.0f, 80.0f});
    service_->refreshInteractivePreview();
    ASSERT_TRUE(service_->finishInteractiveSelection().success);
    EXPECT_TRUE(selection_values(*scene_manager_).empty());
}

TEST_F(SelectionServiceInteractionsTest, CancelingRingsStrokePreservesTheOriginalSelection) {
    set_initial_selection({0, 1});
    service_->setTestingHoveredGaussianId(0);
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings, lfs::vis::SelectionMode::Replace,
        {10.0f, 10.0f}, 0.0f));
    service_->cancelInteractiveSelection();
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, ViewerSelectionShapesMatchProjectedCentersAtDisplayScale) {
    using lfs::vis::SelectionMode;
    using lfs::vis::SelectionShape;
    Viewport camera(1, 1);
    const auto settings = rendering_manager_->getSettings();
    std::vector<float> xyz;
    for (int y = -4; y <= 4; ++y) {
        for (int x = -4; x <= 4; ++x) {
            const auto world = glm::vec3(1, -1, -1) * (camera.camera.t + camera.camera.R * glm::vec3(x * 0.35f, y * 0.35f, -8.0f));
            xyz.insert(xyz.end(), {world.x, world.y, world.z});
        }
    }
    auto& scene = scene_manager_->getScene();
    scene.clear();
    const auto id = scene.addSplat("grid", make_test_splat(xyz));
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
    for (const bool transformed : {false, true}) {
        const auto transform = glm::translate(glm::mat4(1.0f), transformed ? glm::vec3(0.31f, -0.17f, 0.23f) : glm::vec3(0.0f));
        scene.setNodeTransform(id, transform);
        for (const auto size : {glm::ivec2(200, 160), glm::ivec2(250, 200), glm::ivec2(400, 320), glm::ivec2(151, 119)}) {
            SCOPED_TRACE(::testing::Message() << transformed << " " << size.x << "x" << size.y);
            service_->setTestingViewport({.x = 324.0f, .y = 30.0f, .width = 200.0f, .height = 160.0f, .render_width = size.x, .render_height = size.y});
            const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(size, settings.focal_length_mm);
            std::vector<uint8_t> rect, brush;
            for (size_t i = 0; i < xyz.size(); i += 3) {
                const auto world = glm::vec3(1, -1, -1) * glm::vec3(transform * glm::vec4(xyz[i], xyz[i + 1], xyz[i + 2], 1.0f));
                const auto view = glm::transpose(camera.camera.R) * (world - camera.camera.t);
                const glm::vec2 pixel(size.x * 0.5f + fx * view.x / -view.z - 0.5f,
                                      size.y * 0.5f - fy * view.y / -view.z - 0.5f);
                const glm::vec2 local(pixel.x * 200.0f / size.x, pixel.y * 160.0f / size.y);
                rect.push_back(local.x >= 73.0f && local.x <= 119.0f && local.y >= 59.0f && local.y <= 103.0f);
                const glm::vec2 delta(pixel.x - 96.0f * size.x / 200.0f, pixel.y - 81.0f * size.y / 160.0f);
                brush.push_back(glm::dot(delta, delta) <= std::pow(23.0f * size.x / 200.0f, 2));
            }
            ASSERT_TRUE(service_->beginInteractiveSelection(SelectionShape::Rectangle, SelectionMode::Replace, {397, 89}, 0));
            service_->updateInteractiveSelection({443, 133});
            ASSERT_TRUE(service_->finishInteractiveSelection().success);
            EXPECT_EQ(selection_values(*scene_manager_), rect);
            ASSERT_TRUE(service_->beginInteractiveSelection(SelectionShape::Polygon, SelectionMode::Replace, {397, 89}, 0));
            ASSERT_TRUE(service_->appendInteractivePolygonVertex({443, 89}));
            ASSERT_TRUE(service_->appendInteractivePolygonVertex({443, 133}));
            ASSERT_TRUE(service_->appendInteractivePolygonVertex({397, 133}));
            ASSERT_TRUE(service_->finishInteractiveSelection().success);
            EXPECT_EQ(selection_values(*scene_manager_), rect);
            ASSERT_TRUE(service_->selectRect(73, 59, 119, 103, SelectionMode::Replace, -1).success);
            EXPECT_EQ(selection_values(*scene_manager_), rect);
            ASSERT_TRUE(service_->selectPolygon({{73, 59}, {119, 59}, {119, 103}, {73, 103}}, SelectionMode::Replace, -1).success);
            EXPECT_EQ(selection_values(*scene_manager_), rect);
            ASSERT_TRUE(service_->selectLasso({{73, 59}, {119, 59}, {119, 103}, {73, 103}}, SelectionMode::Replace, -1).success);
            EXPECT_EQ(selection_values(*scene_manager_), rect);
            ASSERT_TRUE(service_->beginInteractiveSelection(SelectionShape::Brush, SelectionMode::Replace, {420, 111}, 23));
            ASSERT_TRUE(service_->finishInteractiveSelection().success);
            EXPECT_EQ(selection_values(*scene_manager_), brush);
            ASSERT_TRUE(service_->selectBrush(96, 81, 23, SelectionMode::Replace, -1).success);
            EXPECT_EQ(selection_values(*scene_manager_), brush);
        }
    }
}

TEST_F(SelectionServiceInteractionsTest, MissingSelectionGroupStillSelectsLikeANewScene) {
    auto& scene = scene_manager_->getScene();
    const lfs::core::Scene fresh;
    scene.removeSelectionGroup(scene.getActiveSelectionGroup());
    ASSERT_EQ(scene.getSelectionGroups().size(), fresh.getSelectionGroups().size());
    ASSERT_FALSE(scene.getSelectionGroups().empty());
    EXPECT_EQ(scene.getActiveSelectionGroup(), fresh.getActiveSelectionGroup());
    EXPECT_EQ(scene.getSelectionGroups().front().id, fresh.getSelectionGroups().front().id);
    EXPECT_EQ(scene.getSelectionGroups().front().name, fresh.getSelectionGroups().front().name);
    EXPECT_FLOAT_EQ(scene.getSelectionGroups().front().color.x, fresh.getSelectionGroups().front().color.x);
    EXPECT_FLOAT_EQ(scene.getSelectionGroups().front().color.y, fresh.getSelectionGroups().front().color.y);
    EXPECT_FLOAT_EQ(scene.getSelectionGroups().front().color.z, fresh.getSelectionGroups().front().color.z);

    service_->setTestingScreenPositions(make_screen_positions({10.0f, 10.0f, 80.0f, 80.0f}));
    const auto rect = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    ASSERT_TRUE(rect.success) << rect.error;
    EXPECT_EQ(rect.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));

    const auto mask = service_->applyMask(
        std::vector<uint8_t>{1, 1}, lfs::vis::SelectionMode::Replace);
    ASSERT_TRUE(mask.success) << mask.error;
    EXPECT_EQ(mask.affected_count, 2u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1}));

    scene.installRestoreSelectionState({});
    EXPECT_EQ(scene.getActiveSelectionGroup(), fresh.getActiveSelectionGroup());
    EXPECT_EQ(scene.getSelectionGroups().front().name, fresh.getSelectionGroups().front().name);
    const auto restored = service_->applyMask(
        std::vector<uint8_t>{0, 1}, lfs::vis::SelectionMode::Replace);
    ASSERT_TRUE(restored.success) << restored.error;
    EXPECT_EQ(restored.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, DatasetCameraSelectionKeepsImagePixelCoordinates) {
    using lfs::vis::SelectionMode;
    service_->setTestingViewport({.x = 324, .y = 30, .width = 100, .height = 100, .render_width = 200, .render_height = 200});
    service_->setTestingScreenPositionsForCamera(3, make_screen_positions({20, 20, 60, 60}));
    ASSERT_TRUE(service_->selectRect(0, 0, 40, 40, SelectionMode::Replace, 3).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    ASSERT_TRUE(service_->selectPolygon({{0, 0}, {40, 0}, {40, 40}, {0, 40}}, SelectionMode::Replace, 3).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    ASSERT_TRUE(service_->selectLasso({{0, 0}, {40, 0}, {40, 40}, {0, 40}}, SelectionMode::Replace, 3).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    ASSERT_TRUE(service_->selectBrush(20, 20, 15, SelectionMode::Replace, 3).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

// Selection previews are render queries. Repeating one without a change must not request a frame.
TEST_F(SelectionServiceInteractionsTest, UnchangedSelectionPreviewsRequestNoFrames) {
    auto& ledger = rendering_manager_->frameDemandLedger();
    const auto requests_frame = [&] { return !ledger.plan(lfs::vis::FrameClock::now()).empty(); };

    Viewport viewport(100, 100);
    ToolContext context(rendering_manager_.get(), scene_manager_.get(), &viewport, nullptr);
    SelectionTool tool;
    ASSERT_TRUE(tool.initialize(context));
    tool.setEnabled(true);
    tool.setDepthFilterEnabled(true);
    tool.update(context);
    ASSERT_TRUE(rendering_manager_->getSettings().depth_filter_enabled);
    (void)requests_frame();
    tool.update(context);
    EXPECT_FALSE(requests_frame()) << "depth box";

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Polygon, lfs::vis::SelectionMode::Replace, {0.0f, 0.0f}, 0.0f));
    ASSERT_TRUE(service_->appendInteractivePolygonVertex({30.0f, 0.0f}));
    service_->refreshInteractivePreview();
    (void)requests_frame();
    service_->refreshInteractivePreview();
    EXPECT_FALSE(requests_frame()) << "open polygon";
    service_->updateInteractiveSelection({20.0f, 10.0f});
    service_->refreshInteractivePreview();
    EXPECT_TRUE(requests_frame()) << "open polygon after a cursor move";
    service_->cancelInteractiveSelection();

    // Away from the only splat, ring hover finds nothing at either position.
    service_->updatePassiveRingHoverPreview({90.0f, 90.0f}, lfs::vis::SelectionMode::Replace);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    service_->updatePassiveRingHoverPreview({91.0f, 90.0f}, lfs::vis::SelectionMode::Replace);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    (void)requests_frame();
    service_->updatePassiveRingHoverPreview({92.0f, 90.0f}, lfs::vis::SelectionMode::Replace);
    EXPECT_FALSE(requests_frame()) << "ring hover over empty space";
}
