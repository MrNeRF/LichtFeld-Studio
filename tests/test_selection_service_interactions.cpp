/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/image_io.hpp"
#include "core/selection_ops.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "input/input_controller.hpp"
#include "input/key_codes.hpp"
#include "internal/viewport.hpp"
#include "lfs/training/ops/registry.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/rendering_types.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen_service.hpp"
#include "selection/selection_service.hpp"
#include "test_view_targets.hpp"
#include "tools/selection_tool.hpp"
#include "tools/tool_base.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/nodes/modifier_manager.hpp"
#include <filesystem>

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
        return tensor.gpu();
    }

    std::shared_ptr<Tensor> make_screen_positions(const std::vector<float>& xy) {
        return std::make_shared<Tensor>(
            Tensor::from_vector(xy, {xy.size() / 2, size_t{2}}, Device::GPU).to(DataType::Float32));
    }

    std::unique_ptr<lfs::core::SplatData> make_test_splat(const std::vector<float>& xyz) {
        const size_t count = xyz.size() / 3;
        auto means = Tensor::from_vector(xyz, {count, size_t{3}}, Device::GPU).to(DataType::Float32);
        auto sh0 = Tensor::zeros({count, size_t{1}, size_t{3}}, Device::GPU, DataType::Float32);
        auto shN = Tensor::zeros({count, size_t{3}, size_t{3}}, Device::GPU, DataType::Float32);
        auto scaling = Tensor::zeros({count, size_t{3}}, Device::GPU, DataType::Float32);

        std::vector<float> rotation_data(count * 4, 0.0f);
        for (size_t i = 0; i < count; ++i) {
            rotation_data[i * 4] = 1.0f;
        }
        auto rotation = Tensor::from_vector(rotation_data, {count, size_t{4}}, Device::GPU).to(DataType::Float32);
        auto opacity = Tensor::zeros({count, size_t{1}}, Device::GPU, DataType::Float32);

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

    // A commit that selects nothing may either store an all-zero mask or clear the
    // mask entirely; both mean "no splat selected".
    bool nothing_selected(const lfs::vis::SceneManager& scene_manager) {
        const auto values = selection_values(scene_manager);
        return std::all_of(values.begin(), values.end(), [](const uint8_t v) { return v == 0; });
    }

    std::vector<bool> deleted_values(const lfs::core::SplatData& splat) {
        if (!splat.has_deleted_mask()) {
            return {};
        }
        return splat.deleted().cpu().to_vector_bool();
    }

    void arm_viewer_camera_depth_band(lfs::vis::RenderingManager& rendering_manager) {
        auto settings = rendering_manager.getSettings();
        settings.depth_filter_enabled = true;
        // Camera-depth band [8.0, 8.875]: keeps splat0 (8.5442), rejects splat1 (9.2063).
        settings.depth_filter_min = {-0.5f, -0.5f, -8.875f};
        settings.depth_filter_max = {0.5f, 0.5f, -8.0f};
        // Full-viewport window so only depth can decide.
        settings.depth_filter_scale_x = 1.0f;
        settings.depth_filter_scale_y = 1.0f;
        settings.depth_filter_offset_x = 0.0f;
        settings.depth_filter_offset_y = 0.0f;
        rendering_manager.updateSettings(settings);
    }

    void arm_wide_full_frame_depth_window(lfs::vis::RenderingManager& rendering_manager) {
        auto settings = rendering_manager.getSettings();
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = {-0.5f, -0.5f, -100.0f};
        settings.depth_filter_max = {0.5f, 0.5f, 0.0f};
        settings.depth_filter_scale_x = 1.0f;
        settings.depth_filter_scale_y = 1.0f;
        settings.depth_filter_offset_x = 0.0f;
        settings.depth_filter_offset_y = 0.0f;
        rendering_manager.updateSettings(settings);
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
    ASSERT_TRUE(node->model->soft_delete(deleted_cpu.gpu()).is_valid());

    const auto input = mask_cpu.gpu();
    const auto live = node->model->deleted().logical_not().to(Device::GPU).to(DataType::UInt8);
    const auto expected = input.where(
        live.ne(0), Tensor::zeros({kRows}, Device::GPU, DataType::UInt8));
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
        rendering_manager_ = std::make_unique<lfs::vis::RenderingManager>(screens_);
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
    lfs::vis::screen::ScreenService screens_;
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
    lfs::vis::TestViewTargets views{viewport};
    ToolContext context(rendering_manager_.get(), scene_manager_.get(), &views, nullptr);
    InputController controller(nullptr, views);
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
    lfs::vis::TestViewTargets views{viewport};
    ToolContext context(rendering_manager_.get(), scene_manager_.get(), &views, nullptr);
    InputController controller(nullptr, views);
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

// An attribute-only graph keeps every row where it is, so a picked row reads the stored colour.
TEST_F(SelectionServiceInteractionsTest, ColourPickMapsEvaluatedElementBackToStoredPayloadWhenRowsFollow) {
    constexpr float c0 = 0.28209479177387814f;
    auto& scene = scene_manager_->getScene();
    auto* const node = scene.getNode("test");
    ASSERT_NE(node, nullptr);
    node->model->sh0() = Tensor::from_vector(
                             {(0.1f - 0.5f) / c0, (0.2f - 0.5f) / c0, (0.3f - 0.5f) / c0,
                              (0.8f - 0.5f) / c0, (0.6f - 0.5f) / c0, (0.4f - 0.5f) / c0},
                             {2, 1, 3}, Device::GPU)
                             .to(DataType::Float32);
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
    auto& manager = scene_manager_->modifierManager();
    auto& tree = manager.newTree("Exposure");
    const auto input = tree.input_node().name;
    const auto output = tree.output_node().name;
    tree.add_node("lfs.colour_correct", "Correct").input_values["Exposure"] = 1.0f;
    ASSERT_TRUE(tree.remove_link({input, "Geometry", output, "Geometry"}));
    ASSERT_TRUE(tree.add_link({input, "Geometry", "Correct", "Geometry"}));
    ASSERT_TRUE(tree.add_link({"Correct", "Geometry", output, "Geometry"}));
    manager.addModifier(node->uuid, tree.uuid);
    const auto evaluation = manager.evaluate(node->uuid);
    ASSERT_TRUE(evaluation.ok);
    ASSERT_TRUE(evaluation.rows_follow_source);
    ASSERT_TRUE(node->evaluated_model);
    service_->setTestingHoveredGaussianId(1);

    const auto picked = service_->pickAtScreen(50.0f, 50.0f);
    ASSERT_TRUE(picked.has_value()) << picked.error().message;
    EXPECT_TRUE(picked->colour_from_stored_payload);
    ASSERT_EQ(picked->stored_index, std::optional<std::size_t>(1));
    EXPECT_NEAR(picked->colour.r, 0.8f, 1e-5f);
    EXPECT_NEAR(picked->colour.g, 0.6f, 1e-5f);
    EXPECT_NEAR(picked->colour.b, 0.4f, 1e-5f);
    EXPECT_NEAR(picked->world_position.x, 1.0f, 1e-5f);
}

// Equal counts prove nothing about row order (a join can swap rows), so without an evaluation
// that kept the order the pick reports the displayed element.
TEST_F(SelectionServiceInteractionsTest, ColourPickReadsTheDisplayedElementWhenRowOrderIsUnproven) {
    constexpr float c0 = 0.28209479177387814f;
    auto& scene = scene_manager_->getScene();
    auto* const node = scene.getNode("test");
    ASSERT_NE(node, nullptr);
    auto evaluated = make_test_splat({10.0f, 0.0f, 0.0f, 20.0f, 0.0f, 0.0f});
    evaluated->sh0() = Tensor::from_vector(
                           {(0.0f - 0.5f) / c0, (1.0f - 0.5f) / c0, (0.0f - 0.5f) / c0,
                            (0.0f - 0.5f) / c0, (0.0f - 0.5f) / c0, (1.0f - 0.5f) / c0},
                           {2, 1, 3}, Device::GPU)
                           .to(DataType::Float32);
    scene.setNodeEvaluatedPayload(node->uuid,
                                  std::shared_ptr<lfs::core::SplatData>(std::move(evaluated)),
                                  {}, {});
    service_->setTestingHoveredGaussianId(1);

    const auto picked = service_->pickAtScreen(50.0f, 50.0f);
    ASSERT_TRUE(picked.has_value()) << picked.error().message;
    EXPECT_FALSE(picked->colour_from_stored_payload);
    EXPECT_FALSE(picked->stored_index.has_value());
    EXPECT_NEAR(picked->colour.r, 0.0f, 1e-5f);
    EXPECT_NEAR(picked->colour.g, 0.0f, 1e-5f);
    EXPECT_NEAR(picked->colour.b, 1.0f, 1e-5f);
    EXPECT_NEAR(picked->world_position.x, 20.0f, 1e-5f);
}

TEST_F(SelectionServiceInteractionsTest, ColourPickFallsBackToEvaluatedPayloadWhenTopologyChanged) {
    constexpr float c0 = 0.28209479177387814f;
    auto& scene = scene_manager_->getScene();
    auto* const node = scene.getNode("test");
    ASSERT_NE(node, nullptr);
    auto evaluated = make_test_splat({5.0f, 0.0f, 0.0f});
    evaluated->sh0() = Tensor::from_vector(
                           {(0.25f - 0.5f) / c0, (0.5f - 0.5f) / c0, (0.75f - 0.5f) / c0},
                           {1, 1, 3}, Device::GPU)
                           .to(DataType::Float32);
    scene.setNodeEvaluatedPayload(node->uuid,
                                  std::shared_ptr<lfs::core::SplatData>(std::move(evaluated)),
                                  {}, {});
    service_->setTestingHoveredGaussianId(0);

    const auto picked = service_->pickAtScreen(50.0f, 50.0f);
    ASSERT_TRUE(picked.has_value()) << picked.error().message;
    EXPECT_FALSE(picked->colour_from_stored_payload);
    EXPECT_FALSE(picked->stored_index.has_value());
    EXPECT_NEAR(picked->colour.r, 0.25f, 1e-5f);
    EXPECT_NEAR(picked->colour.g, 0.5f, 1e-5f);
    EXPECT_NEAR(picked->colour.b, 0.75f, 1e-5f);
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
    // The strokes also cover the copy's second splat, whose node is not selected.
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        80.0f,
        80.0f,
        80.0f,
        80.0f,
        10.0f,
        10.0f,
    }));

    const auto brush = service_->selectBrush(10.0f, 10.0f, 5.0f, lfs::vis::SelectionMode::Replace);
    ASSERT_TRUE(brush.success) << brush.error;
    EXPECT_EQ(brush.affected_count, 2u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 1, 0}));

    const auto lasso = service_->selectLasso(
        {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}},
        lfs::vis::SelectionMode::Replace);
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
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    ASSERT_TRUE(result.success) << result.error;
    EXPECT_EQ(result.affected_count, 2u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0, 1, 0}));

    scene_manager_->getScene().setNodeLocked("copy", true);
    set_initial_selection({0, 0, 0, 0});
    const auto locked_result = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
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
        return service_->selectRect(0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, -1);
    },
                 unlocked_first_row);
    expect_shape([this] {
        return service_->selectPolygon(
            {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}}, lfs::vis::SelectionMode::Replace, -1);
    },
                 unlocked_first_row);
    expect_shape([this] {
        return service_->selectLasso(
            {{0.0f, 0.0f}, {50.0f, 0.0f}, {0.0f, 50.0f}}, lfs::vis::SelectionMode::Replace, -1);
    },
                 unlocked_first_row);
    expect_shape([this] {
        return service_->selectBrush(10.0f, 10.0f, 5.0f, lfs::vis::SelectionMode::Replace, -1);
    },
                 unlocked_first_row);

    service_->setTestingHoveredGaussianId(2);
    set_initial_selection({0, 0, 0, 0});
    const auto ring = service_->selectRing(10.0f, 10.0f, lfs::vis::SelectionMode::Replace, -1);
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
    auto grown = lfs::core::selection_grow(input, model->means(), 100.0f, 1).to(DataType::Bool);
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
    ASSERT_TRUE(result.success) << "error: " << result.error;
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
    ASSERT_TRUE(result.success) << "error: " << result.error;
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
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, TestingScreenPositionsFallbackAppliesDepthFilterInPointCloudMode) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    arm_viewer_camera_depth_band(*rendering_manager_);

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
    ASSERT_TRUE(result.success) << "error: " << result.error;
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
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
    EXPECT_FALSE(service_->isInteractiveSelectionActive());
}

TEST_F(SelectionServiceInteractionsTest, RingsCommitAppliesDepthFilter) {
    set_initial_selection({0, 0});

    arm_viewer_camera_depth_band(*rendering_manager_);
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
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(result.affected_count, 0u);
    EXPECT_TRUE(selection_values(*scene_manager_).empty());
    EXPECT_FALSE(service_->isInteractiveSelectionActive());
}
// If the filter never ran, the negative would yield {0,1} and fail; if the filter
// rejected everything, the positive would yield {} and fail. Neither test alone
// excludes both wrong modes.
TEST_F(SelectionServiceInteractionsTest, RingsCommitKeepsGaussianInsideDepthBand) {
    set_initial_selection({0, 0});

    arm_viewer_camera_depth_band(*rendering_manager_);
    service_->setTestingHoveredGaussianId(0);

    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;

    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Rings,
        lfs::vis::SelectionMode::Replace,
        {50.0f, 50.0f},
        0.0f,
        filters));

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    EXPECT_FALSE(service_->isInteractiveSelectionActive());
}

// A window over the whole viewport leaves the camera depth range as the only restriction,
// in either projection.
TEST_F(SelectionServiceInteractionsTest, FullFrameDepthWindowRestrictsByCameraDepthOnly) {
    service_->setTestingScreenPositions(make_screen_positions({
        10.0f,
        10.0f,
        20.0f,
        20.0f,
    }));
    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;
    const auto select_all_in_rect = [&](const bool orthographic, const float near_depth, const float far_depth) {
        set_initial_selection({0, 0});
        arm_wide_full_frame_depth_window(*rendering_manager_);
        auto settings = rendering_manager_->getSettings();
        settings.point_cloud_mode = true;
        settings.orthographic = orthographic;
        settings.ortho_scale = 10.0f;
        settings.depth_filter_min.z = -far_depth;
        settings.depth_filter_max.z = -near_depth;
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
        // The gaussians are 8.5442 and 9.2063 in front of the viewer.
        EXPECT_EQ(select_all_in_rect(orthographic, 1.0f, 100.0f), 2);
        EXPECT_EQ(select_all_in_rect(orthographic, 8.0f, 8.875f), 1);
        EXPECT_EQ(select_all_in_rect(orthographic, 20.0f, 100.0f), 0);
    }
}

// A small window restricts across the view even where the depth range admits every gaussian.
TEST_F(SelectionServiceInteractionsTest, SmallDepthWindowRestrictsAcrossTheView) {
    arm_wide_full_frame_depth_window(*rendering_manager_);
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_scale_x = 0.1f;
    settings.depth_filter_scale_y = 0.1f;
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
    // Only the first gaussian sits on the optical axis.
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

// A stroke follows the depth filter when it is switched while the stroke is drawn.
TEST_F(SelectionServiceInteractionsTest, DepthFilterSwitchedMidStrokeAppliesToTheStroke) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    settings.depth_filter_enabled = false;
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

    arm_viewer_camera_depth_band(*rendering_manager_);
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
    rendering_manager_->updateSettings(settings);
    arm_viewer_camera_depth_band(*rendering_manager_);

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

    // Widen the range: the second gaussian is in range now.
    arm_wide_full_frame_depth_window(*rendering_manager_);
    service_->updateInteractiveSelection({20.0f, 20.0f});

    const auto result = service_->finishInteractiveSelection();
    ASSERT_TRUE(result.success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 1}));
}

TEST_F(SelectionServiceInteractionsTest, RingDepthRangeExpansionReplaysRetainedSamples) {
    auto settings = rendering_manager_->getSettings();
    settings.point_cloud_mode = true;
    rendering_manager_->updateSettings(settings);
    arm_viewer_camera_depth_band(*rendering_manager_);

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

    arm_wide_full_frame_depth_window(*rendering_manager_);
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
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(result.affected_count, 1u);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

// --- Command-camera mask/filter projection identity -----------------
//
// These two tests pin that a command selection builds its mask from the camera
// named by camera_index, while applyDepthFilter must use the same command
// camera — not the interactive-or-focused viewer viewport. Mask construction
// and depth filtering must therefore run against the SAME camera.
//
// Fixture geometry (both derived from source, not assumed):
//   * Viewer camera: the file-static testing viewport, t = (-5.657, 3, -5.657)
//     looking at the origin. Camera depths: splat0 = 8.5442, splat1 = 9.2063.
//   * Dataset camera below: world->camera R is the cyclic permutation mapping
//     world +X onto camera +Z, with T = (0, 0, 10). Camera depths:
//     splat0 (0,0,0) -> 10.0, splat1 (1,0,0) -> 11.0. Both project exactly to
//     the principal point, so the screen-window rect never co-decides.
//
// The depth band is encoded near = -max.z, far = -min.z. Band [9.5, 10.5]
// therefore keeps ONLY splat0 under the dataset camera, and rejects BOTH splats
// under the viewer camera. The three distinguishable outcomes are:
//   {1, 0} filter ran against the command camera (correct)
//   {}     filter ran against the wrong camera
//   {1, 1} filter did not run
// Neither test can pass vacuously.
namespace {

    std::shared_ptr<lfs::core::Camera> make_x_axis_dataset_camera(
        lfs::core::CameraModelType model = lfs::core::CameraModelType::PINHOLE,
        const std::string& image_name = "dataset.png") {
        // world->camera rotation: R * (1,0,0) = (0,0,1), det = +1.
        auto rotation = Tensor::from_vector(
            std::vector<float>{
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f,
                1.0f, 0.0f, 0.0f},
            {size_t{3}, size_t{3}}, Device::CPU);
        auto translation = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 10.0f}, {size_t{3}}, Device::CPU);
        return std::make_shared<lfs::core::Camera>(
            std::move(rotation),
            std::move(translation),
            100.0f, 100.0f, 50.0f, 50.0f,
            Tensor{}, Tensor{},
            model,
            image_name, std::filesystem::path{}, std::filesystem::path{},
            100, 100, 0);
    }

    void arm_dataset_camera_depth_band(lfs::vis::RenderingManager& rendering_manager) {
        auto settings = rendering_manager.getSettings();
        settings.depth_filter_enabled = true;
        // near = -max.z = 9.5, far = -min.z = 10.5
        settings.depth_filter_min = {-0.5f, -0.5f, -10.5f};
        settings.depth_filter_max = {0.5f, 0.5f, -9.5f};
        // Full-viewport window so only depth can decide.
        settings.depth_filter_scale_x = 1.0f;
        settings.depth_filter_scale_y = 1.0f;
        settings.depth_filter_offset_x = 0.0f;
        settings.depth_filter_offset_y = 0.0f;
        rendering_manager.updateSettings(settings);
    }

    std::shared_ptr<lfs::core::Camera> make_dataset_camera_with_center(const float center_x, const float center_y) {
        auto rotation = Tensor::from_vector(
            std::vector<float>{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f},
            {size_t{3}, size_t{3}}, Device::CPU);
        auto translation = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 10.0f}, {size_t{3}}, Device::CPU);
        return std::make_shared<lfs::core::Camera>(
            std::move(rotation), std::move(translation),
            100.0f, 100.0f, center_x, center_y,
            Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
            "dataset.png", std::filesystem::path{}, std::filesystem::path{},
            100, 100, 0);
    }

    void arm_off_centre_depth_window(lfs::vis::RenderingManager& rendering_manager) {
        auto settings = rendering_manager.getSettings();
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = {-0.5f, -0.5f, -10.5f};
        settings.depth_filter_max = {0.5f, 0.5f, -9.5f};
        settings.depth_filter_scale_x = 0.3f;
        settings.depth_filter_scale_y = 0.3f;
        settings.depth_filter_offset_x = 1.0f;
        settings.depth_filter_offset_y = 0.0f;
        rendering_manager.updateSettings(settings);
    }

    std::shared_ptr<lfs::core::Camera> make_asymmetric_dataset_camera() {
        auto rotation = Tensor::from_vector(
            std::vector<float>{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f},
            {size_t{3}, size_t{3}}, Device::CPU);
        auto translation = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 10.0f}, {size_t{3}}, Device::CPU);
        return std::make_shared<lfs::core::Camera>(
            std::move(rotation), std::move(translation),
            500.0f, 600.0f, 320.0f, 240.0f,
            Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
            "asym.png", std::filesystem::path{}, std::filesystem::path{},
            640, 480, 0);
    }

    void arm_asymmetric_depth_window(lfs::vis::RenderingManager& rendering_manager) {
        auto settings = rendering_manager.getSettings();
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = {-0.5f, -0.5f, -10.5f};
        settings.depth_filter_max = {0.5f, 0.5f, -9.5f};
        settings.depth_filter_scale_x = 0.35f;
        settings.depth_filter_scale_y = 0.35f;
        settings.depth_filter_offset_x = 0.35f;
        settings.depth_filter_offset_y = 0.0f;
        rendering_manager.updateSettings(settings);
    }

    // x-axis dataset camera (T=(0,0,10), cam_pos=(-10,0,0)): depth = p_x + 10.
    // On the optical axis with p_y > 0: view_x = view_y = 0, px = center_x, py = center_y.
    void install_m44_axis_depth_pair_fixture(lfs::vis::SceneManager& scene_manager) {
        // A bare SceneManager stays ContentType::Empty, and buildRenderState() only
        // assembles the combined model for SplatFiles.
        scene_manager.changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        scene_manager.getScene().removeNode("test");
        // Convention for the x-axis dataset cameras in this file (R rows {0,1,0;0,0,1;1,0,0},
        // T=(0,0,10)), verified empirically against the real projector + depth filter:
        //   depth = p_x + 10;  px = center_x + f*(p_y/depth);  py = center_y - f*(p_z/depth)
        // splat0 = origin: depth 10 (inside band [9.5,10.5]), on-axis (px = center_x).
        // splat1 = (1.5,0,0): depth 11.5 — band-rejected.
        scene_manager.getScene().addSplat("m44_axis_depth", make_test_splat({0.0f, 0.0f, 0.0f,
                                                                             1.5f, 0.0f, 0.0f}));
    }

    void install_m44_resized_viewport_fixture(lfs::vis::SceneManager& scene_manager) {
        // A bare SceneManager stays ContentType::Empty, and buildRenderState() only
        // assembles the combined model for SplatFiles.
        scene_manager.changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        scene_manager.getScene().removeNode("test");
        // Convention for the x-axis dataset cameras in this file (R rows {0,1,0;0,0,1;1,0,0},
        // T=(0,0,10)), verified empirically against the real projector + depth filter:
        //   depth = p_x + 10;  px = center_x + f*(p_y/depth);  py = center_y - f*(p_z/depth)
        // Camera is CENTRED (cx=50) at viewport 100; correctly scaled intrinsics give
        // splat0 (0,3,0): depth 10, px = 50+100*0.3 = 80, py = 50 — inside the armed
        // window x-range [70,100] and the [70,100]x[35,65] rect. Wrongly image-scaled
        // intrinsics (cx=2, f=4) would put it at px = 2+4*0.3 = 3.2 — inside the [0,10]
        // control rect, which must select nothing.
        // splat1 (1.5,3,0): depth 11.5 — band-rejected.
        scene_manager.getScene().addSplat("m44_resized", make_test_splat({0.0f, 3.0f, 0.0f,
                                                                          1.5f, 3.0f, 0.0f}));
    }

    void install_m44_asymmetric_fixture(lfs::vis::SceneManager& scene_manager) {
        // A bare SceneManager stays ContentType::Empty, and buildRenderState() only
        // assembles the combined model for SplatFiles.
        scene_manager.changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        scene_manager.getScene().removeNode("test");
        // Convention for the x-axis dataset cameras in this file (R rows {0,1,0;0,0,1;1,0,0},
        // T=(0,0,10)), verified empirically against the real projector + depth filter:
        //   depth = p_x + 10;  px = center_x + f*(p_y/depth);  py = center_y - f*(p_z/depth)
        // Band here is [10.5,11.5]. splat0 (2.5,0,0): depth 12.5 — band-rejected.
        // splat1 (1,3.96,0): depth 11, u = 3.96/11 = 0.36 -> px = 320+500*0.36 = 500,
        // inside the window x-range [280.8,504.8] with the CARRIED fx=500; an
        // aspect-reconstructed fx=600 would give px = 536 — outside. py = 240.
        scene_manager.getScene().addSplat("m44_asym", make_test_splat({2.5f, 0.0f, 0.0f,
                                                                       1.0f, 3.96f, 0.0f}));
    }

    // Viewer orbit camera: the world origin projects exactly onto the containment
    // principal point (verified empirically), so px equals the supplied center_x.
    void install_m44_viewer_containment_fixture(lfs::vis::SceneManager& scene_manager) {
        // A bare SceneManager stays ContentType::Empty, and buildRenderState() only
        // assembles the combined model for SplatFiles — without this the real screen-
        // position projector sees no renderable gaussians.
        scene_manager.changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        scene_manager.getScene().removeNode("test");
        scene_manager.getScene().addSplat(
            "m44_viewer_containment",
            make_test_splat({0.0f, 0.0f, 0.0f,
                             0.0f, 5.0f, 0.0f}));
    }

    // Same x-axis camera as install_m44_axis_depth_pair_fixture, but splat1 is
    // off-axis so a hover pick at the optical-axis principal point cannot
    // resolve it. splat0 origin: depth 10, px = 50, py = 50. splat1 (1.5, 5, 0):
    // depth 11.5 (band-rejected), px = 50 + 100*(5/11.5) ≈ 93.5 — well outside
    // HOVER_PICK_RADIUS_PX of (50, 50).
    void install_m44_color_seed_fixture(lfs::vis::SceneManager& scene_manager) {
        scene_manager.changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        scene_manager.getScene().removeNode("test");
        scene_manager.getScene().addSplat(
            "m44_color_seed",
            make_test_splat({0.0f, 0.0f, 0.0f,
                             1.5f, 5.0f, 0.0f}));
    }

    // x-axis camera at cam_pos=(-10,0,0) looking +X. splat0 (-20,0,0) sits
    // directly behind the camera (visualizer view_z = +10): pinhole rejects
    // (vksplat depth = -view_z < 0), equirect maps it to the image edge with
    // depth = 10. splat1 (1000,0,0) is in front at depth 1010, outside a
    // (0, 100] band under both models.
    void install_equirect_behind_camera_fixture(lfs::vis::SceneManager& scene_manager) {
        scene_manager.changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
        scene_manager.getScene().removeNode("test");
        scene_manager.getScene().addSplat(
            "equirect_behind",
            make_test_splat({-20.0f, 0.0f, 0.0f,
                             1000.0f, 0.0f, 0.0f}));
    }

    void starve_testing_viewport(lfs::vis::SelectionService& service) {
        service.setTestingViewport({
            .x = 0.0f,
            .y = 0.0f,
            .width = 0.0f,
            .height = 0.0f,
            .render_width = 0,
            .render_height = 0,
        });
    }

} // namespace

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraRectFiltersWithTheCommandCameraNotTheViewer) {
    install_m44_axis_depth_pair_fixture(*scene_manager_);
    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("dataset.png", cameras_group, make_x_axis_dataset_camera());
    ASSERT_EQ(scene_manager_->getScene().getAllCameras().size(), 1u);

    arm_dataset_camera_depth_band(*rendering_manager_);

    // Real projector, no screen-position stub. Both splats sit on the optical
    // axis so they share px = center_x = 50, py = 50 and fall inside this rect;
    // only the depth band can discriminate. splat0 origin: depth 10 (inside
    // [9.5, 10.5]). splat1 (1.5, 0, 0): depth 11.5 — band-rejected.
    const auto result = service_->selectRect(40.0f, 35.0f, 60.0f, 65.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(result.success) << "error: " << result.error;

    // Depth filtering must use camera 0 (band keeps splat0 only), NOT the
    // viewer camera (which rejects both and yields {}).
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraColorSeedFiltersWithTheCommandCamera) {
    install_m44_color_seed_fixture(*scene_manager_);
    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("dataset.png", cameras_group, make_x_axis_dataset_camera());
    ASSERT_EQ(scene_manager_->getScene().getAllCameras().size(), 1u);

    arm_dataset_camera_depth_band(*rendering_manager_);

    // Deliberately NOT setTestingHoveredGaussianId: the override short-circuits
    // resolveCommandHoveredGaussianId and would bypass the seed-camera identity
    // this test exists to prove. No command-camera screen-position stub either:
    // the seed is picked from the real projector. splat0 origin projects to the
    // principal point (50, 50); splat1 is off-axis so it cannot steal the pick.
    // camera_index >= 0 never consults the viewer-side testing_screen_positions_
    // hook, so that stub is omitted too.

    // CONTROL: with filtering off, the seed resolves and the colour selection
    // succeeds. This is what makes the assertion below non-vacuous - it proves
    // the fixture can seed, so a later failure is the FILTER's doing.
    {
        lfs::vis::SelectionFilterState unfiltered;
        const auto control =
            service_->selectByColorAt(50.0f, 50.0f, lfs::vis::SelectionMode::Replace, unfiltered, 0);
        ASSERT_TRUE(control.success) << "fixture cannot seed at all: " << control.error;
        ASSERT_FALSE(selection_values(*scene_manager_).empty());
    }

    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;

    // Colour selection applies filters during SEED PICKING (applyFilters inside
    // pickHoveredGaussianIdFromScreenPositions), BEFORE commitSelection — which
    // is why a rect-only repair would leave this path wrong.
    // Under the command camera the band accepts splat0, so the seed must survive.
    const auto result = service_->selectByColorAt(50.0f, 50.0f, lfs::vis::SelectionMode::Replace, filters, 0);
    ASSERT_TRUE(result.success) << "seed rejected by a filter using the wrong camera: " << result.error;

    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraIndexOutOfRangeHardFailsWithoutOverrides) {
    set_initial_selection({1, 0});

    const auto result = service_->selectRect(
        0.0f, 0.0f, 50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 99);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.affected_count, 0u);
    EXPECT_EQ(result.error, "Camera index out of range");
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, ArmedOverrideWithInvalidCameraFailsInsteadOfFallingBackToViewer) {
    // An armed test switch must not silently move projection onto the viewer camera.
    auto rotation = Tensor::from_vector(
        std::vector<float>{
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 1.0f},
        {size_t{3}, size_t{3}}, Device::CPU);
    auto translation = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 10.0f}, {size_t{3}}, Device::CPU);
    const auto zero_dimension_camera = std::make_shared<lfs::core::Camera>(
        std::move(rotation),
        std::move(translation),
        100.0f, 100.0f, 50.0f, 50.0f,
        Tensor{}, Tensor{},
        lfs::core::CameraModelType::PINHOLE,
        "zero_dim.png", std::filesystem::path{}, std::filesystem::path{},
        0, 0, 0);

    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("zero_dim.png", cameras_group, zero_dimension_camera);
    ASSERT_EQ(scene_manager_->getScene().getAllCameras().size(), 1u);

    set_initial_selection({1, 0});
    service_->setTestingHoveredGaussianId(1);

    const auto result = service_->selectRing(50.0f, 50.0f, lfs::vis::SelectionMode::Replace, 0);
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.error, "Camera projection unavailable");
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraOffCentrePrincipalPointSurvivesTheDepthFilter) {
    install_m44_axis_depth_pair_fixture(*scene_manager_);
    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("dataset.png", cameras_group,
                                         make_dataset_camera_with_center(80.0f, 50.0f));
    arm_off_centre_depth_window(*rendering_manager_);

    // splat0 = origin: on the optical axis, so px = center_x = 80 - inside BOTH the
    // discriminating rectangle [70,100]x[35,65] (which a hard-centred shape projector
    // would miss at px = 50) and the armed window x-range [70,100]. splat1: depth 11.5,
    // band-rejected. The rectangle, not just the window, must discriminate so a broken
    // shape lane cannot pass on the depth filter alone.
    const auto selected = service_->selectRect(70.0f, 35.0f, 100.0f, 65.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(selected.success) << "error: " << selected.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));

    // Control: image-centred camera puts the same splat at px = 50 - outside [70,100].
    scene_manager_->getScene().addCamera("dataset_centre.png", cameras_group,
                                         make_dataset_camera_with_center(50.0f, 50.0f));
    const auto control = service_->selectRect(70.0f, 35.0f, 100.0f, 65.0f, lfs::vis::SelectionMode::Replace, 1);
    ASSERT_TRUE(control.success) << "error: " << control.error;
    EXPECT_TRUE(nothing_selected(*scene_manager_));
}

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraResizedDatasetScalesIntrinsicsToTheSelectionViewport) {
    install_m44_resized_viewport_fixture(*scene_manager_);
    auto rotation = Tensor::from_vector(
        std::vector<float>{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f},
        {size_t{3}, size_t{3}}, Device::CPU);
    auto translation = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 10.0f}, {size_t{3}}, Device::CPU);
    auto camera = std::make_shared<lfs::core::Camera>(
        std::move(rotation), std::move(translation),
        100.0f, 100.0f, 50.0f, 50.0f,
        Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
        "resize.png", std::filesystem::path{}, std::filesystem::path{},
        100, 100, 0);
    camera->set_image_dimensions(4, 4);

    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("resize.png", cameras_group, camera);
    arm_off_centre_depth_window(*rendering_manager_);

    // Correctly scaled intrinsics (to max(image_*, camera_*) = 100): splat0 (0,3,0)
    // projects to px = 50+100*0.3 = 80, py = 50 - inside [70,100]x[35,65] and the window.
    const auto scaled = service_->selectRect(70.0f, 35.0f, 100.0f, 65.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(scaled.success) << "error: " << scaled.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));

    // Wrongly image-scaled intrinsics (cx=2, f=4) would land it at px = 3.2 - inside
    // this control rect, which must therefore select nothing.
    const auto halved = service_->selectRect(0.0f, 0.0f, 10.0f, 10.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(halved.success) << "error: " << halved.error;
    EXPECT_TRUE(nothing_selected(*scene_manager_));
}

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraAsymmetricFocalsFilterThroughApplyDepthFilter) {
    install_m44_asymmetric_fixture(*scene_manager_);
    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("asym.png", cameras_group, make_asymmetric_dataset_camera());
    auto settings = rendering_manager_->getSettings();
    settings.depth_filter_enabled = true;
    settings.depth_filter_min = {-0.5f, -0.5f, -11.5f};
    settings.depth_filter_max = {0.5f, 0.5f, -10.5f};
    settings.depth_filter_scale_x = 0.35f;
    settings.depth_filter_scale_y = 0.35f;
    settings.depth_filter_offset_x = 0.35f;
    settings.depth_filter_offset_y = 0.0f;
    rendering_manager_->updateSettings(settings);

    // splat1 (1,3.96,0): depth 11, px = 320+500*0.36 = 500 with the CARRIED fx=500 -
    // inside the window x-range [280.8,504.8]; an aspect-reconstructed fx=600 would give
    // px = 536, outside. splat0: depth 12.5, band-rejected.
    const auto result = service_->selectRect(0.0f, 0.0f, 640.0f, 480.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, ScreenPositionCacheIsNotSharedAcrossContainmentIntrinsics) {
    install_m44_viewer_containment_fixture(*scene_manager_);
    auto settings = rendering_manager_->getSettings();
    settings.depth_filter_enabled = false;
    rendering_manager_->updateSettings(settings);

    const lfs::rendering::CameraIntrinsics intrinsics_a{
        .focal_x = 100.0f,
        .focal_y = 100.0f,
        .center_x = 40.0f,
        .center_y = 50.0f};
    const lfs::rendering::CameraIntrinsics intrinsics_b{
        .focal_x = 100.0f,
        .focal_y = 100.0f,
        .center_x = 70.0f,
        .center_y = 50.0f};

    // The default viewer camera projects the world origin exactly onto the
    // containment principal point (verified empirically), so the rect around
    // px=40 catches splat0 under A (cx=40) and misses it under B (cx=70). A
    // stale screen-position cache from A would keep selecting it under B.
    service_->setTestingContainmentIntrinsics(intrinsics_a);
    const auto first = service_->selectRect(35.0f, 40.0f, 45.0f, 60.0f, lfs::vis::SelectionMode::Replace);
    ASSERT_TRUE(first.success) << "error: " << first.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));

    service_->setTestingContainmentIntrinsics(intrinsics_b);
    const auto second = service_->selectRect(35.0f, 40.0f, 45.0f, 60.0f, lfs::vis::SelectionMode::Replace);
    ASSERT_TRUE(second.success) << "error: " << second.error;
    EXPECT_TRUE(nothing_selected(*scene_manager_));
    service_->setTestingContainmentIntrinsics(std::nullopt);
}

TEST_F(SelectionServiceInteractionsTest, ExplicitCameraEquirectangularKeepsSplatBehindTheCamera) {
    install_equirect_behind_camera_fixture(*scene_manager_);
    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera(
        "equirect.png", cameras_group,
        make_x_axis_dataset_camera(lfs::core::CameraModelType::EQUIRECTANGULAR, "equirect.png"));
    ASSERT_EQ(scene_manager_->getScene().getAllCameras().size(), 1u);

    // Viewer stays pinhole: leaking settings.equirectangular into the explicit-
    // camera snapshot would classify this as pinhole and drop splat0.
    ASSERT_FALSE(rendering_manager_->getSettings().equirectangular);
    arm_wide_full_frame_depth_window(*rendering_manager_);

    // Real projector, no screen-position stub. Splat0 is directly behind the
    // camera: vis = (0, 0, +10), vk = (0, 0, -10),
    // px = (atan2(0, -1)/(2π) + 0.5)*100 = 100, py = 50 — the image edge.
    // Splat1 is in front on-axis at px = 50, py = 50, depth 1010. A full-frame
    // rect includes both so only the depth band can discriminate:
    // {1, 0} equirect kept the behind-camera splat and band-rejected the far one
    // {}     leaked the viewer's pinhole (behind-camera z-reject)
    // {1, 1} depth filter did not run
    const auto result = service_->selectRect(0.0f, 0.0f, 100.0f, 100.0f, lfs::vis::SelectionMode::Replace, 0);
    ASSERT_TRUE(result.success) << "error: " << result.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

TEST_F(SelectionServiceInteractionsTest, FilteredSelectAllAndInvertRequireProjectionOnlyWhenDepthFilterOn) {
    starve_testing_viewport(*service_);

    ASSERT_FALSE(rendering_manager_->getSettings().depth_filter_enabled);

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

    const auto all = service_->selectAllFiltered();
    ASSERT_TRUE(all.success) << "error: " << all.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 0, 1, 1}));

    set_initial_selection({0, 0, 1, 0});
    const auto inverted = service_->invertFiltered();
    ASSERT_TRUE(inverted.success) << "error: " << inverted.error;
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 0, 0, 1}));

    auto settings = rendering_manager_->getSettings();
    settings.depth_filter_enabled = true;
    rendering_manager_->updateSettings(settings);

    const auto all_fail = service_->selectAllFiltered();
    EXPECT_FALSE(all_fail.success);
    EXPECT_EQ(all_fail.error, "Invalid projection context");

    const auto invert_fail = service_->invertFiltered();
    EXPECT_FALSE(invert_fail.success);
    EXPECT_EQ(invert_fail.error, "Invalid projection context");
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{0, 0, 0, 1}));
}

TEST_F(SelectionServiceInteractionsTest, DepthWindowChangeInvalidatesInteractiveBrushFilterCache) {
    scene_manager_->changeContentType(lfs::vis::SceneManager::ContentType::SplatFiles);
    scene_manager_->getScene().removeNode("test");
    scene_manager_->getScene().addSplat(
        "brush_depth_window",
        make_test_splat({
            0.0f,
            5.0f,
            0.0f,
            0.0f,
            -5.0f,
            0.0f,
        }));

    const auto cameras_group = scene_manager_->getScene().addGroup("Cameras");
    scene_manager_->getScene().addCamera("dataset.png", cameras_group, make_x_axis_dataset_camera());
    arm_dataset_camera_depth_band(*rendering_manager_);

    service_->setTestingScreenPositions(make_screen_positions({
        100.0f,
        50.0f,
        0.0f,
        50.0f,
    }));

    lfs::vis::SelectionFilterState filters;
    filters.depth_filter = true;

    auto arm_left_depth_window = [&](lfs::vis::RenderingManager& rendering_manager) {
        auto settings = rendering_manager.getSettings();
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = {-0.5f, -0.5f, -10.5f};
        settings.depth_filter_max = {0.5f, 0.5f, -9.5f};
        settings.depth_filter_scale_x = 0.3f;
        settings.depth_filter_scale_y = 0.3f;
        settings.depth_filter_offset_x = -1.0f;
        settings.depth_filter_offset_y = 0.0f;
        rendering_manager.updateSettings(settings);
    };

    set_initial_selection({0, 0});
    arm_left_depth_window(*rendering_manager_);
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Brush,
        lfs::vis::SelectionMode::Replace,
        {50.0f, 50.0f},
        80.0f,
        filters));
    service_->updateInteractiveSelection({50.0f, 50.0f});
    service_->refreshInteractivePreview();
    const auto fresh_left = service_->finishInteractiveSelection();
    ASSERT_TRUE(fresh_left.success) << fresh_left.error;
    const auto fresh_left_values = selection_values(*scene_manager_);

    set_initial_selection({0, 0});
    arm_off_centre_depth_window(*rendering_manager_);
    ASSERT_TRUE(service_->beginInteractiveSelection(
        lfs::vis::SelectionShape::Brush,
        lfs::vis::SelectionMode::Replace,
        {50.0f, 50.0f},
        80.0f,
        filters));
    service_->updateInteractiveSelection({50.0f, 50.0f});
    service_->refreshInteractivePreview();

    // Mechanism regression: the brush point count is UNCHANGED, so without the
    // invalidation the incremental rebuild early-returns and the preview stays
    // filtered by the old window. The invalidation must zero the folded-point
    // cache and the next refresh must rebuild from point zero.
    const auto stale_count = service_->interactiveBrushPreviewPointCountForTest();
    ASSERT_GT(stale_count, 0u);
    arm_left_depth_window(*rendering_manager_);
    service_->invalidateInteractiveBrushFilterCache();
    EXPECT_EQ(service_->interactiveBrushPreviewPointCountForTest(), 0u);
    service_->refreshInteractivePreview();
    EXPECT_EQ(service_->interactiveBrushPreviewPointCountForTest(), stale_count);

    const auto brush_result = service_->finishInteractiveSelection();
    ASSERT_TRUE(brush_result.success) << brush_result.error;
    EXPECT_EQ(selection_values(*scene_manager_), fresh_left_values);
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
    EXPECT_EQ(result.error, "Camera index out of range");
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
    if (!lfs::training::training_ops(lfs::core::default_gpu_backend()).temporal)
        GTEST_SKIP() << "This device has no operations for splats that move over time";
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
                            {2, 1, 3}, Device::GPU);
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
    if (!lfs::training::training_ops(lfs::core::default_gpu_backend()).temporal)
        GTEST_SKIP() << "This device has no operations for splats that move over time";
    auto moving = make_test_splat({2.0f, 0.0f, 0.0f});
    lfs::core::TemporalSplatRow row{};
    row[9] = -2.0; // Base linear velocity along X.
    moving->temporal_rows = std::make_shared<std::vector<lfs::core::TemporalSplatRow>>(1, row);
    moving->temporal_time_range = lfs::core::TemporalSplatTimeRange{0.0, 1.0};
    ASSERT_NE(scene_manager_->getScene().addSplat("moving", std::move(moving)), lfs::core::NULL_NODE);

    auto settings = rendering_manager_->getSettings();
    settings.crop_filter_for_selection = false;
    rendering_manager_->updateSettings(settings);
    // The range holds the origin, not x = 1 or x = 2.
    arm_viewer_camera_depth_band(*rendering_manager_);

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
    if (!lfs::training::training_ops(lfs::core::default_gpu_backend()).temporal)
        GTEST_SKIP() << "This device has no operations for splats that move over time";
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
    rendering_manager_->updateSettings(settings);
    // Dev's depth filter is a camera-space window. The default camera sees
    // the origin at depth 8.5442; the x=1 and x=5 points lie outside this band.
    arm_viewer_camera_depth_band(*rendering_manager_);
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
    auto& scene = scene_manager_->getScene();
    const auto cameras_group = scene.addGroup("Cameras");
    // The splats at x = 0 and x = 1 land on image pixels (20, 20) and (70, 20). Read as window
    // coordinates of the half-size viewport, the shapes below would reach the second one too.
    auto rotation = Tensor::from_vector(
        std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f},
        {size_t{3}, size_t{3}}, Device::CPU);
    auto translation = Tensor::from_vector(std::vector<float>{-0.6f, -0.6f, 2.0f}, {size_t{3}}, Device::CPU);
    scene.addCamera("dataset.png", cameras_group,
                    std::make_shared<lfs::core::Camera>(
                        std::move(rotation), std::move(translation),
                        100.0f, 100.0f, 50.0f, 50.0f, Tensor{}, Tensor{},
                        lfs::core::CameraModelType::PINHOLE, "dataset.png",
                        std::filesystem::path{}, std::filesystem::path{}, 100, 100, 0));
    ASSERT_TRUE(service_->selectRect(0, 0, 40, 40, SelectionMode::Replace, 0).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    ASSERT_TRUE(service_->selectPolygon({{0, 0}, {40, 0}, {40, 40}, {0, 40}}, SelectionMode::Replace, 0).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    ASSERT_TRUE(service_->selectLasso({{0, 0}, {40, 0}, {40, 40}, {0, 40}}, SelectionMode::Replace, 0).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
    ASSERT_TRUE(service_->selectBrush(20, 20, 15, SelectionMode::Replace, 0).success);
    EXPECT_EQ(selection_values(*scene_manager_), (std::vector<uint8_t>{1, 0}));
}

// Selection previews are render queries. Repeating one without a change must not request a frame.
TEST_F(SelectionServiceInteractionsTest, UnchangedSelectionPreviewsRequestNoFrames) {
    auto& ledger = rendering_manager_->frameDemandLedger();
    const auto requests_frame = [&] { return !ledger.plan(lfs::vis::FrameClock::now()).empty(); };

    Viewport viewport(100, 100);
    lfs::vis::TestViewTargets views{viewport};
    ToolContext context(rendering_manager_.get(), scene_manager_.get(), &views, nullptr);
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
