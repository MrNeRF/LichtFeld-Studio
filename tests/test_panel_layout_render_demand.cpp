/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include <python/python_runtime.hpp>
#include <visualizer/app_store.hpp>
#include <visualizer/gui/panel_layout.hpp>
#include <visualizer/gui/panel_registry.hpp>
#include <visualizer/gui/resize_geometry.hpp>
#include <visualizer/gui/rmlui/rmlui_manager.hpp>
#include <visualizer/gui/viewport_gizmo_geometry.hpp>

#include <memory>
#include <string>
#include <unordered_map>

namespace {

    TEST(ViewportGizmoGeometryTest, SmallScaledPanelsKeepNavigationClearOfTheToolRail) {
        using namespace lfs::vis::gui;
        for (const float scale : {1.0f, 1.5f, 2.0f}) {
            EXPECT_TRUE(viewportGizmoFits(209.0f * scale, 164.0f * scale, scale));
            EXPECT_FALSE(viewportGizmoFits(208.0f * scale, 164.0f * scale, scale));
            EXPECT_FALSE(viewportGizmoFits(209.0f * scale, 163.0f * scale, scale));
            EXPECT_FALSE(viewportGizmoFits(100.0f * scale, 200.0f * scale, scale));
        }
    }

    std::array<lfs::vis::gui::ViewportGizmoMarker, 6> homeGizmoMarkers(const float scale = 1.0f) {
        using lfs::vis::gui::ViewportGizmoMarker;
        std::array<ViewportGizmoMarker, 6> markers{{
            {0, {1164.0f, 81.0f}, 8.2f, true},
            {1, {1182.0f, 60.0f}, 8.2f, true},
            {2, {1201.0f, 81.0f}, 8.2f, true},
            {3, {1208.0f, 96.0f}, 8.2f, true},
            {4, {1182.0f, 115.0f}, 8.2f, true},
            {5, {1156.0f, 96.0f}, 8.2f, true},
        }};
        for (auto& marker : markers) {
            marker.screen_pos *= scale;
            marker.radius *= scale;
        }
        return markers;
    }

    TEST(ViewportGizmoGeometryTest, EveryCircleCenterSelectsItsAxisAtEveryUiScale) {
        using namespace lfs::vis::gui;
        for (const float scale : {1.0f, 1.5f, 2.0f}) {
            auto markers = homeGizmoMarkers(scale);
            for (const auto& marker : markers) {
                EXPECT_EQ(hitTestViewportGizmoMarkers(markers, marker.screen_pos), marker.encoded_axis);
                EXPECT_EQ(hitTestViewportGizmoMarkers(markers, marker.screen_pos + glm::vec2(scale)),
                          marker.encoded_axis);
            }
            std::reverse(markers.begin(), markers.end());
            for (const auto& marker : markers) {
                EXPECT_EQ(hitTestViewportGizmoMarkers(markers, marker.screen_pos), marker.encoded_axis);
            }
        }
    }

    TEST(ViewportGizmoGeometryTest, OverlappingPositiveCirclesSelectTheNearestCenter) {
        using namespace lfs::vis::gui;
        std::array<ViewportGizmoMarker, 6> markers{};
        markers[0] = {0, {10.0f, 10.0f}, 8.0f, true};
        markers[1] = {1, {25.0f, 10.0f}, 8.0f, true};
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {24.0f, 10.0f}), 1);
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {11.0f, 10.0f}), 0);
    }

    TEST(ViewportGizmoGeometryTest, ExistingUnambiguousHitsAndMissesMatchFirstHitReference) {
        using namespace lfs::vis::gui;
        const auto markers = homeGizmoMarkers();
        int checked = 0;
        for (int y = 30; y <= 145; ++y) {
            for (int x = 1120; x <= 1240; ++x) {
                const glm::vec2 mouse(x, y);
                int first = -1;
                int hits = 0;
                for (const auto& marker : markers) {
                    const auto delta = mouse - marker.screen_pos;
                    const float radius = marker.radius * VIEWPORT_AXIS_MARKER_HOVER_SCALE;
                    if (marker.visible && glm::dot(delta, delta) <= radius * radius) {
                        if (first == -1)
                            first = marker.encoded_axis;
                        ++hits;
                    }
                }
                if (hits <= 1) {
                    EXPECT_EQ(hitTestViewportGizmoMarkers(markers, mouse), first);
                    ++checked;
                }
            }
        }
        EXPECT_GT(checked, 10000);
    }

    TEST(ViewportGizmoGeometryTest, HitToleranceIncludesBoundaryAndIgnoresHiddenMarkers) {
        using namespace lfs::vis::gui;
        std::array<ViewportGizmoMarker, 6> markers{};
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {0.0f, 0.0f}), -1);
        markers[0] = {0, {0.0f, 0.0f}, 8.0f, true};
        markers[1] = {1, {20.0f, 0.0f}, 8.0f, false};
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {9.6f, 0.0f}), 0);
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {11.0f, 0.0f}), -1);
        markers[1].visible = true;
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {11.0f, 0.0f}), 1);
    }

    TEST(ViewportGizmoGeometryTest, PickingMatchesTheDrawnFrontMarker) {
        using namespace lfs::vis::gui;
        std::array<ViewportGizmoMarker, 6> markers{};
        markers[0] = {0, {100.0f, 100.0f}, 10.0f, true, 0.5f};
        markers[4] = {4, {108.0f, 100.0f}, 10.0f, true, 0.2f};
        // Both circles cover the point; the front one is drawn on top.
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {101.0f, 100.0f}), 4);
        // Beyond a marker's hovered edge the sphere stays free to drag.
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {100.0f, 112.5f}), -1);
    }

    TEST(ViewportGizmoGeometryTest, EqualDistanceAndCoincidentMarkersKeepFirstHitOrder) {
        using namespace lfs::vis::gui;
        std::array<ViewportGizmoMarker, 6> markers{};
        markers[0] = {2, {0.0f, 0.0f}, 8.0f, true};
        markers[1] = {5, {16.0f, 0.0f}, 8.0f, true};
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {8.0f, 0.0f}), 2);
        markers[1].screen_pos = markers[0].screen_pos;
        EXPECT_EQ(hitTestViewportGizmoMarkers(markers, {0.0f, 0.0f}), 2);
    }

    TEST(ResizeGeometryTest, HitZoneStraddlesEdgeAtEveryUiScale) {
        using namespace lfs::vis::gui;
        for (float scale : {1.0f, 1.25f, 1.5f, 2.0f}) {
            const auto zone = resizeHitZone(400.0f, scale);
            EXPECT_FLOAT_EQ(zone.min, 400.0f - RESIZE_GRAB_HALF_WIDTH_DP * scale);
            EXPECT_FLOAT_EQ(zone.max, 400.0f + RESIZE_GRAB_HALF_WIDTH_DP * scale);
            EXPECT_TRUE(zone.contains(400.0f - 2.0f * scale));
            EXPECT_TRUE(zone.contains(400.0f + 2.0f * scale));
            EXPECT_FALSE(zone.contains(400.0f - 5.0f * scale));
            EXPECT_FALSE(zone.contains(400.0f + 5.0f * scale));
            EXPECT_FLOAT_EQ(resizeContentWidth(400.0f, scale), zone.min);
            EXPECT_FALSE(zone.contains(resizeContentWidth(400.0f, scale) - 0.5f));
            const auto floating_zone = resizeHitZone(400.0f, scale, 6.0f);
            EXPECT_FLOAT_EQ(floating_zone.min, 400.0f - 6.0f * scale);
            EXPECT_FLOAT_EQ(floating_zone.max, 400.0f + 6.0f * scale);
            EXPECT_TRUE(floating_zone.contains(400.0f - 5.0f * scale));
            EXPECT_TRUE(floating_zone.contains(400.0f + 5.0f * scale));
        }
    }

    TEST(ResizeGeometryTest, AbsoluteDragClampsAndResumesAfterReturning) {
        using namespace lfs::vis::gui;
        const ResizeDrag drag{400.0f, 402.0f};
        EXPECT_FLOAT_EQ(drag.edgeAt(602.0f, 250.0f, 500.0f), 500.0f);
        EXPECT_FLOAT_EQ(drag.edgeAt(302.0f, 250.0f, 500.0f), 300.0f);
        EXPECT_FLOAT_EQ(drag.edgeAt(102.0f, 250.0f, 500.0f), 250.0f);
        EXPECT_FLOAT_EQ(drag.edgeAt(352.0f, 250.0f, 500.0f), 350.0f);
    }

    TEST(ResizeGeometryTest, RightPanelSettersResumeImmediatelyAfterClamp) {
        using namespace lfs::vis::gui;
        const float previous_dpi = lfs::python::get_shared_dpi_scale();
        for (float scale : {1.0f, 1.25f, 1.5f, 2.0f}) {
            lfs::python::set_shared_dpi_scale(scale);
            PanelLayoutManager layout;
            const ScreenState screen{.work_size = {3200.0f, 1600.0f}};
            layout.setRightPanelWidth(100000.0f, screen);
            EXPECT_LT(layout.getRightPanelWidth(), 3200.0f);
            layout.setRightPanelWidth(600.0f, screen);
            EXPECT_FLOAT_EQ(layout.getRightPanelWidth(), 600.0f);
            layout.setScenePanelHeight(500.0f, 1600.0f);
            const float scene_top = 8.0f + (1600.0f - 16.0f) * layout.getScenePanelRatio() -
                                    PanelLayoutManager::SPLITTER_H * scale * 0.5f;
            EXPECT_NEAR(scene_top, 500.0f, 0.001f);
        }
        lfs::python::set_shared_dpi_scale(previous_dpi);
    }

    class CountingDirectPanel final : public lfs::vis::gui::IPanel {
    public:
        explicit CountingDirectPanel(float height, bool poll_result = true)
            : height_(height), poll_result_(poll_result) {}

        void draw(const lfs::vis::gui::PanelDrawContext&) override {}
        void suspendInput() override { ++suspend_count; }
        int suspend_count = 0;

        bool poll(const lfs::vis::gui::PanelDrawContext&) override { return poll_result_; }

        void setPollResult(bool value) { poll_result_ = value; }

        lfs::vis::gui::PanelRenderCapabilities renderCapabilities() const override {
            return {.direct = true};
        }

        lfs::vis::gui::PanelDirectRenderResult renderDirect(
            const lfs::vis::gui::PanelDirectRenderRequest& request,
            const lfs::vis::gui::PanelDrawContext&) override {
            using lfs::vis::gui::PanelDirectRenderMode;
            last_clip_y_min = request.clip_y_min;
            last_clip_y_max = request.clip_y_max;
            switch (request.mode) {
            case PanelDirectRenderMode::Measure:
                break;
            case PanelDirectRenderMode::Preload:
                ++preload_count;
                break;
            case PanelDirectRenderMode::Draw:
                ++draw_count;
                last_draw_x = request.x;
                last_draw_y = request.y;
                last_draw_width = request.width;
                last_draw_height = request.height;
                break;
            case PanelDirectRenderMode::Cached:
                ++cached_draw_count;
                last_cached_x = request.x;
                last_cached_width = request.width;
                break;
            }
            return {.handled = true, .height = height_};
        }

        float last_clip_y_min = -1.0f;
        float last_clip_y_max = -1.0f;
        int preload_count = 0;
        int draw_count = 0;
        int cached_draw_count = 0;
        float last_draw_x = 0.0f;
        float last_draw_y = 0.0f;
        float last_draw_width = 0.0f;
        float last_draw_height = 0.0f;
        float last_cached_x = 0.0f;
        float last_cached_width = 0.0f;
        bool poll_result_ = true;

    private:
        float height_ = 0.0f;
    };

    class PollGatedUpdatePanel final : public lfs::vis::gui::IPanel {
    public:
        void draw(const lfs::vis::gui::PanelDrawContext&) override {}

        lfs::vis::gui::PanelRenderCapabilities renderCapabilities() const override {
            return {.direct = true};
        }

        lfs::vis::gui::PanelDirectRenderResult renderDirect(
            const lfs::vis::gui::PanelDirectRenderRequest& request,
            const lfs::vis::gui::PanelDrawContext&) override {
            if (request.mode == lfs::vis::gui::PanelDirectRenderMode::Draw)
                pending_update = false;
            return {.handled = true, .height = 24.0f};
        }

        bool poll(const lfs::vis::gui::PanelDrawContext&) override {
            ++poll_count;
            return poll_result;
        }

        void setPollVisibility(const bool visible) override {
            poll_visible = visible;
        }

        bool isVisibleForAnimation() const override {
            return poll_visible;
        }

        bool needsAnimationFrame() const override {
            return pending_update;
        }

        void setPollResult(const bool result) { poll_result = result; }

        bool poll_result = false;
        bool poll_visible = true;
        bool pending_update = true;
        int poll_count = 0;
    };

    class PanelLayoutRenderDemandTest : public ::testing::Test {
    protected:
        float previous_dpi_ = 1.0f;
        void SetUp() override {
            previous_dpi_ = lfs::python::get_shared_dpi_scale();
            lfs::python::set_shared_dpi_scale(1.0f);
            lfs::vis::gui::PanelRegistry::instance().unregister_all_non_native();
        }

        void TearDown() override {
            lfs::python::set_shared_dpi_scale(previous_dpi_);
            lfs::vis::gui::PanelRegistry::instance().unregister_all_non_native();
        }

        static std::shared_ptr<CountingDirectPanel> registerPanel(
            std::string id,
            lfs::vis::gui::PanelSpace space,
            float height,
            uint32_t options = 0,
            float initial_width = 0.0f,
            float initial_height = 0.0f,
            bool enabled = true,
            bool poll_result = true,
            bool is_native = false) {
            auto panel = std::make_shared<CountingDirectPanel>(height, poll_result);
            lfs::vis::gui::PanelInfo info;
            info.id = std::move(id);
            info.label = info.id;
            info.space = space;
            info.options = options;
            info.initial_width = initial_width;
            info.initial_height = initial_height;
            info.is_native = is_native;
            info.enabled = enabled;
            info.panel = panel;
            EXPECT_TRUE(lfs::vis::gui::PanelRegistry::instance().register_panel(std::move(info)));
            return panel;
        }

        static lfs::vis::gui::ScreenState screen() {
            return {
                .work_pos = {0.0f, 0.0f},
                .work_size = {1280.0f, 720.0f},
                .any_item_active = false,
            };
        }
    };

} // namespace

TEST_F(PanelLayoutRenderDemandTest, SideDockCollapsePreservesPanelsAndSkipsLiveAndCachedDraws) {
    using namespace lfs::vis::gui;
    auto left = registerPanel("collapse.left", PanelSpace::LeftDock, 500.0f);
    auto right = registerPanel("collapse.right", PanelSpace::MainPanelTab, 500.0f);
    PanelLayoutManager layout;
    layout.setActiveTab("collapse.right");
    layout.setSideDockCollapsed(lfs::core::SideDock::Left, true);
    layout.setSideDockCollapsed(lfs::core::SideDock::Right, true);
    std::unordered_map<std::string, bool> windows;
    std::string focus;
    layout.renderLeftDock({}, true, false, {}, screen());
    layout.renderLeftDockCached({}, true, false, {}, screen());
    layout.renderRightPanel({}, {}, true, false, windows, focus, {}, screen());
    layout.renderRightPanelCached({}, {}, true, false, windows, focus, {}, screen());
    for (const auto& panel : {left, right}) {
        EXPECT_EQ(panel->preload_count, 0);
        EXPECT_EQ(panel->draw_count, 0);
        EXPECT_EQ(panel->cached_draw_count, 0);
    }
    EXPECT_TRUE(PanelRegistry::instance().is_panel_enabled("collapse.left"));
    EXPECT_TRUE(PanelRegistry::instance().is_panel_enabled("collapse.right"));
    EXPECT_EQ(layout.getActiveTab(), "collapse.right");
    const auto viewport = layout.computeViewportLayout(true, false, false, screen());
    EXPECT_FLOAT_EQ(viewport.pos.x, screen().work_pos.x);
    EXPECT_FLOAT_EQ(viewport.size.x, screen().work_size.x);
}

TEST_F(PanelLayoutRenderDemandTest, SideDocksCollapseIndependentlyAndRestorePreferredWidthsAfterResize) {
    using namespace lfs::vis::gui;
    registerPanel("collapse.left", PanelSpace::LeftDock, 500.0f);
    PanelLayoutManager layout;
    layout.setLeftDockWidth(290.0f);
    layout.setRightPanelWidth(370.0f, screen());
    const auto original = layout.computeViewportLayout(true, false, false, screen());
    layout.setSideDockCollapsed(lfs::core::SideDock::Left, true);
    const auto left_closed = layout.computeViewportLayout(true, false, false, screen());
    EXPECT_FLOAT_EQ(left_closed.size.x, original.size.x + original.pos.x);
    EXPECT_FALSE(layout.isRightDockCollapsed());
    layout.setSideDockCollapsed(lfs::core::SideDock::Right, true);
    ScreenState narrow{.work_size = {300.0f, 400.0f}};
    layout.enforceWidthConstraints(true, false, narrow);
    EXPECT_FLOAT_EQ(layout.computeViewportLayout(true, false, false, narrow).size.x, 300.0f);
    const auto saved = layout.captureProjectState();
    EXPECT_FLOAT_EQ(saved.left_dock_width, 290.0f);
    EXPECT_FLOAT_EQ(saved.right_panel_width, 370.0f);
    PanelLayoutManager restored;
    restored.applyProjectState(saved);
    EXPECT_TRUE(restored.isLeftDockCollapsed());
    EXPECT_TRUE(restored.isRightDockCollapsed());
    EXPECT_FLOAT_EQ(restored.computeViewportLayout(true, true, false, screen()).size.x, screen().work_size.x);
    restored.setSideDockCollapsed(lfs::core::SideDock::Left, false);
    restored.setSideDockCollapsed(lfs::core::SideDock::Right, false);
    restored.enforceWidthConstraints(true, false, screen());
    const auto reopened = restored.computeViewportLayout(true, false, false, screen());
    EXPECT_FLOAT_EQ(reopened.pos.x, original.pos.x);
    EXPECT_FLOAT_EQ(reopened.size.x, original.size.x);
    EXPECT_EQ(restored.captureProjectState().active_tab_id, saved.active_tab_id);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockDrawsOnlyActivePanelAtFullContentHeight) {
    using namespace lfs::vis::gui;

    auto first = registerPanel("test.bottom.draw.first", PanelSpace::BottomDock, 20.0f);
    auto second = registerPanel("test.bottom.draw.second", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx;
    draw_ctx.ui = &ui;
    PanelInputState input;

    layout.renderBottomDock(draw_ctx, true, false, input, screen());

    ASSERT_TRUE(layout.isBottomDockVisible());
    ASSERT_EQ(layout.bottomDockTabs().size(), 2);
    EXPECT_EQ(layout.getBottomDockActiveTab(), "test.bottom.draw.first");
    EXPECT_EQ(first->draw_count, 1);
    EXPECT_EQ(second->draw_count, 0);
    const auto bar = layout.bottomDockTabBarRect();
    const float dpi = lfs::python::get_shared_dpi_scale();
    EXPECT_FLOAT_EQ(bar.y, layout.bottomDockTopY() + PanelLayoutManager::DOCK_GRIP_H * dpi);
    EXPECT_FLOAT_EQ(first->last_draw_y, bar.y + bar.height);
    EXPECT_FLOAT_EQ(first->last_draw_y,
                    layout.bottomDockTopY() +
                        (PanelLayoutManager::DOCK_GRIP_H + PanelLayoutManager::TAB_BAR_H + 1.0f) * dpi);
    EXPECT_FLOAT_EQ(first->last_draw_height,
                    layout.getBottomDockHeight() - bar.height - PanelLayoutManager::DOCK_GRIP_H * dpi);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockGripStripStartsResizeAndReleaseOutsideEndsIt) {
    using namespace lfs::vis::gui;

    registerPanel("test.bottom.grip", PanelSpace::BottomDock, 20.0f);
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    const float previous_dpi = lfs::python::get_shared_dpi_scale();
    for (float scale : {1.0f, 1.25f, 1.5f, 2.0f}) {
        lfs::python::set_shared_dpi_scale(scale);
        PanelLayoutManager layout;
        ScreenState s = screen();
        s.work_size = {2400.0f, 2000.0f};
        PanelInputState input;
        layout.renderBottomDock(draw_ctx, true, false, input, s);

        const float start_height = layout.getBottomDockHeight();
        input.mouse_x = 800.0f;
        input.mouse_y = layout.bottomDockTopY() + (PanelLayoutManager::DOCK_GRIP_H - 2.0f) * scale;
        input.mouse_down[0] = true;
        input.mouse_clicked[0] = true;
        layout.renderBottomDock(draw_ctx, true, false, input, s);
        EXPECT_TRUE(layout.isResizeInteractionActive());

        input.mouse_clicked[0] = false;
        input.mouse_y -= 40.0f;
        layout.renderBottomDock(draw_ctx, true, false, input, s);
        EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), start_height + 40.0f);

        input.mouse_down[0] = false;
        input.mouse_x = 2000.0f;
        input.mouse_y = -100.0f;
        layout.renderBottomDock(draw_ctx, true, false, input, s);
        EXPECT_FALSE(layout.isResizeInteractionActive());
        EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), start_height + 40.0f);
    }
    lfs::python::set_shared_dpi_scale(previous_dpi);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockEnablingPanelActivatesIt) {
    using namespace lfs::vis::gui;

    auto first = registerPanel("test.bottom.enable.first", PanelSpace::BottomDock, 20.0f);
    auto second = registerPanel("test.bottom.enable.second", PanelSpace::BottomDock, 20.0f,
                                0, 0.0f, 0.0f, false);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    PanelInputState input;

    layout.renderBottomDock(draw_ctx, true, false, input, screen());
    PanelRegistry::instance().set_panel_enabled("test.bottom.enable.second", true);
    layout.renderBottomDock(draw_ctx, true, false, input, screen());

    EXPECT_EQ(layout.getBottomDockActiveTab(), "test.bottom.enable.second");
    EXPECT_EQ(first->draw_count, 1);
    EXPECT_EQ(second->draw_count, 1);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockClosingActivePanelFallsBackToFirst) {
    using namespace lfs::vis::gui;

    auto first = registerPanel("test.bottom.close.first", PanelSpace::BottomDock, 20.0f);
    auto second = registerPanel("test.bottom.close.second", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    layout.setBottomDockActiveTab("test.bottom.close.second");
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    PanelInputState input;

    layout.renderBottomDock(draw_ctx, true, false, input, screen());
    PanelRegistry::instance().set_panel_enabled("test.bottom.close.second", false);
    layout.renderBottomDock(draw_ctx, true, false, input, screen());

    EXPECT_EQ(layout.getBottomDockActiveTab(), "test.bottom.close.first");
    EXPECT_EQ(first->draw_count, 1);
    EXPECT_EQ(second->draw_count, 1);
}

TEST_F(PanelLayoutRenderDemandTest, PollFalsePanelIsNotVisibleAndPollFlipDoesNotActivateIt) {
    using namespace lfs::vis::gui;

    auto first = registerPanel("test.bottom.poll.first", PanelSpace::BottomDock, 20.0f);
    auto hidden = registerPanel("test.bottom.poll.hidden", PanelSpace::BottomDock, 20.0f,
                                0, 0.0f, 0.0f, true, false, false);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    PanelInputState input;

    layout.renderBottomDock(draw_ctx, true, false, input, screen());
    ASSERT_EQ(layout.bottomDockTabs().size(), 1);
    EXPECT_EQ(layout.getBottomDockActiveTab(), "test.bottom.poll.first");
    hidden->setPollResult(true);
    ++draw_ctx.scene_generation;
    layout.renderBottomDock(draw_ctx, true, false, input, screen());

    ASSERT_EQ(layout.bottomDockTabs().size(), 2);
    EXPECT_EQ(layout.getBottomDockActiveTab(), "test.bottom.poll.first");
    EXPECT_EQ(first->draw_count, 2);
    EXPECT_EQ(hidden->draw_count, 0);
}

TEST_F(PanelLayoutRenderDemandTest, ApplyProjectStateRestoresBottomDockActiveTab) {
    using namespace lfs::vis::gui;

    auto first = registerPanel("test.bottom.restore.first", PanelSpace::BottomDock, 20.0f);
    auto second = registerPanel("test.bottom.restore.second", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    PanelLayoutProjectState state;
    state.bottom_dock_active_tab_id = "test.bottom.restore.second";
    layout.applyProjectState(state);
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    PanelInputState input;

    layout.renderBottomDock(draw_ctx, true, false, input, screen());

    EXPECT_EQ(layout.getBottomDockActiveTab(), "test.bottom.restore.second");
    EXPECT_EQ(first->draw_count, 0);
    EXPECT_EQ(second->draw_count, 1);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockCachedDrawsOnlyLastActivePanel) {
    using namespace lfs::vis::gui;

    auto first = registerPanel("test.bottom.cached.first", PanelSpace::BottomDock, 20.0f);
    auto second = registerPanel("test.bottom.cached.second", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    layout.setBottomDockActiveTab("test.bottom.cached.second");
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    PanelInputState input;

    layout.renderBottomDock(draw_ctx, true, false, input, screen());
    first->draw_count = second->draw_count = 0;
    layout.renderBottomDockCached(draw_ctx, true, false, input, screen());

    EXPECT_EQ(first->cached_draw_count, 0);
    EXPECT_EQ(second->cached_draw_count, 1);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockCollapseKeepsActivePanelAndHeight) {
    using namespace lfs::vis::gui;
    auto panel = registerPanel("test.bottom.collapse", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    PanelInputState input;
    const auto s = screen();

    layout.renderBottomDock(draw_ctx, true, false, input, s);
    ASSERT_TRUE(layout.isBottomDockVisible());
    const float expanded_height = layout.computeBottomDockReservedHeight(true, false, s);
    const auto active = layout.getBottomDockActiveTab();
    const int draws = panel->draw_count;

    layout.setSideDockCollapsed(lfs::core::SideDock::Bottom, !layout.isBottomDockCollapsed());
    layout.renderBottomDock(draw_ctx, true, false, input, s);
    layout.renderBottomDockCached(draw_ctx, true, false, input, s);
    EXPECT_TRUE(layout.isBottomDockVisible());
    EXPECT_EQ(layout.computeBottomDockReservedHeight(true, false, s), 0.0f);
    EXPECT_EQ(layout.computeBottomDockReservedHeight(true, true, s), 0.0f);
    EXPECT_EQ(panel->draw_count, draws);
    EXPECT_EQ(panel->cached_draw_count, 0);
    auto saved = layout.captureProjectState();
    PanelLayoutManager restored;
    restored.applyProjectState(saved);
    EXPECT_TRUE(restored.isBottomDockCollapsed());
    restored.renderBottomDock(draw_ctx, true, false, input, s);
    auto late_panel = registerPanel("test.bottom.late", PanelSpace::BottomDock, 20.0f);
    restored.renderBottomDock(draw_ctx, true, false, input, s);
    EXPECT_TRUE(restored.isBottomDockCollapsed());
    EXPECT_EQ(late_panel->draw_count, 0);
    EXPECT_EQ(restored.getBottomDockActiveTab(), active);

    restored.setBottomDockActiveTab("test.bottom.late");
    EXPECT_TRUE(restored.isBottomDockCollapsed());
    EXPECT_EQ(restored.getBottomDockActiveTab(), "test.bottom.late");

    restored.setBottomDockActiveTab(active);
    restored.setSideDockCollapsed(lfs::core::SideDock::Bottom, false);
    restored.renderBottomDock(draw_ctx, true, false, input, s);
    EXPECT_FLOAT_EQ(restored.computeBottomDockReservedHeight(true, false, s), expanded_height);
    EXPECT_EQ(restored.getBottomDockActiveTab(), active);
    EXPECT_GT(panel->draw_count, draws);
    EXPECT_EQ(late_panel->draw_count, 0);
}

TEST_F(PanelLayoutRenderDemandTest, VerticalTabsReserveWidthInLiveAndCachedContent) {
    using namespace lfs::vis::gui;
    auto scene = registerPanel("test.scene.vertical", PanelSpace::SceneHeader, 120.0f);
    auto active = registerPanel("test.active.vertical", PanelSpace::MainPanelTab, 2000.0f);
    UIContext ui;
    PanelDrawContext draw_ctx{.ui = &ui};
    std::unordered_map<std::string, bool> windows;
    std::string focus;
    const float previous_dpi = lfs::python::get_shared_dpi_scale();
    for (float dpi : {1.0f, 1.5f, 2.0f}) {
        lfs::python::set_shared_dpi_scale(dpi);
        for (float height : {320.0f, 720.0f, 1600.0f}) {
            PanelLayoutManager layout;
            layout.setActiveTab("test.active.vertical");
            PanelInputState input;
            auto s = screen();
            s.work_size = {2400, height};
            layout.renderRightPanel(ui, draw_ctx, true, false, windows, focus, input, s);
            const float expected_width = layout.getRightPanelWidth() - 16.0f -
                                         PanelLayoutManager::RIGHT_TAB_BAR_W * dpi;
            const float expected_y = 8.0f + layout.scenePanelHeight(s.work_size.y - 16.0f, dpi) +
                                     (PanelLayoutManager::SPLITTER_H + PanelLayoutManager::RIGHT_PANEL_SECTION_GAP) * dpi;
            const float expected_x = s.work_size.x - layout.getRightPanelWidth() + 8 +
                                     PanelLayoutManager::RIGHT_TAB_BAR_W * dpi;
            EXPECT_FLOAT_EQ(active->last_draw_x, expected_x);
            EXPECT_FLOAT_EQ(active->last_draw_width, expected_width);
            EXPECT_FLOAT_EQ(active->last_draw_y, expected_y);
            EXPECT_FLOAT_EQ(scene->last_draw_width, layout.getRightPanelWidth() - 16.0f);
            EXPECT_FLOAT_EQ(scene->last_clip_y_min, 8.0f);
            EXPECT_FLOAT_EQ(scene->last_clip_y_max, 8.0f + layout.scenePanelHeight(s.work_size.y - 16.0f, dpi));
            EXPECT_LT(scene->last_clip_y_max, active->last_draw_y);
            layout.renderRightPanelCached(ui, draw_ctx, true, false, windows, focus, input, s);
            EXPECT_FLOAT_EQ(active->last_cached_x, expected_x);
            EXPECT_FLOAT_EQ(active->last_cached_width, expected_width);
            EXPECT_FLOAT_EQ(scene->last_cached_width, layout.getRightPanelWidth() - 16.0f);
            EXPECT_FLOAT_EQ(scene->last_clip_y_min, 8.0f);
            EXPECT_FLOAT_EQ(scene->last_clip_y_max, 8.0f + layout.scenePanelHeight(s.work_size.y - 16.0f, dpi));
            // Scrolling the category rail must not scroll the panel beneath it.
            input.mouse_x = s.work_size.x - layout.getRightPanelWidth() + 8 + 14 * dpi;
            input.mouse_y = expected_y + 30;
            input.mouse_wheel = -1;
            layout.renderRightPanel(ui, draw_ctx, true, false, windows, focus, input, s);
            EXPECT_EQ(layout.captureProjectState().tab_scroll_offset, 0);
            // Ctrl+wheel in the content remains available to the panel.
            input.mouse_x = active->last_draw_x + 10;
            input.key_ctrl = true;
            layout.renderRightPanel(ui, draw_ctx, true, false, windows, focus, input, s);
            EXPECT_GT(layout.captureProjectState().tab_scroll_offset, 0);
        }
    }
    lfs::python::set_shared_dpi_scale(previous_dpi);
}

TEST_F(PanelLayoutRenderDemandTest, CanCacheSceneHeaderWhileDrawingActiveTabLive) {
    using namespace lfs::vis::gui;

    auto scene_header = registerPanel("test.scene", PanelSpace::SceneHeader, 120.0f);
    auto active_tab = registerPanel("test.active", PanelSpace::MainPanelTab, 200.0f);

    PanelLayoutManager layout;
    layout.setActiveTab("test.active");
    UIContext ui;
    PanelDrawContext draw_ctx;
    draw_ctx.ui = &ui;
    std::unordered_map<std::string, bool> window_states;
    std::string focus_panel_name;
    PanelInputState input;

    layout.renderRightPanel(ui, draw_ctx, true, false, window_states, focus_panel_name,
                            input, screen(),
                            {.scene_header_live = false, .active_tab_live = true});

    EXPECT_EQ(scene_header->preload_count, 0);
    EXPECT_EQ(scene_header->draw_count, 0);
    EXPECT_EQ(scene_header->cached_draw_count, 1);
    EXPECT_EQ(active_tab->preload_count, 1);
    EXPECT_EQ(active_tab->draw_count, 1);
    EXPECT_EQ(active_tab->cached_draw_count, 0);
}

TEST_F(PanelLayoutRenderDemandTest, CanDrawSceneHeaderLiveWhileCachingActiveTab) {
    using namespace lfs::vis::gui;

    auto scene_header = registerPanel("test.scene", PanelSpace::SceneHeader, 120.0f);
    auto active_tab = registerPanel("test.active", PanelSpace::MainPanelTab, 200.0f);

    PanelLayoutManager layout;
    layout.setActiveTab("test.active");
    UIContext ui;
    PanelDrawContext draw_ctx;
    draw_ctx.ui = &ui;
    std::unordered_map<std::string, bool> window_states;
    std::string focus_panel_name;
    PanelInputState input;

    layout.renderRightPanel(ui, draw_ctx, true, false, window_states, focus_panel_name,
                            input, screen(),
                            {.scene_header_live = true, .active_tab_live = false});

    EXPECT_EQ(scene_header->preload_count, 1);
    EXPECT_EQ(scene_header->draw_count, 1);
    EXPECT_EQ(scene_header->cached_draw_count, 0);
    EXPECT_EQ(active_tab->preload_count, 0);
    EXPECT_EQ(active_tab->draw_count, 0);
    EXPECT_EQ(active_tab->cached_draw_count, 1);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockStartsAfterVisibleLeftDock) {
    using namespace lfs::vis::gui;

    registerPanel("test.left", PanelSpace::LeftDock, 100.0f);
    auto bottom = registerPanel("test.bottom", PanelSpace::BottomDock, 100.0f);

    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx;
    draw_ctx.ui = &ui;
    PanelInputState input;

    layout.renderLeftDock(draw_ctx, true, false, input, screen());
    ASSERT_TRUE(layout.isLeftDockVisible());

    const auto viewport = layout.computeViewportLayout(true, false, false, screen());
    layout.renderBottomDock(draw_ctx, true, false, input, screen());

    EXPECT_FLOAT_EQ(bottom->last_draw_x, viewport.pos.x);
    EXPECT_FLOAT_EQ(bottom->last_draw_width, viewport.size.x);

    layout.renderBottomDockCached(draw_ctx, true, false, input, screen());

    EXPECT_FLOAT_EQ(bottom->last_cached_x, viewport.pos.x);
    EXPECT_FLOAT_EQ(bottom->last_cached_width, viewport.size.x);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockCornersShareTheSameBoundaryAsTheSideDocks) {
    using namespace lfs::vis::gui;
    auto bottom = registerPanel("test.bottom.corners", PanelSpace::BottomDock, 20.0f);
    registerPanel("test.left.corners", PanelSpace::LeftDock, 100.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext ctx{.ui = &ui};
    PanelInputState input;
    const auto s = screen();
    layout.renderBottomDock(ctx, true, false, input, s);
    const auto original = layout.computeBottomDockHorizontalLayout(true, false, s);
    const float h = layout.computeBottomDockReservedHeight(true, false, s);
    ASSERT_GT(h, 0.0f);
    ASSERT_GT(original.x, s.work_pos.x);

    layout.toggleBottomDockCorner(lfs::core::SideDock::Left);
    layout.renderBottomDock(ctx, true, false, input, s);
    EXPECT_FLOAT_EQ(bottom->last_draw_x, s.work_pos.x);
    EXPECT_FLOAT_EQ(bottom->last_draw_x + bottom->last_draw_width, original.x + original.width);
    EXPECT_FLOAT_EQ(layout.computeSideDockHeight(lfs::core::SideDock::Left, true, false, s), s.work_size.y - h);
    EXPECT_FLOAT_EQ(layout.computeSideDockHeight(lfs::core::SideDock::Right, true, false, s), s.work_size.y);

    layout.toggleBottomDockCorner(lfs::core::SideDock::Right);
    layout.renderBottomDockCached(ctx, true, false, input, s);
    EXPECT_FLOAT_EQ(bottom->last_cached_width, s.work_size.x);
    EXPECT_FLOAT_EQ(layout.computeSideDockHeight(lfs::core::SideDock::Right, true, false, s), s.work_size.y - h);

    layout.setSideDockCollapsed(lfs::core::SideDock::Bottom, true);
    EXPECT_FLOAT_EQ(layout.computeSideDockHeight(lfs::core::SideDock::Left, true, false, s), s.work_size.y);
    EXPECT_FLOAT_EQ(layout.computeSideDockHeight(lfs::core::SideDock::Right, true, false, s), s.work_size.y);

    PanelLayoutManager restored;
    restored.applyProjectState(layout.captureProjectState());
    restored.setSideDockCollapsed(lfs::core::SideDock::Bottom, false);
    restored.renderBottomDock(ctx, true, false, input, s);
    EXPECT_FLOAT_EQ(bottom->last_draw_width, s.work_size.x);
    EXPECT_FLOAT_EQ(restored.computeSideDockHeight(lfs::core::SideDock::Right, true, false, s),
                    restored.bottomDockTopY() - s.work_pos.y);
    restored.toggleBottomDockCorner(lfs::core::SideDock::Left);
    restored.renderBottomDock(ctx, true, false, input, s);
    EXPECT_FLOAT_EQ(bottom->last_draw_x, original.x);
    EXPECT_FLOAT_EQ(bottom->last_draw_x + bottom->last_draw_width, s.work_pos.x + s.work_size.x);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockResizeBandPreservesDragsAndReleasesFromElsewhere) {
    using namespace lfs::vis::gui;
    registerPanel("test.bottom.drag", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext ctx{.ui = &ui};
    const auto s = screen();
    PanelInputState input;
    layout.renderBottomDock(ctx, true, false, input, s);
    const auto dock = layout.computeBottomDockHorizontalLayout(true, false, s);
    input.mouse_x = dock.x + dock.width / 2.0f;
    input.mouse_y = layout.bottomDockTopY();
    for (int button = 0; button < 3; ++button) {
        input.mouse_down[button] = true;
        layout.renderBottomDock(ctx, true, false, input, s);
        EXPECT_FALSE(layout.isBottomDockHoveringEdge());
        EXPECT_FALSE(layout.isBottomDockResizing());
        layout.renderBottomDockCached(ctx, true, false, input, s);
        EXPECT_FALSE(layout.isBottomDockHoveringEdge());

        input.mouse_down[button] = false;
        input.mouse_released[button] = true;
        layout.renderBottomDock(ctx, true, false, input, s);
        EXPECT_FALSE(layout.isBottomDockHoveringEdge());
        input.mouse_released[button] = false;
    }
    layout.renderBottomDockCached(ctx, true, false, input, s);
    EXPECT_TRUE(layout.isBottomDockHoveringEdge());

    std::unordered_map<std::string, bool> windows;
    std::string focus;
    layout.renderRightPanelCached(ui, ctx, true, false, windows, focus, input, s);
    EXPECT_EQ(layout.getCursorRequest(), CursorRequest::ResizeNS);

    input.mouse_clicked[0] = true;
    input.mouse_down[0] = true;
    layout.renderBottomDock(ctx, true, false, input, s);
    input.mouse_clicked[0] = false;
    input.mouse_y -= 40.0f;
    layout.renderBottomDock(ctx, true, false, input, s);
    layout.renderRightPanel(ui, ctx, true, false, windows, focus, input, s);
    EXPECT_TRUE(layout.isBottomDockResizing());
    EXPECT_EQ(layout.getCursorRequest(), CursorRequest::ResizeNS);

    input.mouse_down[0] = false;
    input.mouse_released[0] = true;
    layout.renderBottomDock(ctx, true, false, input, s);
    layout.renderRightPanelCached(ui, ctx, true, false, windows, focus, input, s);
    EXPECT_EQ(layout.getCursorRequest(), CursorRequest::None);
}

TEST_F(PanelLayoutRenderDemandTest, FillViewportFloatingPanelDoesNotBlockBottomDockResize) {
    using namespace lfs::vis::gui;
    registerPanel("test.bottom.fill_resize", PanelSpace::BottomDock, 20.0f);
    registerPanel("test.fill.preview", PanelSpace::Floating, 400.0f,
                  static_cast<uint32_t>(PanelOption::FILL_VIEWPORT));

    PanelLayoutManager layout;
    UIContext ui;
    const auto s = screen();
    PanelInputState input;
    PanelDrawContext ctx{.ui = &ui};
    layout.renderBottomDock(ctx, true, false, input, s);

    const auto viewport = layout.computeViewportLayout(true, false, false, s);
    ctx.viewport = &viewport;
    ctx.screen_bounds = PanelDrawBounds{.width = s.work_size.x, .height = s.work_size.y};
    PanelRegistry::instance().render_panels({
                                                .target = PanelRenderTarget::for_space(PanelSpace::Floating),
                                                .mode = PanelRenderMode::Standard,
                                                .input = &input,
                                            },
                                            ctx);

    const auto dock = layout.computeBottomDockHorizontalLayout(true, false, s);
    const float mid_x = dock.x + dock.width * 0.5f;
    const float top_y = layout.bottomDockTopY();
    ASSERT_GT(top_y, 0.0f);

    // Inside the viewport, FILL_VIEWPORT blocks 3D viewport interaction...
    EXPECT_TRUE(PanelRegistry::instance().isPositionOverFloatingPanel(mid_x, top_y - 20.0f));
    // ...but it must NOT inflate past its bottom border into the bottom dock resize grip.
    EXPECT_FALSE(PanelRegistry::instance().isPositionOverFloatingPanel(mid_x, top_y + 2.0f));
    EXPECT_FALSE(PanelRegistry::instance().isPositionOverFloatingPanel(
        mid_x, top_y - 1.0f, {}, /*include_fill_viewport=*/false));

    // Hover and drag the bottom dock edge downward to shrink the dock and enlarge the preview.
    const float start_h = layout.getBottomDockHeight();
    input.mouse_x = mid_x;
    input.mouse_y = top_y - 1.0f;
    layout.renderBottomDock(ctx, true, false, input, s);
    EXPECT_TRUE(layout.isBottomDockHoveringEdge());

    input.mouse_clicked[0] = true;
    input.mouse_down[0] = true;
    layout.renderBottomDock(ctx, true, false, input, s);
    EXPECT_TRUE(layout.isBottomDockResizing());

    input.mouse_clicked[0] = false;
    input.mouse_y = s.work_pos.y + s.work_size.y - 40.0f;
    layout.renderBottomDock(ctx, true, false, input, s);
    EXPECT_LT(layout.getBottomDockHeight(), start_h);
    EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), 220.0f);
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockMinimumAgreesWithViewportAndDragAtEveryUiScale) {
    using namespace lfs::vis::gui;
    registerPanel("test.bottom.minimum_height", PanelSpace::BottomDock, 20.0f);
    UIContext ui;
    PanelDrawContext ctx{.ui = &ui};

    for (const float dpi : {1.0f, 1.5f, 2.0f}) {
        SCOPED_TRACE(dpi);
        lfs::python::set_shared_dpi_scale(dpi);
        PanelLayoutManager layout;
        auto s = screen();
        s.work_size = {1600.0f, 1200.0f};
        const float minimum = 220.0f * dpi;
        PanelInputState input;
        layout.renderBottomDock(ctx, true, false, input, s);
        auto persisted = layout.captureProjectState();
        persisted.bottom_dock_height = 116.0f * dpi;
        layout.applyProjectState(persisted);
        EXPECT_FLOAT_EQ(layout.computeBottomDockReservedHeight(true, false, s), minimum);
        layout.renderBottomDock(ctx, true, false, input, s);
        EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), minimum);
        const auto dock = layout.computeBottomDockHorizontalLayout(true, false, s);
        input.mouse_x = dock.x + dock.width * 0.5f;
        input.mouse_y = layout.bottomDockTopY() - 1.0f;
        input.mouse_clicked[0] = true;
        input.mouse_down[0] = true;
        layout.renderBottomDock(ctx, true, false, input, s);
        ASSERT_TRUE(layout.isBottomDockResizing());

        input.mouse_clicked[0] = false;
        input.mouse_y += 30.0f * dpi;
        layout.renderBottomDock(ctx, true, false, input, s);
        EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), minimum);
        input.mouse_y -= 50.0f * dpi;
        layout.renderBottomDock(ctx, true, false, input, s);
        EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), minimum + 20.0f * dpi);

        input.mouse_down[0] = false;
        s.work_size.y = 300.0f * dpi;
        EXPECT_FLOAT_EQ(layout.computeBottomDockReservedHeight(true, false, s), 160.0f * dpi);
        layout.renderBottomDock(ctx, true, false, input, s);
        EXPECT_FLOAT_EQ(layout.getBottomDockHeight(), 160.0f * dpi);
    }
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockOwnsResizeAtExtendedLeftCorner) {
    using namespace lfs::vis::gui;
    registerPanel("test.bottom.corner_resize", PanelSpace::BottomDock, 20.0f);
    registerPanel("test.left.corner_resize", PanelSpace::LeftDock, 100.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext ctx{.ui = &ui};
    PanelInputState input;
    const auto s = screen();
    layout.toggleBottomDockCorner(lfs::core::SideDock::Left);
    layout.renderBottomDock(ctx, true, false, input, s);
    const auto left = layout.computeLeftDockLayout(true, false, s);
    ASSERT_GT(left.panel_width, 0.0f);
    ASSERT_GT(layout.bottomDockTopY(), 0.0f);

    input.mouse_x = left.panel_x + left.panel_width;
    input.mouse_y = layout.bottomDockTopY() - 1.0f;
    input.mouse_clicked[0] = true;
    input.mouse_down[0] = true;
    layout.renderBottomDock(ctx, true, false, input, s);
    layout.renderLeftDock(ctx, true, false, input, s);
    EXPECT_TRUE(layout.isBottomDockResizing());
    EXPECT_FALSE(layout.isLeftDockResizing());
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockResizeEdgeReachesIntoExtendedRightCorner) {
    using namespace lfs::vis::gui;
    registerPanel("test.bottom.right_corner_resize", PanelSpace::BottomDock, 20.0f);
    PanelLayoutManager layout;
    UIContext ui;
    const PanelDrawContext ctx{.ui = &ui};
    const auto s = screen();
    layout.renderBottomDock(ctx, true, false, {}, s);
    const float right_edge = s.work_pos.x + s.work_size.x - layout.getRightPanelWidth();
    const float y = layout.bottomDockTopY() - 1.0f;
    ASSERT_GT(y, 0.0f);
    EXPECT_FALSE(layout.isPositionOverBottomDockResizeEdge(right_edge + 1.0f, y, true, false, s));
    layout.toggleBottomDockCorner(lfs::core::SideDock::Right);
    EXPECT_TRUE(layout.isPositionOverBottomDockResizeEdge(right_edge + 1.0f, y, true, false, s));
    EXPECT_FALSE(layout.isPositionOverBottomDockResizeEdge(right_edge + 1.0f, y - 10.0f, true, false, s));
    layout.setSideDockCollapsed(lfs::core::SideDock::Bottom, true);
    EXPECT_FALSE(layout.isPositionOverBottomDockResizeEdge(right_edge + 1.0f, y, true, false, s));
}

TEST_F(PanelLayoutRenderDemandTest, LeftDockReservationAppliesOnTheFramePanelBecomesVisible) {
    using namespace lfs::vis::gui;

    PanelLayoutManager layout;
    const auto s = screen();

    const auto closed = layout.computeBottomDockHorizontalLayout(true, false, s);
    EXPECT_FLOAT_EQ(closed.x, s.work_pos.x);

    registerPanel("test.left", PanelSpace::LeftDock, 100.0f);

    const auto open = layout.computeBottomDockHorizontalLayout(true, false, s);
    EXPECT_GT(open.x, closed.x);
    EXPECT_LT(open.width, closed.width);

    const auto hidden_ui = layout.computeBottomDockHorizontalLayout(true, true, s);
    EXPECT_FLOAT_EQ(hidden_ui.x, s.work_pos.x);
    EXPECT_FLOAT_EQ(hidden_ui.width, s.work_size.x);

    PanelRegistry::instance().set_panel_enabled("test.left", false);
    const auto disabled = layout.computeBottomDockHorizontalLayout(true, false, s);
    EXPECT_FLOAT_EQ(disabled.x, closed.x);
    EXPECT_FLOAT_EQ(disabled.width, closed.width);
    PanelRegistry::instance().set_panel_enabled("test.left", true);
}

TEST_F(PanelLayoutRenderDemandTest, FloatingViewportAnchorStaysInViewportHole) {
    using namespace lfs::vis::gui;

    registerPanel("test.left.viewport_float", PanelSpace::LeftDock, 100.0f);
    auto seq = registerPanel("test.seq.viewport_float",
                             PanelSpace::Floating,
                             200.0f,
                             static_cast<uint32_t>(PanelOption::FLOAT_IN_VIEWPORT),
                             8192.0f);

    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx;
    draw_ctx.ui = &ui;
    const auto s = screen();
    const auto viewport = layout.computeViewportLayout(true, false, false, s);
    draw_ctx.viewport = &viewport;
    draw_ctx.screen_bounds = PanelDrawBounds{
        .width = s.work_size.x,
        .height = s.work_size.y,
    };

    PanelRegistry::instance().render_panels({
                                                .target = PanelRenderTarget::for_space(PanelSpace::Floating),
                                                .mode = PanelRenderMode::Standard,
                                            },
                                            draw_ctx);

    EXPECT_EQ(seq->draw_count, 1);
    EXPECT_GE(seq->last_draw_x, viewport.pos.x);
    EXPECT_LE(seq->last_draw_x + seq->last_draw_width, viewport.pos.x + viewport.size.x);
    const float right_edge = s.work_pos.x + s.work_size.x - layout.getRightPanelWidth();
    EXPECT_LE(seq->last_draw_x + seq->last_draw_width, right_edge);
    EXPECT_FLOAT_EQ(seq->last_draw_y + seq->last_draw_height,
                    viewport.pos.y + viewport.size.y);
}

TEST_F(PanelLayoutRenderDemandTest, SetPanelSpaceFloatingMasksSameFrame) {
    using namespace lfs::vis::gui;

    registerPanel("test.left.same_frame", PanelSpace::LeftDock, 100.0f);
    registerPanel("test.seq.same_frame",
                  PanelSpace::BottomDock,
                  200.0f,
                  static_cast<uint32_t>(PanelOption::FLOAT_IN_VIEWPORT),
                  8192.0f,
                  200.0f);

    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext draw_ctx;
    draw_ctx.ui = &ui;
    const auto s = screen();
    const auto viewport = layout.computeViewportLayout(true, false, false, s);
    draw_ctx.viewport = &viewport;
    draw_ctx.screen_bounds = PanelDrawBounds{
        .width = s.work_size.x,
        .height = s.work_size.y,
    };

    PanelRegistry::instance().render_panels({
                                                .target = PanelRenderTarget::for_space(PanelSpace::Floating),
                                                .mode = PanelRenderMode::Standard,
                                            },
                                            draw_ctx);

    ASSERT_TRUE(PanelRegistry::instance().set_panel_space("test.seq.same_frame",
                                                          PanelSpace::Floating));

    ASSERT_GT(viewport.pos.x, 32.0f);

    const float band_x = viewport.pos.x + 16.0f;
    const float band_y = viewport.pos.y + viewport.size.y - 100.0f;
    EXPECT_TRUE(PanelRegistry::instance().isPositionOverFloatingPanel(band_x, band_y));

    const float left_x = s.work_pos.x + 8.0f;
    EXPECT_FALSE(PanelRegistry::instance().isPositionOverFloatingPanel(left_x, band_y));
}

TEST_F(PanelLayoutRenderDemandTest,
       PollHiddenPendingUpdateDoesNotDemandAnimationUntilVisible) {
    using namespace lfs::vis::gui;

    auto panel = std::make_shared<PollGatedUpdatePanel>();
    PanelInfo info;
    info.id = "test.poll_gated_update";
    info.label = info.id;
    info.space = PanelSpace::MainPanelTab;
    info.is_native = false;
    info.panel = panel;
    ASSERT_TRUE(PanelRegistry::instance().register_panel(std::move(info)));

    PanelDrawContext ctx;
    const PanelRenderOptions preload{
        .target = PanelRenderTarget::for_panel("test.poll_gated_update"),
        .mode = PanelRenderMode::DirectPreload,
        .width = 320.0f,
        .height = 200.0f,
    };
    const PanelAnimationVisibility visibility{
        .active_main_tab = "test.poll_gated_update",
    };

    PanelRegistry::instance().render_panels(preload, ctx);
    EXPECT_FALSE(panel->poll_visible);
    EXPECT_FALSE(PanelRegistry::instance().needsAnimationFrameForVisiblePanels(visibility));
    EXPECT_TRUE(panel->pending_update);

    panel->setPollResult(true);
    PanelRegistry::instance().invalidate_poll_cache();
    PanelRegistry::instance().render_panels(preload, ctx);
    EXPECT_TRUE(panel->poll_visible);
    EXPECT_TRUE(PanelRegistry::instance().needsAnimationFrameForVisiblePanels(visibility));

    PanelRegistry::instance().render_panels({
                                                .target = preload.target,
                                                .mode = PanelRenderMode::Direct,
                                                .width = preload.width,
                                                .height = preload.height,
                                            },
                                            ctx);
    EXPECT_FALSE(panel->pending_update);
    EXPECT_FALSE(PanelRegistry::instance().needsAnimationFrameForVisiblePanels(visibility));
}

TEST_F(PanelLayoutRenderDemandTest, BottomDockAndSequencerChangesPublishToolbarGeneration) {
    using namespace lfs::vis::gui;

    PanelLayoutManager layout;
    auto& generation = lfs::vis::app_store().viewport_toolbar_generation;
    const auto initial = generation.get();

    layout.setBottomDockActiveTab("test.bottom.first");
    EXPECT_EQ(generation.get(), initial + 1);
    layout.setBottomDockActiveTab("test.bottom.first");
    EXPECT_EQ(generation.get(), initial + 1);
    layout.setBottomDockActiveTab("test.bottom.second");
    EXPECT_EQ(generation.get(), initial + 2);

    layout.setShowSequencer(true);
    EXPECT_EQ(generation.get(), initial + 3);
    layout.setShowSequencer(true);
    EXPECT_EQ(generation.get(), initial + 3);
    layout.setShowSequencer(false);
    EXPECT_EQ(generation.get(), initial + 4);
}

TEST_F(PanelLayoutRenderDemandTest, ToolbarFloatsAtViewportEdgeAtBothScales) {
    using namespace lfs::vis::gui;

    auto projects = registerPanel("lfs.asset_manager", PanelSpace::LeftDock, 100.0f);
    auto& reg = PanelRegistry::instance();
    const float previous_dpi = lfs::python::get_shared_dpi_scale();
    for (const float dpi : {1.0f, 1.5f}) {
        SCOPED_TRACE(dpi);
        lfs::python::set_shared_dpi_scale(dpi);
        PanelLayoutManager layout;
        UIContext ui;
        PanelDrawContext ctx;
        ctx.ui = &ui;
        PanelInputState input;
        const ScreenState s{.work_pos = {23.0f, 31.0f}, .work_size = {3000.0f, 1800.0f}};
        for (const float width : {320.0f, 500.0f, 760.0f, 1100.0f}) {
            SCOPED_TRACE(width);
            layout.setLeftDockWidth(width * dpi);
            reg.set_panel_enabled("lfs.asset_manager", true);
            EXPECT_TRUE(reg.set_panel_space("lfs.asset_manager", PanelSpace::LeftDock));
            layout.renderLeftDock(ctx, true, false, input, s);
            const auto docked = layout.computeLeftDockLayout(true, false, s);
            EXPECT_FLOAT_EQ(docked.panel_x, s.work_pos.x);
            EXPECT_FLOAT_EQ(docked.panel_width, width * dpi);
            EXPECT_FLOAT_EQ(docked.toolbar_x, s.work_pos.x + (width + 22.0f) * dpi);
            EXPECT_FLOAT_EQ(projects->last_draw_x, docked.panel_x);
            EXPECT_FLOAT_EQ(layout.computeViewportLayout(true, false, false, s).pos.x,
                            docked.panel_x + docked.panel_width);
            layout.renderLeftDockCached(ctx, true, false, input, s);
            EXPECT_FLOAT_EQ(projects->last_cached_x, docked.panel_x);
            EXPECT_FLOAT_EQ(projects->last_cached_width,
                            resizeContentWidth(docked.panel_width, dpi));

            layout.setSideDockCollapsed(lfs::core::SideDock::Left, true);
            const auto collapsed = layout.computeLeftDockLayout(true, false, s);
            EXPECT_FLOAT_EQ(collapsed.panel_width, 0.0f);
            EXPECT_FLOAT_EQ(collapsed.toolbar_x, s.work_pos.x + 22.0f * dpi);
            layout.setSideDockCollapsed(lfs::core::SideDock::Left, false);

            reg.set_panel_enabled("lfs.asset_manager", false);
            layout.renderLeftDock(ctx, true, false, input, s);
            const auto closed = layout.computeLeftDockLayout(true, false, s);
            EXPECT_FLOAT_EQ(closed.panel_width, 0.0f);
            EXPECT_FLOAT_EQ(closed.toolbar_x, s.work_pos.x + 8.0f * dpi);

            reg.set_panel_enabled("lfs.asset_manager", true);
            EXPECT_TRUE(reg.set_panel_space("lfs.asset_manager", PanelSpace::Floating));
            layout.renderLeftDock(ctx, true, false, input, s);
            const auto floating = layout.computeLeftDockLayout(true, false, s);
            EXPECT_FLOAT_EQ(floating.panel_width, 0.0f);
            EXPECT_FLOAT_EQ(floating.toolbar_x, s.work_pos.x + 8.0f * dpi);
        }

        registerPanel("test.other.left", PanelSpace::LeftDock, 100.0f);
        layout.renderLeftDock(ctx, true, false, input, s);
        const auto other = layout.computeLeftDockLayout(true, false, s);
        EXPECT_FLOAT_EQ(other.panel_x, s.work_pos.x);
        EXPECT_FLOAT_EQ(other.toolbar_x, s.work_pos.x + other.panel_width + 22.0f * dpi);
        EXPECT_GT(other.panel_width, 0.0f);
        reg.unregister_panel("test.other.left");

        reg.set_panel_space("lfs.asset_manager", PanelSpace::LeftDock);
        for (const auto [show_main, hidden] : {std::pair{false, false}, std::pair{true, true}}) {
            const auto hidden_dock = layout.computeLeftDockLayout(show_main, hidden, s);
            EXPECT_FLOAT_EQ(hidden_dock.panel_width, 0.0f);
            EXPECT_FLOAT_EQ(hidden_dock.toolbar_x, s.work_pos.x + 8.0f * dpi);
        }
    }
    lfs::python::set_shared_dpi_scale(previous_dpi);
}

TEST_F(PanelLayoutRenderDemandTest, PanelsGrowBackWhenTheWindowGrowsAgain) {
    using namespace lfs::vis::gui;

    registerPanel("lfs.asset_manager", PanelSpace::LeftDock, 100.0f);
    auto& reg = PanelRegistry::instance();
    reg.set_panel_enabled("lfs.asset_manager", true);
    ASSERT_TRUE(reg.set_panel_space("lfs.asset_manager", PanelSpace::LeftDock));
    const float previous_dpi = lfs::python::get_shared_dpi_scale();
    lfs::python::set_shared_dpi_scale(1.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext ctx;
    ctx.ui = &ui;
    PanelInputState input;
    const ScreenState wide{.work_size = {1920.0f, 1200.0f}};
    const ScreenState narrow{.work_size = {640.0f, 480.0f}};
    const auto show = [&](const ScreenState& s) {
        layout.enforceWidthConstraints(true, false, s);
        layout.renderLeftDock(ctx, true, false, input, s);
    };
    layout.setLeftDockWidth(320.0f);
    layout.setRightPanelWidth(360.0f, wide);
    show(wide);

    show(narrow);
    EXPECT_LT(layout.getLeftDockWidth() + layout.getRightPanelWidth(), 640.0f);
    EXPECT_FLOAT_EQ(layout.captureProjectState().left_dock_width, 320.0f);
    EXPECT_FLOAT_EQ(layout.captureProjectState().right_panel_width, 360.0f);

    lfs::python::set_shared_dpi_scale(2.0f);
    show(ScreenState{.work_size = {1000.0f, 700.0f}});
    EXPECT_FALSE(layout.isLeftDockVisible());
    lfs::python::set_shared_dpi_scale(1.0f);
    show(wide);
    EXPECT_TRUE(layout.isLeftDockVisible());
    EXPECT_FLOAT_EQ(layout.getLeftDockWidth(), 320.0f);
    EXPECT_FLOAT_EQ(layout.getRightPanelWidth(), 360.0f);
    lfs::python::set_shared_dpi_scale(previous_dpi);
}

TEST_F(PanelLayoutRenderDemandTest, SceneTreeKeepsRowsOnShortWindowsAtHighUiScale) {
    using lfs::vis::gui::PanelLayoutManager;
    PanelLayoutManager layout;
    constexpr float dpi = 2.0f;
    constexpr float avail_h = 684.0f;
    EXPECT_GE(layout.scenePanelHeight(avail_h, dpi), avail_h * 0.5f)
        << "the default split left the scene tree without rows";
    EXPECT_LE(layout.scenePanelHeight(300.0f, dpi), 150.0f) << "the scene took more than half a tiny panel";
    EXPECT_FLOAT_EQ(layout.scenePanelHeight(1100.0f, 1.0f),
                    1100.0f * layout.getScenePanelRatio() - PanelLayoutManager::SPLITTER_H * 0.5f)
        << "the minimum overrode the user's split on a tall panel";
}

TEST_F(PanelLayoutRenderDemandTest, FloatingToolbarStaysOutsideTheDockResizeBand) {
    using namespace lfs::vis::gui;

    auto projects = registerPanel("lfs.asset_manager", PanelSpace::LeftDock, 100.0f);
    PanelLayoutManager layout;
    UIContext ui;
    PanelDrawContext ctx;
    ctx.ui = &ui;
    PanelInputState input;
    const auto s = screen();
    layout.renderLeftDock(ctx, true, false, input, s);
    const auto before = layout.computeLeftDockLayout(true, false, s);
    input.mouse_x = before.toolbar_x + 1.0f;
    input.mouse_y = 200.0f;
    input.mouse_clicked[0] = true;
    input.mouse_down[0] = true;
    layout.renderLeftDock(ctx, true, false, input, s);
    EXPECT_FALSE(layout.isResizeInteractionActive());
    EXPECT_FLOAT_EQ(layout.getLeftDockWidth(), before.panel_width);

    // The dock content stops before the inner half of the resize zone.
    input.mouse_x = before.panel_x + before.panel_width - 2.0f;
    layout.renderLeftDock(ctx, true, false, input, s);
    EXPECT_TRUE(layout.isResizeInteractionActive());
    EXPECT_FLOAT_EQ(projects->last_draw_width,
                    resizeContentWidth(before.panel_width, lfs::python::get_shared_dpi_scale()));
    input.mouse_down[0] = false;
    input.mouse_clicked[0] = false;
    layout.renderLeftDock(ctx, true, false, input, s);
    EXPECT_FALSE(layout.isResizeInteractionActive());

    // The outer half starts a drag as well.
    input.mouse_x = before.panel_x + before.panel_width + 2.0f;
    input.mouse_down[0] = true;
    input.mouse_clicked[0] = true;
    layout.renderLeftDock(ctx, true, false, input, s);
    EXPECT_TRUE(layout.isResizeInteractionActive());
    input.mouse_clicked[0] = false;
    input.mouse_x += 180.0f;
    layout.renderLeftDock(ctx, true, false, input, s);
    const auto after = layout.computeLeftDockLayout(true, false, s);
    EXPECT_FLOAT_EQ(after.panel_width, before.panel_width + 180.0f);
    EXPECT_FLOAT_EQ(after.toolbar_x, after.panel_x + after.panel_width +
                                         22.0f * lfs::python::get_shared_dpi_scale());
    EXPECT_LE(after.edge_max_x, after.toolbar_x);
    input.mouse_down[0] = false;
    input.mouse_x = s.work_pos.x + s.work_size.x + 200.0f;
    layout.renderLeftDock(ctx, true, false, input, s);
    EXPECT_FALSE(layout.isResizeInteractionActive());
    EXPECT_FLOAT_EQ(layout.getLeftDockWidth(), after.panel_width);
}

TEST_F(PanelLayoutRenderDemandTest, ConsoleResolutionMatchesPreparedViewportWhenReopeningDock) {
    using namespace lfs::vis::gui;
    const float previous_dpi = lfs::python::get_shared_dpi_scale();
    lfs::python::set_shared_dpi_scale(1.0f);
    PanelLayoutManager layout;
    const ScreenState screen{.work_size = {900.0f, 600.0f}};
    layout.setSideDockCollapsed(lfs::core::SideDock::Left, true);
    layout.setRightPanelWidth(360.0f, screen);
    layout.setPythonConsoleWidth(450.0f);
    layout.enforceWidthConstraints(true, false, screen);
    const auto prepared = layout.computeViewportLayout(true, false, true, screen);
    const float resolved = layout.resolvePythonConsoleWidth(screen);
    EXPECT_FLOAT_EQ(resolved, 338.0f);
    EXPECT_FLOAT_EQ(prepared.size.x, 198.0f);
    layout.setPythonConsoleWidth(resolved);
    EXPECT_EQ(layout.computeViewportLayout(true, false, true, screen).size, prepared.size);
    for (float width : {100.0f, 250.0f, 360.0f}) {
        const ScreenState narrow{.work_size = {width, 600.0f}};
        layout.enforceWidthConstraints(true, false, narrow);
        const float console = layout.resolvePythonConsoleWidth(narrow);
        EXPECT_GE(console, 0.0f);
        EXPECT_LE(console, width);
        EXPECT_GE(layout.computeViewportLayout(true, false, true, narrow).size.x, 0.0f);
    }
    lfs::python::set_shared_dpi_scale(previous_dpi);
}

TEST_F(PanelLayoutRenderDemandTest, SuspendsOnlyDockHostsIncludingChildrenWithoutDisablingPanels) {
    using namespace lfs::vis::gui;
    auto& reg = PanelRegistry::instance();
    const auto root = registerPanel("test.suspend.root", PanelSpace::MainPanelTab, 100);
    const auto child = registerPanel("test.suspend.child", PanelSpace::MainPanelTab, 100);
    const auto left = registerPanel("test.suspend.left", PanelSpace::LeftDock, 100);
    const auto floating = registerPanel("test.suspend.floating", PanelSpace::Floating, 100);
    ASSERT_TRUE(reg.set_panel_parent("test.suspend.child", "test.suspend.root"));
    reg.suspend_input(PanelSpace::LeftDock);
    EXPECT_EQ(left->suspend_count, 1);
    EXPECT_EQ(root->suspend_count, 0);
    EXPECT_EQ(child->suspend_count, 0);
    reg.suspend_input(PanelSpace::MainPanelTab);
    EXPECT_EQ(root->suspend_count, 1);
    EXPECT_EQ(child->suspend_count, 1);
    EXPECT_EQ(floating->suspend_count, 0);
    for (const char* id : {"test.suspend.root", "test.suspend.child", "test.suspend.left", "test.suspend.floating"}) {
        const auto panel = reg.get_panel(id);
        ASSERT_TRUE(panel.has_value());
        EXPECT_TRUE(panel->enabled);
    }
}
